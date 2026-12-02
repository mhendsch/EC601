"""
Forecast of an athlete's best 20-minute power over the next 28 days, as a range.

The model predicts three quantiles (10%, 50%, 90%) of target_ratio = future best / 90-day best,
then multiplies by the athlete's 90-day best to get watts. Ranges are then widened or narrowed
by a margin measured on a separate group of athletes (conformalised quantile regression), so that
about 80% of new athletes' months should fall inside the range.

This is a forecast of what is likely, from athletes with similar histories. It does not say that
changing training would change the result.

Needs scikit-learn 1.1 or newer (quantile loss for HistGradientBoostingRegressor).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from athlete_pipeline import build_examples, feature_columns, fit_scaler, transform

QUANTILES = (0.1, 0.5, 0.9)
MIN_SESSIONS_28D = 4          # the model was trained on weeks with at least this many rides in 28 days


def _ratios(fit, df):
    """Quantiles of target_ratio for each row, in increasing order."""
    x = transform(df.reindex(columns=fit["scaler"]["cols"]), fit["scaler"])   # missing columns -> training median
    r = np.column_stack([fit["models"][q].predict(x) for q in fit["quantiles"]])
    return np.sort(r, axis=1)


def fit_forecast(train, quantiles=QUANTILES, seed=0):
    cols = feature_columns(train)
    scaler = fit_scaler(train, cols)
    x, y = transform(train, scaler), train["target_ratio"].to_numpy()
    models = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=seed).fit(x, y)
              for q in quantiles}
    return {"scaler": scaler, "models": models, "quantiles": tuple(quantiles), "margin": 0.0}


def calibrate(fit, calib):
    """Widen (or narrow) the range by the margin that would have covered the right share of the
    `calib` athletes' weeks. `calib` must be athletes the model was not trained on."""
    r, y = _ratios(fit, calib), calib["target_ratio"].to_numpy()
    miss = np.maximum(r[:, 0] - y, y - r[:, -1])          # how far outside the range each week fell (negative = inside)
    level = fit["quantiles"][-1] - fit["quantiles"][0]
    k = min(np.ceil((len(miss) + 1) * level) / len(miss), 1.0)
    return {**fit, "margin": float(np.quantile(miss, k))}


def predict_forecast(fit, df):
    """DataFrame (same index as df) with low / median / high in watts."""
    r = _ratios(fit, df)
    mid = r[:, len(fit["quantiles"]) // 2]
    low = np.minimum(r[:, 0] - fit["margin"], mid)
    high = np.maximum(r[:, -1] + fit["margin"], mid)
    base = df["baseline"].to_numpy()
    out = pd.DataFrame({"low": low * base, "median": mid * base, "high": high * base}, index=df.index)
    return out.clip(lower=0)


def naive_interval(train, df, lo=0.1, hi=0.9):
    """Simple comparison: the athlete's 28-day best times the typical spread seen in training."""
    ratio = (train["target"] / train["best20m_28d"].fillna(train["baseline"])).replace([np.inf, -np.inf], np.nan)
    q = ratio.quantile([lo, 0.5, hi]).to_numpy()
    base = df["best20m_28d"].fillna(df["baseline"]).to_numpy()
    return pd.DataFrame({"low": base * q[0], "median": base * q[1], "high": base * q[2]}, index=df.index)


def evaluate(pred, df):
    """Quality of a forecast on weeks whose real result (df['target']) is known."""
    y = df["target"].to_numpy()
    low, mid, high = (pred[c].to_numpy() for c in ("low", "median", "high"))
    return {"coverage_%": 100 * np.mean((y >= low) & (y <= high)),
            "below_range_%": 100 * np.mean(y < low), "above_range_%": 100 * np.mean(y > high),
            "mean_width_W": float(np.mean(high - low)),
            "median_MAE_W": float(np.mean(np.abs(mid - y)))}


def forecast_athlete(fit, workouts, athlete):
    """Plain-language forecast from an athlete's rides (`workouts` = cleaned rides)."""
    snap = build_examples(workouts[workouts["athlete"] == athlete], latest_only=True)
    if snap.empty:
        return (f"{athlete}: no forecast. It needs at least 10 rides with 20-minute power "
                "and more than 90 days of history.")
    row = snap.iloc[[0]]
    p = predict_forecast(fit, row).iloc[0]
    b28, b90 = row["best20m_28d"].iloc[0], row["baseline"].iloc[0]
    lines = [f"Athlete {athlete}, as of {row['date'].iloc[0]:%Y-%m-%d} (their last recorded ride day):",
             f"  Expected best 20-minute power over the next 28 days: {p['median']:.0f} W",
             f"  Likely range (about 8 months in 10): {p['low']:.0f} to {p['high']:.0f} W",
             f"  For comparison, their best was {b90:.0f} W over the last 90 days and "
             + (f"{b28:.0f} W over the last 28 days." if pd.notna(b28) else "not recorded in the last 28 days.")]
    if row["sessions_28d"].iloc[0] < MIN_SESSIONS_28D:
        lines.append(f"  Note: fewer than {MIN_SESSIONS_28D} rides in the last 28 days. The model was trained on "
                     "more active weeks, so treat this as rough.")
    lines.append("  This is the best 20 minutes in any recorded ride, so a month without a hard effort will come in "
                 "lower. It describes athletes with similar histories and does not say what to change.")
    return "\n".join(lines)
