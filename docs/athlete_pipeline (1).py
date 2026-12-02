"""
EC601 - predicting athletic performance from prior wearable data.
Dataset: GoldenCheetah OpenData (OSF 6hfpz). One zip per athlete, holding
  - {athlete-id}.json : athlete info + per-workout summary
  - one CSV per workout: second-by-second secs, km, power, hr, cad, alt

Pipeline
  1. summarise_athlete()  zip  -> one row per workout   (cached to disk)
  2. clean_workouts()     drop junk workouts / impossible sensor values
  3. build_examples()     workouts -> weekly (features from the past, target in the future)
  4. split_by_athlete()   train / val / test with no athlete in two sets
  5. train_mlp()          PyTorch regressor with early stopping, compared to a baseline
  6. compare_models()     baselines vs ridge vs boosted trees vs MLP over several splits
  7. feature_importance() which feature groups the prediction relies on

Target ("timed-trial outcome"): best 20-minute average power in the NEXT 28 days.
Features: only data from on/before the snapshot date, so nothing leaks from the future.
"""
from collections import Counter
from pathlib import Path
import json
import re
import zipfile

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. Loading: zip -> per-workout summary
# ----------------------------------------------------------------------------
# Accepted spellings for each channel (CSV headers are lower-cased first).
ALIASES = {
    "secs": ["secs", "time", "seconds"],
    "km": ["km", "distance"],
    "power": ["power", "watts"],
    "hr": ["hr", "heartrate", "heart_rate"],
    "cad": ["cad", "cadence"],
    "alt": ["alt", "altitude"],
}
DATE_RE = re.compile(r"(\d{4})\D(\d{2})\D(\d{2})\D(\d{2})\D(\d{2})\D(\d{2})")


def _col(df, name):
    for alias in ALIASES[name]:
        if alias in df.columns:
            return pd.to_numeric(df[alias], errors="coerce").to_numpy(dtype=float).copy()
    return np.full(len(df), np.nan)


MAX_HOLD_S = 10      # gaps up to this long hold the last reading ("smart recording"); longer ones are pauses


def best_average(x, seconds, dt=1.0, secs=None):
    """Highest average of x over any window of `seconds` of ELAPSED time (mean-maximal effort).
    `secs` is each sample's timestamp. A sample lasts until the next one if that is at most MAX_HOLD_S
    away; otherwise it lasts `dt` and the rest of the gap counts as zero. Without `secs`, samples are
    taken to be `dt` apart. NaN if less than `seconds` of data was recorded."""
    x = np.nan_to_num(np.asarray(x, dtype=float))
    if len(x) == 0:
        return np.nan
    # time steps between samples; missing, repeated or backwards timestamps count as one normal step
    step = np.full(len(x) - 1, float(dt)) if secs is None else np.diff(np.asarray(secs, dtype=float))
    step = np.where(np.isfinite(step) & (step > 0), step, dt)
    t = np.concatenate([[0.0], np.cumsum(step)])
    lasts = np.append(np.where(step <= max(MAX_HOLD_S, dt), step, dt), dt)
    if lasts.sum() < seconds - 1e-6:
        return np.nan
    # running total of (power x time) at the start and end of every sample; flat during pauses
    done = np.cumsum(x * lasts)
    edges = np.column_stack([t, t + lasts]).ravel()
    total = np.column_stack([done - x * lasts, done]).ravel()
    # the best window starts or ends at one of those points
    starts = np.clip(np.concatenate([edges, edges - seconds]), 0.0, max(edges[-1] - seconds, 0.0))
    gain = np.interp(starts + seconds, edges, total) - np.interp(starts, edges, total)
    return float(gain.max() / seconds)


def normalized_power(power, dt=1.0):
    n = int(round(30 / dt))
    if len(power) < n * 2:
        return np.nan
    c = np.cumsum(np.insert(np.nan_to_num(power), 0, 0.0))
    rolling = (c[n:] - c[:-n]) / n
    return float(np.mean(rolling ** 4) ** 0.25)


def summarise_workout(df):
    """Second-by-second samples -> dict of summary numbers for one workout."""
    df = df.rename(columns=lambda c: str(c).strip().lower())
    secs, km = _col(df, "secs"), _col(df, "km")
    power, hr, cad, alt = _col(df, "power"), _col(df, "hr"), _col(df, "cad"), _col(df, "alt")
    if len(df) < 2:
        return None

    # sensor sanity limits -> NaN (treated as missing, not as zero)
    power[(power < 0) | (power > 2500)] = np.nan
    hr[(hr < 30) | (hr > 230)] = np.nan
    cad[(cad < 0) | (cad > 250)] = np.nan

    dt = np.nanmedian(np.diff(secs)) if np.isfinite(secs).sum() > 2 else 1.0
    if not np.isfinite(dt) or dt <= 0:
        dt = 1.0
    duration = len(df) * dt
    has_power = np.nanmax(power) > 0 if np.isfinite(power).any() else False
    has_hr = np.isfinite(hr).mean() > 0.5

    out = {
        "duration_h": duration / 3600,
        "distance_km": np.nanmax(km) if np.isfinite(km).any() else np.nan,
        "hr_avg": np.nanmean(hr) if has_hr else np.nan,
        "hr_max": np.nanmax(hr) if has_hr else np.nan,
        "cad_avg": np.nanmean(cad[cad > 0]) if (cad > 0).any() else np.nan,
        "climb_m": float(np.nansum(np.clip(np.diff(alt), 0, None))) if np.isfinite(alt).sum() > 2 else np.nan,
        "power_avg": np.nan, "np": np.nan, "work_kj": np.nan,
        "mmp_1m": np.nan, "mmp_5m": np.nan, "mmp_10m": np.nan, "mmp_20m": np.nan, "mmp_60m": np.nan,
    }
    if has_power:
        out["power_avg"] = np.nanmean(power)
        out["np"] = normalized_power(power, dt)
        out["work_kj"] = np.nansum(power) * dt / 1000
        out["mmp_1m"] = best_average(power, 60, dt, secs)
        out["mmp_5m"] = best_average(power, 300, dt, secs)
        out["mmp_10m"] = best_average(power, 600, dt, secs)
        out["mmp_20m"] = best_average(power, 1200, dt, secs)
        out["mmp_60m"] = best_average(power, 3600, dt, secs)        # NaN for rides shorter than 1 h
    return out


def _read_athlete_json(zf):
    """Returns (athlete info dict, {workout timestamp -> sport}). Tolerates a missing/odd JSON."""
    info, sports = {}, {}
    for name in zf.namelist():
        if not name.lower().endswith(".json"):
            continue
        try:
            meta = json.loads(zf.read(name).decode("utf-8", errors="ignore"))
        except Exception:
            continue
        athlete = meta.get("ATHLETE", {})
        info = {"gender": athlete.get("gender"), "yob": pd.to_numeric(athlete.get("yob"), errors="coerce")}
        for ride in meta.get("RIDES", []):
            m = DATE_RE.search(str(ride.get("date", "")))
            if m:
                sports[pd.Timestamp(*map(int, m.groups()))] = ride.get("sport")
    return info, sports


MAX_UTC_OFFSET_S = 14 * 3600


def match_sports(starts, sports):
    """Sport label for each workout start time. CSV file names appear to use local time and the JSON
    uses UTC, so two times match if they differ by a whole number of quarter hours, at most 14 hours.
    If several JSON rides qualify, take the offset seen most often in this athlete's unambiguous
    matches, then the smallest offset."""
    when = {int((t - pd.Timestamp(0)).total_seconds()): t for t in sports}
    candidates = []
    for start in starts:
        sec = int((start - pd.Timestamp(0)).total_seconds())
        offsets = range(-MAX_UTC_OFFSET_S, MAX_UTC_OFFSET_S + 1, 900)
        candidates.append([(off, when[sec - off]) for off in offsets if sec - off in when])
    common = Counter(c[0][0] for c in candidates if len(c) == 1)
    return [sports[min(c, key=lambda m: (-common[m[0]], abs(m[0])))[1]] if c else None for c in candidates]


def summarise_athlete(zip_path):
    """One athlete zip -> DataFrame with one row per workout."""
    zip_path = Path(zip_path)
    rows = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        info, sports = _read_athlete_json(zf)
        for name in zf.namelist():
            if not name.lower().endswith(".csv"):
                continue
            m = DATE_RE.search(Path(name).name)      # workout start time is in the file name
            if not m:
                continue
            try:
                with zf.open(name) as f:
                    row = summarise_workout(pd.read_csv(f))
            except Exception:
                continue                              # corrupt / empty file
            if row is None:
                continue
            start = pd.Timestamp(*map(int, m.groups()))
            rows.append({"athlete": zip_path.stem, "start": start, "sport": None, **info, **row})
    for r, sport in zip(rows, match_sports([r["start"] for r in rows], sports)):
        r["sport"] = sport
    return pd.DataFrame(rows)


def load_all(directory, cache_dir="workout_cache_v3", max_athletes=None):
    """Summarise every athlete zip in `directory`. Each athlete is cached, so reruns are fast
    and an interrupted run resumes where it stopped. Use a new cache_dir whenever
    summarise_workout or the sport matching changes: cached files are not recomputed."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    zips = sorted(p for p in Path(directory).iterdir() if zipfile.is_zipfile(p))
    frames = []
    for i, zp in enumerate(zips[:max_athletes]):
        cached = cache_dir / f"{zp.stem}.csv"
        if cached.exists():
            if cached.stat().st_size > 1:
                frames.append(pd.read_csv(cached, parse_dates=["start"]))
            continue
        try:
            df = summarise_athlete(zp)
        except zipfile.BadZipFile:
            df = pd.DataFrame()
        df.to_csv(cached, index=False)
        if len(df):
            frames.append(df)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(zips[:max_athletes])} athletes summarised")
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------
# 2. Cleaning
# ----------------------------------------------------------------------------
BIKE_LABELS = {"bike", "cycling", "virtualride", "ride", "ebikeride", "mountainbikeride"}
NON_BIKE_RE = (r"\b(?:run|running|swim|swimming|row|rowing|walk|walking|hike|hiking|ski|skiing|"
               r"paddle|paddling|standuppaddling|ellip\w*|strength|yoga|treadmill|kayak\w*)\b")


def cycling_mask(w):
    """True for workouts that look like cycling. Most workouts have no sport label and many labels
    are free text (workout names), so:
      1. clear bike label            -> keep
      2. clear non-bike label        -> drop (run, swim, row, walk, elliptical...)
      3. no label / unclear label    -> keep only if it has 20-min power, and either
           - has a cadence of 40-125 rpm, or
           - has no cadence and does not average 1-20 km/h (0 or missing distance is kept)
    Cadence alone does not separate running: in this data many runs have no cadence, and the median
    of the labelled runs checked was about 87, inside the cycling range. On labelled workouts with
    20-min power this rule passed 16.3% of runs and 99.3% of bike rides (the cadence-only rule:
    97.6% and 99.9%). Some runs without a label can still get through.
    """
    label = w["sport"].astype("string").str.lower().str.strip()
    is_bike = label.isin(BIKE_LABELS).fillna(False).to_numpy()
    is_other = label.str.contains(NON_BIKE_RE, regex=True).fillna(False).to_numpy() & ~is_bike
    cad = w["cad_avg"]
    slow = (w["distance_km"] / w["duration_h"]).between(1, 20)        # running speeds, in km/h
    plausible = w["mmp_20m"].notna() & (cad.between(40, 125) | (cad.isna() & ~slow))
    keep = is_bike | (~is_other & plausible.to_numpy())
    print(f"cycling filter: {len(w):,} workouts -> kept {keep.sum():,} "
          f"({(is_bike).sum():,} labelled bike, {(keep & ~is_bike).sum():,} by power+cadence); "
          f"dropped {(is_other).sum():,} labelled non-bike, {(~keep & ~is_other).sum():,} unlabelled without cycling power")
    return keep


def clean_workouts(w, min_minutes=10, max_hours=12, cycling_only=True):
    """cycling_only: running/rowing watts are not comparable to cycling watts (see cycling_mask)."""
    w = w.drop_duplicates(["athlete", "start"]).copy()
    if cycling_only:
        w = w[cycling_mask(w)]
    w = w[w["duration_h"].between(min_minutes / 60, max_hours)]
    # corrupt distance channel (seen: 75,000 km/h): blank the distance, keep the rest of the workout
    w.loc[w["distance_km"] / w["duration_h"] > 80, "distance_km"] = np.nan
    w = w[w["start"].between("2000-01-01", pd.Timestamp.now())]
    # a 20-min best above ~500 W is beyond world-class: almost always a mis-calibrated meter
    for col, limit in [("mmp_20m", 500), ("mmp_5m", 700), ("mmp_1m", 1200)]:
        w.loc[w[col] > limit, ["power_avg", "np", "work_kj", "mmp_1m", "mmp_5m", "mmp_10m",
                               "mmp_20m", "mmp_60m"]] = np.nan
    return w.sort_values(["athlete", "start"]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# 3. Features (past) and target (future)
# ----------------------------------------------------------------------------
NEAR_BEST = 0.95      # a "near-best" day reaches this share of the 90-day best 20-min power
NEW_FEATURES = ["best20m_7d", "best20m_14d", "best20m_180d", "days_since_best20m_90d",
                "near_best_days_28d", "power_rides_28d",
                "best10m_28d", "best10m_90d", "best60m_28d", "best60m_90d"]


def _days_since_max(window):
    """Days from the most recent occurrence of the window's maximum to the window's last day."""
    return float(np.nanargmax(window[::-1]))      # reversed, so the first hit is the most recent


def _athlete_examples(w, horizon=28, step=7, latest_only=False, as_of=None):
    day = w["start"].dt.normalize()
    agg = w.groupby(day).agg(
        hours=("duration_h", "sum"), km=("distance_km", "sum"), kj=("work_kj", "sum"),
        sessions=("duration_h", "size"), hr=("hr_avg", "mean"), np_=("np", "mean"),
        mmp1=("mmp_1m", "max"), mmp5=("mmp_5m", "max"), mmp20=("mmp_20m", "max"),
        mmp10=("mmp_10m", "max"), mmp60=("mmp_60m", "max"), power_rides=("mmp_20m", "count"))
    end = agg.index.max() if as_of is None else max(agg.index.max(), pd.Timestamp(as_of).normalize())
    d = agg.reindex(pd.date_range(agg.index.min(), end, freq="D"))          # as_of: days after the last ride count as rest
    load = ["hours", "km", "kj", "sessions", "power_rides"]
    d[load] = d[load].fillna(0)                      # no workout that day = zero load
    active = (d["sessions"] > 0).astype(float)

    f = pd.DataFrame(index=d.index)
    # --- training volume over the last week / month / quarter
    for n in (7, 28, 90):
        f[f"hours_{n}d"] = d["hours"].rolling(n, min_periods=1).sum()
        f[f"kj_{n}d"] = d["kj"].rolling(n, min_periods=1).sum()
    f["km_28d"] = d["km"].rolling(28, min_periods=1).sum()
    f["sessions_7d"] = d["sessions"].rolling(7, min_periods=1).sum()
    f["sessions_28d"] = d["sessions"].rolling(28, min_periods=1).sum()
    # --- fitness / fatigue / form (exponentially weighted load, as in the Banister model)
    f["fitness_42d"] = d["kj"].ewm(alpha=1 / 42, adjust=False).mean()
    f["fatigue_7d"] = d["kj"].ewm(alpha=1 / 7, adjust=False).mean()
    f["form"] = f["fitness_42d"] - f["fatigue_7d"]
    f["ramp_28d"] = f["fitness_42d"] - f["fitness_42d"].shift(28)
    # --- consistency: the proposal's focus on non-professionals who train irregularly
    f["active_days_28d"] = active.rolling(28, min_periods=1).sum()
    f["weekly_hours_std_12w"] = f["hours_7d"].rolling(84, min_periods=14).std()
    last_active = pd.Series(np.where(active > 0, np.arange(len(d)), np.nan), index=d.index).ffill()
    f["days_since_last"] = np.arange(len(d)) - last_active
    # --- prior performance
    for name, col in [("best1m", "mmp1"), ("best5m", "mmp5"), ("best20m", "mmp20")]:
        f[f"{name}_28d"] = d[col].rolling(28, min_periods=1).max()
        f[f"{name}_90d"] = d[col].rolling(90, min_periods=1).max()
    for name, col in [("best10m", "mmp10"), ("best60m", "mmp60")]:
        f[f"{name}_28d"] = d[col].rolling(28, min_periods=1).max()
        f[f"{name}_90d"] = d[col].rolling(90, min_periods=1).max()
    # shorter and longer windows for the target's own duration
    for n in (7, 14, 180):
        f[f"best20m_{n}d"] = d["mmp20"].rolling(n, min_periods=1).max()
    # --- recency and opportunity
    f["days_since_best20m_90d"] = d["mmp20"].rolling(90, min_periods=1).apply(_days_since_max, raw=True)
    # days (not rides) in the last 28 within NEAR_BEST of the 90-day best as of the snapshot day
    f["near_best_days_28d"] = sum(
        (d["mmp20"].shift(k) >= NEAR_BEST * f["best20m_90d"]).astype(float) for k in range(28))
    f["power_rides_28d"] = d["power_rides"].rolling(28, min_periods=1).sum()   # rides with 20-min power
    f["best20m_trend"] = f["best20m_28d"] / f["best20m_90d"]
    f["sprint_vs_endurance"] = f["best1m_90d"] / f["best20m_90d"]
    # --- heart rate and efficiency (watts produced per heartbeat; rises as aerobic fitness improves)
    f["hr_avg_28d"] = d["hr"].rolling(28, min_periods=1).mean()
    ef = d["np_"] / d["hr"]
    f["efficiency_28d"] = ef.rolling(28, min_periods=1).mean()
    f["efficiency_trend"] = f["efficiency_28d"] / ef.rolling(90, min_periods=1).mean()

    # --- target: best 20-min power in the `horizon` days AFTER the snapshot day
    future = d["mmp20"][::-1].rolling(horizon, min_periods=1).max()[::-1].shift(-1)
    f["target"] = future
    f["baseline"] = f["best20m_90d"]                 # "they'll do what they did before"

    if latest_only:                                  # forecasting: only the last day, no target needed
        return f.iloc[[-1]].dropna(subset=["best20m_90d"]) if len(f) > 90 else f.iloc[0:0]
    f = f.iloc[90::step]                             # weekly snapshots, after 90 days of history
    f = f.iloc[: max(0, len(f) - horizon // step)]   # future window must lie inside the data
    return f.dropna(subset=["target", "best20m_90d"])


AGE_RANGE = (10, 90)      # ages outside this come from a wrong year of birth


def build_examples(workouts, horizon=28, step=7, min_sessions_28d=4, latest_only=False, as_of=None):
    """One row per athlete per week: features from the past, target from the future."""
    parts = []
    for athlete, w in workouts.groupby("athlete"):
        if w["mmp_20m"].notna().sum() < 10:
            continue                                 # no usable power meter
        ex = _athlete_examples(w, horizon, step, latest_only, as_of)
        if ex.empty:
            continue
        ex.insert(0, "athlete", athlete)
        ex.insert(1, "date", ex.index)
        if "yob" in w and pd.notna(w["yob"].iloc[0]):
            age = ex["date"].dt.year - float(w["yob"].iloc[0])
            ex["age"] = age.where(age.between(*AGE_RANGE))      # data-entry errors -> missing
        if "gender" in w:
            ex["is_female"] = float(str(w["gender"].iloc[0]).upper().startswith("F"))
        parts.append(ex)
    if latest_only:                                  # one row per athlete: their most recent day, for forecasting
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    ex = pd.concat(parts, ignore_index=True)
    ex = ex[ex["sessions_28d"] >= min_sessions_28d]
    # predict the change relative to the athlete's own level, not raw watts (see notes)
    ex["target_ratio"] = ex["target"] / ex["baseline"]
    return ex[ex["target_ratio"].between(0.4, 1.6)].reset_index(drop=True)


NON_FEATURES = ["athlete", "date", "target", "target_ratio", "baseline"]


def feature_columns(examples):
    return [c for c in examples.columns if c not in NON_FEATURES]


# ----------------------------------------------------------------------------
# 4. Split + normalise
# ----------------------------------------------------------------------------
def split_by_athlete(examples, val=0.15, test=0.15, seed=0):
    """Whole athletes go to one set, so the test set is people the model has never seen."""
    athletes = np.array(examples["athlete"].unique(), dtype=object)
    np.random.default_rng(seed).shuffle(athletes)
    n_test, n_val = int(len(athletes) * test), int(len(athletes) * val)
    test_a, val_a = set(athletes[:n_test]), set(athletes[n_test:n_test + n_val])
    is_test, is_val = examples["athlete"].isin(test_a), examples["athlete"].isin(val_a)
    return examples[~is_test & ~is_val], examples[is_val], examples[is_test]


def fit_scaler(train, cols):
    """Median for filling gaps, mean/std for z-scoring: all from the TRAINING set only."""
    med = train[cols].median()
    filled = train[cols].fillna(med)
    return {"cols": cols, "median": med, "mean": filled.mean(), "std": filled.std().replace(0, 1)}


def transform(df, scaler):
    x = df[scaler["cols"]].replace([np.inf, -np.inf], np.nan).fillna(scaler["median"])
    return ((x - scaler["mean"]) / scaler["std"]).clip(-5, 5).to_numpy(dtype=np.float32)


# ----------------------------------------------------------------------------
# 5. Model
# ----------------------------------------------------------------------------
def train_mlp(train, val, test, hidden=64, lr=1e-3, max_epochs=300, patience=20, seed=0, device=None):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    cols = feature_columns(train)
    scaler = fit_scaler(train, cols)
    if device is None:
        device = "cpu"
        if torch.cuda.is_available():
            try:                                      # the GPU may be too old for this PyTorch build
                torch.randperm(4, device="cuda")
                device = "cuda"
            except Exception:
                print("GPU not usable with this PyTorch build - training on CPU instead")

    def tensors(df):
        return (torch.tensor(transform(df, scaler), device=device),
                torch.tensor(df["target_ratio"].to_numpy(np.float32), device=device))

    (xtr, ytr), (xva, yva), (xte, _) = tensors(train), tensors(val), tensors(test)
    model = nn.Sequential(
        nn.Linear(len(cols), hidden), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()

    best_val, best_state, stale = float("inf"), None, 0
    for epoch in range(max_epochs):
        model.train()
        for idx in torch.randperm(len(xtr), device=device).split(256):
            opt.zero_grad()
            loss_fn(model(xtr[idx]).squeeze(1), ytr[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(xva).squeeze(1), yva).item()
        if v < best_val - 1e-6:                       # early stopping on the validation set
            best_val, stale = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred = model(xte).squeeze(1).cpu().numpy() * test["baseline"].to_numpy()
    truth, base = test["target"].to_numpy(), test["baseline"].to_numpy()
    report = {
        "epochs": epoch + 1,
        "test_examples": len(test), "test_athletes": test["athlete"].nunique(),
        "model_MAE_watts": float(np.mean(np.abs(pred - truth))),
        "baseline_MAE_watts": float(np.mean(np.abs(base - truth))),
        "model_MAPE_%": float(np.mean(np.abs(pred - truth) / truth) * 100),
        "baseline_MAPE_%": float(np.mean(np.abs(base - truth) / truth) * 100),
    }
    return model, scaler, report


# ----------------------------------------------------------------------------
# 6. Is the result robust? Several athlete splits, several methods
# ----------------------------------------------------------------------------
def compare_models(examples, seeds=(0, 1, 2, 3, 4)):
    """Test-set MAE in watts for naive baselines, two classical models and the MLP,
    repeated over different random athlete splits. Returns one row per split."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    rows = []
    for seed in seeds:
        train, val, test = split_by_athlete(examples, seed=seed)
        truth, base = test["target"].to_numpy(), test["baseline"].to_numpy()
        mae = lambda pred: float(np.mean(np.abs(pred - truth)))
        scaler = fit_scaler(train, feature_columns(train))
        fit_on = pd.concat([train, val])              # these two don't need a validation set
        xfit, yfit, xte = transform(fit_on, scaler), fit_on["target_ratio"], transform(test, scaler)
        row = {
            "seed": seed, "test_athletes": test["athlete"].nunique(),
            "90d best": mae(base),
            "90d best x typical drop": mae(base * train["target_ratio"].median()),
            "28d best": mae(test["best20m_28d"].fillna(test["baseline"]).to_numpy()),
            "ridge": mae(Ridge(alpha=1.0).fit(xfit, yfit).predict(xte) * base),
            "boosted trees": mae(HistGradientBoostingRegressor(random_state=seed).fit(xfit, yfit).predict(xte) * base),
            "MLP": train_mlp(train, val, test, seed=seed)[2]["model_MAE_watts"],
        }
        rows.append(row)
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})
    table = pd.DataFrame(rows).set_index("seed")
    print("\nMAE in watts over", len(table), "splits (lower is better):")
    print(table.drop(columns="test_athletes").agg(["mean", "std"]).T.round(2).sort_values("mean"))
    return table


# ----------------------------------------------------------------------------
# 7. Which features matter?
# ----------------------------------------------------------------------------
FEATURE_GROUPS = {
    "training volume": ["hours_7d", "kj_7d", "hours_28d", "kj_28d", "hours_90d", "kj_90d",
                        "km_28d", "sessions_7d", "sessions_28d"],
    "fitness / fatigue / form": ["fitness_42d", "fatigue_7d", "form", "ramp_28d"],
    "consistency / recovery": ["active_days_28d", "weekly_hours_std_12w", "days_since_last"],
    "prior performance": ["best1m_28d", "best1m_90d", "best5m_28d", "best5m_90d", "best20m_28d",
                          "best20m_90d", "best20m_trend", "sprint_vs_endurance",
                          "best10m_28d", "best10m_90d", "best60m_28d", "best60m_90d",
                          "best20m_7d", "best20m_14d", "best20m_180d"],
    "recency / opportunity": ["days_since_best20m_90d", "near_best_days_28d", "power_rides_28d"],
    "heart rate / efficiency": ["hr_avg_28d", "efficiency_28d", "efficiency_trend"],
    "athlete (age, sex)": ["age", "is_female"],
}


def feature_importance(examples, seeds=(0, 1, 2), repeats=3):
    """Permutation importance of a boosted-tree model, measured on athletes it has never seen.
    Shuffling a feature (or a whole group of features) in the test set breaks its link to the
    target; importance = how many watts of average error that adds. Also returns the sign of each
    feature in a linear model. Both describe association with future performance, NOT cause:
    this does not show that changing a feature would change performance.
    Returns (per-feature table, per-group table)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(0)
    feat_rows, group_rows = [], []
    for seed in seeds:
        train, val, test = split_by_athlete(examples, seed=seed)
        cols = feature_columns(train)
        scaler = fit_scaler(train, cols)
        fit_on = pd.concat([train, val])
        xfit, yfit, xte = transform(fit_on, scaler), fit_on["target_ratio"], transform(test, scaler)
        trees = HistGradientBoostingRegressor(random_state=seed).fit(xfit, yfit)
        ridge = Ridge(alpha=1.0).fit(xfit, yfit)
        truth, base = test["target"].to_numpy(), test["baseline"].to_numpy()
        mae = lambda x: float(np.mean(np.abs(trees.predict(x) * base - truth)))
        ref = mae(xte)

        def permuted_cost(idx):
            costs = []
            for _ in range(repeats):
                x = xte.copy()
                x[:, idx] = x[rng.permutation(len(x))][:, idx]    # shuffle rows jointly for these columns
                costs.append(mae(x) - ref)
            return float(np.mean(costs))

        for j, c in enumerate(cols):
            # ridge coefficient: change in predicted ratio per 1 std of the feature, in watts
            feat_rows.append({"seed": seed, "feature": c, "watts_lost": permuted_cost([j]),
                              "linear_effect_W": float(ridge.coef_[j] * base.mean())})
        for g, names in FEATURE_GROUPS.items():
            idx = [cols.index(n) for n in names if n in cols]
            if idx:
                group_rows.append({"seed": seed, "group": g, "watts_lost": permuted_cost(idx)})

    feats = (pd.DataFrame(feat_rows).groupby("feature")
             .agg(watts_lost=("watts_lost", "mean"), spread=("watts_lost", "std"),
                  linear_effect_W=("linear_effect_W", "mean")).sort_values("watts_lost", ascending=False))
    groups = (pd.DataFrame(group_rows).groupby("group")
              .agg(watts_lost=("watts_lost", "mean"), spread=("watts_lost", "std"))
              .sort_values("watts_lost", ascending=False))
    return feats.round(3), groups.round(3)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    DATA = Path("/projectnb/ece601/EC601_Hendsch&Chiaravalloti/athlete_datasets/6hfpz-osfstorage-archive")
    workouts = clean_workouts(load_all(DATA, max_athletes=200))   # start small, then raise
    examples = build_examples(workouts)
    print(f"{len(workouts)} workouts -> {len(examples)} examples from {examples['athlete'].nunique()} athletes")
    train, val, test = split_by_athlete(examples)
    model, scaler, report = train_mlp(train, val, test)
    for k, v in report.items():
        print(f"{k:>20}: {v:.2f}" if isinstance(v, float) else f"{k:>20}: {v}")
