"""
Proof-of-concept suggestions built on the forecast. NOT medical or coaching advice.

Three parts:
  1. Target wattage: the forecast range read as a floor (low), an expected value (median) and a stretch (high).
  2. A "log a test effort" prompt. The target is the best 20 minutes in ANY recorded ride, so a month with no
     hard 20-minute effort cannot score well. The prompt comes from the athlete's own recent history.
  3. What-if scenarios for the next 7 days: rest week, repeat last week, or last week with one 20-minute effort at
     90 / 95 / 100% of the 90-day best. The model re-forecasts the 28 days after that week for each.

Safeguards for part 3. The model learned from what athletes happened to do, and its features move together, so a
scenario is only reported with evidence from real athletes:
  * a scenario is shown only if at least MIN_WEEKS weeks from MIN_ATHLETES athletes with a similar profile
    did something like it (same rides per week; same share of best power for effort scenarios);
  * the result of those real weeks is shown next to the model's number;
  * "clear effect" needs the model and the similar athletes to agree on the direction, the change to be at least
    MIN_EFFECT of the repeat-week forecast, and an athlete-level 95% bootstrap interval that excludes zero;
    anything else is reported as "no clear effect".
The data are observational: athletes who rested or rode hard may differ in ways the features miss.
"""
import numpy as np
import pandas as pd

from athlete_pipeline import build_examples, NEAR_BEST
from forecast import predict_forecast, MIN_SESSIONS_28D

EFFORT_LEVELS = (0.90, 0.95, 1.00)     # 20-minute effort as a share of the 90-day best
LEVEL_TOL = 0.025                       # a real week counts as "like" a level if within this share of it
PROFILE = ["best20m_90d", "fitness_42d", "hours_28d", "sessions_28d", "age"]    # what makes athletes "similar"
COHORT_K = 2000                         # similar weeks considered
MIN_WEEKS, MIN_ATHLETES = 30, 15        # evidence needed before a scenario is shown
MIN_EFFECT = 0.01                       # model change needed (share of the repeat-week forecast)
DAY = pd.Timedelta(days=1)


# ----------------------------------------------------------------------------
# Evidence from real athletes
# ----------------------------------------------------------------------------
def make_chain(examples):
    """Pair every weekly row with the NEXT week's row (7 days later) of the same athlete.
    Gives, for each week: what the athlete did over the following 7 days, and how the 28 days after that went."""
    nxt = examples[["athlete", "date", "sessions_7d", "hours_7d", "best20m_7d", "target", "baseline"]].copy()
    nxt["date"] = nxt["date"] - 7 * DAY
    nxt.columns = ["athlete", "date", "next_sessions_7d", "next_hours_7d", "next_best20m_7d",
                   "next_target", "next_baseline"]
    c = examples.merge(nxt, on=["athlete", "date"])
    c["next_ratio"] = c["next_target"] / c["next_baseline"]             # outcome, as the model forecasts it
    c["next_effort"] = c["next_best20m_7d"] / c["baseline"]             # next week's best 20 min vs the 90-day best
    return c.reset_index(drop=True)


def _cohort(chain, row, athlete, k=COHORT_K):
    """The k weeks from OTHER athletes whose profile is closest to this athlete's current row."""
    ref = chain[chain["athlete"] != athlete]
    med, sd = ref[PROFILE].median(), ref[PROFILE].std().replace(0, 1)
    z = lambda d: ((d[PROFILE].fillna(med) - med) / sd).to_numpy(dtype=float)
    dist = np.linalg.norm(z(ref) - z(row)[0], axis=1)
    return ref.iloc[np.argsort(dist)[:min(k, len(ref))]]


def _wmedian(v, w):
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w)
    return v[min(np.searchsorted(c, 0.5 * c[-1]), len(v) - 1)]


def _boot_diff(ratio, in_a, in_b, athlete_code, reps=300, seed=0):
    """95% interval for median(a) - median(b), resampling whole athletes."""
    rng, m, out = np.random.default_rng(seed), athlete_code.max() + 1, []
    for _ in range(reps):
        cnt = np.bincount(rng.integers(0, m, m), minlength=m)[athlete_code]
        wa, wb = cnt * in_a, cnt * in_b
        if wa.sum() > 0 and wb.sum() > 0:
            out.append(_wmedian(ratio[in_a], wa[in_a]) - _wmedian(ratio[in_b], wb[in_b]))
    return tuple(np.percentile(out, [2.5, 97.5])) if len(out) >= 50 else (np.nan, np.nan)


def _band(coh, s):
    """Weeks whose next 7 days had about the same number of rides as the athlete's last week (s rides)."""
    return coh["next_sessions_7d"].between(0.67 * s, 1.5 * s)


# ----------------------------------------------------------------------------
# Hypothetical next week
# ----------------------------------------------------------------------------
def _next_week(g, as_of, kind, target_w=None):
    """Athlete's rides plus a hypothetical next 7 days: 'rest' adds nothing; 'repeat' copies the last 7 days
    shifted forward; 'effort' does the same but one ride includes a 20-minute effort at target_w."""
    if kind == "rest":
        return g, False
    day = g["start"].dt.normalize()
    last = g[(day > as_of - 7 * DAY) & (day <= as_of)].copy()
    last["start"] = last["start"] + 7 * DAY
    changed = False
    if kind == "effort":
        powered = last[last["mmp_20m"].notna()]
        pool = powered[powered["duration_h"] >= 0.75]
        pool = pool if len(pool) else (powered if len(powered) else last)
        i = pool["mmp_20m"].fillna(-1).idxmin() if pool["mmp_20m"].notna().any() else pool["duration_h"].idxmax()
        old = last.at[i, "mmp_20m"]
        if not (pd.notna(old) and old >= target_w):          # last week already had an effort this hard
            old = 0.0 if pd.isna(old) else old
            for col in ("mmp_1m", "mmp_5m", "mmp_10m", "mmp_20m"):   # shorter bests can't be below the 20-min best
                last.at[i, col] = max(target_w, last.at[i, col]) if pd.notna(last.at[i, col]) else target_w
            extra_kj = (target_w - old) * 1.2                         # 1200 s at the higher power, in kJ
            last.at[i, "work_kj"] = (last.at[i, "work_kj"] if pd.notna(last.at[i, "work_kj"]) else 0.0) + extra_kj
            last.at[i, "np"] = max(last.at[i, "np"], 0.9 * target_w) if pd.notna(last.at[i, "np"]) else 0.9 * target_w
            changed = True
    return pd.concat([g, last], ignore_index=True), changed


def _out_of_range(row_now, row_new, ref, cols, lo=0.01, hi=0.99):
    """Features that the scenario pushes outside the range seen in similar athletes' real weeks (`ref`),
    when they were inside before."""
    q = ref[cols].quantile([lo, hi])
    bad = []
    for c in cols:
        if pd.isna(row_new[c].iloc[0]):
            continue
        out_new = not (q.at[lo, c] <= row_new[c].iloc[0] <= q.at[hi, c])
        out_now = pd.notna(row_now[c].iloc[0]) and not (q.at[lo, c] <= row_now[c].iloc[0] <= q.at[hi, c])
        if out_new and not out_now:
            bad.append(c)
    return bad


# ----------------------------------------------------------------------------
# The three parts
# ----------------------------------------------------------------------------
def targets(fit, row):
    """Part 1: floor / expected / stretch in watts for the next 28 days, from the forecast range."""
    p = predict_forecast(fit, row).iloc[0]
    b90 = row["baseline"].iloc[0]
    return {"floor": p["low"], "expected": p["median"], "stretch": p["high"], "best_90d": b90}


def opportunity(row, chain, athlete):
    """Part 2: has the athlete had a chance to show their best? Returns (flag, message)."""
    near = row["near_best_days_28d"].iloc[0]
    rides = row["power_rides_28d"].iloc[0]
    since = row["days_since_best20m_90d"].iloc[0]
    b90 = row["baseline"].iloc[0]
    coh = _cohort(chain, row, athlete)
    zero, some = coh[coh["near_best_days_28d"] == 0], coh[coh["near_best_days_28d"] > 0]
    ev = ""
    if len(zero) >= MIN_WEEKS and len(some) >= MIN_WEEKS:
        ev = (f" Among {len(coh):,} weeks of similar athletes, the next-28-day best was a median "
              f"{zero['target_ratio'].median():.2f}x their 90-day best after a month with no such effort "
              f"({len(zero):,} weeks) and {some['target_ratio'].median():.2f}x after a month with at least one "
              f"({len(some):,} weeks). This is an association, not proof.")
    if rides == 0 or pd.isna(row["best20m_28d"].iloc[0]):
        return True, ("No ride with 20-minute power in the last 28 days. The target is the best 20 minutes in any "
                      f"recorded ride, so a hard 20-minute effort near {b90:.0f} W is needed to score near the "
                      "90-day best." + ev)
    if near == 0:
        return True, (f"No day in the last 28 came within {1 - NEAR_BEST:.0%} of the 90-day best ({b90:.0f} W); the "
                      f"best effort was {since:.0f} days ago. The forecast reflects that. A hard 20-minute effort "
                      "that gets recorded is the way to show where you are." + ev)
    return False, (f"{near:.0f} day(s) in the last 28 came within {1 - NEAR_BEST:.0%} of the 90-day best. Nothing to flag.")


def what_if(fit, workouts, athlete, chain, reps=300):
    """Part 3: re-forecast under rest / repeat / effort scenarios for the next 7 days, with evidence from similar
    athletes. Returns (table, note); table is None if the athlete cannot be assessed."""
    g = workouts[workouts["athlete"] == athlete]
    now = build_examples(g, latest_only=True)
    if now.empty:
        return None, "Not enough history for scenarios."
    row = now.iloc[[0]]
    as_of, s = row["date"].iloc[0], row["sessions_7d"].iloc[0]
    if s == 0:
        return None, "No rides in the last 7 days, so there is no usual week to build scenarios from."
    base = row["baseline"].iloc[0]
    coh = _cohort(chain, row, athlete)
    code = pd.factorize(coh["athlete"])[0]
    ratio = coh["next_ratio"].to_numpy()
    band = _band(coh, s).to_numpy()
    eff = coh["next_effort"]
    masks = {"rest": (coh["next_sessions_7d"] == 0).to_numpy(), "repeat": band}
    for L in EFFORT_LEVELS:
        masks[f"effort_{L:.2f}"] = (band & eff.between(L - LEVEL_TOL, L + LEVEL_TOL)).to_numpy()

    feature_cols = fit["scaler"]["cols"]
    rows, hyp_rows = [], {}
    plan = [("rest", "rest", None), ("repeat", "repeat", None)] + \
           [(f"effort_{L:.2f}", "effort", L * base) for L in EFFORT_LEVELS]
    for key, kind, watts in plan:
        gg, changed = _next_week(g, as_of, kind, watts)
        if kind == "effort" and not changed:
            continue                                            # last week already contained this effort
        hyp = build_examples(gg, latest_only=True, as_of=as_of + 7 * DAY)
        if hyp.empty:
            continue
        hyp_rows[key] = hyp.iloc[[0]]
        p = predict_forecast(fit, hyp_rows[key]).iloc[0]
        rows.append({"key": key, "watts": watts, "low": p["low"], "expected": p["median"], "high": p["high"],
                     "ratio": p["median"] / hyp_rows[key]["baseline"].iloc[0]})
    t = pd.DataFrame(rows).set_index("key")
    if "repeat" not in t.index:
        return None, "Could not build a usual week from the last 7 days."

    ref_exp = t.at["repeat", "expected"]
    out = []
    for key, r in t.iterrows():
        m = masks[key]
        n_w, n_a = int(m.sum()), int(pd.Series(code[m]).nunique())
        d_model = r["expected"] - ref_exp
        rec = {"scenario": key, "effort_W": r["watts"], "expected_W": r["expected"], "low_W": r["low"],
               "high_W": r["high"], "model_change_W": d_model, "similar_weeks": n_w, "similar_athletes": n_a,
               "similar_median_ratio": float(np.median(ratio[m])) if n_w else np.nan,
               "diff_vs_repeat": np.nan, "diff_ci_low": np.nan, "diff_ci_high": np.nan, "verdict": ""}
        if key == "repeat":
            odd = _out_of_range(row, hyp_rows["repeat"], coh, feature_cols)
            rec["verdict"] = "comparison" + (f" (repeating last week pushes {', '.join(odd[:3])} outside the range "
                                             "seen in real weeks, so treat the comparison with care)" if odd else "")
        elif n_w < MIN_WEEKS or n_a < MIN_ATHLETES:
            rec["verdict"] = "not enough similar athletes did this, so no suggestion"
        else:
            lo, hi = _boot_diff(ratio, m, band, code, reps=reps)
            diff = float(np.median(ratio[m]) - np.median(ratio[band]))
            rec.update(diff_vs_repeat=diff, diff_ci_low=lo, diff_ci_high=hi)
            agree = np.sign(d_model) == np.sign(diff) and abs(d_model) >= MIN_EFFECT * ref_exp
            excludes_zero = np.isfinite(lo) and (lo > 0 or hi < 0)
            odd = _out_of_range(hyp_rows["repeat"], hyp_rows[key], coh, feature_cols)   # vs the repeat week
            if odd:                                              # model is being asked about unseen territory
                rec["verdict"] = f"no clear effect (the scenario pushes {', '.join(odd[:3])} outside the range seen in similar athletes' weeks)"
            elif agree and excludes_zero:
                rec["verdict"] = ("model and similar athletes both point to a higher result" if diff > 0
                                  else "model and similar athletes both point to a lower result")
            else:
                rec["verdict"] = "no clear effect"
        out.append(rec)
    return pd.DataFrame(out).set_index("scenario"), ""


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
LABEL = {"rest": "A full rest week", "repeat": "Repeat last week"}


def suggest_athlete(fit, workouts, athlete, chain, scenario_fit=None):
    """Plain-language proof-of-concept suggestions. Returns the text.
    `fit` gives the forecast (parts 1-2); `scenario_fit` (default: `fit`) gives the what-if numbers (part 3)."""
    snap = build_examples(workouts[workouts["athlete"] == athlete], latest_only=True)
    if snap.empty:
        return (f"{athlete}: no suggestions. It needs at least 10 rides with 20-minute power and more than "
                "90 days of history.")
    row = snap.iloc[[0]]
    t = targets(fit, row)
    flag, msg = opportunity(row, chain, athlete)
    lines = [f"Athlete {athlete}, as of {row['date'].iloc[0]:%Y-%m-%d}. PROOF OF CONCEPT, not medical or coaching advice.",
             "", "1. Target wattage for the next 28 days (best 20 minutes in any recorded ride)",
             f"   Floor {t['floor']:.0f} W | expected {t['expected']:.0f} W | stretch {t['stretch']:.0f} W "
             f"(their 90-day best is {t['best_90d']:.0f} W)",
             "", "2. Chance to show your best" + (" [flag]" if flag else ""), f"   {msg}"]
    if row["sessions_28d"].iloc[0] < MIN_SESSIONS_28D:
        lines.append(f"   Fewer than {MIN_SESSIONS_28D} rides in the last 28 days: the model saw few weeks like this.")
    table, note = what_if(scenario_fit or fit, workouts, athlete, chain)
    lines += ["", "3. What-if for the next 7 days (experimental; forecast for the 28 days after that week)"]
    if table is None:
        lines.append(f"   {note}")
    else:
        for key, r in table.iterrows():
            name = LABEL.get(key) or f"One ride with a {r['effort_W']:.0f} W 20-minute effort"
            line = f"   {name}: expected {r['expected_W']:.0f} W"
            if key != "repeat":
                line += f" ({round(r['model_change_W']):+d} W vs repeating last week)"
            line += f". {r['similar_weeks']} similar weeks from {r['similar_athletes']} athletes did this"
            if key != "repeat" and pd.notna(r["diff_vs_repeat"]):
                line += (f"; their results were {r['diff_vs_repeat']:+.3f} (95% CI {r['diff_ci_low']:+.3f} to "
                         f"{r['diff_ci_high']:+.3f}) of the 90-day best vs a repeat week")
            lines.append(line + (f". {r['verdict'].capitalize()}." if key != "repeat" else
                                 (f". Note: {r['verdict'][12:-1]}." if len(r["verdict"]) > 10 else ".")))
    lines += ["", "These come from athletes' recorded data. They show what went with what, not what causes what."]
    return "\n".join(lines)


def summarise_scenarios(fit, workouts, athletes, chain, reps=100):
    """How often do scenarios give a clear effect across many athletes? Honest summary for the write-up."""
    rows = []
    for a in athletes:
        tbl, _ = what_if(fit, workouts, a, chain, reps=reps)
        if tbl is None:
            continue
        for key, r in tbl.iterrows():
            if key != "repeat":
                rows.append({"athlete": a, "scenario": key, "model_change_W": r["model_change_W"],
                             "model_change_pct": 100 * r["model_change_W"] / tbl.at["repeat", "expected_W"],
                             "enough_evidence": r["similar_weeks"] >= MIN_WEEKS and r["similar_athletes"] >= MIN_ATHLETES,
                             "clear": r["verdict"].startswith("model and similar")})
    d = pd.DataFrame(rows)
    if d.empty:
        return d, pd.DataFrame()
    s = d.groupby("scenario").agg(athletes=("athlete", "nunique"),
                                  median_model_change_pct=("model_change_pct", "median"),
                                  share_enough_evidence=("enough_evidence", "mean"),
                                  share_clear=("clear", "mean"))
    return d, s
