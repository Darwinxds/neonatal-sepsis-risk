"""
01_export_model.py
==================
Export the Aim A risk model for the web calculator.

Model: ridge logistic regression for 30-day death WITHOUT maximum temperature
(the version agreed after the sensitivity analyses: same performance as the
primary model, and it uses only information available when the evaluation
starts). 14 predictors; gestational age, birth weight and age at evaluation as
restricted cubic splines (3 knots).

Pre-specified condition for building a calculator (protocol): calibration
slope 0.8-1.2 and intercept within +/-0.2 in both validation schemes. This
script re-checks that from the cross-fitted risks of ../03_aimB_tta and stops
if it fails.

What is exported (model_params.json), everything the browser needs to
reproduce the prediction exactly:
  - spline knots, standardization means and SDs, coefficients, intercept
  - the same parameters from 200 bootstrap refits (resampling infants, penalty
    fixed), used to show an uncertainty range for each prediction
  - percentiles of the cross-fitted risk in the 1946 development episodes
    (to say where a baby sits relative to the cohort)
  - performance figures shown on the page
A parity check confirms that a plain-NumPy re-implementation of the formula
(the same arithmetic the web page uses) matches scikit-learn to 1e-9.

Run:    python3 01_export_model.py     (about 2 minutes)
Output: model_params.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "02_aimA_mortality"))
from aimA_utils import (BINARY, CONTINUOUS, LABELS, load_data, make_logistic, metrics, np, pd,  # noqa: E402
                        threshold_table)
from sklearn.base import clone  # noqa: E402

d = load_data()
CONT = [c for c in CONTINUOUS if c != "temp_max"]            # ga_weeks, birth_weight_kg, log_onset_age
PRED = CONT + BINARY
X, y, g = d[PRED].values, d["y_30d"].values, d["infant"].values

# ---------------------------------------------------------------------------
# 1. Calibration condition (cross-fitted risks from Aim B step 1)
# ---------------------------------------------------------------------------
oof = pd.read_csv(HERE.parent / "03_aimB_tta" / "results" / "baseline_risk_oof.csv")
oof = oof.set_index("episode_id").loc[d.episode_id]
m_cv = metrics(y, oof.risk.values)
ok = 0.8 <= m_cv["Cal. slope"] <= 1.2 and abs(m_cv["Cal. intercept"]) <= 0.2
print(f"Cross-fitted: AUROC {m_cv['AUROC']:.3f}, slope {m_cv['Cal. slope']:.2f}, intercept {m_cv['Cal. intercept']:.2f}")
if not ok:
    sys.exit("Calibration condition not met: calculator not built (protocol).")


# ---------------------------------------------------------------------------
# 2. Final model on all episodes
# ---------------------------------------------------------------------------
def params_of(pipe):
    """Pull out the numbers the browser needs from a fitted pipeline."""
    return {"knots": [k.tolist() for k in pipe.named_steps["spline"].knots_],
            "mean": pipe.named_steps["scale"].mean_.tolist(),
            "sd": pipe.named_steps["scale"].scale_.tolist(),
            "coef": pipe.named_steps["model"].coef_[0].tolist(),
            "intercept": float(pipe.named_steps["model"].intercept_[0])}


search = make_logistic(1, n_continuous=len(CONT))
search.fit(X, y, groups=g)
final = search.best_estimator_
P = params_of(final)


# ---------------------------------------------------------------------------
# 3. Parity check: the plain formula (as implemented in the web page)
#    must reproduce scikit-learn's predictions on complete rows
# ---------------------------------------------------------------------------
def rcs(x, t):
    """Harrell restricted cubic spline, 3 knots: [x, scaled non-linear term]."""
    p3 = lambda u: np.maximum(u, 0) ** 3                              # noqa: E731
    nl = (p3(x - t[0]) - p3(x - t[1]) * (t[2] - t[0]) / (t[2] - t[1])
          + p3(x - t[2]) * (t[1] - t[0]) / (t[2] - t[1])) / (t[2] - t[0]) ** 2
    return [x, nl]


def predict_manual(row, p):
    """row = raw predictor values in PRED order (no missing)."""
    feats = []
    for j in range(len(CONT)):
        feats += rcs(row[j], p["knots"][j])
    feats += list(row[len(CONT):])
    z = (np.array(feats) - np.array(p["mean"])) / np.array(p["sd"])
    lp = p["intercept"] + float(np.dot(z, p["coef"]))
    return 1 / (1 + np.exp(-lp))


complete = ~np.isnan(X).any(axis=1)
sk = final.predict_proba(X[complete])[:, 1]
mn = np.array([predict_manual(r, P) for r in X[complete]])
max_diff = float(np.max(np.abs(sk - mn)))
print(f"Parity check on {complete.sum()} complete rows: max |difference| = {max_diff:.2e}")
assert max_diff < 1e-9, "manual formula does not match scikit-learn"

# ---------------------------------------------------------------------------
# 4. Bootstrap refits for an uncertainty range (penalty held fixed)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(2026)
infants = np.unique(g)
rows_of = {i: np.where(g == i)[0] for i in infants}
boots = []
for b in range(200):
    idx = np.concatenate([rows_of[i] for i in rng.choice(infants, len(infants), replace=True)])
    boots.append(params_of(clone(final).fit(X[idx], y[idx])))
print(f"{len(boots)} bootstrap refits")

# ---------------------------------------------------------------------------
# 5. Write JSON
# ---------------------------------------------------------------------------
pct = np.percentile(oof.risk.values, np.arange(0, 101)).tolist()     # cohort risk distribution
by_year = pd.read_csv(HERE.parent / "02_aimA_mortality" / "results" / "by_year_30d.csv")
out = {
    "model": "Ridge logistic regression, 30-day death after a sepsis evaluation (temperature-free version)",
    "continuous": CONT, "binary": BINARY, "labels": {k: LABELS[k] for k in PRED},
    "C": float(search.best_params_["model__C"]),
    "final": P, "bootstrap": boots,
    "cohort_risk_percentiles": pct,
    "performance": {"AUROC": m_cv["AUROC"], "slope": m_cv["Cal. slope"], "intercept": m_cv["Cal. intercept"],
                    "n_episodes": int(len(d)), "n_deaths": int(y.sum()), "n_infants": int(len(infants)),
                    "loyo_auroc_min": float(by_year[(by_year.model == "LR") & (by_year["held-out year"] != "pooled")].AUROC.min()),
                    "loyo_auroc_max": float(by_year[(by_year.model == "LR") & (by_year["held-out year"] != "pooled")].AUROC.max())},
    "ranges": {c: [float(np.nanpercentile(d[c], 1)), float(np.nanpercentile(d[c], 99))] for c in CONT},
    # reference infant for the 'what moves this risk' panel: continuous predictors at the
    # cohort median, every yes/no predictor absent
    "reference": {c: float(np.nanmedian(d[c])) for c in CONT},
    # how the cross-fitted risks behave at fixed cut-offs (development data)
    "thresholds": threshold_table(y, oof.risk.values, (0.05, 0.10)).to_dict(orient="records"),
    "parity_max_abs_diff": max_diff,
}
def rnd(o):
    """Round floats to 6 significant digits (keeps the web page small)."""
    if isinstance(o, float):
        return float(f"{o:.6g}")
    if isinstance(o, list):
        return [rnd(v) for v in o]
    if isinstance(o, dict):
        return {k: rnd(v) for k, v in o.items()}
    return o


(HERE / "model_params.json").write_text(json.dumps(rnd(out), default=lambda v: v.item() if hasattr(v, "item") else str(v)))
print("written", HERE / "model_params.json")
print("Ranges (1st-99th pct):", {k: np.round(v, 2).tolist() for k, v in out["ranges"].items()})
