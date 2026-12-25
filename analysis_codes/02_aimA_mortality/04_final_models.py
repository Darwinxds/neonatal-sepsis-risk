"""
04_final_models.py
==================
Fit the two Aim A models on ALL 1946 episodes (the models a reader would use)
and describe what drives their predictions.

Ridge logistic regression (LR)
  - penalty strength C tuned once by grouped CV on all data
  - odds ratios for the 11 binary predictors (present vs absent)
  - for the 4 spline predictors: odds ratio curves relative to the median value
  - 95% CIs from 200 bootstrap refits that resample infants (C held fixed)
XGBoost (XGB)
  - tuned once by grouped CV on all data
  - SHAP values: each predictor's push on each episode's predicted log-odds

Note: ridge shrinks coefficients toward zero on purpose, so the odds ratios
are conservative. They describe the prediction model and are not causal effects.

Run:     python3 04_final_models.py [--outcome 30d|14d] [--boot 200]
Runtime: about 3-5 minutes.
Outputs (results/):
  final_lr_odds_ratios_<o>.csv       binary predictors: OR with 95% CI
  final_lr_spline_curves_<o>.csv     continuous predictors: OR vs value, with 95% CI
  final_lr_settings_<o>.txt          tuned C and spline knots
  final_xgb_shap_values_<o>.csv      SHAP value per episode and predictor
  final_xgb_shap_importance_<o>.csv  mean |SHAP| per predictor
  final_models_<o>.joblib            both fitted models (for later use, e.g. a calculator)
"""
import argparse
import warnings

from aimA_utils import (BINARY, CONTINUOUS, LABELS, PREDICTORS, RESULTS, load_data, make_logistic, make_xgboost,
                        np, pd, require)

warnings.filterwarnings("ignore")
shap = require("shap")
joblib = require("joblib")
from sklearn.base import clone  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--outcome", default="30d", choices=["30d", "14d"])
parser.add_argument("--boot", type=int, default=200)
args = parser.parse_args()
O = args.outcome

d = load_data()
X, y, g = d[PREDICTORS].values, d[f"y_{O}"].values, d["infant"].values

# ---------------------------------------------------------------------------
# 1. Logistic model: tune C once, then fit on all data
# ---------------------------------------------------------------------------
lr_search = make_logistic(seed=1)
lr_search.fit(X, y, groups=g)
lr = lr_search.best_estimator_                       # pipeline: impute -> spline -> scale -> logistic
best_C = lr_search.best_params_["model__C"]


def binary_log_or(pipe):
    """Log odds ratio (present vs absent) of each binary predictor.
    Binary predictors pass through the spline step unchanged and are then
    standardized, so coefficient / standard deviation = effect per unit (0 -> 1)."""
    coef = pipe.named_steps["model"].coef_[0]
    sd = pipe.named_steps["scale"].scale_
    k = len(CONTINUOUS) * 2                          # first columns are spline terms (2 per continuous predictor)
    return coef[k:] / sd[k:]


# Grid of values for each continuous predictor: 5th to 95th percentile
grids = {c: np.linspace(*np.nanpercentile(d[c], [5, 95]), 40) for c in CONTINUOUS}
ref_row = np.r_[np.nanmedian(d[CONTINUOUS].values, axis=0), np.zeros(len(BINARY))]  # medians, binaries absent


def spline_log_or(pipe):
    """Log odds ratio along each continuous predictor's grid, relative to its median,
    with all other predictors held at the reference row."""
    out = {}
    for j, c in enumerate(CONTINUOUS):
        rows = np.tile(ref_row, (len(grids[c]), 1))
        rows[:, j] = grids[c]
        lp = pipe.decision_function(rows)                   # linear predictor (log-odds)
        lp_ref = pipe.decision_function(ref_row[None, :])[0]
        out[c] = lp - lp_ref
    return out


point_bin = binary_log_or(lr)
point_spl = spline_log_or(lr)

# ---------------------------------------------------------------------------
# 2. Bootstrap (resampling infants) for 95% CIs, C held fixed
# ---------------------------------------------------------------------------
rng = np.random.default_rng(2026)
infants = np.unique(g)
rows_of = {k: np.where(g == k)[0] for k in infants}
boot_bin, boot_spl = [], {c: [] for c in CONTINUOUS}
for b in range(args.boot):
    idx = np.concatenate([rows_of[k] for k in rng.choice(infants, len(infants), replace=True)])
    if y[idx].sum() < 10:
        continue
    pipe = clone(lr).fit(X[idx], y[idx])
    boot_bin.append(binary_log_or(pipe))
    for c, v in spline_log_or(pipe).items():
        boot_spl[c].append(v)
boot_bin = np.array(boot_bin)

ors = pd.DataFrame({
    "predictor": [LABELS[b] for b in BINARY],
    "prevalence %": [100 * d[b].mean() for b in BINARY],
    "OR": np.exp(point_bin),
    "ci_low": np.exp(np.percentile(boot_bin, 2.5, axis=0)),
    "ci_high": np.exp(np.percentile(boot_bin, 97.5, axis=0)),
}).sort_values("OR", ascending=False)
ors.to_csv(RESULTS / f"final_lr_odds_ratios_{O}.csv", index=False)

curves = []
for c in CONTINUOUS:
    bs = np.array(boot_spl[c])
    curves.append(pd.DataFrame({"predictor": c, "label": LABELS[c], "value": grids[c],
                                "OR": np.exp(point_spl[c]),
                                "ci_low": np.exp(np.percentile(bs, 2.5, axis=0)),
                                "ci_high": np.exp(np.percentile(bs, 97.5, axis=0)),
                                "reference_value": np.nanmedian(d[c])}))
pd.concat(curves).to_csv(RESULTS / f"final_lr_spline_curves_{O}.csv", index=False)

knots = lr.named_steps["spline"].knots_
(RESULTS / f"final_lr_settings_{O}.txt").write_text(
    f"Ridge penalty C = {best_C:.4g} (tuned by 3-fold grouped CV on log loss)\n"
    f"Bootstrap refits used for CIs: {len(boot_bin)}\n"
    + "".join(f"Knots for {c}: {np.round(k, 3).tolist()}\n" for c, k in zip(CONTINUOUS, knots)))

# ---------------------------------------------------------------------------
# 3. XGBoost: tune once, fit on all data, SHAP values
# ---------------------------------------------------------------------------
xgb_search = make_xgboost(seed=1)
xgb_search.fit(X, y, groups=g)
xgb_model = xgb_search.best_estimator_
explainer = shap.TreeExplainer(xgb_model)
sv = explainer.shap_values(X)                          # log-odds contributions, one row per episode
shap_df = pd.DataFrame(sv, columns=PREDICTORS)
shap_df.insert(0, "episode_id", d.episode_id.values)
shap_df.to_csv(RESULTS / f"final_xgb_shap_values_{O}.csv", index=False)
pd.DataFrame({"predictor": PREDICTORS, "label": [LABELS[p] for p in PREDICTORS],
              "mean_abs_shap": np.abs(sv).mean(axis=0)}
             ).sort_values("mean_abs_shap", ascending=False).to_csv(
    RESULTS / f"final_xgb_shap_importance_{O}.csv", index=False)

joblib.dump({"logistic": lr, "xgboost": xgb_model, "predictors": PREDICTORS,
             "xgb_params": xgb_search.best_params_, "lr_C": best_C},
            RESULTS / f"final_models_{O}.joblib")

print(f"LR: C = {best_C:.4g}; XGB: {xgb_search.best_params_}")
print(ors.round(2).to_string(index=False))
