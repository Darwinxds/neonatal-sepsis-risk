"""
01_aimC_models.py
=================
Aim C (secondary, exploratory): can the bedside variables available when a
sepsis evaluation starts tell which episodes will turn out to be
culture-proven bacteraemia?

Outcome: culture-proven bacteraemia (sepsis_group 1 AND positive blood culture;
128 of 1946 episodes). Episodes positive only at other sites (urine,
pleural/peritoneal fluid, CSF; 66 episodes) count as negative in the primary
analysis and are removed in a sensitivity analysis.

Predictors, models, validation and measures are IDENTICAL to Aim A (protocol):
15 bedside predictors; ridge logistic regression (splines) and XGBoost, tuned
inside each training fold; 5-fold CV grouped by infant.

Steps (each writes to results/):
  1. Primary: 20 repeats of 5-fold CV       -> aimC_performance.csv, aimC_oof_predictions.csv,
                                               aimC_by_repeat.csv, aimC_thresholds.csv
  2. Sensitivity: non-blood positives removed, 5 repeats  -> aimC_sensitivity.csv
  3. Internal-external validation by study year           -> aimC_by_year.csv
  4. Final ridge logistic model on all episodes: odds ratios with
     200 grouped bootstrap refits; XGBoost SHAP importance -> aimC_odds_ratios.csv,
                                                            aimC_shap_importance.csv
A pre-specified reading rule (protocol): an AUROC below 0.70 is reported as
evidence that bedside variables alone cannot triage evaluations.

Run:     python3 01_aimC_models.py            (about 25 minutes on 2 CPU cores)
         python3 01_aimC_models.py --repeats 2 --boot 20   (quick check)
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "02_aimA_mortality"))      # reuse the Aim A code
from aimA_utils import (BINARY, CONTINUOUS, LABELS, PREDICTORS, grouped_bootstrap, load_data,  # noqa: E402
                        make_logistic, make_xgboost, metrics, np, pd, require, threshold_table)
from sklearn.base import clone                                  # noqa: E402
from sklearn.metrics import roc_auc_score                       # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold       # noqa: E402

warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser()
parser.add_argument("--repeats", type=int, default=20)
parser.add_argument("--sens_repeats", type=int, default=5)
parser.add_argument("--boot", type=int, default=200)
args = parser.parse_args()
RES = HERE / "results"
RES.mkdir(exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Data: outcome = culture-proven bacteraemia; flag for non-blood positives
# ---------------------------------------------------------------------------
raw = pd.read_csv(HERE.parent / "input" / "deid-nicu-sepsis-tta.csv")
d = load_data()
d["nonblood_positive"] = ((raw["sepsis_group"] == 1) & (raw["blood_culture_positive"] == 0)).astype(int).values
y_all = d["culture_proven"].values
log(f"{y_all.sum()} bacteraemia episodes of {len(d)}; {d.nonblood_positive.sum()} non-blood positives")


def repeated_cv(X, y, g, repeats):
    """Nested grouped CV for both models; returns out-of-fold risks [n, repeats]."""
    oof = {m: np.full((len(y), repeats), np.nan) for m in ("LR", "XGB")}
    for r in range(repeats):
        seed = r + 1
        for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, g):
            for name, search in (("LR", make_logistic(seed)), ("XGB", make_xgboost(seed))):
                search.fit(X[tr], y[tr], groups=g[tr])
                oof[name][te, r] = search.predict_proba(X[te])[:, 1]
        log(f"   repeat {seed}/{repeats}")
    return oof


def summarise(y, g, oof, label):
    """Point estimates from repeat-averaged risks, grouped-bootstrap 95% CIs."""
    rows = []
    for name in oof:
        risk = oof[name].mean(axis=1)
        pt = metrics(y, risk)
        bt = pd.DataFrame(grouped_bootstrap(g, lambda idx: metrics(y[idx], risk[idx])))
        for k, v in pt.items():
            rows.append({"analysis": label, "model": name, "measure": k, "estimate": v,
                         "ci_low": bt[k].quantile(.025), "ci_high": bt[k].quantile(.975)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Primary analysis
# ---------------------------------------------------------------------------
X, g = d[PREDICTORS].values, d["infant"].values
log("Step 1: primary cross-validation")
oof = repeated_cv(X, y_all, g, args.repeats)
perf = summarise(y_all, g, oof, "primary")
perf.to_csv(RES / "aimC_performance.csv", index=False)
pd.DataFrame([{"model": m, "repeat": r + 1, **metrics(y_all, oof[m][:, r])} for m in oof for r in range(args.repeats)]
             ).to_csv(RES / "aimC_by_repeat.csv", index=False)
risk = {m: oof[m].mean(axis=1) for m in oof}
pd.DataFrame({"episode_id": d.episode_id, "y": y_all, "nonblood_positive": d.nonblood_positive,
              **{f"risk_{m}": risk[m] for m in risk}}).to_csv(RES / "aimC_oof_predictions.csv", index=False)
# thresholds near the outcome rate (6.6%) and twice it
pd.concat([threshold_table(y_all, risk[m], (0.05, 0.10)).assign(model=m) for m in risk]
          ).to_csv(RES / "aimC_thresholds.csv", index=False)

# ---------------------------------------------------------------------------
# 2. Sensitivity: remove the 66 episodes positive only at non-blood sites
# ---------------------------------------------------------------------------
log("Step 2: sensitivity analysis without non-blood positives")
keep = d.nonblood_positive.values == 0
oof_s = repeated_cv(X[keep], y_all[keep], g[keep], args.sens_repeats)
sens = summarise(y_all[keep], g[keep], oof_s, "non-blood positives removed")
pd.concat([perf, sens]).to_csv(RES / "aimC_sensitivity.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Internal-external validation by study year
# ---------------------------------------------------------------------------
log("Step 3: leave-one-year-out")
yr = d.year.values
rows = []
for held in sorted(np.unique(yr)):
    tr, te = yr != held, yr == held
    for name, make in (("LR", make_logistic), ("XGB", make_xgboost)):
        s = make(1)
        s.fit(X[tr], y_all[tr], groups=g[tr])
        p = s.predict_proba(X[te])[:, 1]
        rows.append({"held-out year": int(held), "model": name, "episodes": int(te.sum()),
                     "bacteraemia": int(y_all[te].sum()), "AUROC": roc_auc_score(y_all[te], p),
                     "O:E ratio": y_all[te].sum() / p.sum()})
pd.DataFrame(rows).to_csv(RES / "aimC_by_year.csv", index=False)

# ---------------------------------------------------------------------------
# 4. Final models on all episodes: odds ratios (LR) and SHAP importance (XGB)
# ---------------------------------------------------------------------------
log("Step 4: final models")
lr_s = make_logistic(1)
lr_s.fit(X, y_all, groups=g)
lr = lr_s.best_estimator_
k = len(CONTINUOUS) * 2


def log_or(pipe):
    return pipe.named_steps["model"].coef_[0][k:] / pipe.named_steps["scale"].scale_[k:]


point = log_or(lr)
rng = np.random.default_rng(2026)
infants = np.unique(g)
rows_of = {i: np.where(g == i)[0] for i in infants}
boots = []
for _ in range(args.boot):
    idx = np.concatenate([rows_of[i] for i in rng.choice(infants, len(infants), replace=True)])
    boots.append(log_or(clone(lr).fit(X[idx], y_all[idx])))
boots = np.array(boots)
pd.DataFrame({"predictor": [LABELS[b] for b in BINARY], "prevalence %": [100 * d[b].mean() for b in BINARY],
              "OR": np.exp(point), "ci_low": np.exp(np.percentile(boots, 2.5, axis=0)),
              "ci_high": np.exp(np.percentile(boots, 97.5, axis=0))}
             ).sort_values("OR", ascending=False).to_csv(RES / "aimC_odds_ratios.csv", index=False)

shap = require("shap")
xs = make_xgboost(1)
xs.fit(X, y_all, groups=g)
sv = shap.TreeExplainer(xs.best_estimator_).shap_values(X)
pd.DataFrame({"predictor": PREDICTORS, "label": [LABELS[p] for p in PREDICTORS],
              "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False
                                                                      ).to_csv(RES / "aimC_shap_importance.csv", index=False)

print(perf.pivot_table(index="measure", columns="model", values="estimate").round(3))
print(sens[sens.measure == "AUROC"].round(3).to_string(index=False))
print(pd.DataFrame(rows).round(3).to_string(index=False))
log("done")
