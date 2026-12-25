"""
02_cross_validation.py
======================
Primary validation of the Aim A models: 5-fold cross-validation grouped by
infant, repeated 20 times (seeds 1-20), with hyperparameters tuned inside each
training fold (nested design). Two models are compared:

  - LR : ridge logistic regression with restricted cubic splines (primary)
  - XGB: gradient-boosted trees (XGBoost)

Every episode receives one out-of-fold prediction per repeat. The 20
predictions are averaged into a single cross-validated risk per episode, and
all reported measures are computed from those risks. 95% CIs come from 1000
bootstrap resamples of infants. Per-repeat results show split-to-split spread.

Pre-specified selection rule (protocol): XGB replaces LR only if its AUROC is
at least 0.02 higher AND its calibration slope is no further from 1.

Run:     python3 02_cross_validation.py [--outcome 30d|14d] [--repeats 20]
Runtime: about 10-20 minutes on 2 CPU cores for 20 repeats.
Outputs (results/, suffix = outcome):
  oof_predictions_<o>.csv          averaged out-of-fold risk per episode and model
  cv_metrics_by_repeat_<o>.csv     measures for each repeat and model
  performance_<o>.csv              point estimates with 95% CIs (main table)
  auroc_difference_<o>.csv         XGB minus LR AUROC, paired bootstrap CI
  decision_curve_<o>.csv           net benefit at thresholds 2-20%
  thresholds_<o>.csv               sensitivity/specificity/PPV at 5% and 10%
  subgroup_<o>.csv                 performance in preterm and term infants
  hyperparameters_<o>.csv          tuned settings in every outer fold
  permutation_importance_<o>.csv   AUROC drop when a predictor is shuffled (repeat 1, held-out folds)
  model_selection_<o>.txt          result of the selection rule
"""
import argparse
import time
import warnings

from aimA_utils import (PREDICTORS, RESULTS, grouped_bootstrap, load_data, make_logistic, make_xgboost,
                        metrics, net_benefit, np, pd, threshold_table)
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")             # silence convergence/future warnings in the long loop

parser = argparse.ArgumentParser()
parser.add_argument("--outcome", default="30d", choices=["30d", "14d"])
parser.add_argument("--repeats", type=int, default=20)
args = parser.parse_args()
O = args.outcome

# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
d = load_data()
X = d[PREDICTORS].values
y = d[f"y_{O}"].values
g = d["infant"].values
n = len(d)
print(f"Outcome {O}: {y.sum()} events in {n} episodes from {len(np.unique(g))} infants")

# ---------------------------------------------------------------------------
# 2. Repeated grouped cross-validation
# ---------------------------------------------------------------------------
MODELS = {"LR": make_logistic, "XGB": make_xgboost}
oof = {m: np.full((n, args.repeats), np.nan) for m in MODELS}      # out-of-fold risks
hyper, perm_rows = [], []
t0 = time.time()
for r in range(args.repeats):
    seed = r + 1
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for f, (tr, te) in enumerate(outer.split(X, y, g)):
        for name, make in MODELS.items():
            search = make(seed)
            search.fit(X[tr], y[tr], groups=g[tr])                    # inner tuning uses training infants only
            oof[name][te, r] = search.predict_proba(X[te])[:, 1]
            hyper.append({"repeat": seed, "fold": f + 1, "model": name, **search.best_params_})
            if r == 0:                                                # importance on held-out folds, first repeat
                pi = permutation_importance(search.best_estimator_, X[te], y[te], scoring="roc_auc",
                                            n_repeats=10, random_state=seed)
                for j, p in enumerate(PREDICTORS):
                    perm_rows.append({"model": name, "fold": f + 1, "predictor": p,
                                      "auroc_drop": pi.importances_mean[j]})
    print(f"repeat {seed}/{args.repeats} done ({(time.time() - t0) / 60:.1f} min)", flush=True)

# ---------------------------------------------------------------------------
# 3. Per-repeat measures (shows how much results move between random splits)
# ---------------------------------------------------------------------------
per_repeat = []
for name in MODELS:
    for r in range(args.repeats):
        per_repeat.append({"model": name, "repeat": r + 1, **metrics(y, oof[name][:, r])})
per_repeat = pd.DataFrame(per_repeat)
per_repeat.to_csv(RESULTS / f"cv_metrics_by_repeat_{O}.csv", index=False)

# ---------------------------------------------------------------------------
# 4. Averaged out-of-fold risk per episode, with grouped-bootstrap CIs
# ---------------------------------------------------------------------------
risk = {m: oof[m].mean(axis=1) for m in MODELS}
pd.DataFrame({"episode_id": d.episode_id, "infant": g, "year": d.year, "y": y,
              "ga_weeks": d.ga_weeks, **{f"risk_{m}": risk[m] for m in MODELS}}
             ).to_csv(RESULTS / f"oof_predictions_{O}.csv", index=False)

perf = []
for name in MODELS:
    point = metrics(y, risk[name])
    boots = pd.DataFrame(grouped_bootstrap(g, lambda idx: metrics(y[idx], risk[name][idx])))
    spread = per_repeat[per_repeat.model == name]
    for k, v in point.items():
        perf.append({"model": name, "measure": k, "estimate": v,
                     "ci_low": boots[k].quantile(0.025), "ci_high": boots[k].quantile(0.975),
                     "repeat_min": spread[k].min(), "repeat_max": spread[k].max()})
perf = pd.DataFrame(perf)
perf.to_csv(RESULTS / f"performance_{O}.csv", index=False)

# Paired difference in AUROC (same bootstrap samples for both models)
diff = grouped_bootstrap(g, lambda idx: roc_auc_score(y[idx], risk["XGB"][idx]) - roc_auc_score(y[idx], risk["LR"][idx]))
d_point = roc_auc_score(y, risk["XGB"]) - roc_auc_score(y, risk["LR"])
pd.DataFrame([{"comparison": "XGB - LR", "AUROC difference": d_point,
               "ci_low": np.quantile(diff, 0.025), "ci_high": np.quantile(diff, 0.975)}]
             ).to_csv(RESULTS / f"auroc_difference_{O}.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Clinical usefulness: decision curves and fixed thresholds
# ---------------------------------------------------------------------------
thr = np.round(np.arange(0.02, 0.2001, 0.005), 3)
dca = []
for name in MODELS:
    nb = net_benefit(y, risk[name], thr)
    nb.insert(0, "model_name", name)
    dca.append(nb)
pd.concat(dca).to_csv(RESULTS / f"decision_curve_{O}.csv", index=False)

pd.concat([threshold_table(y, risk[m]).assign(model=m) for m in MODELS]
          ).to_csv(RESULTS / f"thresholds_{O}.csv", index=False)

# ---------------------------------------------------------------------------
# 6. Subgroups: preterm (<37 weeks) and term (>=37 weeks) infants
# ---------------------------------------------------------------------------
sub = []
for label, mask in [("preterm <37 wk", d.ga_weeks < 37), ("term >=37 wk", d.ga_weeks >= 37)]:
    mask = mask.values
    for name in MODELS:
        sub.append({"subgroup": label, "model": name, "episodes": int(mask.sum()),
                    "events": int(y[mask].sum()), **metrics(y[mask], risk[name][mask])})
pd.DataFrame(sub).to_csv(RESULTS / f"subgroup_{O}.csv", index=False)

pd.DataFrame(hyper).to_csv(RESULTS / f"hyperparameters_{O}.csv", index=False)
pd.DataFrame(perm_rows).groupby(["model", "predictor"], as_index=False)["auroc_drop"].mean(
).to_csv(RESULTS / f"permutation_importance_{O}.csv", index=False)

# ---------------------------------------------------------------------------
# 7. Pre-specified model selection rule
# ---------------------------------------------------------------------------
mean_auc = per_repeat.groupby("model")["AUROC"].mean()
slope = {m: metrics(y, risk[m])["Cal. slope"] for m in MODELS}
gain = mean_auc["XGB"] - mean_auc["LR"]
xgb_wins = gain >= 0.02 and abs(slope["XGB"] - 1) <= abs(slope["LR"] - 1)
text = (f"Mean AUROC across repeats: LR {mean_auc['LR']:.3f}, XGB {mean_auc['XGB']:.3f} (difference {gain:+.3f}).\n"
        f"Calibration slope: LR {slope['LR']:.2f}, XGB {slope['XGB']:.2f}.\n"
        f"Rule: XGB preferred only if AUROC gain >= 0.02 and slope no further from 1.\n"
        f"Selected model: {'XGB' if xgb_wins else 'LR (ridge logistic regression)'}\n")
(RESULTS / f"model_selection_{O}.txt").write_text(text)
print(perf.pivot(index="measure", columns="model", values="estimate").round(3))
print(text)
print(f"Total time {(time.time() - t0) / 60:.1f} min")
