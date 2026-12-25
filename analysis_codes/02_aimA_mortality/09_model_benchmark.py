"""
09_model_benchmark.py
=====================
Supplementary model comparison for Aim A (30-day mortality). All models see the
SAME cross-validation splits (5 repeats x 5 folds, grouped by infant, seeds 1-5)
and are scored the same way, so differences reflect the algorithm only.

  Baseline-3   plain logistic regression with 3 predictors only (intubated,
               inotropes, central line): how much do the other 12 predictors add?
  Ridge LR     primary model (15 predictors, splines, ridge penalty)
  XGBoost      gradient-boosted trees (as in the primary analysis)
  RandomForest random forest (median imputation; leaf size and features per split tuned)
  TabPFN       tabular foundation model (Hollmann et al., Nature 2025), v2 weights,
               no tuning. OPTIONAL: runs only if the weights file is present at
               <project>/external_models/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt
               (download: https://huggingface.co/Prior-Labs/TabPFN-v2-clf ; Prior Labs licence)

The primary model choice is NOT changed by this comparison (it was fixed in the
protocol); the table is reported as supplementary material.

Run:     python3 09_model_benchmark.py
Runtime: about 15 minutes without TabPFN; TabPFN adds roughly 1 minute per fold on CPU.
Outputs (results/):
  benchmark_performance.csv     AUROC, AUPRC, Brier, calibration per model (95% CIs)
  benchmark_auroc_vs_ridge.csv  paired AUROC difference vs ridge LR (95% CI)
  benchmark_oof_predictions.csv averaged out-of-fold risk per episode and model
"""
import time
import warnings

from aimA_utils import (PREDICTORS, PROJECT, RESULTS, grouped_bootstrap, inner_cv, load_data, make_logistic,
                        make_xgboost, metrics, np, pd, require)
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
REPEATS = 5
TABPFN_CKPT = PROJECT / "input" / "external_models" / "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"

d = load_data()
X, y, g = d[PREDICTORS].values, d["y_30d"].values, d["infant"].values
base_cols = [PREDICTORS.index(c) for c in ("intubated", "inotropes", "central_line")]


# ---------------------------------------------------------------------------
# Model factories: each returns an object with fit(X, y, groups) / predict_proba
# ---------------------------------------------------------------------------
class Baseline3:
    """Unpenalized logistic regression on the 3 strongest bedside predictors.
    These three have no missing values, so no imputation is needed."""
    def __init__(self, seed):
        self.m = LogisticRegression(C=1e12, max_iter=5000)

    def fit(self, X, y, groups=None):
        self.m.fit(X[:, base_cols], y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X[:, base_cols])


def make_rf(seed):
    """Random forest: median imputation, 500 trees; minimum leaf size and number of
    features per split tuned on log loss by grouped inner CV."""
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("model", RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=1))])
    grid = {"model__min_samples_leaf": [10, 30], "model__max_features": ["sqrt", 0.5]}
    return GridSearchCV(pipe, grid, scoring="neg_log_loss", cv=inner_cv(seed), n_jobs=2)


class TabPFNWrapper:
    """TabPFN v2 with default settings (it learns 'in context', no tuning needed;
    handles missing values itself)."""
    def __init__(self, seed):
        tabpfn = require("tabpfn")
        from tabpfn.constants import ModelVersion
        self.m = tabpfn.TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, device="cpu", random_state=seed, model_path=str(TABPFN_CKPT))

    def fit(self, X, y, groups=None):
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


MODELS = {"Baseline-3": Baseline3, "Ridge LR": make_logistic, "XGBoost": make_xgboost, "RandomForest": make_rf}
if TABPFN_CKPT.exists():
    MODELS["TabPFN"] = TabPFNWrapper
    print("TabPFN weights found: TabPFN included")
else:
    print(f"TabPFN weights not found at {TABPFN_CKPT}: TabPFN skipped")

# ---------------------------------------------------------------------------
# Same splits for every model
# ---------------------------------------------------------------------------
oof = {m: np.full((len(d), REPEATS), np.nan) for m in MODELS}
t0 = time.time()
for r in range(REPEATS):
    seed = r + 1
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, g):
        for name, make in MODELS.items():
            model = make(seed)
            model.fit(X[tr], y[tr], groups=g[tr])
            oof[name][te, r] = model.predict_proba(X[te])[:, 1]
    print(f"repeat {seed}/{REPEATS} ({(time.time() - t0) / 60:.1f} min)", flush=True)

# ---------------------------------------------------------------------------
# Scores, grouped-bootstrap CIs, paired differences vs ridge LR
# ---------------------------------------------------------------------------
risk = {m: oof[m].mean(axis=1) for m in MODELS}
rows, diffs = [], []
for name in MODELS:
    pt = metrics(y, risk[name])
    bt = pd.DataFrame(grouped_bootstrap(g, lambda idx: metrics(y[idx], risk[name][idx])))
    rows.append({"model": name, **{k: v for k, v in pt.items()},
                 "AUROC_low": bt.AUROC.quantile(.025), "AUROC_high": bt.AUROC.quantile(.975),
                 "slope_low": bt["Cal. slope"].quantile(.025), "slope_high": bt["Cal. slope"].quantile(.975),
                 "AUROC_mean_over_repeats": np.mean([roc_auc_score(y, oof[name][:, r]) for r in range(REPEATS)])})
    if name != "Ridge LR":
        dd = grouped_bootstrap(g, lambda idx: roc_auc_score(y[idx], risk[name][idx]) - roc_auc_score(y[idx], risk["Ridge LR"][idx]))
        diffs.append({"model": name, "AUROC minus ridge LR": pt["AUROC"] - roc_auc_score(y, risk["Ridge LR"]),
                      "ci_low": np.quantile(dd, .025), "ci_high": np.quantile(dd, .975)})
perf = pd.DataFrame(rows)
perf.to_csv(RESULTS / "benchmark_performance.csv", index=False)
pd.DataFrame(diffs).to_csv(RESULTS / "benchmark_auroc_vs_ridge.csv", index=False)
pd.DataFrame({"episode_id": d.episode_id, "y": y, **{f"risk_{m}": risk[m] for m in MODELS}}
             ).to_csv(RESULTS / "benchmark_oof_predictions.csv", index=False)
print(perf[["model", "AUROC", "AUROC_low", "AUROC_high", "Cal. slope", "Cal. intercept", "Brier"]].round(3).to_string(index=False))
print(pd.DataFrame(diffs).round(3).to_string(index=False))
print(f"Total {(time.time() - t0) / 60:.1f} min")
