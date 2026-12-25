"""
00_reduced_model_validation.py
==============================
Validate a REDUCED calculator model that keeps only the predictors found to
be associated with 30-day death in Aim A, and compare it with the 14-predictor
model (no temperature) that the first calculator used.

Selection rule (applied to the Aim A final ridge model, results of
../02_aimA_mortality/04_final_models.py):
  - a yes/no predictor is kept if its 95% bootstrap CI for the odds ratio
    excludes 1;
  - a continuous predictor is kept if its spline curve's 95% CI excludes 1
    anywhere in the observed range;
  - maximum temperature stays out regardless (agreed earlier: the daily
    maximum may include readings taken after the evaluation started).
With the current results this keeps: intubated, inotropes, central line,
congenital surgical disease. The script reads the rule's inputs from the
results files, so it stays correct if Aim A is re-run.

Two validations:
  A. Fixed reduced model, 20 x 5-fold CV grouped by infant (seeds 1-20, the
     same splits as Aim A and Aim B step 1), ridge penalty tuned inside each
     training fold. Compared with the 14-predictor cross-fitted risks from
     ../03_aimB_tta/results/baseline_risk_oof.csv (same seeds and splits):
     paired AUROC difference with a 1000-sample grouped bootstrap CI.
  B. Nested selection (5 repeats): inside every outer training fold the
     selection rule for yes/no predictors is re-applied from scratch
     (14-predictor ridge model, 100 grouped bootstrap refits, keep CIs that
     exclude 1), then the reduced model is fitted and scored on the held-out
     fold. This shows how much of validation A's performance comes from having
     chosen the predictors on the full data (selection optimism), and how
     often each predictor is chosen. Continuous predictors are not re-tested
     inside folds (none passed on the full data).

Run:     python3 00_reduced_model_validation.py      (about 15-25 minutes, 2 cores)
Outputs (results/):
  reduced_selection.csv            predictors and why each is kept or dropped
  reduced_performance.csv          A: measures with 95% CIs, reduced vs 14-predictor
  reduced_auroc_difference.csv     A: paired AUROC difference
  reduced_thresholds.csv           A: sensitivity etc. at 5% and 10%
  reduced_decision_curve.csv       A: net benefit 2-20%
  reduced_oof_predictions.csv      A: averaged out-of-fold risk per episode
  nested_selection_performance.csv B: measures for the nested-selection risks
  nested_selection_frequency.csv   B: share of training folds selecting each predictor
"""
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "02_aimA_mortality"))
from aimA_utils import (BINARY, CONTINUOUS, LABELS, grouped_bootstrap, load_data, make_logistic,  # noqa: E402
                        metrics, net_benefit, np, pd, threshold_table)
from sklearn.experimental import enable_iterative_imputer  # noqa: E402,F401
from sklearn.impute import IterativeImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")
AIMA = HERE.parent / "02_aimA_mortality" / "results"
AIMB = HERE.parent / "03_aimB_tta" / "results"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
REPEATS_A, REPEATS_B, N_BOOT_SEL = 20, 5, 100

d = load_data()
y, g = d["y_30d"].values, d["infant"].values

# ---------------------------------------------------------------------------
# 1. Apply the selection rule to the Aim A final-model results
# ---------------------------------------------------------------------------
label_to_var = {v: k for k, v in LABELS.items()}
ors = pd.read_csv(AIMA / "final_lr_odds_ratios_30d.csv")
ors["variable"] = ors.predictor.map(label_to_var)
ors["kept"] = (ors.ci_low > 1) | (ors.ci_high < 1)
curves = pd.read_csv(AIMA / "final_lr_spline_curves_30d.csv")
cont = (curves.assign(sig=(curves.ci_low > 1) | (curves.ci_high < 1))
        .groupby("predictor", as_index=False).sig.any().rename(columns={"predictor": "variable", "sig": "kept"}))
cont.loc[cont.variable == "temp_max", "kept"] = False      # excluded by the earlier timing decision
sel = pd.concat([
    ors[["variable", "OR", "ci_low", "ci_high", "kept"]].assign(type="yes/no"),
    cont.assign(type="continuous"),
], ignore_index=True)
sel["reason"] = np.where(sel.kept, "95% CI excludes 1", "95% CI includes 1")
sel.loc[sel.variable == "temp_max", "reason"] = "excluded: daily maximum may postdate the evaluation"
sel.to_csv(RESULTS / "reduced_selection.csv", index=False)
KEEP = [v for v in BINARY if v in set(sel.variable[sel.kept])] + \
       [v for v in CONTINUOUS if v in set(sel.variable[sel.kept])]
n_cont = sum(v in CONTINUOUS for v in KEEP)
KEEP = [v for v in KEEP if v in CONTINUOUS] + [v for v in KEEP if v in BINARY]   # continuous first
print("Kept predictors:", KEEP)

# ---------------------------------------------------------------------------
# 2. Validation A: fixed reduced model, 20 x 5-fold grouped CV
# ---------------------------------------------------------------------------
X = d[KEEP].values
oof = np.full((len(d), REPEATS_A), np.nan)
t0 = time.time()
for r in range(REPEATS_A):
    seed = r + 1
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, g):
        m = make_logistic(seed, n_continuous=n_cont)
        m.fit(X[tr], y[tr], groups=g[tr])
        oof[te, r] = m.predict_proba(X[te])[:, 1]
    print(f"A: repeat {seed}/{REPEATS_A} ({(time.time() - t0) / 60:.1f} min)", flush=True)
risk_red = oof.mean(axis=1)

full = pd.read_csv(AIMB / "baseline_risk_oof.csv").set_index("episode_id").loc[d.episode_id]
risk_full = full.risk.values
pd.DataFrame({"episode_id": d.episode_id, "infant": g, "y": y, "risk_reduced": risk_red,
              "risk_14_predictors": risk_full}).to_csv(RESULTS / "reduced_oof_predictions.csv", index=False)


def perf_table(risks):
    rows = []
    for name, p in risks.items():
        point = metrics(y, p)
        boots = pd.DataFrame(grouped_bootstrap(g, lambda idx: metrics(y[idx], p[idx])))
        for k, v in point.items():
            rows.append({"model": name, "measure": k, "estimate": v,
                         "ci_low": boots[k].quantile(0.025), "ci_high": boots[k].quantile(0.975)})
    return pd.DataFrame(rows)


risks = {"Reduced (4 predictors)": risk_red, "14 predictors": risk_full}
perf_table(risks).to_csv(RESULTS / "reduced_performance.csv", index=False)
diff = grouped_bootstrap(g, lambda idx: roc_auc_score(y[idx], risk_red[idx]) - roc_auc_score(y[idx], risk_full[idx]))
pd.DataFrame([{"comparison": "reduced minus 14 predictors",
               "AUROC difference": roc_auc_score(y, risk_red) - roc_auc_score(y, risk_full),
               "ci_low": np.quantile(diff, 0.025), "ci_high": np.quantile(diff, 0.975)}]
             ).to_csv(RESULTS / "reduced_auroc_difference.csv", index=False)
pd.concat([threshold_table(y, p).assign(model=k) for k, p in risks.items()]
          ).to_csv(RESULTS / "reduced_thresholds.csv", index=False)
thr = np.round(np.arange(0.02, 0.2001, 0.005), 3)
pd.concat([net_benefit(y, p, thr).assign(model_name=k) for k, p in risks.items()]
          ).to_csv(RESULTS / "reduced_decision_curve.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Validation B: selection repeated inside every training fold
# ---------------------------------------------------------------------------
CONT14 = [c for c in CONTINUOUS if c != "temp_max"]
P14 = CONT14 + BINARY
X14 = d[P14].values
bin_pos = {v: len(CONT14) + i for i, v in enumerate(BINARY)}


def select_in_fold(Xtr, ytr, gtr, seed):
    """Re-apply the yes/no selection rule on training infants only: fit the
    14-predictor ridge model (penalty tuned once on the fold), then 100 grouped
    bootstrap refits with that penalty; keep predictors whose OR CI excludes 1."""
    tuned = make_logistic(seed, n_continuous=len(CONT14)).fit(Xtr, ytr, groups=gtr)
    pipe = tuned.best_estimator_
    imp = IterativeImputer(max_iter=10, random_state=seed).fit(Xtr)
    Z = pipe.named_steps["spline"].fit(imp.transform(Xtr)).transform(imp.transform(Xtr))
    C = tuned.best_params_["model__C"]
    # binary columns sit after the spline columns, in BINARY order
    first_bin = Z.shape[1] - len(BINARY)
    rng = np.random.default_rng(seed)
    uniq = np.unique(gtr)
    rows_of = {k: np.where(gtr == k)[0] for k in uniq}
    log_or = []
    for _ in range(N_BOOT_SEL):
        idx = np.concatenate([rows_of[k] for k in rng.choice(uniq, len(uniq), replace=True)])
        if ytr[idx].sum() == 0:
            continue
        sc = StandardScaler().fit(Z[idx])
        lr = LogisticRegression(C=C, l1_ratio=0, solver="lbfgs", max_iter=5000).fit(sc.transform(Z[idx]), ytr[idx])
        log_or.append(lr.coef_[0][first_bin:] / sc.scale_[first_bin:])   # per unit change (0 -> 1)
    log_or = np.array(log_or)
    lo, hi = np.quantile(log_or, 0.025, axis=0), np.quantile(log_or, 0.975, axis=0)
    return [v for i, v in enumerate(BINARY) if lo[i] > 0 or hi[i] < 0]


oof_b = np.full((len(d), REPEATS_B), np.nan)
chosen = []
t0 = time.time()
for r in range(REPEATS_B):
    seed = r + 1
    for f, (tr, te) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X14, y, g)):
        picked = select_in_fold(X14[tr], y[tr], g[tr], seed)
        chosen.append({"repeat": seed, "fold": f + 1, **{v: int(v in picked) for v in BINARY}})
        cols = [bin_pos[v] for v in picked]
        m = make_logistic(seed, n_continuous=0)
        m.fit(X14[tr][:, cols], y[tr], groups=g[tr])
        oof_b[te, r] = m.predict_proba(X14[te][:, cols])[:, 1]
        print(f"B: repeat {seed} fold {f + 1}: {picked} ({(time.time() - t0) / 60:.1f} min)", flush=True)
risk_nested = oof_b.mean(axis=1)
freq = pd.DataFrame(chosen)[BINARY].mean().rename("share_of_folds").reset_index().rename(columns={"index": "variable"})
freq.sort_values("share_of_folds", ascending=False).to_csv(RESULTS / "nested_selection_frequency.csv", index=False)
perf_table({"Nested selection": risk_nested}).to_csv(RESULTS / "nested_selection_performance.csv", index=False)

print(pd.read_csv(RESULTS / "reduced_performance.csv").round(3).to_string())
print(pd.read_csv(RESULTS / "reduced_auroc_difference.csv").round(3).to_string())
print(pd.read_csv(RESULTS / "nested_selection_performance.csv").round(3).to_string())
print(freq.round(2).to_string())
