"""
07_sensitivity_analyses.py
==========================
Pre-specified sensitivity analyses for Aim A (analysis protocol, items 1-5).
Each scenario changes ONE thing relative to the primary analysis and reruns
the same nested, infant-grouped cross-validation for both models:

  primary            all 15 predictors, all episodes, 30-day mortality (reference, same 5 repeats)
  no_temperature     maximum temperature removed (the daily maximum may include
                     readings taken after the evaluation started)
  ga_only            birth weight removed (correlates 0.89 with gestational age)
  complete_case      episodes with any missing predictor removed (no imputation needed)
  first_episode      only each infant's first evaluation (removes repeated episodes)
  outcome_14d        14-day instead of 30-day mortality

To keep run time reasonable, each scenario uses 5 repeats of 5-fold CV
(seeds 1-5) instead of the 20 used in the primary analysis; the 'primary'
row is rerun with the same 5 repeats so all rows are directly comparable.
For the ridge logistic model, odds ratios of the binary predictors are
re-estimated in each scenario (all episodes of that scenario, 200 grouped
bootstrap refits for 95% CIs).

Run:     python3 07_sensitivity_analyses.py [--repeats 5] [--boot 200]
Runtime: about 30 minutes on 2 CPU cores.
Outputs (results/):
  sensitivity_performance.csv   AUROC, calibration and Brier per scenario and model (95% CIs)
  sensitivity_odds_ratios.csv   ridge logistic odds ratios per scenario
  sensitivity_log.txt           progress log
"""
import argparse
import time
import warnings

from aimA_utils import (BINARY, CONTINUOUS, LABELS, RESULTS, grouped_bootstrap, load_data, make_logistic,
                        make_xgboost, metrics, np, pd)
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser()
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--boot", type=int, default=200)
args = parser.parse_args()

full = load_data()

# ---------------------------------------------------------------------------
# 1. Scenario definitions: (description, continuous predictors, binary predictors, row filter, outcome)
# ---------------------------------------------------------------------------
first_ep = (full.sort_values(["infant", "onset_age_days", "episode_id"])
            .drop_duplicates("infant", keep="first").index)
complete = full.dropna(subset=CONTINUOUS + BINARY).index
SCENARIOS = {
    "primary":        ("All predictors, all episodes, 30-day death", CONTINUOUS, BINARY, full.index, "y_30d"),
    "no_temperature": ("Maximum temperature removed", [c for c in CONTINUOUS if c != "temp_max"], BINARY,
                       full.index, "y_30d"),
    "ga_only":        ("Birth weight removed (gestational age kept)",
                       [c for c in CONTINUOUS if c != "birth_weight_kg"], BINARY, full.index, "y_30d"),
    "complete_case":  ("Episodes with any missing predictor removed", CONTINUOUS, BINARY, complete, "y_30d"),
    "first_episode":  ("First evaluation per infant only", CONTINUOUS, BINARY, first_ep, "y_30d"),
    "outcome_14d":    ("14-day instead of 30-day death", CONTINUOUS, BINARY, full.index, "y_14d"),
}

log = open(RESULTS / "sensitivity_log.txt", "w")


def say(msg):
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()


perf_rows, or_rows = [], []
t0 = time.time()
for key, (desc, cont, binr, rows, outcome) in SCENARIOS.items():
    d = full.loc[rows]
    preds = cont + binr                                     # continuous first (needed by the spline step)
    X, y, g = d[preds].values, d[outcome].values, d["infant"].values
    n_cont = len(cont)
    say(f"[{key}] {desc}: {len(d)} episodes, {int(y.sum())} deaths, {len(np.unique(g))} infants")

    # --- 2. Repeated nested grouped CV, both models -------------------------
    oof = {m: np.full((len(d), args.repeats), np.nan) for m in ("LR", "XGB")}
    for r in range(args.repeats):
        seed = r + 1
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in outer.split(X, y, g):
            for name, search in (("LR", make_logistic(seed, n_cont)), ("XGB", make_xgboost(seed))):
                search.fit(X[tr], y[tr], groups=g[tr])
                oof[name][te, r] = search.predict_proba(X[te])[:, 1]
        say(f"   repeat {seed}/{args.repeats} ({(time.time() - t0) / 60:.1f} min)")

    for name in oof:
        risk = oof[name].mean(axis=1)
        point = metrics(y, risk)
        boots = pd.DataFrame(grouped_bootstrap(g, lambda idx: metrics(y[idx], risk[idx])))
        per_rep = [metrics(y, oof[name][:, r])["AUROC"] for r in range(args.repeats)]
        perf_rows.append({
            "scenario": key, "description": desc, "model": name, "episodes": len(d), "deaths": int(y.sum()),
            "AUROC": point["AUROC"], "AUROC_low": boots["AUROC"].quantile(0.025),
            "AUROC_high": boots["AUROC"].quantile(0.975), "AUROC_mean_over_repeats": np.mean(per_rep),
            "Cal. slope": point["Cal. slope"], "slope_low": boots["Cal. slope"].quantile(0.025),
            "slope_high": boots["Cal. slope"].quantile(0.975), "Cal. intercept": point["Cal. intercept"],
            "Brier": point["Brier"], "AUPRC": point["AUPRC"]})

    # --- 3. Ridge logistic odds ratios on all episodes of the scenario -------
    lr_search = make_logistic(1, n_cont)
    lr_search.fit(X, y, groups=g)
    lr = lr_search.best_estimator_
    k = n_cont * 2                                          # spline columns come first (2 per continuous)

    def log_or(pipe):
        return pipe.named_steps["model"].coef_[0][k:] / pipe.named_steps["scale"].scale_[k:]

    point = log_or(lr)
    rng = np.random.default_rng(2026)
    infants = np.unique(g)
    rows_of = {i: np.where(g == i)[0] for i in infants}
    boots = []
    for _ in range(args.boot):
        idx = np.concatenate([rows_of[i] for i in rng.choice(infants, len(infants), replace=True)])
        if y[idx].sum() >= 10:
            boots.append(log_or(clone(lr).fit(X[idx], y[idx])))
    boots = np.array(boots)
    for j, b in enumerate(binr):
        or_rows.append({"scenario": key, "predictor": LABELS[b], "OR": np.exp(point[j]),
                        "ci_low": np.exp(np.percentile(boots[:, j], 2.5)),
                        "ci_high": np.exp(np.percentile(boots[:, j], 97.5)), "C": lr_search.best_params_["model__C"]})
    say(f"   done ({(time.time() - t0) / 60:.1f} min)")

perf = pd.DataFrame(perf_rows)
perf.to_csv(RESULTS / "sensitivity_performance.csv", index=False)
pd.DataFrame(or_rows).to_csv(RESULTS / "sensitivity_odds_ratios.csv", index=False)
say(perf[["scenario", "model", "episodes", "deaths", "AUROC", "AUROC_low", "AUROC_high", "Cal. slope"]]
    .round(3).to_string(index=False))
say(f"Total {(time.time() - t0) / 60:.1f} min")
