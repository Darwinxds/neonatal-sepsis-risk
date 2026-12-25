"""
03_internal_external_by_year.py
===============================
Secondary validation of Aim A: internal-external cross-validation by study
year. Each study year is held out in turn; both models are tuned and trained
on the other three years and then predict the held-out year. This shows
whether performance holds when the model meets patients from a different
period (care improved over the years, so case mix and outcomes shifted).

Year 4 is a partial year with only 8 deaths, so per-year figures are
imprecise and are reported descriptively; the pooled row combines all four
held-out years.

Run:     python3 03_internal_external_by_year.py [--outcome 30d|14d]
Runtime: about 2 minutes.
Outputs: results/by_year_<o>.csv, results/by_year_predictions_<o>.csv
"""
import argparse
import warnings

from aimA_utils import PREDICTORS, RESULTS, load_data, make_logistic, make_xgboost, metrics, np, pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser()
parser.add_argument("--outcome", default="30d", choices=["30d", "14d"])
O = parser.parse_args().outcome

d = load_data()
X, y, g, year = d[PREDICTORS].values, d[f"y_{O}"].values, d["infant"].values, d["year"].values
pred = {m: np.full(len(d), np.nan) for m in ("LR", "XGB")}

rows = []
for held in sorted(np.unique(year)):
    tr, te = year != held, year == held
    for name, make in [("LR", make_logistic), ("XGB", make_xgboost)]:
        search = make(seed=1)
        search.fit(X[tr], y[tr], groups=g[tr])          # tuning uses the three training years only
        p = search.predict_proba(X[te])[:, 1]
        pred[name][te] = p
        m = {"AUROC": roc_auc_score(y[te], p), "observed deaths": int(y[te].sum()),
             "expected deaths": p.sum(), "O:E ratio": y[te].sum() / p.sum()}
        # calibration slope is unstable with very few events; report it only with >= 20 deaths
        if y[te].sum() >= 20:
            full = metrics(y[te], p)
            m.update({"Cal. intercept": full["Cal. intercept"], "Cal. slope": full["Cal. slope"]})
        rows.append({"held-out year": int(held), "model": name, "episodes": int(te.sum()), **m})
    print(f"year {held} done", flush=True)

# Pooled: all held-out predictions together
for name in pred:
    full = metrics(y, pred[name])
    rows.append({"held-out year": "pooled", "model": name, "episodes": len(y), "AUROC": full["AUROC"],
                 "observed deaths": int(y.sum()), "expected deaths": pred[name].sum(), "O:E ratio": full["O:E ratio"],
                 "Cal. intercept": full["Cal. intercept"], "Cal. slope": full["Cal. slope"]})

out = pd.DataFrame(rows)
out.to_csv(RESULTS / f"by_year_{O}.csv", index=False)
pd.DataFrame({"episode_id": d.episode_id, "year": year, "y": y, "risk_LR": pred["LR"], "risk_XGB": pred["XGB"]}
             ).to_csv(RESULTS / f"by_year_predictions_{O}.csv", index=False)
print(out.round(3).to_string(index=False))
