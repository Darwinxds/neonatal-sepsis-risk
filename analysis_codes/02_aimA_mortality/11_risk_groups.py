"""
11_risk_groups.py   (added 1 December 2026)
=================
Low, middle and high risk groups for 30-day death at sepsis evaluation, built
from the cross-validated (out-of-fold) predictions, so no infant is scored by a
model that saw it.

Why: Miselli et al. (Pediatr Res 2025) and Kumar et al. (J Perinatol 2026)
present their models as risk groups with the observed event rate in each.
A three-row table is easier for clinicians to read than an AUROC, and adds the
sensitivity, specificity, PPV and NPV that CMPB asks for at more than one cut-off.

Cut-offs (fixed before looking at the table): below 2%, 2% to below 10%, 10% or
more. 2% is a rule-out level (well under the 5.0% overall mortality) and 10%
is the upper threshold already reported in thresholds_30d.csv.

Two models are reported:
  primary     ridge LR with 15 predictors (oof_predictions_30d.csv, risk_LR)
  calculator  ridge LR without maximum temperature, 14 predictors, the model
              in the web calculator (../03_aimB_tta/results/baseline_risk_oof.csv)

95% CIs for observed mortality and for the threshold measures come from the
grouped bootstrap used throughout (1000 draws, infants resampled, seed 2026).

Run:     python3 11_risk_groups.py
Runtime: under 1 minute.
Outputs (results/):
  risk_groups_30d.csv         episodes, deaths, observed and mean predicted risk per group
  thresholds_extra_30d.csv    sensitivity, specificity, PPV, NPV at 2% and 10% with 95% CIs
"""
from pathlib import Path

from aimA_utils import grouped_bootstrap, np, pd, threshold_table

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CUTS = [0.02, 0.10]
LABELS = ["Low (<2%)", "Middle (2% to <10%)", "High (>=10%)"]

oof = pd.read_csv(RESULTS / "oof_predictions_30d.csv")
calc = pd.read_csv(HERE.parent / "03_aimB_tta" / "results" / "baseline_risk_oof.csv")
d = oof.merge(calc[["episode_id", "risk"]], on="episode_id", validate="one_to_one")
y, g = d["y"].values, d["infant"].values
MODELS = {"Primary (15 predictors)": d["risk_LR"].values,
          "Calculator (14 predictors, no temperature)": d["risk"].values}


def group_of(p):
    """0 = low, 1 = middle, 2 = high."""
    return np.digitize(p, CUTS)


rows, thr_rows = [], []
for name, p in MODELS.items():
    grp = group_of(p)
    # observed mortality per group, with infant-level bootstrap CIs
    def obs_rates(idx, grp=grp):
        out = {}
        for k in range(3):
            m = grp[idx] == k
            out[k] = y[idx][m].mean() if m.any() else np.nan
        return out
    boots = pd.DataFrame(grouped_bootstrap(g, obs_rates))
    for k, label in enumerate(LABELS):
        m = grp == k
        rows.append({"model": name, "group": label, "episodes": int(m.sum()),
                     "share_of_episodes_%": 100 * m.mean(), "deaths": int(y[m].sum()),
                     "share_of_deaths_%": 100 * y[m].sum() / y.sum(),
                     "observed_mortality_%": 100 * y[m].mean(),
                     "obs_low_%": 100 * boots[k].quantile(0.025), "obs_high_%": 100 * boots[k].quantile(0.975),
                     "mean_predicted_%": 100 * p[m].mean()})

    # sensitivity, specificity, PPV, NPV at the two cut-offs, with CIs
    point = threshold_table(y, p, thresholds=CUTS)
    def thr_stats(idx, p=p):
        t = threshold_table(y[idx], p[idx], thresholds=CUTS)
        return {f"{c}_{th}": t.loc[i, c] for i, th in enumerate(CUTS)
                for c in ["sensitivity", "specificity", "PPV", "NPV"]}
    tb = pd.DataFrame(grouped_bootstrap(g, thr_stats))
    for i, th in enumerate(CUTS):
        r = {"model": name, "threshold": th, "flagged_%": point.loc[i, "flagged %"],
             "TP": point.loc[i, "TP"], "FP": point.loc[i, "FP"], "FN": point.loc[i, "FN"], "TN": point.loc[i, "TN"]}
        for c in ["sensitivity", "specificity", "PPV", "NPV"]:
            r[c] = point.loc[i, c]
            r[f"{c}_low"] = tb[f"{c}_{th}"].quantile(0.025)
            r[f"{c}_high"] = tb[f"{c}_{th}"].quantile(0.975)
        thr_rows.append(r)

groups = pd.DataFrame(rows)
thr = pd.DataFrame(thr_rows)
groups.to_csv(RESULTS / "risk_groups_30d.csv", index=False)
thr.to_csv(RESULTS / "thresholds_extra_30d.csv", index=False)

pd.set_option("display.width", 200, "display.max_columns", 30)
print(groups.round(2).to_string(index=False))
print()
print(thr.round(3).to_string(index=False))
