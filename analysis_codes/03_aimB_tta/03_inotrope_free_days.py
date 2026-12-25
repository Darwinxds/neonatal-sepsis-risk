"""
03_inotrope_free_days.py
========================
Aim B, secondary outcome: inotrope-free days (0-28) after the evaluation, in
the extended cohort (culture-proven + clinical sepsis). Fitted in Python
because R geepack has no negative binomial family.

Model: GEE with negative binomial variance (alpha = 1, the Stata xtgee default
used in the original paper), log link, exchangeable correlation within infant,
robust SEs. Results are incidence rate ratios (IRR) per 30-minute delay; an
IRR below 1 means fewer days free of inotropes (longer circulatory support).
Covariates: the same full and reduced sets as the mortality models in
02_tta_models.R.

Run:    python3 03_inotrope_free_days.py
Output: results/b3_inotrope_free_days.csv
"""
import importlib
import subprocess
import sys
from pathlib import Path


def require(module, pip_name=None):
    """Import `module`; if missing, install it with pip and import again."""
    try:
        return importlib.import_module(module)
    except ImportError:
        name = pip_name or module
        print(f"[setup] installing '{name}' ...")
        for extra in ([], ["--user"], ["--break-system-packages"]):
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", name, *extra])
                break
            except subprocess.CalledProcessError:
                continue
        importlib.invalidate_caches()
        return importlib.import_module(module)


np = require("numpy")
pd = require("pandas")
sm = require("statsmodels.api", "statsmodels")
smf = require("statsmodels.formula.api", "statsmodels")

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "input" / "deid-nicu-sepsis-tta.csv"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

d = pd.read_csv(DATA)
d["tta30"] = d.time_to_antibiotics / 30
d["female"] = 1 - d.sex
d["cp"] = ((d.sepsis_group == 1) & (d.blood_culture_positive == 1)).astype(int)
d["year"] = d.period.astype("category")
ext = d[((d.cp == 1) | (d.sepsis_group == 3)) & d.gestational_age_at_birth_weeks.notna()].sort_values(
    ["unique_patient_id", "episode_id"])

FULL = ("tta30 + gestational_age_at_birth_weeks + female + comorbidity_necrotizing_enterocolitis + "
        "comorbidity_chronic_lung_disease + comorbidity_cardiac + comorbidity_surgical + comorbidity_ivh_or_shunt + "
        "C(year) + intubated_at_time_of_sepsis_evaluation + inotrope_at_time_of_sepsis_eval + ecmo + central_venous_line")
REDUCED = ("tta30 + gestational_age_at_birth_weeks + female + intubated_at_time_of_sepsis_evaluation + "
           "inotrope_at_time_of_sepsis_eval + C(year)")

rows = []
for adj, rhs in (("full", FULL), ("reduced", REDUCED)):
    m = smf.gee(f"inotrope_free_days ~ {rhs}", groups="unique_patient_id", data=ext,
                family=sm.families.NegativeBinomial(alpha=1.0), cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = np.exp(m.conf_int().loc["tta30"])
    rows.append({"outcome": "inotrope-free days", "adjustment": adj, "episodes": len(ext),
                 "IRR_per30": np.exp(m.params.tta30), "low": ci[0], "high": ci[1], "p": m.pvalues.tta30})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / "b3_inotrope_free_days.csv", index=False)
print(out.round(3).to_string(index=False))
