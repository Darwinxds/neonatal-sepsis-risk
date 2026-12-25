"""
01_reproduce_schmatz_tables.py
==============================
Reproduce Table I (cohort description) and Table IV (multivariable GEE models)
of Schmatz et al., J Pediatr 2020;217:59-65, from the public CHOP dataset
(deid-nicu-sepsis-tta.csv, Ostapenko et al., Data in Brief 2019).

What the script does
--------------------
1. Loads the dataset and derives the analysis variables.
2. Builds Table I (infant-level and episode-level characteristics,
   culture-proven sepsis vs all others, Wilcoxon / chi-square tests).
3. Fits the four Table IV models (7/14/30-day mortality, inotrope-free days)
   with a GEE written in NumPy (exchangeable correlation, robust SEs).
4. Writes both tables, with the published values alongside, to results/.

How to run (from any folder)
----------------------------
    python3 01_reproduce_schmatz_tables.py                 # default data path
    python3 01_reproduce_schmatz_tables.py <path/to/csv>   # custom data path

Default data path: analysis_codes/input/deid-nicu-sepsis-tta.csv,
where <project> is two folders above this script (the neo_sepsis folder).
Outputs: results/table1_reproduced.csv, results/table4_reproduced.csv,
         results/tta_median_by_period.csv, results/check_glm_coefficients.csv

Next scripts: 02_geepack_models.R (R cross-check), 03_plot_figures.py (figures).
"""

# ---------------------------------------------------------------------------
# 0. Packages: load if present, otherwise install (pip) and then load
# ---------------------------------------------------------------------------
import importlib
import subprocess
import sys
from pathlib import Path


def require(module, pip_name=None):
    """Import `module`; if it is missing, install it with pip and import again.
    Tries a normal install, then --user, then --break-system-packages
    (needed on some managed Linux Pythons)."""
    try:
        return importlib.import_module(module)
    except ImportError:
        name = pip_name or module
        print(f"[setup] '{module}' not found; installing '{name}' with pip ...")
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
stats = require("scipy.stats", "scipy")
require("sklearn", "scikit-learn")
from sklearn.linear_model import LogisticRegression  # noqa: E402  (imported after the install check)

# ---------------------------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent                  # .../analysis/01_reproduction
PROJECT = HERE.parent                               # .../neo_sepsis
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "input" / "deid-nicu-sepsis-tta.csv"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 2. Load data and derive variables
# ---------------------------------------------------------------------------
d = pd.read_csv(DATA)
d["race"] = pd.to_numeric(d["race"], errors="coerce")       # 'NI' (not informed) becomes missing
d["tta30"] = d["time_to_antibiotics"] / 30.0                # exposure in 30-minute units, as in the paper
d["female"] = 1 - d["sex"]                                  # dataset codes sex 1 = male; Table IV reports female
# Culture-proven sepsis as defined in the paper: bacterial culture group AND positive blood culture
d["cp"] = ((d["sepsis_group"] == 1) & (d["blood_culture_positive"] == 1)).astype(int)
d["los_days"] = d["length_of_stay_hours"] / 24.0
# Corrected gestational age at evaluation = GA at birth + postnatal age in weeks
d["cga_weeks"] = d["gestational_age_at_birth_weeks"] + d["onset_age_in_days"] / 7.0


# ---------------------------------------------------------------------------
# 3. Table I
# ---------------------------------------------------------------------------
def med_iqr(x, nd=1):
    """'median (Q1-Q3)' string, ignoring missing values."""
    q = np.percentile(x.dropna(), [50, 25, 75])
    return f"{q[0]:.{nd}f} ({q[1]:.{nd}f}-{q[2]:.{nd}f})"


def n_pct(x):
    """'count (percent)' string for a 0/1 variable."""
    return f"{int(x.sum())} ({100 * x.mean():.0f})"


def wilcoxon_p(a, b):
    """Two-sided Wilcoxon rank-sum (Mann-Whitney U) P value."""
    return stats.mannwhitneyu(a.dropna(), b.dropna(), alternative="two-sided").pvalue


def chi2_p(x, g):
    """Pearson chi-square P value without continuity correction (as in Stata 'tab, chi2')."""
    return stats.chi2_contingency(pd.crosstab(x, g), correction=False)[1]


def fmt_p(p):
    return "<.001" if p < 0.001 else f"{p:.2f}"


rows = []

# --- 3a. Infant level: an infant is 'culture-proven' if ANY of its episodes is.
#     Comorbidities count as present if recorded in any episode; length of stay
#     is the longest recorded admission (8 infants have two different values).
pat = d.groupby("unique_patient_id").agg(
    cp=("cp", "max"), bw=("birth_weight_kg", "first"), ga=("gestational_age_at_birth_weeks", "first"),
    male=("sex", "first"), race=("race", "first"),
    cld=("comorbidity_chronic_lung_disease", "max"), nec=("comorbidity_necrotizing_enterocolitis", "max"),
    surg=("comorbidity_surgical", "max"), ivh=("comorbidity_ivh_or_shunt", "max"),
    card=("comorbidity_cardiac", "max"), los=("los_days", "max"))
P1, P0 = pat[pat.cp == 1], pat[pat.cp == 0]
rows.append(["Patient demographics", f"N = {len(pat)}", f"n = {len(P1)}", f"n = {len(P0)}", ""])
for lab, col, nd in [("Birthweight (kg)", "bw", 1), ("Gestational age (weeks)", "ga", 0)]:
    rows.append([lab, med_iqr(pat[col], nd), med_iqr(P1[col], nd), med_iqr(P0[col], nd),
                 fmt_p(wilcoxon_p(P1[col], P0[col]))])
rows.append(["Male sex", n_pct(pat.male), n_pct(P1.male), n_pct(P0.male), fmt_p(chi2_p(pat.male, pat.cp))])

# Race: White = 5, Black = 3, Other = 1/2/6 (American Indian, Asian, two or more).
# Unknown (0) and not informed are left out, which reproduces the paper's counts.
race_cat = pat.race.map({5: "White", 3: "Black", 1: "Other", 2: "Other", 6: "Other"})
p_race = chi2_p(race_cat.dropna(), pat.cp[race_cat.notna()])
for r in ["White", "Black", "Other"]:
    x = (race_cat == r).astype(int)
    rows.append([f"Race: {r}", n_pct(x), n_pct(x[pat.cp == 1]), n_pct(x[pat.cp == 0]),
                 fmt_p(p_race) if r == "Black" else ""])
for lab, col in [("CLD", "cld"), ("Prior NEC", "nec"), ("Congenital surgical disease", "surg"),
                 ("Intraventricular hemorrhage", "ivh"), ("Congenital cardiac disease", "card")]:
    rows.append([lab, n_pct(pat[col]), n_pct(P1[col]), n_pct(P0[col]), fmt_p(chi2_p(pat[col], pat.cp))])
rows.append(["Length of stay (days)", med_iqr(pat.los, 0), med_iqr(P1.los, 0), med_iqr(P0.los, 0),
             fmt_p(wilcoxon_p(P1.los, P0.los))])

# --- 3b. Episode level
E1, E0 = d[d.cp == 1], d[d.cp == 0]
rows.append(["Episode demographics", f"n = {len(d)}", f"n = {len(E1)}", f"n = {len(E0)}", ""])
for lab, col, nd in [("Age at sepsis evaluation (days)", "onset_age_in_days", 0),
                     ("Corrected GA at evaluation (weeks)", "cga_weeks", 0)]:
    rows.append([lab, med_iqr(d[col], nd), med_iqr(E1[col], nd), med_iqr(E0[col], nd),
                 fmt_p(wilcoxon_p(E1[col], E0[col]))])
for lab, col in [("Central venous line", "central_venous_line"), ("ECMO at evaluation", "ecmo"),
                 ("Intubated at evaluation", "intubated_at_time_of_sepsis_evaluation"),
                 ("Mortality within 7 days", "overall_mortality_within_7_days"),
                 ("Mortality within 14 days", "overall_mortality_within_14_days"),
                 ("Mortality within 30 days", "overall_mortality_within_30_days")]:
    rows.append([lab, n_pct(d[col]), n_pct(E1[col]), n_pct(E0[col]), fmt_p(chi2_p(d[col], d.cp))])

t1 = pd.DataFrame(rows, columns=["Variable", "Total", "Culture-proven sepsis", "All others", "P"])

# Published Table I values (total / culture-proven / others), typed from the paper for comparison
PUB1 = {"Birthweight (kg)": "2.3 (1-3) / 1.5 (1-3) / 2.3 (1-3)", "Gestational age (weeks)": "34 (29-37) / 32 (27-36) / 35 (29-38)",
        "Male sex": "573 (58) / 61 (54) / 512 (59)", "Race: White": "425 (43) / 42 (37) / 383 (44)",
        "Race: Black": "224 (23) / 29 (26) / 195 (23)", "Race: Other": "57 (6) / 3 (3) / 54 (6)",
        "CLD": "227 (23) / 40 (35) / 187 (21)", "Prior NEC": "131 (13) / 32 (28) / 99 (11)",
        "Congenital surgical disease": "301 (31) / 31 (27) / 270 (31)",
        "Intraventricular hemorrhage": "108 (11) / 19 (17) / 89 (10)",
        "Congenital cardiac disease": "123 (12) / 19 (17) / 104 (12)",
        "Length of stay (days)": "53 (24-118) / 95 (50-184) / 49 (21-105)",
        "Age at sepsis evaluation (days)": "44 (10-105) / 35 (18-114) / 44 (10-105)",
        "Corrected GA at evaluation (weeks)": "40 (35-47) / 40 (33-47) / 40 (36-47)",
        "Central venous line": "1306 (67) / 114 (89) / 1192 (66)", "ECMO at evaluation": "77 (4) / 3 (2) / 74 (4)",
        "Intubated at evaluation": "1262 (65) / 82 (64) / 1180 (65)",
        "Mortality within 7 days": "62 (3) / 11 (9) / 51 (3)", "Mortality within 14 days": "80 (4) / 14 (11) / 66 (4)",
        "Mortality within 30 days": "97 (5) / 16 (13) / 81 (5)"}
t1["Published (total / CP / others)"] = t1.Variable.map(PUB1).fillna("")
t1.to_csv(RESULTS / "table1_reproduced.csv", index=False)


# ---------------------------------------------------------------------------
# 4. GEE (generalized estimating equations) in NumPy
# ---------------------------------------------------------------------------
def gee(y, X, groups, family="binomial", alpha_nb=1.0, maxit=100, tol=1e-8):
    """Fit a GEE with an exchangeable working correlation and robust (sandwich) SEs.

    family='binomial': logit link, variance mu(1-mu)            -> mortality models
    family='nb'      : log link, variance mu + alpha*mu^2 (alpha fixed at 1,
                       the Stata xtgee default)                  -> inotrope-free days
    Returns coefficients, robust standard errors and the estimated correlation (rho).
    """
    y, X, g = np.asarray(y, float), np.asarray(X, float), np.asarray(groups)
    n, p = X.shape
    clusters = [np.where(g == k)[0] for k in pd.unique(g)]       # row indices of each infant

    def mean_var(eta):
        """Return mean, d(mean)/d(eta) and variance function for the chosen family."""
        if family == "binomial":
            mu = 1 / (1 + np.exp(-eta))
            return mu, mu * (1 - mu), mu * (1 - mu)
        mu = np.exp(eta)
        return mu, mu, mu + alpha_nb * mu ** 2

    # Step 1: starting values from an ordinary GLM (independence), fitted by IRLS
    beta = np.zeros(p)
    if family == "nb":
        beta[0] = np.log(y.mean())
    for _ in range(100):
        mu, dmu, V = mean_var(X @ beta)
        w = dmu ** 2 / V
        z = X @ beta + (y - mu) / dmu
        new = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * z))
        done = np.max(np.abs(new - beta)) < tol
        beta = new
        if done:
            break

    def working_cov_inv(i, rho, phi, V):
        """Inverse of the working covariance for one infant's episodes."""
        R = np.full((len(i), len(i)), rho)
        np.fill_diagonal(R, 1.0)
        sd = np.sqrt(V[i])
        return np.linalg.inv(phi * (sd[:, None] * R * sd[None, :]))

    # Step 2: alternate between moment estimates of (phi, rho) and a Fisher-scoring step for beta
    for _ in range(maxit):
        mu, dmu, V = mean_var(X @ beta)
        r = (y - mu) / np.sqrt(V)                                  # Pearson residuals
        phi = np.sum(r ** 2) / (n - p)                             # scale
        pair_sum = sum((r[i].sum() ** 2 - np.sum(r[i] ** 2)) / 2 for i in clusters)
        n_pairs = sum(len(i) * (len(i) - 1) / 2 for i in clusters)
        rho = pair_sum / ((n_pairs - p) * phi) if n_pairs > p else 0.0
        B, U = np.zeros((p, p)), np.zeros(p)
        for i in clusters:
            Vinv = working_cov_inv(i, rho, phi, V)
            D = dmu[i][:, None] * X[i]
            B += D.T @ Vinv @ D
            U += D.T @ Vinv @ (y[i] - mu[i])
        step = np.linalg.solve(B, U)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break

    # Step 3: robust sandwich covariance  B^-1 M B^-1
    mu, dmu, V = mean_var(X @ beta)
    B, M = np.zeros((p, p)), np.zeros((p, p))
    for i in clusters:
        Vinv = working_cov_inv(i, rho, phi, V)
        D = dmu[i][:, None] * X[i]
        B += D.T @ Vinv @ D
        s = D.T @ Vinv @ (y[i] - mu[i])
        M += np.outer(s, s)
    Binv = np.linalg.inv(B)
    return beta, np.sqrt(np.diag(Binv @ M @ Binv)), rho


def fit_table4_model(outcome, covariates, family, data):
    """Fit one Table IV model; return exp(coef), 95% CI and P for each covariate."""
    sub = data.dropna(subset=[outcome] + covariates)               # complete-case, as in the paper
    X = np.column_stack([np.ones(len(sub))] + [sub[c].values for c in covariates])
    b, se, rho = gee(sub[outcome].values, X, sub["unique_patient_id"].values, family)
    out = {}
    for j, c in enumerate(covariates, start=1):
        p = 2 * (1 - stats.norm.cdf(abs(b[j] / se[j])))
        out[c] = (np.exp(b[j]), np.exp(b[j] - 1.96 * se[j]), np.exp(b[j] + 1.96 * se[j]), p)
    return out, len(sub), rho


# ---------------------------------------------------------------------------
# 5. Table IV: covariate sets exactly as listed in the published table
# ---------------------------------------------------------------------------
cp = d[d.cp == 1].copy()
SPECS = [
    ("7-Day mortality", "overall_mortality_within_7_days",
     ["tta30", "gestational_age_at_birth_weeks", "female"], "binomial"),
    ("14-Day mortality", "overall_mortality_within_14_days",
     ["tta30", "gestational_age_at_birth_weeks", "female", "comorbidity_surgical"], "binomial"),
    ("30-Day mortality", "overall_mortality_within_30_days",
     ["tta30", "gestational_age_at_birth_weeks", "female", "comorbidity_surgical"], "binomial"),
    ("Inotrope-free days", "inotrope_free_days",
     ["tta30", "gestational_age_at_birth_weeks", "female", "comorbidity_surgical", "central_venous_line"], "nb"),
]
LABELS = {"tta30": "Time to antibiotics (per 30 min)", "gestational_age_at_birth_weeks": "Gestational age (weeks)",
          "female": "Female sex", "comorbidity_surgical": "Congenital surgical disease",
          "central_venous_line": "Central venous line"}
PUB4 = {  # published Table IV values, typed from the paper
    ("7-Day mortality", "tta30"): "1.20 [0.88-1.65]", ("14-Day mortality", "tta30"): "1.47 [1.15-1.87]",
    ("30-Day mortality", "tta30"): "1.47 [1.11-1.94]", ("Inotrope-free days", "tta30"): "0.91 [0.84-0.98]",
    ("7-Day mortality", "gestational_age_at_birth_weeks"): "0.89 [0.77-1.02]",
    ("14-Day mortality", "gestational_age_at_birth_weeks"): "0.96 [0.85-1.08]",
    ("30-Day mortality", "gestational_age_at_birth_weeks"): "0.95 [0.86-1.06]",
    ("Inotrope-free days", "gestational_age_at_birth_weeks"): "1.01 [0.99-1.02]",
    ("7-Day mortality", "female"): "1.42 [0.35-5.70]", ("14-Day mortality", "female"): "0.91 [0.26-3.13]",
    ("30-Day mortality", "female"): "0.94 [0.30-2.96]", ("Inotrope-free days", "female"): "1.04 [0.91-1.19]",
    ("14-Day mortality", "comorbidity_surgical"): "0.26 [0.03-2.28]",
    ("30-Day mortality", "comorbidity_surgical"): "0.22 [0.03-1.88]",
    ("Inotrope-free days", "comorbidity_surgical"): "1.13 [0.99-1.30]",
    ("Inotrope-free days", "central_venous_line"): "0.83 [0.68-1.02]",
}
t4 = []
for name, outcome, covs, fam in SPECS:
    res, n_used, rho = fit_table4_model(outcome, covs, fam, cp)
    for c in covs:
        est, lo, hi, p = res[c]
        t4.append([name, LABELS[c], f"{est:.2f} [{lo:.2f}-{hi:.2f}]", f"{p:.3f}",
                   PUB4.get((name, c), ""), n_used, f"{rho:.3f}"])
t4 = pd.DataFrame(t4, columns=["Outcome", "Characteristic", "Reproduced", "P", "Published", "n episodes", "rho"])
t4.to_csv(RESULTS / "table4_reproduced.csv", index=False)

# ---------------------------------------------------------------------------
# 6. Checks and extras
# ---------------------------------------------------------------------------
# (a) With every episode treated as independent, GEE must equal ordinary logistic
#     regression. Compare against scikit-learn (unpenalized) for the 14-day model.
sub = cp.dropna(subset=["gestational_age_at_birth_weeks"])
covs14 = ["tta30", "gestational_age_at_birth_weeks", "female", "comorbidity_surgical"]
X14 = np.column_stack([np.ones(len(sub))] + [sub[c].values for c in covs14])
b_ind, _, _ = gee(sub["overall_mortality_within_14_days"].values, X14, np.arange(len(sub)))
# C very large = effectively no penalty (portable across scikit-learn versions)
lr = LogisticRegression(C=1e12, max_iter=5000).fit(sub[covs14].values, sub["overall_mortality_within_14_days"])
check = pd.DataFrame({"term": ["intercept"] + covs14, "own_GEE_independence": b_ind,
                      "sklearn_logistic": np.r_[lr.intercept_, lr.coef_[0]]})
check.to_csv(RESULTS / "check_glm_coefficients.csv", index=False)
assert np.allclose(check.own_GEE_independence, check.sklearn_logistic, atol=1e-3), "GEE check failed"

# (b) Median time to antibiotics per study year (paper reports first month vs 2017)
d.groupby("period")["time_to_antibiotics"].median().to_csv(RESULTS / "tta_median_by_period.csv")

pd.set_option("display.width", 200)
print(t1.to_string(index=False), "\n")
print(t4.to_string(index=False), "\n")
print("GEE vs logistic check passed. Results written to", RESULTS)
