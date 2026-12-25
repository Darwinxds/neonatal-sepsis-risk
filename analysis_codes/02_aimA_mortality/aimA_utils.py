"""
aimA_utils.py
=============
Shared code for Aim A (mortality risk at the time of sepsis evaluation).
Imported by the numbered scripts in this folder; not run on its own.

Contents
--------
require()            load a package, installing it with pip if missing
paths                project, data, results and figures folders
load_data()          read the dataset and build the predictor matrix
PREDICTORS           the 15 pre-specified candidate predictors (protocol, Aim A)
RCS                  restricted cubic spline transformer (Harrell's formula)
make_logistic()      penalized (ridge) logistic pipeline with inner grouped tuning
make_xgboost()       XGBoost pipeline with inner grouped tuning
metrics()            AUROC, AUPRC, Brier, scaled Brier, calibration intercept/slope, O:E
net_benefit()        decision-curve net benefit
grouped_bootstrap()  95% CIs by resampling infants (not episodes)
"""

# ---------------------------------------------------------------------------
# Packages: load if present, otherwise install (pip) and load
# ---------------------------------------------------------------------------
import importlib
import subprocess
import sys
from pathlib import Path


def require(module, pip_name=None):
    """Import `module`; if missing, install it with pip (normal, then --user,
    then --break-system-packages) and import again."""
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
require("sklearn", "scikit-learn")
xgb = require("xgboost")
sm = require("statsmodels.api", "statsmodels")

from sklearn.base import BaseEstimator, TransformerMixin                     # noqa: E402
from sklearn.experimental import enable_iterative_imputer                    # noqa: E402,F401
from sklearn.impute import IterativeImputer                                  # noqa: E402
from sklearn.linear_model import LogisticRegression                          # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold      # noqa: E402
from sklearn.pipeline import Pipeline                                        # noqa: E402
from sklearn.preprocessing import StandardScaler                             # noqa: E402

# ---------------------------------------------------------------------------
# Paths (relative to this file, so the folder can be moved as a whole)
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent                    # .../analysis/02_aimA_mortality
PROJECT = HERE.parent                                 # .../neo_sepsis
DATA = PROJECT / "input" / "deid-nicu-sepsis-tta.csv"
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Predictors (fixed in the analysis protocol before any model was fitted)
# ---------------------------------------------------------------------------
# Continuous predictors get restricted cubic splines (3 knots) in the logistic model.
CONTINUOUS = ["ga_weeks", "birth_weight_kg", "log_onset_age", "temp_max"]
BINARY = ["male", "intubated", "inotropes", "central_line", "umbilical_art_line", "ecmo",
          "nec", "chronic_lung_disease", "cardiac", "surgical", "ivh_or_shunt"]
PREDICTORS = CONTINUOUS + BINARY

LABELS = {  # readable names for tables and figures
    "ga_weeks": "Gestational age at birth (weeks)", "birth_weight_kg": "Birth weight (kg)",
    "log_onset_age": "Age at evaluation (log days)", "temp_max": "Maximum temperature (°C)",
    "male": "Male sex", "intubated": "Intubated", "inotropes": "On inotropes",
    "central_line": "Central venous line", "umbilical_art_line": "Umbilical arterial line", "ecmo": "ECMO",
    "nec": "Prior NEC", "chronic_lung_disease": "Chronic lung disease", "cardiac": "Congenital heart disease",
    "surgical": "Congenital surgical disease", "ivh_or_shunt": "IVH or VP shunt",
}

OUTCOMES = {"30d": "overall_mortality_within_30_days", "14d": "overall_mortality_within_14_days"}


def load_data(path=DATA):
    """Read the CSV and return a data frame with the predictor columns,
    outcomes, infant id (for grouping) and study year."""
    raw = pd.read_csv(path)
    d = pd.DataFrame({
        "episode_id": raw["episode_id"],
        "infant": raw["unique_patient_id"],
        "year": raw["period"].str.extract(r"(\d)").astype(int)[0],      # 'Year 1' -> 1
        "ga_weeks": raw["gestational_age_at_birth_weeks"],
        "birth_weight_kg": raw["birth_weight_kg"],
        "log_onset_age": np.log(raw["onset_age_in_days"] + 1),           # +1 because day 0 exists
        "temp_max": raw["temp_celsius"],
        "male": raw["sex"],
        "intubated": raw["intubated_at_time_of_sepsis_evaluation"],
        "inotropes": raw["inotrope_at_time_of_sepsis_eval"],
        "central_line": raw["central_venous_line"],
        "umbilical_art_line": raw["umbilical_arterial_line"],
        "ecmo": raw["ecmo"],
        "nec": raw["comorbidity_necrotizing_enterocolitis"],
        "chronic_lung_disease": raw["comorbidity_chronic_lung_disease"],
        "cardiac": raw["comorbidity_cardiac"],
        "surgical": raw["comorbidity_surgical"],
        "ivh_or_shunt": raw["comorbidity_ivh_or_shunt"],
        "onset_age_days": raw["onset_age_in_days"],
        "culture_proven": ((raw["sepsis_group"] == 1) & (raw["blood_culture_positive"] == 1)).astype(int),
    })
    for k, col in OUTCOMES.items():
        d[f"y_{k}"] = raw[col].astype(int)
    return d


# ---------------------------------------------------------------------------
# Restricted cubic spline (natural spline) transformer
# ---------------------------------------------------------------------------
class RCS(BaseEstimator, TransformerMixin):
    """Restricted cubic spline basis (Harrell), applied column by column.

    With k knots each variable gives k-1 columns: the variable itself plus k-2
    non-linear terms. Knots are placed at the 10th, 50th and 90th percentiles of
    the TRAINING data (k = 3), so they are re-estimated inside every CV fold.
    The curve is linear beyond the outer knots, which avoids wild tails.
    `columns` = positions of the continuous variables; other columns pass through.
    """

    def __init__(self, columns, n_knots=3):
        self.columns = columns
        self.n_knots = n_knots

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        q = {3: [10, 50, 90], 4: [5, 35, 65, 95], 5: [5, 27.5, 50, 72.5, 95]}[self.n_knots]
        self.knots_ = [np.percentile(X[:, c], q) for c in self.columns]
        return self

    @staticmethod
    def _basis(x, t):
        """Harrell's restricted cubic spline terms for one variable and knots t."""
        k = len(t)
        scale = (t[-1] - t[0]) ** 2                       # keeps the terms on a sensible scale
        pos3 = lambda u: np.maximum(u, 0) ** 3            # noqa: E731  truncated cubic (u)+^3
        cols = [x]
        for j in range(k - 2):
            term = (pos3(x - t[j])
                    - pos3(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
                    + pos3(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2]))
            cols.append(term / scale)
        return np.column_stack(cols)

    def transform(self, X):
        X = np.asarray(X, float)
        parts = [self._basis(X[:, c], t) for c, t in zip(self.columns, self.knots_)]
        rest = np.delete(X, self.columns, axis=1)
        return np.column_stack(parts + [rest])


# ---------------------------------------------------------------------------
# Model pipelines (all preprocessing is inside, so it is re-fitted in every fold)
# ---------------------------------------------------------------------------
def inner_cv(seed):
    """3-fold inner CV for tuning, grouped by infant and stratified by outcome."""
    return StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)


def make_logistic(seed, n_continuous=None):
    """Ridge logistic regression.
    Steps: impute missing values (chained equations) -> spline continuous
    predictors -> standardize -> L2-penalized logistic regression.
    The penalty strength C is tuned on log loss by grouped inner CV.
    The predictor matrix must list the continuous predictors FIRST;
    n_continuous says how many there are (default: all 4 in CONTINUOUS;
    sensitivity analyses that drop one pass a smaller number)."""
    k = len(CONTINUOUS) if n_continuous is None else n_continuous
    cont_idx = list(range(k))                            # continuous predictors come first
    pipe = Pipeline([
        ("impute", IterativeImputer(max_iter=10, random_state=seed)),
        ("spline", RCS(columns=cont_idx, n_knots=3)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(l1_ratio=0, solver="lbfgs", max_iter=5000)),
    ])
    grid = {"model__C": np.logspace(-3, 1, 13)}          # small C = strong shrinkage
    return GridSearchCV(pipe, grid, scoring="neg_log_loss", cv=inner_cv(seed), n_jobs=1)


XGB_GRID = {  # kept small on purpose: few events, shallow trees
    "max_depth": [2, 3],
    "n_estimators": [100, 300],
    "min_child_weight": [1, 5],
    "learning_rate": [0.05],
}


def make_xgboost(seed):
    """Gradient-boosted trees (XGBoost). Missing values are handled natively by
    XGBoost (learned default direction), so no imputation step is needed.
    Depth, number of trees and minimum child weight are tuned on log loss."""
    model = xgb.XGBClassifier(objective="binary:logistic", subsample=0.8, colsample_bytree=0.8,
                              reg_lambda=1.0, eval_metric="logloss", random_state=seed, n_jobs=1,
                              tree_method="hist")
    return GridSearchCV(model, XGB_GRID, scoring="neg_log_loss", cv=inner_cv(seed), n_jobs=2)


# ---------------------------------------------------------------------------
# Performance measures
# ---------------------------------------------------------------------------
def calibration_intercept_slope(y, p):
    """Calibration slope: coefficient of logit(p) in a logistic model of y.
    Calibration intercept (calibration-in-the-large): intercept of a logistic
    model of y with logit(p) as an offset (slope fixed at 1).
    Ideal values: slope 1, intercept 0."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    intercept = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return intercept, slope


def metrics(y, p):
    """Dictionary of the protocol's performance measures."""
    y, p = np.asarray(y), np.asarray(p)
    brier = brier_score_loss(y, p)
    prev = y.mean()
    ci, cs = calibration_intercept_slope(y, p)
    return {"AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
            "Brier": brier, "Scaled Brier": 1 - brier / (prev * (1 - prev)),
            "Cal. intercept": ci, "Cal. slope": cs, "O:E ratio": y.sum() / p.sum()}


def net_benefit(y, p, thresholds):
    """Decision-curve net benefit of the model, treat-all and treat-none.
    NB = TP/n - FP/n * pt/(1-pt) at each risk threshold pt."""
    y, p = np.asarray(y), np.asarray(p)
    n, prev = len(y), y.mean()
    rows = []
    for t in thresholds:
        flag = p >= t
        tp, fp = np.sum(flag & (y == 1)), np.sum(flag & (y == 0))
        w = t / (1 - t)
        rows.append({"threshold": t, "model": tp / n - fp / n * w, "treat_all": prev - (1 - prev) * w,
                     "treat_none": 0.0})
    return pd.DataFrame(rows)


def threshold_table(y, p, thresholds=(0.05, 0.10)):
    """Sensitivity, specificity, PPV, NPV and share flagged at fixed risk cut-offs."""
    y, p = np.asarray(y), np.asarray(p)
    out = []
    for t in thresholds:
        f = p >= t
        tp, fp = np.sum(f & (y == 1)), np.sum(f & (y == 0))
        fn, tn = np.sum(~f & (y == 1)), np.sum(~f & (y == 0))
        out.append({"threshold": t, "flagged %": 100 * f.mean(), "sensitivity": tp / (tp + fn),
                    "specificity": tn / (tn + fp), "PPV": tp / max(tp + fp, 1), "NPV": tn / max(tn + fn, 1),
                    "TP": tp, "FP": fp, "FN": fn, "TN": tn})
    return pd.DataFrame(out)


def grouped_bootstrap(groups, stat_fn, n_boot=1000, seed=2026):
    """95% percentile CI of stat_fn(index) when resampling infants with replacement
    (all episodes of a sampled infant are kept together). stat_fn receives the
    row indices of one bootstrap sample and returns a number or a dict."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rows_of = {g: np.where(groups == g)[0] for g in uniq}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([rows_of[g] for g in pick])
        try:
            draws.append(stat_fn(idx))
        except Exception:          # a resample with no deaths cannot be scored; skip it
            continue
    return draws
