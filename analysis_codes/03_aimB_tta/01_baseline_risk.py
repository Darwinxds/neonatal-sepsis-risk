"""
01_baseline_risk.py
===================
Aim B, step 1: baseline risk of 30-day death for every episode, used in step B4
to ask whether antibiotic delay matters more for high-risk infants.

Model: the Aim A ridge logistic regression WITHOUT maximum temperature (agreed
after the Aim A sensitivity analyses: same performance, and no risk that a
reading taken after the evaluation started enters the baseline risk).
Time to antibiotics is NOT a predictor (it happens after the evaluation starts).

The risk is cross-fitted: each episode's value comes from models that never saw
that infant (5-fold CV grouped by infant, repeated 20 times, averaged). This
stops the baseline risk from being tuned to the very outcomes it is later
compared with.

Run:     python3 01_baseline_risk.py
Runtime: about 8 minutes.
Output:  results/baseline_risk_oof.csv  (episode_id, risk, logit_risk)
"""
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "02_aimA_mortality"))        # reuse the Aim A code
from aimA_utils import BINARY, CONTINUOUS, load_data, make_logistic, metrics, np, pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold                              # noqa: E402

warnings.filterwarnings("ignore")
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
REPEATS = 20

d = load_data()
cont = [c for c in CONTINUOUS if c != "temp_max"]                 # temperature removed
preds = cont + BINARY                                             # continuous first (spline step)
X, y, g = d[preds].values, d["y_30d"].values, d["infant"].values

oof = np.full((len(d), REPEATS), np.nan)
t0 = time.time()
for r in range(REPEATS):
    seed = r + 1
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, g):
        m = make_logistic(seed, n_continuous=len(cont))
        m.fit(X[tr], y[tr], groups=g[tr])
        oof[te, r] = m.predict_proba(X[te])[:, 1]
    print(f"repeat {seed}/{REPEATS} ({(time.time() - t0) / 60:.1f} min)", flush=True)

risk = oof.mean(axis=1)
out = pd.DataFrame({"episode_id": d.episode_id, "risk": risk, "logit_risk": np.log(risk / (1 - risk))})
out.to_csv(RESULTS / "baseline_risk_oof.csv", index=False)
m = metrics(y, risk)
print(f"Cross-fitted baseline risk: AUROC {m['AUROC']:.3f}, calibration slope {m['Cal. slope']:.2f}")
