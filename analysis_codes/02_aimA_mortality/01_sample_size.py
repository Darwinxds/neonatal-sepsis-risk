"""
01_sample_size.py
=================
Minimum sample size for developing the Aim A prediction model, using the
criteria of Riley et al. (BMJ 2020) for a binary outcome:

  Criterion 1  expected uniform shrinkage of at least 0.90 (limits overfitting)
  Criterion 2  small optimism in apparent Nagelkerke R2 (at most 0.05)
  Criterion 3  precise estimate of the overall risk (margin of error 0.05)

Inputs that the calculation needs:
  - outcome prevalence: observed 30-day mortality in the full cohort
  - number of model parameters: 4 continuous predictors x 2 spline terms + 11 binary = 19
  - anticipated Cox-Snell R2: no published model exists for this setting, so the
    conservative default of 15% of the maximum possible R2 is used

Output: results/sample_size.csv (and printed to screen).
Run:    python3 01_sample_size.py
"""
from aimA_utils import BINARY, CONTINUOUS, RESULTS, load_data, np, pd

d = load_data()
n_available = len(d)
events = int(d["y_30d"].sum())
phi = events / n_available                                    # outcome prevalence
n_params = len(CONTINUOUS) * 2 + len(BINARY)                  # 3-knot splines = 2 df per continuous

# Maximum possible Cox-Snell R2 for this prevalence, and the anticipated R2 (15% of the maximum)
ln_lnull = phi * np.log(phi) + (1 - phi) * np.log(1 - phi)    # log-likelihood of the null model, per subject
max_r2cs = 1 - np.exp(2 * ln_lnull)
r2cs = 0.15 * max_r2cs

# Criterion 1: shrinkage S >= 0.90
S = 0.90
n1 = n_params / ((S - 1) * np.log(1 - r2cs / S))

# Criterion 2: optimism in Nagelkerke R2 <= 0.05
delta = 0.05
S2 = r2cs / (r2cs + delta * max_r2cs)
n2 = n_params / ((S2 - 1) * np.log(1 - r2cs / S2))

# Criterion 3: overall risk estimated within +/- 0.05
n3 = (1.96 / 0.05) ** 2 * phi * (1 - phi)

out = pd.DataFrame([
    {"criterion": "1: shrinkage >= 0.90", "required n": int(np.ceil(n1))},
    {"criterion": "2: R2 optimism <= 0.05", "required n": int(np.ceil(n2))},
    {"criterion": "3: overall risk +/- 0.05", "required n": int(np.ceil(n3))},
])
out["available n"] = n_available
out["events available"] = events
out["parameters"] = n_params
out["prevalence"] = round(phi, 4)
out["anticipated R2cs"] = round(r2cs, 4)
out["max R2cs"] = round(max_r2cs, 4)
out.to_csv(RESULTS / "sample_size.csv", index=False)
print(out.to_string(index=False))
print(f"\nRequired n (largest criterion): {out['required n'].max()} episodes; available: {n_available}.")
print("If required > available, an unpenalized model would overfit: penalization (ridge) is needed.")
