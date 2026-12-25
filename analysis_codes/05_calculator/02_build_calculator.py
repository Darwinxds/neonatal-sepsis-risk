"""
02_build_calculator.py
======================
Build the self-contained web calculator and test it.

1. Inserts model_params.json (bedside model, from 01_export_model.py) and
   delay_params.json (time-to-antibiotics panel, from 03_delay_model.R, stored
   under the key "delay") into calculator_template.html -> calculator.html
   (one file, works offline in any browser; open it by double-clicking).
2. Writes test_cases.json: 25 development episodes with complete data and the
   scikit-learn predicted risk for each (refitted exactly as in 01_export_model.py).
3. If Node.js is installed, runs test_calculator.js, which executes the page's
   own calculation code (the <script id="core"> block) on those episodes and
   checks it against scikit-learn (tolerance 1e-4; the exported numbers are
   rounded to 6 significant digits), and the time-to-antibiotics panel against
   the R predictions in results/delay_test_cases.json (same tolerance).

Run order: python3 01_export_model.py ; Rscript 03_delay_model.R ;
           python3 02_build_calculator.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "02_aimA_mortality"))
from aimA_utils import BINARY, CONTINUOUS, load_data, make_logistic, np  # noqa: E402

# 1. Build the page
model = json.loads((HERE / "model_params.json").read_text())
model["delay"] = json.loads((HERE / "delay_params.json").read_text())   # time-to-antibiotics panel
model_json = json.dumps(model)
assert "</script" not in model_json
html = (HERE / "calculator_template.html").read_text().replace("__MODEL_JSON__", model_json)
(HERE / "calculator.html").write_text(html)
print(f"calculator.html written ({len(html) / 1024:.0f} KB)")

# 2. Reference predictions from scikit-learn
d = load_data()
CONT = [c for c in CONTINUOUS if c != "temp_max"]
PRED = CONT + BINARY
X, y, g = d[PRED].values, d["y_30d"].values, d["infant"].values
search = make_logistic(1, n_continuous=len(CONT))
search.fit(X, y, groups=g)
rows = np.where(~np.isnan(X).any(axis=1))[0]
pick = np.random.default_rng(7).choice(rows, 25, replace=False)
cases = [{"inputs": dict(zip(PRED, map(float, X[i]))), "sklearn_risk": float(search.predict_proba(X[i:i + 1])[0, 1])}
         for i in pick]
(HERE / "test_cases.json").write_text(json.dumps(cases))

# 3. Run the JavaScript test
node = shutil.which("node")
if node:
    out = subprocess.run([node, str(HERE / "test_calculator.js")], capture_output=True, text=True)
    print(out.stdout.strip() or out.stderr.strip())
    if out.returncode != 0:
        sys.exit("JavaScript test FAILED")
else:
    print("Node.js not found: JavaScript test skipped (open calculator.html in a browser instead)")
