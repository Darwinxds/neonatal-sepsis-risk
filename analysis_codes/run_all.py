"""Run every script of this folder in order:  python run_all.py
Each script finds its data from its own location, so nothing needs editing."""
import os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
STEPS = """
01_reproduction/01_reproduce_schmatz_tables.py
01_reproduction/02_geepack_models.R
02_aimA_mortality/01_sample_size.py
02_aimA_mortality/02_cross_validation.py
02_aimA_mortality/03_internal_external_by_year.py
02_aimA_mortality/04_final_models.py
02_aimA_mortality/07_sensitivity_analyses.py
02_aimA_mortality/09_model_benchmark.py
02_aimA_mortality/06_summary_report.py
03_aimB_tta/01_baseline_risk.py
03_aimB_tta/02_tta_models.R
03_aimB_tta/03_inotrope_free_days.py
03_aimB_tta/05_summary_report.py
03_aimB_tta/06_sex_analysis.R
03_aimB_tta/07_risk_vs_tta.R
02_aimA_mortality/11_risk_groups.py
04_aimC_bacteraemia/01_aimC_models.py
04_aimC_bacteraemia/03_summary_report.py
05_calculator/00_reduced_model_validation.py
05_calculator/01_export_model.py
05_calculator/03_delay_model.R
05_calculator/02_build_calculator.py
""".split()
rscript = shutil.which("Rscript")
for step in STEPS:
    path = HERE / step
    if step.endswith(".R") and not rscript:
        sys.exit("Rscript not found: install R and add it to PATH")
    t = time.time(); print("==>", step, flush=True)
    subprocess.run([rscript if step.endswith(".R") else sys.executable, str(path)], cwd=path.parent, check=True,
                   env={**os.environ, "PYTHONUTF8": "1"})   # UTF-8 files on Windows too
    print(f"    done in {time.time() - t:.0f} s", flush=True)
