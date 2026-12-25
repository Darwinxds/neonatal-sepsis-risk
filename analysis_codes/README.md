# Analysis code (including the web calculator)

Input: `input/deid-nicu-sepsis-tta.csv` (public, de-identified CHOP dataset, Mendeley Data doi:10.17632/5vdz5cftz7.1).

## Run
```
pip install -r requirements.txt
python run_all.py
```
Also needed: R 4.3 with `geepack` and `data.table` (installed automatically if missing), and Node.js for the calculator test.
Tested with Python 3.13 and R 4.3.3. Run time about 2.5 hours on 2 CPU cores.

## Running on Windows
In PowerShell, `cd` to this folder and run the two commands above. `python` and `Rscript` must be on PATH (`Rscript --version` should answer).
To check only the calculator (about 2 minutes) once the earlier results exist, run `05_calculator/01_export_model.py`, `03_delay_model.R`, `02_build_calculator.py` in that order.

## Order
```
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
```
Results are written to a `results/` folder next to each script. The calculator is `05_calculator/calculator.html` (opens in any browser, offline).

The TabPFN comparison is skipped unless its weights are placed in `input/external_models/` (they were not used for the paper).
