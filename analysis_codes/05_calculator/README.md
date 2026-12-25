# Web risk calculator (30-day death after a NICU sepsis evaluation)

`calculator.html` is a single self-contained page: open it in any browser (double-click), no internet or installation needed.

## What the page shows
**Risk at evaluation (bedside model).** Ridge logistic regression for 30-day death from 14 facts known when the evaluation starts: gestational age, birth weight, age at evaluation (restricted cubic splines), sex, intubation, inotropes, central venous line, umbilical arterial line, ECMO, prior NEC, chronic lung disease, congenital heart disease, congenital surgical disease, IVH or shunt. Cross-validated AUROC 0.74, calibration slope 1.02, intercept -0.01 (meets the pre-specified condition for a calculator: slope 0.8-1.2, intercept within +/-0.2). The page shows the risk with the range across 200 bootstrap refits, its place among the 1946 development evaluations, how each input moves the odds against a typical infant, and how the 5% and 10% cut-offs behaved.

**Time to antibiotics (separate panel).** Time to antibiotics is known only after the first dose, so it is not part of the bedside risk. The panel takes the bedside risk and a delay in minutes and shows the estimated 30-day risk if the infant proves to have blood culture-proven sepsis and if the infant has clinical sepsis, with 95% confidence intervals and a curve from 0 to 240 minutes. Model (`03_delay_model.R`; GEE, exchangeable correlation within infant, robust SEs) in the 484 treated episodes of the Aim B extended cohort:

logit P(death) = b0 + b1 logit(bedside risk) + b2 culture-proven + b3 d + b4 d x culture-proven, with d = (minutes - 60) / 30

The bedside risk used to fit it is each episode's cross-fitted risk from the same 14-predictor model. Each 30-minute delay: OR 1.52 (1.10 to 2.09) in culture-proven sepsis, 1.12 (0.92 to 1.36) in clinical sepsis; interaction P = 0.11. Associations only; never a reason to delay antibiotics.

## Files and run order
1. `01_export_model.py`: checks the calibration condition, refits the bedside model on all episodes, checks the plain formula against scikit-learn, runs 200 bootstrap refits, writes `model_params.json`.
2. `03_delay_model.R`: fits the delay model, writes `delay_params.json` (coefficients and robust covariance matrix) and `results/delay_test_cases.json` (R predictions with confidence limits).
3. `02_build_calculator.py`: merges both parameter files into `calculator_template.html` to make `calculator.html`, writes `test_cases.json` and runs `test_calculator.js` (Node.js), which executes the page's own calculation code and compares it with scikit-learn (bedside risk; observed difference 5.0e-7) and with R (delay panel, risk and confidence limits; 2.1e-7). Tolerance 1e-4.

## Limits (also stated on the page)
Single US referral NICU, 2014 to 2018; internal validation only; overall mortality fell over the study years, so absolute risks may run high elsewhere. The delay estimates rest on 15 deaths among 127 culture-proven episodes, and delays beyond about 260 minutes lie outside 99% of the data. Research tool, not for clinical decisions.
