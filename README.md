# Bedside prediction of 30-day mortality and antibiotic timing in neonatal sepsis evaluations

Analysis code, result tables and web calculator for the manuscript "Bedside prediction of 30-day mortality and antibiotic timing in neonatal sepsis evaluations: a calibrated open calculator and cohort analysis".

The study uses the public Neonatal Sepsis Registry from the Children's Hospital of Philadelphia (1946 sepsis evaluations in 986 infants, September 2014 to February 2018).

> **Research use only.** The model was validated only within the registry of one US referral NICU. The calculator is not for clinical decisions, and it must never be used as a reason to delay antibiotics.

## Calculator

**Open it online: https://darwinxds.github.io/neonatal-sepsis-risk/**

To use it offline, download [`analysis_codes/05_calculator/calculator.html`](analysis_codes/05_calculator/calculator.html) and open it in any browser. No installation is needed. Entered values are neither sent nor saved. The model and its limits are described in the [calculator README](analysis_codes/05_calculator/README.md).

## Contents

| Folder | Contents |
|---|---|
| `analysis_codes/01_reproduction` | Reproduction of the published tables of the original study |
| `analysis_codes/02_aimA_mortality` | 30-day mortality models: ridge logistic regression, XGBoost, comparators, validation and sensitivity analyses |
| `analysis_codes/03_aimB_tta` | Time to antibiotics and mortality (generalized estimating equations) |
| `analysis_codes/04_aimC_bacteraemia` | Models for culture-proven bacteraemia |
| `analysis_codes/05_calculator` | Calculator, its parameters and its tests |

The `results/` folders hold the tables reported in the manuscript. Running the code overwrites them.

## Run the analysis

Requirements: Python 3.13, R 4.3 or later (`Rscript` on PATH) and Node.js (for the calculator test). A separate virtual environment is recommended, because the package versions are fixed.

```
python -m venv venv
venv\Scripts\activate          # Windows; on Linux or macOS: source venv/bin/activate
cd analysis_codes
pip install -r requirements.txt
python run_all.py
```

The run takes about 2.5 hours on 2 CPU cores.

## Reproducibility

Random seeds are fixed. In a rerun on Windows, logistic regression and the calculator gave the same results as the reported Linux run. XGBoost results differed slightly between the two systems (AUROC 0.765 on both).

## Data

`deid-nicu-sepsis-tta.csv` is an unmodified copy of the dataset released by Ostapenko under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite the original sources when you use it:

- Ostapenko S. Neonatal Sepsis Registry: Time to Antibiotic Dataset. Mendeley Data, V1, 2019. https://doi.org/10.17632/5vdz5cftz7.1
- Ostapenko S, Schmatz M, Srinivasan L, et al. Neonatal sepsis registry: time to antibiotic dataset. Data Brief. 2019;27:104788. https://doi.org/10.1016/j.dib.2019.104788
- Schmatz M, Srinivasan L, Grundmeier RW, et al. Surviving sepsis in a referral neonatal intensive care unit. J Pediatr. 2020;217:59-65.e1. https://doi.org/10.1016/j.jpeds.2019.08.023

## Licence

The code is released under the MIT Licence (see `LICENSE`). The dataset keeps its own CC BY 4.0 licence. The fonts embedded in the calculator are under the SIL Open Font License (`analysis_codes/05_calculator/FONT_LICENSES.txt`).

## Authors

Rahul Ojha, Mugdha Srivastava, Afzal Azim, Boddapati Kalyani Bhardwaj, Prabhaker Yadav and Shishir K. Gupta. Affiliations are in `CITATION.cff`.

## Contact

Shishir K. Gupta, Centre of Biomedical Research, Lucknow, India (shishir.gupta@cbmr.res.in)
