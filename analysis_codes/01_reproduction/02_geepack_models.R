# =============================================================================
# 02_geepack_models.R
# -----------------------------------------------------------------------------
# Refit the Table IV mortality models of Schmatz et al. (J Pediatr 2020) with
# R geepack, the package used in the authors' own script (tta-sepsis-paper.R),
# and export coefficients and predicted-probability curves for plotting.
#
# geepack reproduces the published Stata estimates exactly, including the
# 30-day model, where Python GEE implementations differ slightly because the
# within-infant correlation is negative.
#
# How to run (from any folder):
#   Rscript 02_geepack_models.R                  # default data path
#   Rscript 02_geepack_models.R <path/to/csv>    # custom data path
#
# Default data path: analysis_codes/input/deid-nicu-sepsis-tta.csv,
# where <project> is two folders above this script.
# Outputs: results/geepack_coefficients.csv, results/geepack_predicted_mortality.csv
# =============================================================================

# ---- 0. Packages: load if installed, otherwise install from CRAN and load ----
need <- function(pkgs) {
  for (p in pkgs) {
    if (!requireNamespace(p, quietly = TRUE)) {
      message("[setup] installing R package '", p, "' from CRAN ...")
      install.packages(p, repos = "https://cloud.r-project.org", quiet = TRUE)
    }
    suppressPackageStartupMessages(library(p, character.only = TRUE))
  }
}
need(c("data.table", "geepack"))

# ---- 1. Paths -----------------------------------------------------------------
# Folder of this script (works with Rscript); falls back to the working directory
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
here <- if (length(script_arg)) dirname(normalizePath(sub("^--file=", "", script_arg))) else getwd()
project <- dirname(here)
args <- commandArgs(trailingOnly = TRUE)
data_path <- if (length(args) >= 1) args[1] else
  file.path(project, "input", "deid-nicu-sepsis-tta.csv")
results <- file.path(here, "results")
dir.create(results, showWarnings = FALSE)

# ---- 2. Data --------------------------------------------------------------------
nicu <- as.data.table(read.csv(data_path))
nicu[, tta30 := time_to_antibiotics / 30]   # exposure per 30 minutes, as in the paper
nicu[, female := 1 - sex]                    # dataset codes 1 = male; the paper reports female
# Culture-proven sepsis cohort (blood_culture_positive is 1 only within sepsis_group 1);
# complete cases for gestational age, as in the paper (127 of 128 episodes)
cp <- nicu[blood_culture_positive == 1 & !is.na(gestational_age_at_birth_weeks)]
# geepack needs all episodes of an infant in consecutive rows: sort by infant
setorder(cp, unique_patient_id, episode_id)

# ---- 3. Models (covariates as listed in published Table IV) ------------------
models <- list(
  "7-Day mortality"  = overall_mortality_within_7_days  ~ tta30 + gestational_age_at_birth_weeks + female,
  "14-Day mortality" = overall_mortality_within_14_days ~ tta30 + gestational_age_at_birth_weeks + female + comorbidity_surgical,
  "30-Day mortality" = overall_mortality_within_30_days ~ tta30 + gestational_age_at_birth_weeks + female + comorbidity_surgical)

coefs <- list(); preds <- list()
for (nm in names(models)) {
  # GEE: logistic link, exchangeable correlation within infant, robust SEs (geepack default)
  m <- geeglm(models[[nm]], id = as.factor(unique_patient_id), corstr = "exchangeable",
              family = "binomial", data = cp)
  s <- as.data.table(summary(m)$coefficients, keep.rownames = "term")
  s[, outcome := nm]
  coefs[[nm]] <- s

  # Predicted probability over 1-240 minutes for a standard infant:
  # male, born at 31 weeks, no congenital surgical disease (the authors' choice)
  grid <- data.table(tta30 = seq(1, 240, 1) / 30, gestational_age_at_birth_weeks = 31,
                     female = 0, comorbidity_surgical = 0)
  X <- model.matrix(delete.response(terms(m)), grid)
  eta <- as.vector(X %*% coef(m))                         # linear predictor
  se <- sqrt(rowSums((X %*% m$geese$vbeta) * X))          # robust SE of the linear predictor
  preds[[nm]] <- data.table(outcome = nm, tta_min = grid$tta30 * 30, fit = plogis(eta),
                            lwr = plogis(eta - 1.96 * se), upr = plogis(eta + 1.96 * se))
}

# ---- 4. Save ---------------------------------------------------------------------
fwrite(rbindlist(coefs), file.path(results, "geepack_coefficients.csv"))
fwrite(rbindlist(preds), file.path(results, "geepack_predicted_mortality.csv"))
cat("geepack models done; results written to", results, "\n")
