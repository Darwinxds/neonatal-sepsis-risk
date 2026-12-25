# =============================================================================
# 03_delay_model.R
# -----------------------------------------------------------------------------
# Model behind the calculator's "time to antibiotics" panel.
#
# The bedside risk model cannot use time to antibiotics (TTA): it is only known
# after the first dose, and the risk is estimated when the evaluation starts.
# The panel therefore answers a separate question: for an infant with this
# bedside risk, how does the risk of death change with delay, if the infant
# turns out to have culture-proven sepsis, and if the infant turns out to have
# clinical sepsis?
#
# Model (GEE, logit link, exchangeable correlation within infant, robust SEs,
# R geepack), in the Aim B extended cohort (blood culture-proven + clinical
# sepsis with recorded gestational age, 484 episodes):
#
#   logit P(death within 30 days) = b0 + b1 * logit(bedside risk) + b2 * cp
#                                   + b3 * d + b4 * d * cp
#   d  = (TTA - 60) / 30   (30-minute steps, centred at 60 minutes)
#   cp = 1 for blood culture-proven sepsis, 0 for clinical sepsis
#
# Bedside risk = each episode's cross-fitted risk from the 14-predictor ridge
# model without temperature (../03_aimB_tta/results/baseline_risk_oof.csv), the
# same model the calculator shows, so no episode is scored by a model trained
# on it. Study year is not included, so absolute risks average over the study
# period, as the bedside model's do.
#
# These are associations in observational data, not causal effects.
#
# Run:     Rscript 03_delay_model.R
# Outputs: delay_params.json (read by 02_build_calculator.py),
#          results/delay_model_coefficients.csv, results/delay_test_cases.json
# =============================================================================

# ---- 0. Packages: load if installed, otherwise install from CRAN ---------------
need <- function(pkgs) {
  for (p in pkgs) {
    if (!requireNamespace(p, quietly = TRUE)) {
      message("[setup] installing R package '", p, "' from CRAN ...")
      install.packages(p, repos = "https://cloud.r-project.org", quiet = TRUE)
    }
    suppressPackageStartupMessages(library(p, character.only = TRUE))
  }
}
need(c("data.table", "geepack", "jsonlite"))

# ---- 1. Paths ------------------------------------------------------------------
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
here <- if (length(script_arg)) dirname(normalizePath(sub("^--file=", "", script_arg))) else getwd()
project <- dirname(here)
data_path <- file.path(project, "input", "deid-nicu-sepsis-tta.csv")
results <- file.path(here, "results")
dir.create(results, showWarnings = FALSE)
CENTRE <- 60                                                  # minutes

# ---- 2. Data: the Aim B extended cohort ----------------------------------------
nicu <- as.data.table(read.csv(data_path))
nicu[, `:=`(cp = as.integer(sepsis_group == 1 & blood_culture_positive == 1),
            clinical = as.integer(sepsis_group == 3))]
risk <- fread(file.path(here, "..", "03_aimB_tta", "results", "baseline_risk_oof.csv"))
nicu <- merge(nicu, risk, by = "episode_id", all.x = TRUE)
ext <- nicu[(cp == 1 | clinical == 1) & !is.na(gestational_age_at_birth_weeks)]
ext[, d := (time_to_antibiotics - CENTRE) / 30]
setorder(ext, unique_patient_id, episode_id)                  # geepack: an infant's episodes must be consecutive
cat("Cohort:", nrow(ext), "episodes,", uniqueN(ext$unique_patient_id), "infants,",
    sum(ext$overall_mortality_within_30_days), "deaths within 30 days\n")

# ---- 3. Model --------------------------------------------------------------------
fit <- geeglm(overall_mortality_within_30_days ~ logit_risk + cp + d + d:cp,
              id = unique_patient_id, data = ext, family = binomial, corstr = "exchangeable")
b <- coef(fit)
V <- fit$geese$vbeta
dimnames(V) <- list(names(b), names(b))
se <- sqrt(diag(V))
tab <- data.table(term = names(b), estimate = b, se = se, OR = exp(b),
                  low = exp(b - 1.96 * se), high = exp(b + 1.96 * se), p = 2 * pnorm(-abs(b / se)))
fwrite(tab, file.path(results, "delay_model_coefficients.csv"))
print(tab)

# OR per 30 minutes in each group (linear combinations)
or_group <- function(cvec) {
  est <- sum(cvec * b); s <- sqrt(as.numeric(t(cvec) %*% V %*% cvec))
  c(OR = exp(est), low = exp(est - 1.96 * s), high = exp(est + 1.96 * s), p = 2 * pnorm(-abs(est / s)))
}
or_cp <- or_group(c(0, 0, 0, 1, 1))
or_cs <- or_group(c(0, 0, 0, 1, 0))
cat("OR per 30 min, culture-proven:", round(or_cp, 3), "\nOR per 30 min, clinical sepsis:", round(or_cs, 3), "\n")

# ---- 4. Test cases: R predictions the web page must reproduce ---------------------
grid <- CJ(risk = c(0.01, 0.05, 0.2), cp = 0:1, tta = c(15, 60, 120, 240))
X <- cbind(1, qlogis(grid$risk), grid$cp, (grid$tta - CENTRE) / 30, grid$cp * (grid$tta - CENTRE) / 30)
lp <- as.numeric(X %*% b); lps <- sqrt(rowSums((X %*% V) * X))
grid[, `:=`(p = plogis(lp), lo = plogis(lp - 1.96 * lps), hi = plogis(lp + 1.96 * lps))]
write_json(grid, file.path(results, "delay_test_cases.json"), digits = NA)

# ---- 5. Export for the calculator --------------------------------------------------
pct <- function(x, q) as.numeric(quantile(x, q))
out <- list(
  terms = names(b), coef = unname(b), vcov = unname(V), centre_min = CENTRE,
  or_cp = as.list(or_cp), or_cs = as.list(or_cs),
  p_interaction = tab[term == "cp:d"]$p,
  n_episodes = nrow(ext), n_infants = uniqueN(ext$unique_patient_id),
  n_cp = sum(ext$cp), deaths_cp = sum(ext[cp == 1]$overall_mortality_within_30_days),
  n_cs = sum(ext$cp == 0), deaths_cs = sum(ext[cp == 0]$overall_mortality_within_30_days),
  tta_p01 = pct(ext$time_to_antibiotics, 0.01), tta_p99 = pct(ext$time_to_antibiotics, 0.99),
  tta_median = median(ext$time_to_antibiotics),
  tta_q1 = pct(ext$time_to_antibiotics, 0.25), tta_q3 = pct(ext$time_to_antibiotics, 0.75)
)
write_json(out, file.path(here, "delay_params.json"), auto_unbox = TRUE, digits = 8)
cat("written", file.path(here, "delay_params.json"), "\n")
