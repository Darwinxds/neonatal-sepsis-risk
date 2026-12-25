# =============================================================================
# 02_tta_models.R
# -----------------------------------------------------------------------------
# Aim B: time to antibiotics (TTA) and death, re-examined. All models are GEE
# (logit link, exchangeable correlation within infant, robust SEs) fitted with
# R geepack, which reproduced the published Stata estimates exactly.
#
#   B2  Culture-proven cohort (128 episodes): is the TTA effect linear, or does
#       it bend? TTA as a restricted cubic spline (3 knots at the 10th, 50th and
#       90th percentiles) + gestational age, sex, congenital surgical disease
#       (the published Table IV covariates). Wald test for non-linearity.
#   B3  Extended cohort (culture-proven + clinical sepsis, 489 episodes): does
#       the association hold? Linear TTA adjusted for infant factors,
#       comorbidities, study year and severity at evaluation (protocol set);
#       a reduced set (protocol fallback) is fitted alongside. Interaction
#       TTA x culture-proven gives the effect in each group.
#   B4  Extended cohort: is the effect of delay larger in high-risk infants?
#       Adds the cross-fitted baseline risk (01_baseline_risk.py, logit scale)
#       and its interaction with TTA; OR per 30 min at the median risk of each
#       risk tertile.
# Primary outcome 30-day death; 14-day death secondary.
#
# These are associations in observational data, not causal effects. Sicker
# infants tend to receive antibiotics faster (confounding by indication), which
# biases toward finding no harm from delay.
#
# Run:  Rscript 02_tta_models.R            (after 01_baseline_risk.py)
# Outputs (results/): b2_*.csv, b3_*.csv, b4_*.csv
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
need(c("data.table", "geepack"))

# ---- 1. Paths ------------------------------------------------------------------
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
here <- if (length(script_arg)) dirname(normalizePath(sub("^--file=", "", script_arg))) else getwd()
project <- dirname(here)
data_path <- file.path(project, "input", "deid-nicu-sepsis-tta.csv")
results <- file.path(here, "results")
dir.create(results, showWarnings = FALSE)

# ---- 2. Data -----------------------------------------------------------------------
nicu <- as.data.table(read.csv(data_path))
nicu[, `:=`(tta30 = time_to_antibiotics / 30, female = 1 - sex,
            cp = as.integer(sepsis_group == 1 & blood_culture_positive == 1),
            clinical = as.integer(sepsis_group == 3),
            year = factor(period))]
risk <- fread(file.path(results, "baseline_risk_oof.csv"))
nicu <- merge(nicu, risk, by = "episode_id", all.x = TRUE)
setorder(nicu, unique_patient_id, episode_id)          # geepack: an infant's episodes must be consecutive

OUT <- c("30d" = "overall_mortality_within_30_days", "14d" = "overall_mortality_within_14_days")

# GEE helper: returns the model and a tidy coefficient table (OR scale)
fit_gee <- function(formula, data) {
  m <- geeglm(formula, id = unique_patient_id, data = data, family = binomial, corstr = "exchangeable")
  s <- as.data.table(summary(m)$coefficients, keep.rownames = "term")
  setnames(s, c("term", "est", "se", "wald", "p"))
  s[, `:=`(OR = exp(est), low = exp(est - 1.96 * se), high = exp(est + 1.96 * se))]
  list(model = m, coef = s)
}

# Restricted cubic spline basis (Harrell), 3 knots -> linear term + 1 non-linear term
rcs3 <- function(x, knots) {
  t <- knots; k <- 3
  pos3 <- function(u) pmax(u, 0)^3
  nl <- (pos3(x - t[1]) - pos3(x - t[2]) * (t[3] - t[1]) / (t[3] - t[2]) +
           pos3(x - t[3]) * (t[2] - t[1]) / (t[3] - t[2])) / (t[3] - t[1])^2
  cbind(lin = x, nl = nl)
}

# =============================================================================
# B2. Spline for TTA in the culture-proven cohort
# =============================================================================
cp <- nicu[cp == 1 & !is.na(gestational_age_at_birth_weeks)]
knots <- as.numeric(quantile(cp$time_to_antibiotics, c(0.10, 0.50, 0.90)))
B <- rcs3(cp$time_to_antibiotics, knots)
cp[, `:=`(tta_lin = B[, "lin"] / 30, tta_nl = B[, "nl"])]   # linear part per 30 min, like the paper

b2_tests <- list(); b2_curves <- list()
grid_min <- seq(5, 240, by = 1)
for (o in names(OUT)) {
  f <- as.formula(paste(OUT[[o]], "~ tta_lin + tta_nl + gestational_age_at_birth_weeks + female + comorbidity_surgical"))
  fit <- fit_gee(f, cp)
  V <- fit$model$geese$vbeta
  b <- coef(fit$model)
  ix <- match(c("tta_lin", "tta_nl"), names(b))
  # Wald tests: non-linearity (1 df) and any TTA effect (2 df)
  w_nl <- (b[ix[2]]^2) / V[ix[2], ix[2]]
  w_all <- as.numeric(t(b[ix]) %*% solve(V[ix, ix]) %*% b[ix])
  b2_tests[[o]] <- data.table(outcome = o, episodes = nrow(cp), deaths = sum(cp[[OUT[[o]]]]),
                              knots_min = paste(round(knots), collapse = ", "),
                              p_nonlinear = pchisq(w_nl, 1, lower.tail = FALSE),
                              p_overall_tta = pchisq(w_all, 2, lower.tail = FALSE))
  # Curves for a standard infant (male, 31 weeks, no surgical disease, as in the paper's figure):
  # predicted probability, and OR versus a reference TTA of 60 minutes
  Bg <- rcs3(grid_min, knots); Br <- rcs3(60, knots)
  Xg <- cbind(1, Bg[, "lin"] / 30, Bg[, "nl"], 31, 0, 0)
  eta <- as.vector(Xg %*% b); se <- sqrt(rowSums((Xg %*% V) * Xg))
  D <- cbind(Bg[, "lin"] / 30 - Br[1, "lin"] / 30, Bg[, "nl"] - Br[1, "nl"])   # contrast vs 60 min
  lor <- as.vector(D %*% b[ix]); lse <- sqrt(rowSums((D %*% V[ix, ix]) * D))
  b2_curves[[o]] <- data.table(outcome = o, tta_min = grid_min,
                               prob = plogis(eta), prob_low = plogis(eta - 1.96 * se), prob_high = plogis(eta + 1.96 * se),
                               OR_vs_60 = exp(lor), OR_low = exp(lor - 1.96 * lse), OR_high = exp(lor + 1.96 * lse))
}
fwrite(rbindlist(b2_tests), file.path(results, "b2_spline_tests.csv"))
fwrite(rbindlist(b2_curves), file.path(results, "b2_spline_curves.csv"))

# =============================================================================
# B3. Extended cohort: culture-proven + clinical sepsis
# =============================================================================
ext <- nicu[(cp == 1 | clinical == 1) & !is.na(gestational_age_at_birth_weeks)]
FULL <- "tta30 + gestational_age_at_birth_weeks + female + comorbidity_necrotizing_enterocolitis + comorbidity_chronic_lung_disease + comorbidity_cardiac + comorbidity_surgical + comorbidity_ivh_or_shunt + year + intubated_at_time_of_sepsis_evaluation + inotrope_at_time_of_sepsis_eval + ecmo + central_venous_line"
REDUCED <- "tta30 + gestational_age_at_birth_weeks + female + intubated_at_time_of_sepsis_evaluation + inotrope_at_time_of_sepsis_eval + year"

b3_coef <- list(); b3_tta <- list()
for (o in names(OUT)) {
  for (adj in c("full", "reduced")) {
    rhs <- if (adj == "full") FULL else REDUCED
    # (a) overall association
    fit <- fit_gee(as.formula(paste(OUT[[o]], "~", rhs)), ext)
    fit$coef[, `:=`(outcome = o, adjustment = adj, model = "overall")]
    b3_coef[[length(b3_coef) + 1]] <- fit$coef
    # Stability flag (protocol: fall back to the reduced set if estimates are unstable)
    unstable <- any(fit$coef$se > 5, na.rm = TRUE) || any(abs(fit$coef$est) > 10, na.rm = TRUE)
    r <- fit$coef[term == "tta30"]
    b3_tta[[length(b3_tta) + 1]] <- data.table(outcome = o, adjustment = adj, group = "All (extended cohort)",
      episodes = nrow(ext), deaths = sum(ext[[OUT[[o]]]]), OR = r$OR, low = r$low, high = r$high, p = r$p,
      unstable = unstable)
    # (b) effect in culture-proven vs clinical sepsis: interaction TTA x cp
    fi <- fit_gee(as.formula(paste(OUT[[o]], "~", rhs, "+ cp + tta30:cp")), ext)
    b <- coef(fi$model); V <- fi$model$geese$vbeta
    i1 <- match("tta30", names(b)); i2 <- match("tta30:cp", names(b))
    for (grp in c("Clinical sepsis", "Culture-proven")) {
      cvec <- numeric(length(b)); cvec[i1] <- 1; if (grp == "Culture-proven") cvec[i2] <- 1
      est <- sum(cvec * b); se <- sqrt(as.numeric(t(cvec) %*% V %*% cvec))
      sub <- ext[cp == as.integer(grp == "Culture-proven")]
      b3_tta[[length(b3_tta) + 1]] <- data.table(outcome = o, adjustment = adj, group = grp,
        episodes = nrow(sub), deaths = sum(sub[[OUT[[o]]]]), OR = exp(est), low = exp(est - 1.96 * se),
        high = exp(est + 1.96 * se), p = 2 * pnorm(-abs(est / se)), unstable = NA,
        p_interaction = fi$coef[term == "tta30:cp"]$p)
    }
  }
}
fwrite(rbindlist(b3_coef, fill = TRUE), file.path(results, "b3_all_coefficients.csv"))
fwrite(rbindlist(b3_tta, fill = TRUE), file.path(results, "b3_tta_summary.csv"))

# =============================================================================
# B4. Does delay matter more for high-risk infants?
# =============================================================================
ext[, risk_tertile := cut(risk, quantile(risk, c(0, 1/3, 2/3, 1)), include.lowest = TRUE,
                          labels = c("Low", "Middle", "High"))]
b4 <- list(); b4_int <- list()
for (o in names(OUT)) {
  fi <- fit_gee(as.formula(paste(OUT[[o]], "~ tta30 * logit_risk + cp + year")), ext)
  b <- coef(fi$model); V <- fi$model$geese$vbeta
  i1 <- match("tta30", names(b)); i2 <- match("tta30:logit_risk", names(b))
  b4_int[[o]] <- data.table(outcome = o, p_interaction = fi$coef[term == "tta30:logit_risk"]$p,
                            interaction_OR = fi$coef[term == "tta30:logit_risk"]$OR)
  for (tt in levels(ext$risk_tertile)) {
    sub <- ext[risk_tertile == tt]
    L <- median(sub$logit_risk)                                      # evaluate at the tertile's median risk
    cvec <- numeric(length(b)); cvec[i1] <- 1; cvec[i2] <- L
    est <- sum(cvec * b); se <- sqrt(as.numeric(t(cvec) %*% V %*% cvec))
    b4[[length(b4) + 1]] <- data.table(outcome = o, tertile = tt, episodes = nrow(sub),
      deaths = sum(sub[[OUT[[o]]]]), median_risk = plogis(L), risk_range = paste(round(range(sub$risk), 3), collapse = "-"),
      median_tta = median(sub$time_to_antibiotics),
      OR_per30 = exp(est), low = exp(est - 1.96 * se), high = exp(est + 1.96 * se))
  }
}
fwrite(rbindlist(b4), file.path(results, "b4_by_risk_tertile.csv"))
fwrite(rbindlist(b4_int), file.path(results, "b4_interaction.csv"))

# Extended cohort description by culture status (for the paper's Table 4 footnote)
desc <- ext[, .(episodes = .N, infants = uniqueN(unique_patient_id), deaths_30d = sum(overall_mortality_within_30_days),
                deaths_14d = sum(overall_mortality_within_14_days), median_tta = median(time_to_antibiotics),
                q1_tta = quantile(time_to_antibiotics, .25), q3_tta = quantile(time_to_antibiotics, .75)),
            by = .(group = ifelse(cp == 1, "Culture-proven", "Clinical sepsis"))]
fwrite(desc, file.path(results, "b3_cohort_description.csv"))
cat("Aim B models done; results in", results, "\n")
print(rbindlist(b2_tests)); print(rbindlist(b3_tta, fill = TRUE)); print(rbindlist(b4)); print(rbindlist(b4_int))
