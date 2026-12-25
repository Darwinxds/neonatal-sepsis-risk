# =============================================================================
# 06_sex_analysis.R
# -----------------------------------------------------------------------------
# Post hoc (not in the protocol): does infant sex confound or modify the link
# between time to antibiotics (TTA) and death?
#
#   1. Description: sex distribution, TTA and 30-day death by sex, in the full,
#      culture-proven and extended cohorts.
#   2. Confounding: a confounder must be linked to both the exposure (TTA) and
#      the outcome (death). We test both links, and compare the TTA odds ratio
#      with and without sex in the models (change in estimate).
#   3. Effect modification: TTA x female interaction, giving the OR per
#      30-minute delay separately in male and female infants:
#        (a) culture-proven cohort, published covariates (gestational age,
#            congenital surgical disease);
#        (b) clinical sepsis episodes, full B3 adjustment;
#        (c) extended cohort, full B3 adjustment + culture status.
#      Culture-proven episodes with the full B3 adjustment were tried and
#      dropped: 15 deaths against about 15 covariates separate completely
#      (fitted probabilities of 0 or 1) and give meaningless odds ratios.
#
# All models: GEE, logit link, exchangeable correlation within infant, robust
# SEs (R geepack), as in 02_tta_models.R. Associations only.
#
# Run:     Rscript 06_sex_analysis.R          (after 02_tta_models.R)
# Outputs: results/sex_description.csv, results/sex_confounding.csv,
#          results/sex_interaction.csv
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

# ---- 1. Paths and data (same definitions as 02_tta_models.R) -------------------
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
here <- if (length(script_arg)) dirname(normalizePath(sub("^--file=", "", script_arg))) else getwd()
project <- dirname(here)
results <- file.path(here, "results")
nicu <- as.data.table(read.csv(file.path(project, "input", "deid-nicu-sepsis-tta.csv")))
nicu[, `:=`(tta30 = time_to_antibiotics / 30, female = 1 - sex,
            cp = as.integer(sepsis_group == 1 & blood_culture_positive == 1),
            clinical = as.integer(sepsis_group == 3), year = factor(period),
            died30 = overall_mortality_within_30_days)]
setorder(nicu, unique_patient_id, episode_id)          # geepack: an infant's episodes must be consecutive
cpc <- nicu[cp == 1 & !is.na(gestational_age_at_birth_weeks)]
ext <- nicu[(cp == 1 | clinical == 1) & !is.na(gestational_age_at_birth_weeks)]

gee <- function(f, d) geeglm(f, id = unique_patient_id, data = d, family = binomial, corstr = "exchangeable")
or_of <- function(m, cvec) {                            # OR for a linear combination of coefficients
  b <- coef(m); V <- m$geese$vbeta
  v <- numeric(length(b)); names(v) <- names(b); v[names(cvec)] <- cvec
  est <- sum(v * b); se <- sqrt(as.numeric(t(v) %*% V %*% v))
  c(OR = exp(est), low = exp(est - 1.96 * se), high = exp(est + 1.96 * se), p = 2 * pnorm(-abs(est / se)))
}
pval <- function(m, term) { s <- summary(m)$coefficients; s[term, "Pr(>|W|)"] }

# ---- 2. Description ------------------------------------------------------------------
desc <- rbindlist(lapply(list(Full = nicu, `Culture-proven` = cpc, Extended = ext), function(d)
  d[, .(episodes = .N, infants = uniqueN(unique_patient_id), deaths_30d = sum(died30),
        mortality_pct = round(100 * mean(died30), 1), median_tta = as.numeric(median(time_to_antibiotics)),
        q1_tta = quantile(time_to_antibiotics, .25), q3_tta = quantile(time_to_antibiotics, .75)),
    by = .(sex = ifelse(female == 1, "female", "male"))]), idcol = "cohort")
fwrite(desc, file.path(results, "sex_description.csv"))
print(desc)

# ---- 3. Confounding: is sex linked to TTA, and to death? ---------------------------
conf <- list()
for (nm in c("Full", "Culture-proven", "Extended")) {
  d <- list(Full = nicu, `Culture-proven` = cpc, Extended = ext)[[nm]]
  # sex -> TTA: Gaussian GEE on log(TTA) (TTA is right-skewed), exchangeable within infant
  m_tta <- geeglm(log(time_to_antibiotics) ~ female, id = unique_patient_id, data = d,
                  family = gaussian, corstr = "exchangeable")
  r_tta <- exp(coef(m_tta)["female"])
  # sex -> death
  m_d <- gee(died30 ~ female, d)
  o_d <- or_of(m_d, c(female = 1))
  conf[[nm]] <- data.table(cohort = nm,
    tta_ratio_female_vs_male = r_tta, p_sex_tta = pval(m_tta, "female"),
    OR_death_female = o_d[["OR"]], low = o_d[["low"]], high = o_d[["high"]], p_sex_death = o_d[["p"]])
}
# change in the TTA estimate when sex is removed from the published culture-proven model
with_sex <- or_of(gee(died30 ~ tta30 + gestational_age_at_birth_weeks + female + comorbidity_surgical, cpc), c(tta30 = 1))
no_sex   <- or_of(gee(died30 ~ tta30 + gestational_age_at_birth_weeks + comorbidity_surgical, cpc), c(tta30 = 1))
conf <- rbindlist(conf)
conf[, `:=`(TTA_OR_with_sex = NA_real_, TTA_OR_without_sex = NA_real_)]
conf[cohort == "Culture-proven", `:=`(TTA_OR_with_sex = with_sex[["OR"]], TTA_OR_without_sex = no_sex[["OR"]])]
fwrite(conf, file.path(results, "sex_confounding.csv"))
print(conf)

# ---- 4. Effect modification: TTA x female --------------------------------------------
FULL <- "gestational_age_at_birth_weeks + comorbidity_necrotizing_enterocolitis + comorbidity_chronic_lung_disease + comorbidity_cardiac + comorbidity_surgical + comorbidity_ivh_or_shunt + year + intubated_at_time_of_sepsis_evaluation + inotrope_at_time_of_sepsis_eval + ecmo + central_venous_line"
fits <- list(
  `Culture-proven, published covariates` =
    list(d = cpc, f = died30 ~ tta30 * female + gestational_age_at_birth_weeks + comorbidity_surgical),
  `Extended: clinical sepsis, full adjustment` =
    list(d = ext[cp == 0], f = as.formula(paste("died30 ~ tta30 * female +", FULL))),
  `Extended: both groups, full adjustment + culture status` =
    list(d = ext, f = as.formula(paste("died30 ~ tta30 * female + cp + tta30:cp +", FULL)))
)
inter <- list()
for (nm in names(fits)) {
  d <- fits[[nm]]$d
  m <- tryCatch(gee(fits[[nm]]$f, d), error = function(e) NULL)
  if (is.null(m)) { cat("Model failed:", nm, "\n"); next }
  for (s in c("male", "female")) {
    cv <- c(tta30 = 1); if (s == "female") cv <- c(cv, `tta30:female` = 1)
    o <- or_of(m, cv); sub <- d[female == as.integer(s == "female")]
    inter[[length(inter) + 1]] <- data.table(analysis = nm, sex = s, episodes = nrow(sub),
      deaths = sum(sub$died30), OR_per_30min = o[["OR"]], low = o[["low"]], high = o[["high"]],
      p_interaction = pval(m, "tta30:female"))
  }
}
inter <- rbindlist(inter)
fwrite(inter, file.path(results, "sex_interaction.csv"))
print(inter)
