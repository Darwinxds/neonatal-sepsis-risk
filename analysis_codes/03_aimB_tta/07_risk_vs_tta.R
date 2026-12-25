# =============================================================================
# 07_risk_vs_tta.R   (post hoc, added 1 December 2026)
# -----------------------------------------------------------------------------
# Were sicker infants given antibiotics faster?
#
# The Discussion argues that confounding by indication (sicker infants treated
# faster) would bias the delay association towards the null. Kumar et al.
# (J Perinatol 2026) found no relation between a pre-evaluation risk score and
# time to antibiotics (TTA). This script asks the same question in our treated
# cohort (culture-proven + clinical sepsis, gestational age known; 484 episodes),
# using three markers of how ill an infant looked when the evaluation began:
#   1. the cross-fitted baseline risk of 30-day death (01_baseline_risk.py),
#   2. intubation at evaluation,
#   3. inotrope infusion at evaluation.
#
# Measures
#   a) Spearman correlation between baseline risk and TTA, overall and by
#      culture status; 95% CI from a bootstrap that resamples infants
#      (2000 draws, seed 2026), because infants contribute several episodes.
#   b) Median (IQR) TTA by baseline-risk tertile, culture status, 30-day death,
#      intubation and inotropes; and by process markers (central venous line,
#      umbilical arterial line, STAT order priority), plus whole-registry context.
#   c) GEE (gaussian, log TTA, exchangeable correlation within infant, robust
#      SEs): percentage change in TTA per doubling of baseline risk, and for
#      intubated or inotrope-treated infants. A negative value means faster
#      treatment of sicker infants.
#
# Run:     Rscript 07_risk_vs_tta.R        (after 01_baseline_risk.py)
# Runtime: under 1 minute.
# Outputs (results/): risk_vs_tta_correlation.csv, risk_vs_tta_medians.csv,
#                     risk_vs_tta_gee.csv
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

# ---- 2. Data: same treated cohort as B3/B4 in 02_tta_models.R --------------------
nicu <- as.data.table(read.csv(data_path))
nicu[, `:=`(cp = as.integer(sepsis_group == 1 & blood_culture_positive == 1),
            clinical = as.integer(sepsis_group == 3))]
risk <- fread(file.path(results, "baseline_risk_oof.csv"))
nicu <- merge(nicu, risk, by = "episode_id", all.x = TRUE)
ext <- nicu[(cp == 1 | clinical == 1) & !is.na(gestational_age_at_birth_weeks)]
setorder(ext, unique_patient_id, episode_id)   # geepack: an infant's episodes must be consecutive
ext[, `:=`(group = ifelse(cp == 1, "Culture-proven", "Clinical sepsis"),
           log_tta = log(time_to_antibiotics),
           log2_risk = log2(risk),
           died30 = overall_mortality_within_30_days)]
cat(sprintf("Treated cohort: %d episodes, %d infants\n", nrow(ext), uniqueN(ext$unique_patient_id)))

# ---- 3. Spearman correlation with an infant-level bootstrap ------------------------
boot_spearman <- function(dt, B = 2000, seed = 2026) {
  set.seed(seed)
  ids <- unique(dt$unique_patient_id)
  rows <- split(seq_len(nrow(dt)), dt$unique_patient_id)
  est <- cor(dt$risk, dt$time_to_antibiotics, method = "spearman")
  draws <- replicate(B, {
    pick <- sample(as.character(ids), length(ids), replace = TRUE)
    idx <- unlist(rows[pick], use.names = FALSE)
    cor(dt$risk[idx], dt$time_to_antibiotics[idx], method = "spearman")
  })
  data.table(episodes = nrow(dt), infants = length(ids), rho = est,
             low = quantile(draws, 0.025), high = quantile(draws, 0.975),
             p_spearman = suppressWarnings(cor.test(dt$risk, dt$time_to_antibiotics,
                                                    method = "spearman", exact = FALSE)$p.value))
}
corr <- rbind(
  cbind(subset = "All treated episodes", boot_spearman(ext)),
  cbind(subset = "Culture-proven", boot_spearman(ext[cp == 1])),
  cbind(subset = "Clinical sepsis", boot_spearman(ext[clinical == 1])))
fwrite(corr, file.path(results, "risk_vs_tta_correlation.csv"))

# ---- 4. Median (IQR) TTA by marker ------------------------------------------------
cuts <- quantile(ext$risk, c(1 / 3, 2 / 3))
ext[, tertile := factor(fifelse(risk <= cuts[1], "Low", fifelse(risk <= cuts[2], "Middle", "High")),
                        levels = c("Low", "Middle", "High"))]
summ <- function(dt, by, label) {
  dt[, .(episodes = .N,
         median_tta = as.numeric(median(time_to_antibiotics)),
         q1 = as.numeric(quantile(time_to_antibiotics, 0.25)),
         q3 = as.numeric(quantile(time_to_antibiotics, 0.75))), by = by][
    , `:=`(marker = label, level = as.character(get(by)))][, c("marker", "level", "episodes", "median_tta", "q1", "q3"), with = FALSE]
}
meds <- rbind(
  summ(ext, "tertile", "Baseline-risk tertile"),
  summ(ext, "group", "Culture status"),
  summ(ext[, died := fifelse(died30 == 1, "Died by 30 days", "Survived")], "died", "30-day outcome"),
  summ(ext[, intub := fifelse(intubated_at_time_of_sepsis_evaluation == 1, "Intubated", "Not intubated")], "intub", "Intubation at evaluation"),
  summ(ext[, ino := fifelse(inotrope_at_time_of_sepsis_eval == 1, "On inotropes", "No inotropes")], "ino", "Inotropes at evaluation"),
  # Process markers (added 1 December 2026): a line already in place removes the need for new
  # IV access, and a STAT order is the hospital's top-priority medication order.
  summ(ext[, cvl := fifelse(central_venous_line == 1, "Central line in place", "No central line")], "cvl", "Central venous line at evaluation"),
  summ(ext[, ual := fifelse(umbilical_arterial_line == 1, "Umbilical arterial line", "No umbilical arterial line")], "ual", "Umbilical arterial line at evaluation"),
  summ(ext[, stat := fifelse(stat_abx == 1, "STAT order", "Not STAT")], "stat", "Antibiotic order priority"))
# Whole registry (all 1946 evaluations): overall TTA and the share of STAT orders, for context
meds <- rbind(meds, nicu[, .(marker = "All evaluations (whole registry)", level = "All",
                             episodes = .N, median_tta = as.numeric(median(time_to_antibiotics)),
                             q1 = as.numeric(quantile(time_to_antibiotics, 0.25)),
                             q3 = as.numeric(quantile(time_to_antibiotics, 0.75)))],
              nicu[, .(episodes = .N, median_tta = as.numeric(median(time_to_antibiotics)),
                       q1 = as.numeric(quantile(time_to_antibiotics, 0.25)),
                       q3 = as.numeric(quantile(time_to_antibiotics, 0.75))),
                   by = .(level = fifelse(stat_abx == 1, "STAT order", "Not STAT"))][
                , marker := "All evaluations by order priority"][, names(meds), with = FALSE])
setorder(meds, marker, level)
fwrite(meds, file.path(results, "risk_vs_tta_medians.csv"))

# ---- 5. GEE on log TTA: % change in TTA ---------------------------------------
gee_pct <- function(term, data, label) {
  m <- geeglm(as.formula(paste("log_tta ~", term)), id = unique_patient_id, data = data,
              family = gaussian, corstr = "exchangeable")
  s <- summary(m)$coefficients[term, ]
  data.table(predictor = label, episodes = nrow(data),
             pct_change = 100 * (exp(s$Estimate) - 1),
             low = 100 * (exp(s$Estimate - 1.96 * s$Std.err) - 1),
             high = 100 * (exp(s$Estimate + 1.96 * s$Std.err) - 1),
             p = s$`Pr(>|W|)`)
}
gee <- rbind(
  gee_pct("log2_risk", ext, "Baseline risk (per doubling), all treated"),
  gee_pct("log2_risk", ext[cp == 1], "Baseline risk (per doubling), culture-proven"),
  gee_pct("log2_risk", ext[clinical == 1], "Baseline risk (per doubling), clinical sepsis"),
  gee_pct("intubated_at_time_of_sepsis_evaluation", ext, "Intubated vs not, all treated"),
  gee_pct("inotrope_at_time_of_sepsis_eval", ext, "Inotropes vs none, all treated"))
fwrite(gee, file.path(results, "risk_vs_tta_gee.csv"))

print(corr); print(meds); print(gee)
