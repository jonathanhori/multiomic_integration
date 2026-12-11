# Complete data for the missing-data study's "signal only in the view that goes
# missing" arm (docs/viper_shared_extensions_design.md §3, M3).
#
# The single-factor design of the extension studies (generate_multifactor_data.R --single:
# m = 1 relevant factor, g = c sqrt(gamma), beta = +-1, sigma_y^2 = 0.5, K_nuis = 4,
# a = 0.5, nuisance sd 1, density 0.75, rescale_to_target = TRUE), except that the
# relevant factor's support lies in view 3 only (support_views = list(3)). The "signal
# over all views" arm reuses the single-factor datasets themselves
# (sim/data/multi_view_shared_multifactor/single_factor/). Missingness is applied
# afterwards in Python (python/missingness.py), so these files are complete.
#
# Grid (M2 + M3 first, decided 2026-12-08): n {100, 200, 500} x P {600, 3000} x
# c {1, 3, 10}, L = 3 views (p_l = P / 3), reps 1-10, test sets of 100.
# Layout: sim/data/multi_view_shared_missing/signal_view3/{train,test}/n{n}_P{P}_c{c}/
#             sim_data_view3_n{n}_P{P}_c{c}_rep{rep}.rds
# Seeds: set.seed(20261208 + 100000 i_n + 10000 i_P + 100 i_c + rep) (i_* = position in
# the grid vectors), so any dataset can be regenerated alone; existing files are skipped.
#
# --survival: the right-censored arm (python/sim_run_missing_survival.py). The same base
# design and seeds, test sets of 200 (as the survival study), then add_survival_outcome
# (R/sim_methods_survival.R) with log-normal errors, beta_0 = 3 and random censoring at
# rate 0.3, i.e. scenario S1 random0.3 of generate_survival_data.R (whose datasets are the
# "signal all" arm). Layout: .../signal_view3_surv/{train,test}/n{n}_P{P}_c{c}/
#     sim_data_view3surv_n{n}_P{P}_c{c}_rep{rep}.rds
#
# usage: Rscript R/generate_missing_data.R [--survival] [--only n,P,c] [--reps r1,r2,...]

root <- file.path(Sys.getenv("HOME"), "multiomic_integration")
source(file.path(root, "R", "sim_methods.R"))
source(file.path(root, "R", "sim_methods_multifactor.R"))
source(file.path(root, "R", "sim_methods_survival.R"))

N_ARRAY <- c(100, 200, 500)
P_ARRAY <- c(600, 3000)
C_ARRAY <- c(1, 3, 10)
REPS    <- 1:10
TEST_N  <- 100
L <- 3
OUT_ROOT <- file.path(root, "sim", "data", "multi_view_shared_missing", "signal_view3")

args <- commandArgs(trailingOnly = TRUE)
only <- NULL
if (length(i <- which(args == "--only"))) only <- as.numeric(strsplit(args[i + 1], ",")[[1]])
if (length(i <- which(args == "--reps"))) REPS <- as.integer(strsplit(args[i + 1], ",")[[1]])
SURV <- "--survival" %in% args
if (SURV) { TEST_N <- 200; OUT_ROOT <- paste0(OUT_ROOT, "_surv") }

for (i_n in seq_along(N_ARRAY)) for (i_P in seq_along(P_ARRAY)) for (i_c in seq_along(C_ARRAY)) {
  n <- N_ARRAY[i_n]; P <- P_ARRAY[i_P]; c <- C_ARRAY[i_c]
  if (!is.null(only) && !all(c(n, P, c)[seq_along(only)] == only)) next
  cond <- sprintf("n%d_P%d_c%s", n, P, format(c))
  dirs <- file.path(OUT_ROOT, c("train", "test"), cond)
  for (d in dirs) dir.create(d, recursive = TRUE, showWarnings = FALSE)
  for (rep in REPS) {
    fname <- sprintf("sim_data_%s_%s_rep%d.rds", if (SURV) "view3surv" else "view3", cond, rep)
    if (file.exists(file.path(dirs[2], fname))) next
    set.seed(20261208 + 100000 * i_n + 10000 * i_P + 100 * i_c + rep)
    tr <- generate_factor_data_shared_multifactor(
      N = n, p_l_vec = diff(round(seq(0, P, length.out = L + 1))),
      g_target = c * sqrt(P / n), omega = 1, a = 0.5, K_nuis = 4, nuis_sd = 1,
      nuis_density = 0.75, snr_y = 2, support_views = list(3), rescale_to_target = TRUE)
    te <- generate_factor_data_shared_multifactor_testing(TEST_N, tr)
    stopifnot("g_true != g_target" = isTRUE(all.equal(tr$g_true, tr$g_target, tolerance = 1e-10)),
              "support outside view 3" = length(tr$support[[1]][[1]]) == 0 && length(tr$support[[1]][[2]]) == 0,
              "test set strength differs" = identical(te$g_true, tr$g_true))
    if (SURV) {
      U_tr <- runif(n); U_te <- runif(TEST_N)
      set.seed(20261208 + 100000 * i_n + 10000 * i_P + 100 * i_c + rep + 7)
      out <- add_survival_outcome(tr, te, U_tr, U_te, error = "normal", cens = "random", cens_rate = 0.3)
      tr <- out$train; te <- out$test
      stopifnot(all(tr$y > 0), all(te$y > 0))
    }
    saveRDS(tr, file.path(dirs[1], fname))
    saveRDS(te, file.path(dirs[2], fname))
  }
  cat(cond, "done\n")
}
