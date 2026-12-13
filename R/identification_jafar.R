# JAFAR (jafar::gibbs_jafar, D-CUSP prior, Gibbs sampling) on the identification-study
# data: the MCMC baseline for the full VIPER model (docs/identification_study.md).
# JAFAR's outcome regresses on the shared and all view-specific factors (like O2).
#
# usage (repo root):
#   Rscript R/identification_jafar.R --set pilot --task-id 1 [--chains 4 --iter 100000 --burn 50000 --thin 50]
#
# Chain length: at the jafar defaults (20000 / 15000 / 10) the bulk ESS of the shared
# variances was 80-380 on 3 chains; at 100000 / 50000 / 50 it is 470-3800 on 4 chains
# (L2_n500_th90_one_par_O1 rep 1, ~33 min with the 4 chains in parallel).
#
# Tasks are numbered as in python/sim_run_identification.py: cells_<set>.csv rows in order,
# replicates 1..REPS within each cell. Each task runs --chains independent chains (seeds
# differ, so do the random starts) in parallel, one core each.
#
# Convergence. Factors are identified only up to rotation, sign and label, and JAFAR adapts
# the number of columns while it samples, so R-hat on individual loadings means nothing.
# The checks use rotation-invariant summaries of each draw (whitened by that draw's noise
# precision):
#   sh_var_u_v<l>        shared variance along u_hat = Lambda_l a / ||Lambda_l a|| (the
#                        study's key quantity)
#   sh_dir<k>_v<l>       shared variance along the k-th true shared column direction
#   sp_dir<k>_v<l>       specific variance along the k-th true specific column direction
#   sh_tot_v<l>, sp_tot_v<l>   total shared / specific variance (trace)
#   noise_v<l>           mean noise variance of view l;  s2_y  outcome noise variance
#   k_sh_v<l>, k_sp_v<l> effective numbers of shared / specific factors
#   test_mse             that draw's prediction error on the test set
#   sh_var_u_eff_v<l>, sh_tot_eff_v<l>   the same after the effective split (shared columns
#                        substantial, >= 10 % of their largest view, in fewer than two views
#                        count as view-specific); n_moved  columns moved (reported only)
# For each: rank-normalised split R-hat and bulk / tail ESS (posterior package; Vehtari et
# al. 2021). Rule (R-hat < 1.01, bulk ESS >= 400) applied to the study quantities: shared
# variance along u and along the true shared directions, s2_y, test_mse ("mixed"). The
# allocation of a specific factor to a specific column or to a shared column that is weak
# in the other views is a discrete mode the sampler does not leave (seen for 100000
# iterations); it moves the totals, the specific directions and the noise slightly, so those
# are reported (max_rhat_all / min_ess_all) but not part of the rule, and
# allocation_modes counts the distinct per-chain numbers of moved columns.
#
# Output:
#   sim/results/identification/<set>/jafar/<cell>_rep<r>.csv          one row per view
#   sim/results/identification/<set>/jafar/diag/<cell>_rep<r>.csv     one row per summary:
#        rhat, ess_bulk, ess_tail, mean and sd per chain
#   sim/results/identification/<set>/jafar/trace/<cell>_rep<r>.csv    the summaries per
#        kept draw and chain (for trace plots)
# Columns of the main file (pooled over chains; truth has psi = 1, and whitened loadings
# do not depend on the feature standardisation):
#   shared_err, specific_err      relative Frobenius error of the posterior mean of the
#                                 whitened Lambda_l Lambda_l^T (Gamma_l Gamma_l^T)
#   shared_err_alt, specific_err_alt   against the unshifted truth (equivalent-pair cell)
#   post_spread_shared/_specific  posterior mean of ||S^(s) - S_bar||_F / ||S_bar||_F
#   *_eff                         the same after the per-draw effective split
#   shared_err_own, specific_err_own, n_shared_moved_own   the same with JAFAR's own rule:
#                                 a shared column counts as shared in a draw if its D-CUSP
#                                 indicator puts it in the slab in at least two views
# columns/<cell>_rep<r>.csv: per chain, draw, view and shared column, the whitened
#   strength and the slab indicator, so any threshold can be applied afterwards
#   chain_spread_shared/_specific max over chain pairs of the relative distance between
#                                 the chains' posterior means (the MCMC analogue of
#                                 VIPER's start spread)
#   sh_var_u_mean/_lo/_hi/_true, sh_var_u_covered   posterior mean, 95 % interval, truth
#   k_shared_eff, k_specific_eff  posterior medians of the effective factor counts
#   max_rhat, min_ess_bulk, mixed max R-hat / min bulk ESS over the study quantities, and
#                                 whether the rule above holds
#   max_rhat_all, min_ess_all     the same over every continuous summary
#   allocation_modes              distinct allocation modes across chains (1 = all agree)
#   test_mse                      posterior-mean prediction vs test y (training-standardised)
#   fit_s                         wall time of the slowest chain
suppressMessages({ library(jafar); library(parallel); library(posterior) })

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) { i <- match(flag, args); if (is.na(i)) default else args[i + 1] }
SET    <- get_arg("--set", "pilot")
TASK   <- as.integer(get_arg("--task-id", NA))
CHAINS <- as.integer(get_arg("--chains", 4))
ITER   <- as.integer(get_arg("--iter", 100000))
BURN   <- as.integer(get_arg("--burn", 50000))
THIN   <- as.integer(get_arg("--thin", 50))
OUTROOT <- get_arg("--out-root", "sim/results/identification")
RHAT_MAX <- 1.01; ESS_MIN <- 400
SHARED_RATIO <- 0.1   # TODO(Jon): effective split, as in python/sim_run_identification.py
REPS <- c(pilot = 5, full = 20)[[SET]]
ROOT <- "sim/data/multi_view_identification"

cells <- read.csv(file.path(ROOT, sprintf("cells_%s.csv", SET)), stringsAsFactors = FALSE)
tasks <- do.call(rbind, lapply(seq_len(nrow(cells)), function(i) data.frame(i = i, rep = seq_len(REPS))))
stopifnot(!is.na(TASK), TASK >= 1, TASK <= nrow(tasks))
cl <- cells[tasks$i[TASK], ]; rep <- tasks$rep[TASK]
out_dir <- file.path(OUTROOT, SET, "jafar")
for (s in c("", "diag", "trace")) dir.create(file.path(out_dir, s), recursive = TRUE, showWarnings = FALSE)
out_csv <- file.path(out_dir, sprintf("%s_rep%d.csv", cl$cell, rep))
if (file.exists(out_csv)) { cat("exists:", out_csv, "\n"); quit(save = "no") }

f <- function(split) file.path(ROOT, split, cl$cell, sprintf("sim_data_ident_%s_rep%d.rds", cl$cell, rep))
d <- readRDS(f("train")); dt <- readRDS(f("test"))
L <- d$L
X <- lapply(d$X_l, scale)
y <- scale(d$y)
Xte <- lapply(1:L, function(l) scale(dt$X_l[[l]], center = attr(X[[l]], "scaled:center"),
                                     scale = attr(X[[l]], "scaled:scale")))
yte <- as.vector((dt$y - attr(y, "scaled:center")) / attr(y, "scaled:scale"))
unit <- function(M) sweep(M, 2, sqrt(colSums(M^2)), "/")
u_hat <- lapply(1:L, function(l) { u <- as.vector(d$Lambda_l[[l]] %*% d$a); u / sqrt(sum(u^2)) })
dir_sh <- lapply(d$Lambda_l, unit)          # true shared column directions, p_l x K
dir_sp <- lapply(d$Gamma_l, unit)           # true specific column directions, p_l x K_l

# One chain: fit, then per-draw summaries and the chain's posterior-mean Grams.
run_chain <- function(ch) {
  t0 <- Sys.time()
  fit <- gibbs_jafar(X_m = X, y = as.vector(y), tMCMC = ITER, tBurnIn = BURN, tThin = THIN,
                     hyperparams = list(seed = 10000 * tasks$i[TASK] + 100 * rep + ch),
                     parallel = FALSE)
  fit_s <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  pred <- predict_y(Xte, fit)$mean                     # draws x n_test
  S <- nrow(pred)
  tr <- data.frame(chain = ch, draw = seq_len(S), s2_y = 1 / as.vector(fit$s2_inv),
                   test_mse = rowMeans(sweep(pred, 2, yte)^2))
  views <- vector("list", L)
  Lw_all <- lapply(1:L, function(l) { w <- sqrt(fit$s2_inv_m[[l]]); p <- ncol(w)
    lapply(1:S, function(s) matrix(fit$Lambda_m[[l]][s, , ], p) * w[s, ]) })
  Gw_all <- lapply(1:L, function(l) { w <- sqrt(fit$s2_inv_m[[l]]); p <- ncol(w)
    lapply(1:S, function(s) matrix(fit$Gamma_m[[l]][s, , ], p) * w[s, ]) })
  # effective split, per draw: shared columns substantial in fewer than two views move to
  # the specific block of every view (identification_diagnostics.effective_split)
  keep <- lapply(1:S, function(s) {
    St <- sapply(1:L, function(l) colSums(Lw_all[[l]][[s]]^2)); St <- matrix(St, ncol = L)
    mx <- apply(St, 1, max)
    rowSums(St >= SHARED_RATIO * pmax(mx, 1e-300) & mx > 0) >= 2 })
  tr$n_moved <- sapply(keep, function(k) sum(!k))
  # JAFAR's own rule: shared column h is in the slab in view m (D-CUSP indicator,
  # active_Lm); it counts as shared if in the slab in at least two views
  Kc <- dim(fit$Lambda_m[[1]])[3]
  act <- array(fit$active_Lm, dim = c(S, Kc, L))
  keep_own <- lapply(1:S, function(s) rowSums(matrix(act[s, , ], Kc, L) == 1) >= 2)
  tr$n_moved_own <- sapply(keep_own, function(k) sum(!k))
  # per draw, column and view: whitened strength and slab indicator (columns/ output)
  cols <- do.call(rbind, lapply(1:L, function(l) data.frame(
    chain = ch, draw = rep(1:S, each = Kc), view = l, column = rep(1:Kc, S),
    strength = as.vector(sapply(Lw_all[[l]], function(A) colSums(A^2))),
    slab = as.vector(t(act[, , l])))))
  gd <- function(A, M, nM) sqrt(max(sum(crossprod(A)^2) - 2 * sum(A * (M %*% A)) + nM^2, 0)) / nM
  for (l in 1:L) {
    Lw <- Lw_all[[l]]; Gw <- Gw_all[[l]]
    Le <- lapply(1:S, function(s) Lw[[s]][, keep[[s]], drop = FALSE])
    Ge <- lapply(1:S, function(s) cbind(Gw[[s]], Lw[[s]][, !keep[[s]], drop = FALSE]))
    tr[[sprintf("sh_var_u_eff_v%d", l)]] <- sapply(Le, function(A) sum(crossprod(A, u_hat[[l]])^2))
    tr[[sprintf("sh_tot_eff_v%d", l)]] <- sapply(Le, function(A) sum(A^2))
    Lo <- lapply(1:S, function(s) Lw[[s]][, keep_own[[s]], drop = FALSE])
    Go <- lapply(1:S, function(s) cbind(Gw[[s]], Lw[[s]][, !keep_own[[s]], drop = FALSE]))
    along <- function(Ws, U) t(sapply(Ws, function(A) colSums(crossprod(A, U)^2)))
    tr[[sprintf("sh_var_u_v%d", l)]] <- sapply(Lw, function(A) sum(crossprod(A, u_hat[[l]])^2))
    a_sh <- matrix(along(Lw, dir_sh[[l]]), S); a_sp <- matrix(along(Gw, dir_sp[[l]]), S)
    for (k in seq_len(ncol(a_sh))) tr[[sprintf("sh_dir%d_v%d", k, l)]] <- a_sh[, k]
    for (k in seq_len(ncol(a_sp))) tr[[sprintf("sp_dir%d_v%d", k, l)]] <- a_sp[, k]
    tr[[sprintf("sh_tot_v%d", l)]] <- sapply(Lw, function(A) sum(A^2))
    tr[[sprintf("sp_tot_v%d", l)]] <- sapply(Gw, function(A) sum(A^2))
    tr[[sprintf("noise_v%d", l)]] <- rowMeans(1 / fit$s2_inv_m[[l]])
    tr[[sprintf("k_sh_v%d", l)]] <- fit$K_Lm_eff[, l]
    tr[[sprintf("k_sp_v%d", l)]] <- fit$K_Gm_eff[, l]
    Msh <- Reduce(`+`, lapply(Lw, tcrossprod)) / S
    Msp <- Reduce(`+`, lapply(Gw, tcrossprod)) / S
    Msh_e <- Reduce(`+`, lapply(Le, tcrossprod)) / S
    Msp_e <- Reduce(`+`, lapply(Ge, tcrossprod)) / S
    views[[l]] <- list(Msh = Msh, Msp = Msp, Msh_e = Msh_e, Msp_e = Msp_e,
                       Msh_o = Reduce(`+`, lapply(Lo, tcrossprod)) / S,
                       Msp_o = Reduce(`+`, lapply(Go, tcrossprod)) / S,
                       spread_sh = mean(sapply(Lw, gd, M = Msh, nM = sqrt(sum(Msh^2)))),
                       spread_sp = mean(sapply(Gw, gd, M = Msp, nM = sqrt(sum(Msp^2)))))
  }
  list(trace = tr, views = views, cols = cols, pred_mean = colMeans(pred), fit_s = fit_s)
}

chains <- mclapply(seq_len(CHAINS), run_chain, mc.cores = CHAINS, mc.preschedule = FALSE)
bad <- vapply(chains, inherits, TRUE, "try-error")
if (any(bad)) stop("chain(s) failed: ", paste(which(bad), collapse = ", "), "\n", chains[[which(bad)[1]]])
trace <- do.call(rbind, lapply(chains, `[[`, "trace"))
fit_s <- max(sapply(chains, `[[`, "fit_s"))
test_mse <- mean((Reduce(`+`, lapply(chains, `[[`, "pred_mean")) / CHAINS - yte)^2)

# convergence diagnostics on every summary
qty <- setdiff(names(trace), c("chain", "draw"))
draws_arr <- function(v) sapply(split(trace[[v]], trace$chain), identity)   # draws x chains
diag <- do.call(rbind, lapply(qty, function(v) {
  m <- draws_arr(v)
  cm <- colMeans(m); cs <- apply(m, 2, sd)
  data.frame(cell = cl$cell, rep = rep, quantity = v,
             rhat = rhat(m), ess_bulk = ess_bulk(m), ess_tail = ess_tail(m),
             mean = mean(m), sd = sd(as.vector(m)),
             chain_means = paste(signif(cm, 4), collapse = ";"),
             chain_sds = paste(signif(cs, 4), collapse = ";"),
             checked = grepl("^(sh_var_u|sh_dir|s2_y$|test_mse$)", v))
}))
chk <- diag[diag$checked, ]
max_rhat <- max(chk$rhat, na.rm = TRUE); min_ess <- min(chk$ess_bulk, na.rm = TRUE)
mixed <- max_rhat < RHAT_MAX && min_ess >= ESS_MIN
oth <- diag[!grepl("^(k_s[hp]_v|n_moved)", diag$quantity), ]
max_rhat_all <- max(oth$rhat, na.rm = TRUE); min_ess_all <- min(oth$ess_bulk, na.rm = TRUE)
allocation_modes <- length(unique(round(tapply(trace$n_moved, trace$chain, mean))))

gram_err <- function(Mhat, Atrue) { St <- tcrossprod(Atrue); sqrt(sum((Mhat - St)^2)) / sqrt(sum(St^2)) }
rel <- function(A, B) sqrt(sum((A - B)^2)) / sqrt(sum(B^2))
max_pair <- function(Ms) if (length(Ms) < 2) NA else
  max(combn(length(Ms), 2, function(ij) rel(Ms[[ij[1]]], Ms[[ij[2]]])))

rows <- lapply(1:L, function(l) {
  Msh_c <- lapply(chains, function(c) c$views[[l]]$Msh)
  Msp_c <- lapply(chains, function(c) c$views[[l]]$Msp)
  Msh <- Reduce(`+`, Msh_c) / CHAINS; Msp <- Reduce(`+`, Msp_c) / CHAINS
  Mshe_c <- lapply(chains, function(c) c$views[[l]]$Msh_e)
  Mspe_c <- lapply(chains, function(c) c$views[[l]]$Msp_e)
  Mshe <- Reduce(`+`, Mshe_c) / CHAINS; Mspe <- Reduce(`+`, Mspe_c) / CHAINS
  ve <- trace[[sprintf("sh_var_u_eff_v%d", l)]]
  v <- trace[[sprintf("sh_var_u_v%d", l)]]
  v_true <- sum(crossprod(d$Lambda_l[[l]], u_hat[[l]])^2)
  q <- quantile(v, c(0.025, 0.975))
  r <- data.frame(cell = cl$cell, rep = rep, theta = cl$theta, overlap = cl$overlap,
                  a_dir = cl$a_dir, gen_version = cl$outcome, L = L, n = cl$n, view = l,
                  method = "jafar", chains = CHAINS,
                  shared_err = gram_err(Msh, d$Lambda_l[[l]]),
                  specific_err = gram_err(Msp, d$Gamma_l[[l]]),
                  shared_err_alt = NA, specific_err_alt = NA,
                  shared_err_eff = gram_err(Mshe, d$Lambda_l[[l]]),
                  specific_err_eff = gram_err(Mspe, d$Gamma_l[[l]]),
                  shared_err_eff_alt = NA, specific_err_eff_alt = NA,
                  chain_spread_shared_eff = max_pair(Mshe_c), chain_spread_specific_eff = max_pair(Mspe_c),
                  sh_var_u_eff_mean = mean(ve), sh_var_u_eff_lo = quantile(ve, 0.025)[[1]],
                  sh_var_u_eff_hi = quantile(ve, 0.975)[[1]],
                  n_shared_moved = mean(trace$n_moved),
                  shared_err_own = gram_err(Reduce(`+`, lapply(chains, function(c) c$views[[l]]$Msh_o)) / CHAINS, d$Lambda_l[[l]]),
                  specific_err_own = gram_err(Reduce(`+`, lapply(chains, function(c) c$views[[l]]$Msp_o)) / CHAINS, d$Gamma_l[[l]]),
                  n_shared_moved_own = mean(trace$n_moved_own),
                  post_spread_shared = mean(sapply(chains, function(c) c$views[[l]]$spread_sh)),
                  post_spread_specific = mean(sapply(chains, function(c) c$views[[l]]$spread_sp)),
                  chain_spread_shared = max_pair(Msh_c), chain_spread_specific = max_pair(Msp_c),
                  sh_var_u_mean = mean(v), sh_var_u_lo = q[[1]], sh_var_u_hi = q[[2]],
                  sh_var_u_true = v_true, sh_var_u_covered = q[[1]] <= v_true && v_true <= q[[2]],
                  k_shared_eff = median(trace[[sprintf("k_sh_v%d", l)]]),
                  k_specific_eff = median(trace[[sprintf("k_sp_v%d", l)]]),
                  max_rhat = max_rhat, min_ess_bulk = min_ess, mixed = mixed,
                  max_rhat_all = max_rhat_all, min_ess_all = min_ess_all,
                  allocation_modes = allocation_modes,
                  test_mse = test_mse, fit_s = fit_s, iter = ITER, burn = BURN, thin = THIN)
  if (!is.null(d$Lambda_l_alt)) {
    r$shared_err_alt <- gram_err(Msh, d$Lambda_l_alt[[l]])
    r$specific_err_alt <- gram_err(Msp, d$Gamma_l_alt[[l]])
    r$shared_err_eff_alt <- gram_err(Mshe, d$Lambda_l_alt[[l]])
    r$specific_err_eff_alt <- gram_err(Mspe, d$Gamma_l_alt[[l]])
  }
  r
})
out <- do.call(rbind, rows)
write.csv(trace, file.path(out_dir, "trace", sprintf("%s_rep%d.csv", cl$cell, rep)), row.names = FALSE)
dir.create(file.path(out_dir, "columns"), showWarnings = FALSE)
write.csv(do.call(rbind, lapply(chains, `[[`, "cols")),
          file.path(out_dir, "columns", sprintf("%s_rep%d.csv", cl$cell, rep)), row.names = FALSE)
write.csv(diag, file.path(out_dir, "diag", sprintf("%s_rep%d.csv", cl$cell, rep)), row.names = FALSE)
write.csv(out, out_csv, row.names = FALSE)   # written last: its presence marks the task done
cat(sprintf("%s rep%d: %d chains, slowest %.0f s, test MSE %.3f, max R-hat %.3f, min bulk ESS %.0f, mixed %s, allocation modes %d\n",
            cl$cell, rep, CHAINS, fit_s, test_mse, max_rhat, min_ess, mixed, allocation_modes))
print(diag[order(-diag$rhat), c("quantity", "rhat", "ess_bulk", "ess_tail", "chain_means")][1:8, ], row.names = FALSE)
print(out[, c("view", "shared_err", "specific_err", "chain_spread_shared", "sh_var_u_mean", "sh_var_u_true", "sh_var_u_covered")])
