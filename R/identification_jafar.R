# JAFAR (jafar::gibbs_jafar, D-CUSP prior, Gibbs sampling) on the identification-study
# data: the MCMC baseline for the full VIPER model (docs/identification_study.md).
# JAFAR's outcome regresses on the shared and all view-specific factors (like O2).
#
# usage (repo root):
#   Rscript R/identification_jafar.R --set pilot --task-id 1 [--iter 20000 --burn 15000 --thin 10]
#
# Tasks are numbered as in python/sim_run_identification.py: cells_<set>.csv rows in order,
# replicates 1..REPS within each cell. Output, one row per view:
#   sim/results/identification/<set>/jafar/<cell>_rep<r>.csv
# Columns (loadings whitened by each draw's noise precision s2_inv; the truth has psi = 1,
# and whitened loadings do not depend on the feature standardisation):
#   shared_err, specific_err      relative Frobenius error of the posterior mean of the
#                                 whitened Lambda_l Lambda_l^T (Gamma_l Gamma_l^T)
#   shared_err_alt, specific_err_alt   against the unshifted truth (equivalent-pair cell)
#   post_spread_shared/_specific  posterior mean of ||S^(s) - S_bar||_F / ||S_bar||_F
#   sh_var_u_mean/_lo/_hi/_true, sh_var_u_covered
#                                 shared variance along u_hat = Lambda_l a / ||Lambda_l a||:
#                                 posterior mean, 95 % interval, truth, interval covers truth
#   k_shared_eff, k_specific_eff  posterior medians of JAFAR's effective numbers of
#                                 shared factors active in view l and specific factors
#   test_mse                      posterior-mean prediction vs test y (training-standardised)
#   fit_s
suppressMessages(library(jafar))

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) { i <- match(flag, args); if (is.na(i)) default else args[i + 1] }
SET  <- get_arg("--set", "pilot")
TASK <- as.integer(get_arg("--task-id", NA))
ITER <- as.integer(get_arg("--iter", 20000))
BURN <- as.integer(get_arg("--burn", 15000))
THIN <- as.integer(get_arg("--thin", 10))
OUTROOT <- get_arg("--out-root", "sim/results/identification")
REPS <- c(pilot = 5, full = 20)[[SET]]
ROOT <- "sim/data/multi_view_identification"

cells <- read.csv(file.path(ROOT, sprintf("cells_%s.csv", SET)), stringsAsFactors = FALSE)
tasks <- do.call(rbind, lapply(seq_len(nrow(cells)), function(i) data.frame(i = i, rep = seq_len(REPS))))
stopifnot(!is.na(TASK), TASK >= 1, TASK <= nrow(tasks))
cl <- cells[tasks$i[TASK], ]; rep <- tasks$rep[TASK]
out_dir <- file.path(OUTROOT, SET, "jafar"); dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
out_csv <- file.path(out_dir, sprintf("%s_rep%d.csv", cl$cell, rep))
if (file.exists(out_csv)) { cat("exists:", out_csv, "\n"); quit(save = "no") }

f <- function(split) file.path(ROOT, split, cl$cell, sprintf("sim_data_ident_%s_rep%d.rds", cl$cell, rep))
d <- readRDS(f("train")); dt <- readRDS(f("test"))
L <- d$L
X <- lapply(d$X_l, scale)
y <- scale(d$y)
Xte <- lapply(1:L, function(l) scale(dt$X_l[[l]], center = attr(X[[l]], "scaled:center"),
                                     scale = attr(X[[l]], "scaled:scale")))
yte <- (dt$y - attr(y, "scaled:center")) / attr(y, "scaled:scale")

t0 <- Sys.time()
fit <- gibbs_jafar(X_m = X, y = as.vector(y), tMCMC = ITER, tBurnIn = BURN, tThin = THIN,
                   hyperparams = list(seed = 1000 * tasks$i[TASK] + rep), parallel = FALSE)
fit_s <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
pred <- predict_y(Xte, fit)
test_mse <- mean((colMeans(pred$mean) - yte)^2)

# relative Frobenius distance of A A^T to M (p x p), without forming A A^T
gram_dist <- function(A, M, normM) sqrt(max(sum(crossprod(A)^2) - 2 * sum(A * (M %*% A)) + normM^2, 0)) / normM
gram_err <- function(Mhat, Atrue) {
  St <- tcrossprod(Atrue); sqrt(sum((Mhat - St)^2)) / sqrt(sum(St^2))
}

rows <- list()
S <- dim(fit$Lambda_m[[1]])[1]
for (l in 1:L) {
  w <- sqrt(fit$s2_inv_m[[l]])                          # S x p
  p <- ncol(w)
  Lw <- lapply(1:S, function(s) fit$Lambda_m[[l]][s, , , drop = TRUE] * w[s, ])
  Gw <- lapply(1:S, function(s) { G <- fit$Gamma_m[[l]][s, , , drop = FALSE]
                                   matrix(G, p) * w[s, ] })
  Lw <- lapply(Lw, function(A) matrix(A, p))
  Msh <- Reduce(`+`, lapply(Lw, tcrossprod)) / S
  Msp <- Reduce(`+`, lapply(Gw, tcrossprod)) / S
  nsh <- sqrt(sum(Msh^2)); nsp <- sqrt(sum(Msp^2))
  u <- as.vector(d$Lambda_l[[l]] %*% d$a); uh <- u / sqrt(sum(u^2))
  v <- sapply(Lw, function(A) sum(crossprod(A, uh)^2))
  v_true <- sum(crossprod(d$Lambda_l[[l]], uh)^2)
  q <- quantile(v, c(0.025, 0.975))
  r <- data.frame(cell = cl$cell, rep = rep, theta = cl$theta, overlap = cl$overlap,
                  a_dir = cl$a_dir, gen_version = cl$outcome, L = L, n = cl$n, view = l,
                  method = "jafar",
                  shared_err = gram_err(Msh, d$Lambda_l[[l]]),
                  specific_err = gram_err(Msp, d$Gamma_l[[l]]),
                  post_spread_shared = mean(sapply(Lw, gram_dist, M = Msh, normM = nsh)),
                  post_spread_specific = mean(sapply(Gw, gram_dist, M = Msp, normM = nsp)),
                  sh_var_u_mean = mean(v), sh_var_u_lo = q[[1]], sh_var_u_hi = q[[2]],
                  sh_var_u_true = v_true, sh_var_u_covered = q[[1]] <= v_true && v_true <= q[[2]],
                  k_shared_eff = median(fit$K_Lm_eff[, l]), k_specific_eff = median(fit$K_Gm_eff[, l]),
                  test_mse = test_mse, fit_s = fit_s, iter = ITER, burn = BURN, thin = THIN)
  if (!is.null(d$Lambda_l_alt)) {
    r$shared_err_alt <- gram_err(Msh, d$Lambda_l_alt[[l]])
    r$specific_err_alt <- gram_err(Msp, d$Gamma_l_alt[[l]])
  }
  rows[[l]] <- r
}
out <- do.call(rbind, lapply(rows, function(r) { for (nm in c("shared_err_alt", "specific_err_alt"))
  if (is.null(r[[nm]])) r[[nm]] <- NA; r }))
write.csv(out, out_csv, row.names = FALSE)
cat(sprintf("%s rep%d: %.0f s, test MSE %.3f\n", cl$cell, rep, fit_s, test_mse))
print(out[, c("view", "shared_err", "specific_err", "post_spread_shared", "sh_var_u_mean", "sh_var_u_true", "sh_var_u_covered")])
