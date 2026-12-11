# Data for the full-model identification study (docs/identification_study.md).
#
# usage (repo root):
#   Rscript R/generate_identification_data.R --set pilot [--reps 5] [--cells NAME,NAME]
#   Rscript R/generate_identification_data.R --set full  [--reps 20]
#
# Writes sim/data/multi_view_identification/{train,test}/<cell>/sim_data_ident_<cell>_rep<r>.rds
# (train n as in the cell, test n = 500) and cells_<set>.csv (one row per cell, read by
# python/sim_run_identification.py). Existing files are kept.
#
# Every cell has a fixed position in MASTER below; its seed is 1000 * position + rep, so
# a cell's data do not depend on which set generated it. Append new cells at the end.
suppressMessages(library(Matrix))
source("R/sim_methods.R")

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) { i <- match(flag, args); if (is.na(i)) default else args[i + 1] }
SET  <- get_arg("--set", "pilot")
REPS <- as.integer(get_arg("--reps", if (SET == "pilot") 5 else 20))
ONLY <- get_arg("--cells", NA)
ROOT <- "sim/data/multi_view_identification"
N_TEST <- 500
P_L <- 500

cell <- function(L, n, theta, overlap, a_dir, outcome, strong_view1 = 0, shift_t = 0, tag = "") {
  name <- sprintf("L%d_n%d_th%g_%s_%s_%s%s", L, n, theta, overlap,
                  substr(a_dir, 1, 3), outcome, tag)
  data.frame(cell = name, L = L, n = n, theta = theta, overlap = overlap, a_dir = a_dir,
             outcome = outcome, strong_view1 = strong_view1, shift_t = shift_t,
             stringsAsFactors = FALSE)
}

# MASTER cell list (order fixes seeds). L = 2 grid, L = 3 arm, then special cells.
THETAS <- c(90, 20, 10, 5, 2, 0)
MASTER <- do.call(rbind, c(
  unlist(lapply(c(500, 200), function(n) unlist(lapply(THETAS, function(th)
    unlist(lapply(c("one", "two"), function(ov) unlist(lapply(c("parallel", "orthogonal"),
      function(ad) lapply(c("O1", "O2"), function(oc) cell(2, n, th, ov, ad, oc))),
      recursive = FALSE)), recursive = FALSE)), recursive = FALSE)), recursive = FALSE),
  unlist(lapply(c(90, 0), function(th) unlist(lapply(c("parallel", "orthogonal"),
    function(ad) lapply(c("O1", "O2"), function(oc) cell(3, 500, th, "one", ad, oc))),
    recursive = FALSE)), recursive = FALSE),
  list(cell(2, 500, 0, "one", "orthogonal", "O1", shift_t = 0.5, tag = "_eqpair"),
       cell(2, 500, 90, "none", "parallel", "O1", strong_view1 = 200, tag = "_strongv1"))
))
MASTER$position <- seq_len(nrow(MASTER))
stopifnot(!anyDuplicated(MASTER$cell))

# Pilot: L = 2, n = 500, theta {90, 0}, both overlap kinds, both directions, both
# outcome versions (16 cells), plus the equivalent pair and the strong view-1 cell.
PILOT <- with(MASTER, (L == 2 & n == 500 & theta %in% c(90, 0) & overlap %in% c("one", "two")) |
                      grepl("_eqpair|_strongv1", cell))
cells <- switch(SET, pilot = MASTER[PILOT, ], full = MASTER,
                stop("--set must be pilot or full"))
if (!is.na(ONLY)) cells <- cells[cells$cell %in% strsplit(ONLY, ",")[[1]], ]

dir.create(ROOT, recursive = TRUE, showWarnings = FALSE)
write.csv(cells, file.path(ROOT, sprintf("cells_%s.csv", SET)), row.names = FALSE)

for (i in seq_len(nrow(cells))) {
  cl <- cells[i, ]
  for (split in c("train", "test")) dir.create(file.path(ROOT, split, cl$cell), recursive = TRUE, showWarnings = FALSE)
  for (rep in seq_len(REPS)) {
    f <- function(split) file.path(ROOT, split, cl$cell, sprintf("sim_data_ident_%s_rep%d.rds", cl$cell, rep))
    if (file.exists(f("train")) && file.exists(f("test"))) next
    set.seed(1000 * cl$position + rep)
    d <- generate_factor_data_overlap(cl$n, rep(P_L, cl$L), theta_deg = cl$theta,
                                      overlap = cl$overlap, a_dir = cl$a_dir, outcome = cl$outcome,
                                      strong_view1 = cl$strong_view1, shift_t = cl$shift_t)
    d$cell <- cl$cell; d$rep <- rep
    d$oracle <- overlap_oracle(d)
    te <- generate_factor_data_overlap_testing(N_TEST, d)
    saveRDS(d, f("train")); saveRDS(te, f("test"))
  }
  cat(sprintf("%-40s %d reps\n", cl$cell, REPS))
}
