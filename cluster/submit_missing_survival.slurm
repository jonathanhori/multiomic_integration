#!/bin/bash
#SBATCH --job-name=missing_surv
#SBATCH --account=pi_huazhou
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --constraint="intel-gold-6140|intel-gold-6240|intel-gold-6442Y|intel-xeon6-6736P"
# (MOFA's Python backend dies with "illegal instruction" on the old E5-2650v2 / E5-2670
#  nodes; these CPU types ran it fine, 2026-11-30)
#SBATCH --array=1-1152
#SBATCH --output=cluster/logs/missing_surv.%A_%a.out
##SBATCH --mail-user=CHANGE_ME@mail
##SBATCH --mail-type=END,FAIL

# ---------------------------------------------------------------------------
# Hoffman2 Slurm array job: missing-data study for VIPER-Shared, right-censored outcome
# (log-normal AFT; survival data S1 random censoring 0.3): M0 complete (+ M4 test-time
# missing view), M2, M3, M5, M6
# (python/sim_run_missing_survival.py; docs/viper_shared_extensions_design.md §3).
#
# Before the first submission: cluster/setup_hoffman2.sh (environment, MOFA2), and set
# --account above to your group's Slurm account. Submit from the repository root:
#   h2 validate cluster/submit_missing.slurm
#   h2 submit   cluster/submit_missing.slurm
# (or through cluster/feed_array.slurm to stay under the 500-job limit).
#
# One task per condition (python python/sim_run_missing_survival.py --list): 24 cells
# (n {100,200,500} x P {600,3000} x c {1,3,5,10}) x 16 scenario levels (M0 complete +
# M4 test-time missing view; M2 missing entries in views 2-3, pi
# {0.1,0.3,0.5} x genomics driver {risk, purity}; M3 whole views random / monotone /
# mar_risk x rho {0.2,0.4}; M5 combined; M6 proteomics detection
# limit, pure / with random) = 384 tasks, 10 replicates each. Each task generates its
# complete data if missing, applies the missingness (python/missingness.py) and fits, per
# replicate: VIPER with the masked likelihood (local inference on the masked and the
# complete test set, closed form, scores + OLS), VIPER complete-case (M3), VIPER on
# mean-imputed data (the existing pipeline), SVD-impute + PCA5/15 + OLS, ridge, MOFA2 with
# NA and on mean-imputed data. Output: sim/results/missing_study_survival/scores/<cond>.csv (resumable by replicate: a task
# that hits the time limit can simply be resubmitted). Gaussian arm:
# cluster/submit_missing.slurm. Methods here: VIPER log-normal AFT (masked; local and
# closed form), complete-case, mean-imputed, SVD-impute + PCA + AFT, MOFA2 + AFT (with NA and
# mean-imputed), coxnet.
#
# Factor settings (2026-12-14): ids 1-384 are the single-factor design above; 385-768
# repeat every scenario level on the two_factor data (strong + weak factor) and 769-1152 on
# the high_pve data (weak factor + a predictive factor as large as the nuisance ones), both
# at omega_2 = 0.5. Through the feeder: ... feed_array.slurm <this script> 385 1152.
#
# Time: ~6-9 min per replicate at n = 100, P = 600 locally (masked tasks: three VIPER
# fits; M0 tasks: one fit and eight local inferences); larger cells scale roughly with n x P.
# ---------------------------------------------------------------------------

echo "Task $SLURM_ARRAY_TASK_ID of job $SLURM_ARRAY_JOB_ID started on $(hostname -s) at $(date)"
source cluster/hoffman2_env.sh

python python/sim_run_missing_survival.py --task-id "$SLURM_ARRAY_TASK_ID"
status=$?
echo "Task $SLURM_ARRAY_TASK_ID ended at $(date) (exit status $status)"
exit $status   # so Slurm marks a crashed task FAILED, not COMPLETED
