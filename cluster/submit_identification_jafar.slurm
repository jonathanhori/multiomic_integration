#!/bin/bash
#SBATCH --job-name=ident_jafar
#SBATCH --account=pi_huazhou
#SBATCH --time=3:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --constraint="intel-gold-6140|intel-gold-6240|intel-gold-6442Y|intel-xeon6-6736P"
#SBATCH --array=1-90
#SBATCH --output=cluster/logs/ident_jafar.%A_%a.out
##SBATCH --mail-user=CHANGE_ME@mail
##SBATCH --mail-type=END,FAIL

# ---------------------------------------------------------------------------
# Hoffman2 Slurm array job: JAFAR (Gibbs sampler, D-CUSP prior) on the identification-study
# pilot, the MCMC baseline for the full VIPER model (R/identification_jafar.R). Same task
# numbering as cluster/submit_identification.slurm; needs the same data and the jafar R
# package (cluster/setup_hoffman2.sh installs it). Four chains per dataset, run in parallel on
# the four cores; each 100000 iterations, 50000 burn-in, thin 50 (the jafar defaults mix too slowly);
# ~35 min per task locally at n = 500, p = 2 x 500. Convergence: split R-hat and bulk/tail ESS on rotation-
# invariant summaries (see the header of R/identification_jafar.R).
# Output: sim/results/identification/pilot/jafar/{<cell>_rep<r>.csv, diag/, trace/}.
# ---------------------------------------------------------------------------

echo "Task $SLURM_ARRAY_TASK_ID of job $SLURM_ARRAY_JOB_ID started on $(hostname -s) at $(date)"
source cluster/hoffman2_env.sh

# Rscript reads its script while it runs, so a git pull during the array would break running
# tasks: run a private copy.
SCRIPT=$(mktemp "${TMPDIR:-/tmp}/identification_jafar.XXXXXX.R")
cp R/identification_jafar.R "$SCRIPT"
Rscript "$SCRIPT" --set "${IDENT_SET:-pilot}" --task-id "$SLURM_ARRAY_TASK_ID"
status=$?
rm -f "$SCRIPT"
echo "Task $SLURM_ARRAY_TASK_ID ended at $(date) (exit status $status)"
exit $status
