#!/bin/bash
#SBATCH --job-name=ident_jafar
#SBATCH --account=pi_huazhou
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --constraint="intel-gold-6140|intel-gold-6240|intel-gold-6442Y|intel-xeon6-6736P"
#SBATCH --array=1-90
#SBATCH --output=cluster/logs/ident_jafar.%A_%a.out
##SBATCH --mail-user=CHANGE_ME@mail
##SBATCH --mail-type=END,FAIL

# ---------------------------------------------------------------------------
# Hoffman2 Slurm array job: JAFAR (Gibbs sampler, D-CUSP prior) on the identification-study
# pilot, the MCMC baseline for the full VIPER model (R/identification_jafar.R). Same task
# numbering as cluster/submit_identification.slurm; needs the same data and the jafar R
# package (cluster/setup_hoffman2.sh installs it). One chain per dataset, 20000 iterations,
# 15000 burn-in, thin 10 (jafar defaults); ~10 min per task locally at n = 500, p = 2 x 500.
# Output: sim/results/identification/pilot/jafar/<cell>_rep<r>.csv.
# ---------------------------------------------------------------------------

echo "Task $SLURM_ARRAY_TASK_ID of job $SLURM_ARRAY_JOB_ID started on $(hostname -s) at $(date)"
source cluster/hoffman2_env.sh

Rscript R/identification_jafar.R --set "${IDENT_SET:-pilot}" --task-id "$SLURM_ARRAY_TASK_ID"
status=$?
echo "Task $SLURM_ARRAY_TASK_ID ended at $(date) (exit status $status)"
exit $status
