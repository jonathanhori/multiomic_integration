#!/bin/bash
#SBATCH --job-name=ident_viper
#SBATCH --account=pi_huazhou
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --constraint="intel-gold-6140|intel-gold-6240|intel-gold-6442Y|intel-xeon6-6736P"
#SBATCH --array=1-90
#SBATCH --output=cluster/logs/ident_viper.%A_%a.out
##SBATCH --mail-user=CHANGE_ME@mail
##SBATCH --mail-type=END,FAIL

# ---------------------------------------------------------------------------
# Hoffman2 Slurm array job: identification study for the full VIPER model, PILOT
# (python/sim_run_identification.py; docs/identification_study.md).
#
# Data first (once, ~2 min; on a compute node: qrsh / srun --pty bash):
#   source cluster/hoffman2_env.sh && Rscript R/generate_identification_data.R --set pilot
# Then from the repository root:
#   sbatch cluster/submit_identification.slurm
#   sbatch cluster/submit_identification_jafar.slurm      (JAFAR on the same tasks)
#
# One task per (cell, replicate): 18 cells x 5 replicates = 90
# (python python/sim_run_identification.py --set pilot --list). Per task: VIPER with the
# generating outcome version from 3 starts, the other version from 1 start, and in the
# addendum cells shared_column_shrinkage=True from 3 starts (4 or 7 fits, ~1-2 min each
# at n = 500, p = 2 x 500, max 400 epochs). Output:
# sim/results/identification/pilot/{scores,truth}/<cell>_rep<r>.csv; a finished task is
# skipped on resubmission. For the full grid: --set full and --array=1-2120 through
# cluster/feed_array.slurm (after the pilot is reviewed).
# ---------------------------------------------------------------------------

echo "Task $SLURM_ARRAY_TASK_ID of job $SLURM_ARRAY_JOB_ID started on $(hostname -s) at $(date)"
source cluster/hoffman2_env.sh

python python/sim_run_identification.py --set "${IDENT_SET:-pilot}" --task-id "$SLURM_ARRAY_TASK_ID"
status=$?
echo "Task $SLURM_ARRAY_TASK_ID ended at $(date) (exit status $status)"
exit $status   # so Slurm marks a crashed task FAILED, not COMPLETED
