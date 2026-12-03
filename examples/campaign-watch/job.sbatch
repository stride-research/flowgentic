#!/bin/bash
# The resume job the watcher submits: it names the job and adds
# FLOWGENTIC_CAMPAIGN and FLOWGENTIC_EPOCH to the environment it passes on,
# where FLOWGENTIC_ROOT and FLOWGENTIC_PYTHON are set too. Give the partition
# (and the account, if needed) with the watcher's --sbatch-args.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out
set -euo pipefail
"${FLOWGENTIC_PYTHON:-python}" "${FLOWGENTIC_DEMO_DIR:-$SLURM_SUBMIT_DIR}/job.py"
