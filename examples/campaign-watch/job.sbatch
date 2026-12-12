#!/bin/bash
# The resume job the watcher submits: it names the job and adds
# FLOWGENTIC_CAMPAIGN, FLOWGENTIC_EPOCH and FLOWGENTIC_JOB_DIR (this
# script's directory) to the environment it passes on, where FLOWGENTIC_ROOT
# and FLOWGENTIC_PYTHON are set too. Give the partition (and the account, if
# needed) as sbatch's options, after the script on the watcher's line.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --signal=B:TERM@60
#SBATCH --output=%x-%j.out
set -euo pipefail
# exec: Python gets the TERM Slurm sends 60 s before the limit, and leaves.
exec "${FLOWGENTIC_PYTHON:-python}" "$FLOWGENTIC_JOB_DIR/job.py"
