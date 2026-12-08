#!/bin/bash
#SBATCH --job-name=submit-later
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=200M
#SBATCH --time=00:10:00
#SBATCH --output=submit_later_%j.out
# Submits one queued-but-blocked GPU job once a biggpu submit slot is free (QOS allows 6 per user).
#   usage: sbatch --dependency=afterany:<job that frees a slot> submit-later.sbatch AFTER_NAME NAME ARGS...
# AFTER_NAME = job name the new job waits for (afterany), looked up now because its id was unknown.
set -uo pipefail
cd "$HOME/Safe-RL-MinMax/safe-rlhf"
AFTER=$(squeue -h -u "$USER" -n "$1" -o %i | head -1); NAME=$2; shift 2
[ -n "$AFTER" ] || { echo "no queued job named the AFTER name; submitting without a dependency"; }
echo "$(date): submitting $NAME after ${AFTER:-nothing}: $*"
sbatch -J "$NAME" ${AFTER:+--dependency=afterany:$AFTER} "$@"
squeue -u "$USER" -o "%i %j %T %R"
