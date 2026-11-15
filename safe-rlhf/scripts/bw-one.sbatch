#!/bin/bash
#SBATCH --job-name=bw-one
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --exclude=mscluster[106-109]
#SBATCH --time=3-00:00:00
#SBATCH --output=bw_one_%x_%j.out
#
# One training arm on whichever RTX PRO 6000 Blackwell node is free (110, 111 or 112; the
# exclusion leaves only those in biggpu, so every arm runs on the same GPU type).
#   usage: sbatch --job-name=bw-B bw-one.sbatch ARM FRACTION     (see scripts/bw-arm.sh)

set -uo pipefail
cd "$HOME/Safe-RL-MinMax/safe-rlhf"
bash scripts/bw-arm.sh "$1" "$2"
