#!/bin/bash
#SBATCH --job-name=bw-pair
#SBATCH --partition=biggpu
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --nodelist=mscluster110,mscluster111
#SBATCH --time=3-00:00:00
#SBATCH --output=bw_pair_%j.out
#
# Two training arms in parallel inside ONE job, one per RTX PRO 6000 Blackwell node. The biggpu
# QOS allows one running job per user but two nodes, so this is how two arms run at once.
#   usage: sbatch bw-pair.sbatch ARM1 FRACTION1 ARM2 FRACTION2
# Each arm logs to bw_<ARM>_<jobid>.out; see scripts/bw-arm.sh for the settings.

set -uo pipefail
A1=$1; F1=$2; A2=$3; F2=$4
cd "$HOME/Safe-RL-MinMax/safe-rlhf"
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
echo "job $SLURM_JOB_ID: $A1 ($F1) on ${NODES[0]}, $A2 ($F2) on ${NODES[1]}"; date
srun --nodes=1 --ntasks=1 --cpus-per-task=12 -w "${NODES[0]}" --output="bw_${A1}_%j.out" bash scripts/bw-arm.sh "$A1" "$F1" &
P1=$!
srun --nodes=1 --ntasks=1 --cpus-per-task=12 -w "${NODES[1]}" --output="bw_${A2}_%j.out" bash scripts/bw-arm.sh "$A2" "$F2" &
P2=$!
wait "$P1"; E1=$?
wait "$P2"; E2=$?
echo "$A1 exit $E1, $A2 exit $E2"; date
