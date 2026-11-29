#!/bin/bash
#SBATCH --job-name=submit-tier2
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=1-00:00:00
#SBATCH --output=submit_tier2_%j.out
#
# CPU-only helper. biggpu allows 6 submitted jobs per user and all 6 are in use, so this retries
# every 10 minutes until a slot frees (when bw-B 88157 ends), then submits the Blackwell Tier 2
# (PPO-Lag, lambda_lr 0.000625 = the paper's rate per answer) after bw-C2 88159.

cd "$HOME/Safe-RL-MinMax/safe-rlhf"
for i in $(seq 1 140); do
	if j=$(sbatch --parsable --job-name=bw-PPOLag --dependency=afterany:88159 \
	        --export=ALL,LAMBDA_LR=0.000625 scripts/bw-one.sbatch PPOLag 0.54 2>&1); then
		echo "$(date): submitted bw-PPOLag as job $j"
		exit 0
	fi
	echo "$(date): attempt $i not accepted yet: $j"
	sleep 600
done
echo "$(date): gave up after 140 attempts"
exit 1
