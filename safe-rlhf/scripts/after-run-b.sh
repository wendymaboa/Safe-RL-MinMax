#!/bin/bash
# Waits for Run B of job 83850 to end. If it exited cleanly with a saved adapter, cancels 83850
# before Run C does any work, then submits B's held-out evaluation. Job 83869 then gets node 108.
cd "$HOME/Safe-RL-MinMax/safe-rlhf" || exit 1
LOG=lr1e4_BC_83850.out
echo "watching from $(date)"
while true; do
	if grep -aq "Run C, MinMax" "$LOG"; then break; fi
	if out=$(squeue -h -u "$USER" -n lr1e4-BC -o %i 2>/dev/null) && [ -z "$out" ]; then
		echo "83850 left the queue before Run C started: nothing to do ($(date))"
		exit 1
	fi
	sleep 30
done
echo "Run C marker seen at $(date)"
grep -a "Run B exit" "$LOG"
if ! grep -aq "Run B exit: 0" "$LOG" || [ ! -f "$HOME/Safe-RL-MinMax/output/lr1e4_B/adapter_model.safetensors" ]; then
	echo "Run B did not end cleanly or has no adapter: leaving 83850 alone"
	exit 1
fi
scancel 83850 && echo "cancelled 83850 at $(date)"
sbatch scripts/eval-lr1e4-B.sbatch
