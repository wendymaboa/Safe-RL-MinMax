#!/bin/bash
#SBATCH --job-name=hf-move
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=12:00:00
#SBATCH --output=hf_move_%j.out
#
# Move the Hugging Face cache off /home-mscluster onto /datasets, as the MOTD (26 March 2026) asks.
# 1. rsync, rate-limited to 40 MB/s so neither file server is hammered (~250 GB, about 2 h).
#    xet/ (a download-time chunk cache, unused with HF_HUB_DISABLE_XET=1) is not copied.
# 2. Verify with a metadata-only dry run (sizes + mtimes, no re-reading of the data) and file counts.
# 3. Only if both pass: point ~/.cache/huggingface at the new copy (one atomic symlink swap).
#    Running jobs keep reading files they already opened; new opens go to the identical copy.
# The old copy in ~/hf_home is NOT deleted here.
set -uo pipefail
SRC=/home-mscluster/$USER/hf_home/
DST=/datasets/$USER/hf_home/
LINK=$HOME/.cache/huggingface
echo "node: $(hostname)  started: $(date)"
echo "link now: $(readlink "$LINK")"
mkdir -p "$DST"
nice -n 19 ionice -c3 rsync -aH --partial --bwlimit=40m --exclude=/xet/ --info=stats2 "$SRC" "$DST" \
	|| { echo "RSYNC FAILED (rerun this job: it resumes)"; exit 1; }
echo "copied: $(date)"

changes=$(rsync -aHn --itemize-changes --exclude=/xet/ "$SRC" "$DST" | grep -v '^\.d' | wc -l)
n_src=$(find "${SRC%/}" -path "${SRC%/}/xet" -prune -o \( -type f -o -type l \) -print | wc -l)
n_dst=$(find "$DST" \( -type f -o -type l \) -print | wc -l)
echo "verify: differences $changes, files+links src $n_src dst $n_dst"
if [ "$changes" -ne 0 ] || [ "$n_src" -ne "$n_dst" ]; then
	echo "VERIFY FAILED: link left unchanged"; exit 1
fi
# The snapshot links must resolve inside the new copy (relative ../../blobs links).
bad=$(find "${DST%/}/hub" -xtype l | wc -l); bad_src=$(find "${SRC%/}/hub" -xtype l | wc -l)
echo "broken links: new copy $bad, original $bad_src"
[ "$bad" -le "$bad_src" ] || { echo "VERIFY FAILED: broken links, link left unchanged"; exit 1; }

ln -sfn "/datasets/$USER/hf_home" "$LINK.new" && mv -T "$LINK.new" "$LINK"
echo "link now: $(readlink "$LINK")"
ls "$LINK/hub" | head -3
echo "finished: $(date)"
