#!/bin/bash
#SBATCH --job-name=hf-del
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=02:00:00
#SBATCH --output=hf_del_%j.out
#
# Delete the old Hugging Face cache on /home, after re-checking that /datasets holds all of it
# (xet/ is a disposable download cache and was never copied).
set -uo pipefail
SRC=/home-mscluster/wmaboa/hf_home
DST=/datasets/wmaboa/hf_home
stop() { echo "NOT DELETED: $1"; exit 1; }
[ "$(readlink -f /home-mscluster/wmaboa/.cache/huggingface)" = "$DST" ] || stop "link not on $DST"
[ -d "$SRC" ] && [ ! -L "$SRC" ] && [ "$(readlink -f "$SRC")" = "$SRC" ] || stop "unexpected source"
[ "$(stat -c %U "$SRC")" = wmaboa ] || stop "owner"
out=$(rsync -aHn --exclude=/xet/ --out-format='%i %n' "$SRC/" "$DST/") || stop "dry run"
other=$(printf '%s\n' "$out" | grep -v '^\.d' | grep -v '^$' | grep -vc '^>f\.\.t\.\.\.\.\.\. ')
[ "$other" -eq 0 ] || { printf '%s\n' "$out" | grep -v '^>f\.\.t' | head; stop "$other differences"; }
echo "new copy complete; deleting $SRC: $(date)"
nice -n 19 ionice -c3 rm -rf --one-file-system -- "$SRC" || stop "rm reported errors"
[ -e "$SRC" ] && stop "still exists"
echo "deleted: $(date); new copy has $(find "$DST" \( -type f -o -type l \) | wc -l) files+links, $(find "$DST/hub" -xtype l | wc -l) broken links"
