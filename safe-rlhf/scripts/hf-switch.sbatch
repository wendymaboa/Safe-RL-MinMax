#!/bin/bash
#SBATCH --job-name=hf-switch
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00
#SBATCH --output=hf_switch_%j.out
#
# Finish hf-move (97980): the copy completed but some files kept the copy time as mtime, so its
# strict check failed. Here: sizes must match everywhere, every file whose only difference is the
# mtime is compared byte by byte, and only then is ~/.cache/huggingface switched. Deletes nothing.
set -uo pipefail
SRC=/home-mscluster/$USER/hf_home
DST=/datasets/$USER/hf_home
LINK=$HOME/.cache/huggingface
L=$(mktemp) || exit 1; trap 'rm -f "$L"' EXIT
fail() { echo "VERIFY FAILED: $1; link left unchanged"; exit 1; }
echo "node: $(hostname)  started: $(date)"
rsync -aHn --exclude=/xet/ --out-format='%i %n' "$SRC/" "$DST/" > "$L" || fail "rsync dry run"
other=$(grep -v '^\.d' "$L" | grep -vc '^>f\.\.t\.\.\.\.\.\. ')
echo "timestamp-only files: $(grep -c '^>f\.\.t\.\.\.\.\.\. ' "$L"), other differences: $other"
[ "$other" -eq 0 ] || fail "non-timestamp differences"
n=0
while IFS= read -r f; do
	nice -n 19 ionice -c3 cmp -- "$SRC/$f" "$DST/$f" || fail "content differs or unreadable: $f"
	n=$((n+1))
done < <(grep '^>f\.\.t\.\.\.\.\.\. ' "$L" | cut -d' ' -f2-)
echo "byte-identical: $n files"
[ "$n" -eq "$(grep -c '^>f\.\.t\.\.\.\.\.\. ' "$L")" ] || fail "not every listed file was compared"
n_src=$(find "$SRC" -path "$SRC/xet" -prune -o \( -type f -o -type l \) -print | wc -l)
n_dst=$(find "$DST" \( -type f -o -type l \) -print | wc -l)
echo "files+links src $n_src dst $n_dst"; [ "$n_src" -eq "$n_dst" ] || fail "file counts"
bad=$(find "$DST/hub" -xtype l | wc -l); bad_src=$(find "$SRC/hub" -xtype l | wc -l)
echo "broken links: new $bad, original $bad_src"; [ "$bad" -le "$bad_src" ] || fail "broken links"
ln -sfn "$DST" "$LINK.new" && mv -T "$LINK.new" "$LINK" || fail "link swap"
echo "link now: $(readlink "$LINK")"
echo "finished: $(date)"
