#!/usr/bin/env bash
# Download LUNA16 subset0 + annotations.csv + candidates_V2.csv into $DATA_DIR/luna16, and
# annotations_excluded.csv from the official evaluation package evaluationScript.zip
# (LUNA16 challenge, Zenodo record 3723295, CC BY 4.0).
#
# subset0 is ONLY for checking that the RetinaNet pipeline runs end to end (the MONAI bundle was
# trained on LUNA16). Never use it to report detection performance (CLAUDE.md rule 5).
# candidates_V2.csv is also used to list the 888 LUNA16 series that TN1 must exclude from LIDC.
#
# Usage:  bash data/download_luna16.sh [--dry-run]
# Run inside tmux; wget -c resumes after an interrupted download.
set -euo pipefail
source "$(dirname "$0")/_common.sh"
resolve_data_dir
require_cmd wget "Install: sudo apt install wget"
require_cmd unzip "Install: sudo apt install unzip"
require_cmd awk

# NOTE: URLs come from the LUNA16 page (luna16.grand-challenge.org/Data) and could not be checked
# from the development sandbox (Zenodo returned 403). The script checks them with --spider first.
ZENODO="https://zenodo.org/records/3723295/files"
FILES=(subset0.zip annotations.csv candidates_V2.zip evaluationScript.zip)
OUT="$DATA_DIR/luna16"

total=0
for f in "${FILES[@]}"; do
  size=$(wget --spider --server-response "$ZENODO/$f?download=1" 2>&1 | awk 'tolower($1)=="content-length:"{s=$2} END{print s+0}')
  [ "$size" -gt 0 ] || { echo "Cannot read size of $f from $ZENODO. Check the URL on the LUNA16 page." >&2; exit 1; }
  echo "$f: $(( size / 1000000 )) MB"
  total=$(( total + size ))
done
echo "Download total: $(( total / 1000000000 )) GB; peak disk (zip + extracted) about $(( total * 2 / 1000000000 )) GB"
if [ "${1:-}" = "--dry-run" ]; then exit 0; fi
mkdir -p "$OUT"
require_space "$OUT" $(( total * 2 + 2000000000 ))

for f in "${FILES[@]}"; do
  wget -c -O "$OUT/$f" "$ZENODO/$f?download=1"
done

unzip -n -q "$OUT/candidates_V2.zip" -d "$OUT"
rm -f "$OUT/candidates_V2.zip"
# The zip may nest the csv in a folder: bring it up to $OUT, where the Python scripts look
if [ ! -f "$OUT/candidates_V2.csv" ]; then
  found=$(find "$OUT" -name candidates_V2.csv | head -1)
  [ -n "$found" ] || { echo "candidates_V2.csv not found after unzip." >&2; exit 1; }
  mv "$found" "$OUT/candidates_V2.csv"
fi
unzip -o -j -q "$OUT/evaluationScript.zip" evaluationScript/annotations/annotations_excluded.csv -d "$OUT"
rm -f "$OUT/evaluationScript.zip"
unzip -n -q "$OUT/subset0.zip" -d "$OUT"
rm -f "$OUT/subset0.zip"

echo "annotations.csv: $(tail -n +2 "$OUT/annotations.csv" | wc -l) nodule rows"
echo "candidates_V2: $(tail -n +2 "$OUT/candidates_V2.csv" | cut -d, -f1 | sort -u | wc -l) distinct series (expect 888)"
echo ".mhd files in subset0: $(find "$OUT/subset0" -name '*.mhd' | wc -l) (expect about 89)"
