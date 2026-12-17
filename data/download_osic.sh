#!/usr/bin/env bash
# Download OSIC Pulmonary Fibrosis Progression and keep only the CSVs + N chosen patients.
#
# Needs the Kaggle token at ~/.kaggle/access_token (the file is only checked for existence, never
# read or printed here) and acceptance of the competition rules on kaggle.com.
# The Kaggle zip is large and is NOT extracted whole: osic_extract.py reads straight from the zip.
# Peak disk = zip size + the extracted subset; it is printed at the end.
#
# Usage:  bash data/download_osic.sh [N_PATIENTS=30] [--keep-zip]
# Run inside tmux.
set -euo pipefail
source "$(dirname "$0")/_common.sh"
resolve_data_dir
require_cmd uv "Install uv first (see README)."

N="${1:-30}"
OUT="$DATA_DIR/osic"
ZIP="$OUT/osic-pulmonary-fibrosis-progression.zip"
mkdir -p "$OUT"
uv run kaggle --version >/dev/null 2>&1 || { echo "kaggle CLI missing: uv sync --extra data" >&2; exit 1; }
[ -f "$HOME/.kaggle/access_token" ] || { echo "Missing ~/.kaggle/access_token (Kaggle > Settings > API)." >&2; exit 1; }

# The size is not known before downloading, so require a generous margin (zip + extracted subset)
require_space "$OUT" 30000000000
[ -f "$ZIP" ] || uv run kaggle competitions download -c osic-pulmonary-fibrosis-progression -p "$OUT"

REPO="$(cd "$(dirname "$0")/.." && pwd)"
uv run python "$REPO/data/osic_extract.py" --zip "$ZIP" --out "$OUT" --n "$N" --seed 0 \
  --split-file "$REPO/configs/splits/osic_candidates.json"

if [ "${2:-}" != "--keep-zip" ]; then rm -f "$ZIP"; echo "Zip removed."; fi
