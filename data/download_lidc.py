"""Download the LIDC-IDRI series listed in configs/splits/lidc_tn1.json with tcia_utils.

LIDC-IDRI is public on TCIA (CC BY 3.0), no login. Files go to $DATA_DIR/lidc/dicom/<SeriesUID>/.
  uv run python data/download_lidc.py --dry-run     # total GB only
  uv run python data/download_lidc.py               # run inside tmux; finished series are skipped
"""

import argparse
import json
import shutil
from pathlib import Path

from tcia_utils import nbia

from lungvfm.config import load_settings

LIST_FILE = Path(__file__).resolve().parents[1] / "configs" / "splits" / "lidc_tn1.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cases = json.loads(LIST_FILE.read_text(encoding="utf-8"))["cases"]
    total = sum(c["size_bytes"] for c in cases)
    print(f"{len(cases)} series, {total / 1e9:.1f} GB")
    if args.dry_run:
        return

    target = load_settings().data_dir / "lidc" / "dicom"
    target.mkdir(parents=True, exist_ok=True)
    todo = [c["series_uid"] for c in cases if not (target / c["series_uid"]).exists()]
    need = sum(c["size_bytes"] for c in cases if c["series_uid"] in todo) + 2_000_000_000
    if shutil.disk_usage(target).free < need:
        raise SystemExit(f"Not enough disk: need {need / 1e9:.0f} GB")
    print(f"{len(todo)} series still to download")
    if todo:
        nbia.downloadSeries(todo, input_type="list", path=str(target))


if __name__ == "__main__":
    main()
