"""Fetch MedSAM2 (code at a pinned commit, one checkpoint of about 156 MB) into $DATA_DIR/models.

    uv run python scripts/download_medsam2.py

Code: github.com/bowang-lab/MedSAM2 (Apache 2.0). Weights: huggingface.co/wanglab/MedSAM2
(CC BY-SA 4.0), pinned to one revision and checked against their SHA-256. Needs git.
"""

import shutil
import subprocess
import sys
import urllib.request

from lungvfm.config import load_settings
from lungvfm.models import medsam2

URL = f"https://huggingface.co/{medsam2.HF_REPO}/resolve/{medsam2.HF_REVISION}/{medsam2.CHECKPOINT}"


def fetch_code(target) -> None:
    marker = target / medsam2.COMMIT_FILE
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == medsam2.CODE_COMMIT:
        print("Code already present.")
        return
    shutil.rmtree(target, ignore_errors=True)  # our own folder: a partial or older checkout
    subprocess.run(["git", "clone", "--quiet", medsam2.CODE_REPO, str(target)], check=True)
    subprocess.run(
        ["git", "-C", str(target), "checkout", "--quiet", medsam2.CODE_COMMIT], check=True
    )
    # The repository ships a prebuilt binary; we do not load it (hole filling is switched off)
    (target / "sam2" / "_C.so").unlink(missing_ok=True)
    marker.write_text(medsam2.CODE_COMMIT + "\n", encoding="utf-8")
    print(f"Code checked out at {medsam2.CODE_COMMIT[:8]}.")


def main() -> int:
    models_dir = load_settings().data_dir / "models"
    weights = medsam2.weights_path(models_dir)
    weights.parent.mkdir(parents=True, exist_ok=True)
    fetch_code(medsam2.source_dir(models_dir))
    if weights.is_file() and medsam2.file_sha256(weights) == medsam2.CHECKPOINT_SHA256:
        print("Weights already present and verified.")
        return 0
    part = weights.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=60) as response, open(part, "wb") as handle:
        shutil.copyfileobj(response, handle)
    if medsam2.file_sha256(part) != medsam2.CHECKPOINT_SHA256:
        part.unlink()
        print("SHA-256 mismatch: file discarded.", file=sys.stderr)
        return 1
    part.replace(weights)
    print("Weights downloaded and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
