"""Download the RetinaNet weights of the MONAI bundle (84 MB) into $DATA_DIR/models.

    uv run python scripts/download_retinanet.py

Pinned to one Hugging Face commit and checked against its SHA-256.
"""

import shutil
import sys
import urllib.request

from lungvfm.config import load_settings
from lungvfm.models import retinanet

URL = (
    f"https://huggingface.co/MONAI/{retinanet.BUNDLE_NAME}/resolve/"
    f"{retinanet.BUNDLE_REVISION}/models/{retinanet.WEIGHTS_FILE}"
)


def main() -> int:
    target = retinanet.weights_path(load_settings().data_dir / "models")
    if target.is_file() and retinanet.file_sha256(target) == retinanet.WEIGHTS_SHA256:
        print("Weights already present and verified.")
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=60) as response, open(part, "wb") as handle:
        shutil.copyfileobj(response, handle)
    if retinanet.file_sha256(part) != retinanet.WEIGHTS_SHA256:
        part.unlink()
        print("SHA-256 mismatch: file discarded.", file=sys.stderr)
        return 1
    part.replace(target)
    print("Weights downloaded and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
