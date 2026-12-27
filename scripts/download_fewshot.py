"""Download the two candidate feature extractors of TN3 at pinned revisions.

uv run python scripts/download_fewshot.py
"""

import subprocess

from huggingface_hub import hf_hub_download

from lungvfm.config import load_settings
from lungvfm.models.fewshot import CT_FM, VOXELFM


def main() -> None:
    root = load_settings().data_dir / "models" / "fewshot"
    hf_hub_download(
        CT_FM["repo"], CT_FM["file"], revision=CT_FM["revision"], local_dir=root / "ct_fm"
    )
    for name in VOXELFM["files"]:
        hf_hub_download(
            VOXELFM["repo"], name, revision=VOXELFM["revision"], local_dir=root / "voxelfm"
        )
    code = root / "voxelfm" / "code"
    if not code.is_dir():
        subprocess.run(["git", "clone", "-q", VOXELFM["code"], str(code)], check=True)
    subprocess.run(["git", "-C", str(code), "checkout", "-q", VOXELFM["commit"]], check=True)
    print(f"models in {root}")


if __name__ == "__main__":
    main()
