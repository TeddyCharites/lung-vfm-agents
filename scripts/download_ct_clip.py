"""Download CT-CLIP (code at a pinned commit, weights and text-encoder files at pinned revisions).

The weights live in the gated CT-RATE dataset: accept its terms on Hugging Face and run
`huggingface-cli login` first. About 1.8 GB. CC BY-NC-SA 4.0: research only, cite, do not
redistribute.

  uv run python scripts/download_ct_clip.py
"""

import shutil
import subprocess
import sys

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import GatedRepoError

from lungvfm.config import load_settings
from lungvfm.models import ct_clip


def git(*args: str) -> None:
    subprocess.run(["git", *args], check=True)


def clone_code(target) -> None:
    commit = target / ct_clip.COMMIT_FILE
    if commit.is_file() and commit.read_text(encoding="utf-8").strip() == ct_clip.CODE_COMMIT:
        return
    if target.exists():
        shutil.rmtree(target)  # this script's own folder, stale or half downloaded
    git("clone", "--quiet", ct_clip.CODE_REPO, str(target))
    git("-C", str(target), "checkout", "--quiet", ct_clip.CODE_COMMIT)
    commit.write_text(ct_clip.CODE_COMMIT, encoding="utf-8")


def main() -> int:
    models = load_settings().data_dir / "models"
    ct_clip.text_dir(models).mkdir(parents=True, exist_ok=True)
    clone_code(ct_clip.source_dir(models))
    for name in ct_clip.TEXT_FILES:
        hf_hub_download(
            ct_clip.TEXT_REPO, name, revision=ct_clip.TEXT_REVISION,
            local_dir=ct_clip.text_dir(models),
        )  # fmt: skip
    weights = ct_clip.weights_path(models)
    try:
        expected = HfApi().get_paths_info(
            ct_clip.HF_REPO, [ct_clip.CHECKPOINT], repo_type="dataset",
            revision=ct_clip.HF_REVISION,
        )[0].lfs.sha256  # fmt: skip
        if not weights.is_file():
            cached = hf_hub_download(
                ct_clip.HF_REPO, ct_clip.CHECKPOINT, repo_type="dataset",
                revision=ct_clip.HF_REVISION, local_dir=ct_clip.root_dir(models) / "_hf",
            )  # fmt: skip
            shutil.move(cached, weights)
    except GatedRepoError:
        print(
            f"Accept the terms at https://huggingface.co/datasets/{ct_clip.HF_REPO} and log in "
            "with `huggingface-cli login`, then run this again.",
            file=sys.stderr,
        )
        return 1
    if ct_clip.file_sha256(weights) != expected:
        print(f"Checksum mismatch: delete {weights} and run this again.", file=sys.stderr)
        return 1
    print(f"CT-CLIP ready in {ct_clip.root_dir(models)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
