"""Positive control for TN2 (not part of it): pleural effusion, which CT-CLIP usually detects well.

20 volumes of the calibration half (10 positive, 10 negative, seed 0), one prompt pair in the
authors' wording. A high AUC shows the image pipeline is not broken as a whole; it says nothing
about small findings such as nodules, nor about the prompts TN2 uses. Needs a GPU; downloaded
volumes are deleted after scoring.

  uv run python eval/tn2_positive_control.py
"""

import json

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score
from tn2_screening import LISTING, SPLIT

from lungvfm.config import load_settings
from lungvfm.models import ct_clip
from lungvfm.safelog import setup_safe_logging

REPO = "ibrahimhamamci/CT-RATE"
COLUMN = "Pleural effusion"
PROMPTS = {"effusion": [[f"{COLUMN} is present.", f"{COLUMN} is not present."]]}
PER_CLASS, SEED = 10, 0


def main() -> None:
    setup_safe_logging()
    settings = load_settings()
    halves = json.loads(SPLIT.read_text(encoding="utf-8"))["halves"]
    listing = json.loads(LISTING.read_text(encoding="utf-8"))["volumes"]
    paths = {v["volume"]: v["path"] for v in listing}
    labels = pd.read_csv(
        hf_hub_download(
            REPO,
            "dataset/multi_abnormality_labels/valid_predicted_labels.csv",
            repo_type="dataset",
            revision=ct_clip.HF_REVISION,
        )
    ).set_index("VolumeName")
    rng = np.random.default_rng(SEED)
    names = sorted(halves["calibration"])
    chosen = []
    for value in (1, 0):
        pool = [n for n in names if labels.loc[n, COLUMN] == value]
        chosen += [pool[i] for i in rng.permutation(len(pool))[:PER_CLASS]]
    folder = settings.data_dir / "ct_rate" / "control"
    encoder = ct_clip.CtClipEncoder(settings.data_dir / "models", settings.device)
    truth, found = [], []
    for name in chosen:
        path = folder / paths[name]
        hf_hub_download(
            REPO, paths[name], repo_type="dataset", revision=ct_clip.HF_REVISION, local_dir=folder
        )
        result, _ = ct_clip.screen(encoder, path, PROMPTS)
        path.unlink()
        truth.append(int(labels.loc[name, COLUMN]))
        found.append(result.probabilities["effusion"])
        print(name, truth[-1], round(found[-1], 3), flush=True)
    print(f"n={len(truth)} positives={sum(truth)} AUC={roc_auc_score(truth, found):.3f}")


if __name__ == "__main__":
    main()
