"""Turn the hand-corrected labels into an nnU-Net v2 dataset (nothing is trained here).

Only slices marked done=1 in labels_progress.csv become labels; every other slice is "ignore" (2),
so an uncorrected draft can never be used as ground truth. A case with no done slice, or without
label.nii.gz, stops the conversion.

  uv run python scripts/tn3_to_nnunet.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from lungvfm import fibrosis
from lungvfm.config import load_settings
from lungvfm.io.nifti import array_to_image, write_image

DATASET = "Dataset501_OSICFibrosis"


class LabelError(ValueError):
    pass


def case_label(folder: Path, slices: list[int]):
    """(image, label array) with everything outside the done slices set to ignore."""
    if not slices:
        raise LabelError(f"{folder.name}: no slice is marked done=1")
    if not (folder / "label.nii.gz").is_file():
        raise LabelError(f"{folder.name}: label.nii.gz is missing")
    image = sitk.ReadImage(str(folder / "ct.nii.gz"))
    drawn = sitk.ReadImage(str(folder / "label.nii.gz"))
    same = (
        drawn.GetSize() == image.GetSize()
        and np.allclose(drawn.GetSpacing(), image.GetSpacing(), atol=1e-4)
        and np.allclose(drawn.GetOrigin(), image.GetOrigin(), atol=1e-2)
        and np.allclose(drawn.GetDirection(), image.GetDirection(), atol=1e-4)
    )
    if not same:
        raise LabelError(f"{folder.name}: label.nii.gz is not on the grid of ct.nii.gz")
    values = sitk.GetArrayFromImage(drawn)
    if not np.isin(values, (0, 1, 2)).all():
        raise LabelError(f"{folder.name}: label values must be 0, 1 or 2")
    label = np.full(values.shape, fibrosis.LABEL_IGNORE, dtype=np.uint8)
    label[slices] = values[slices]
    return image, label


def convert(labels_dir: Path, out: Path, split: dict) -> int:
    rows = fibrosis.read_progress(labels_dir / "labels_progress.csv")
    cases = {}
    for part, names in split.items():
        for case_id in names:  # read everything first: no half-written dataset
            done = fibrosis.done_slices(rows, case_id)
            cases[case_id] = (part, *case_label(labels_dir / part / case_id, done))
    for case_id, (part, image, label) in cases.items():
        suffix = "Tr" if part == "train" else "Ts"
        write_image(image, out / f"images{suffix}" / f"{case_id}_0000.nii.gz")
        write_image(array_to_image(label, image), out / f"labels{suffix}" / f"{case_id}.nii.gz")
    meta = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "fibrosis": 1, "ignore": 2},
        "numTraining": len(split["train"]),
        "file_ending": ".nii.gz",
    }
    (out / "dataset.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return len(cases)


def main(argv=None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out", type=Path, default=settings.data_dir / "nnunet" / "nnUNet_raw" / DATASET
    )
    args = parser.parse_args(argv)
    try:
        n = convert(fibrosis.labeling_dir(settings.storage_dir), args.out, fibrosis.load_split())
    except LabelError as error:
        print(f"Not converted: {error}")
        return 1
    print(f"{n} cases written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
