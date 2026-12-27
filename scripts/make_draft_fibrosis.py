"""Prepare the labelling folders of TN3; MedSAM2 draft masks for the 10 TRAINING cases only.

Folders are written to STORAGE_DIR/labeling/tn3/{train,test}/<case_id>/. Test cases get the image
and no draft: they are labelled from scratch. Existing files of yours (label.nii.gz,
labels_progress.csv) are never overwritten.

  uv run python scripts/make_draft_fibrosis.py --setup-only   # images and progress file, no GPU
  uv run python scripts/make_draft_fibrosis.py                # also the training drafts (GPU)
"""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from lungvfm import fibrosis
from lungvfm.config import load_settings
from lungvfm.io.nifti import array_to_image, write_image
from lungvfm.models import medsam2
from lungvfm.safelog import describe_error, setup_safe_logging
from lungvfm.schemas import Box3D


def read(path: Path):
    image = sitk.ReadImage(str(path))
    return image, sitk.GetArrayFromImage(image)


def setup(preprocessed: Path, out: Path, split: dict) -> None:
    progress = out / "labels_progress.csv"
    rows = []
    for part, cases in split.items():
        for case_id in cases:
            folder = out / part / case_id
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / "ct.nii.gz").is_file():
                shutil.copy(preprocessed / case_id / "image.nii.gz", folder / "ct.nii.gz")
            _, lung = read(preprocessed / case_id / "lung_mask.nii.gz")
            rows += [
                {"case_id": case_id, "split": part, "slice": k, "done": 0,
                 "annotator": "", "note": ""}
                for k in fibrosis.planned_slices(lung)
            ]  # fmt: skip
    if progress.is_file():
        return
    with open(progress, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fibrosis.PROGRESS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def draft_case(segmenter, ct: np.ndarray, lung: np.ndarray, spacing, slices: list[int]):
    """0/1 mask with a MedSAM2 proposal on the planned slices, kept inside the lungs."""
    candidates = fibrosis.candidate_region(ct, lung, spacing)
    draft = np.zeros(ct.shape, dtype=np.uint8)
    for k in slices:
        boxes = {
            number: Box3D(start=(x0, y0, k), end=(x1, y1, k + 1))
            for number, (x0, y0, x1, y1) in enumerate(
                fibrosis.slice_boxes(candidates[k], spacing), start=1
            )
        }
        if not boxes:
            continue
        for mask in segmenter.segment(ct, boxes).masks.values():
            draft[k][mask[k] & (lung[k] > 0)] = fibrosis.LABEL_FIBROSIS
    return draft


def make_drafts(segmenter, preprocessed: Path, out: Path, split: dict, overwrite=False) -> int:
    rows = fibrosis.read_progress(out / "labels_progress.csv")
    failed = 0
    for number, case_id in enumerate(split["train"], start=1):  # never split["test"]
        target = out / "train" / case_id / "draft.nii.gz"
        if target.is_file() and not overwrite:
            continue
        try:
            image, ct = read(preprocessed / case_id / "image.nii.gz")
            _, lung = read(preprocessed / case_id / "lung_mask.nii.gz")
            slices = sorted(int(r["slice"]) for r in rows if r["case_id"] == case_id)
            draft = draft_case(segmenter, ct, lung, image.GetSpacing(), slices)
            write_image(array_to_image(draft, image), target)
            print(f"[{number}/{len(split['train'])}] {case_id}: {int(draft.sum())} voxels")
        except Exception as error:  # noqa: BLE001  go on with the other cases
            failed += 1
            print(f"[{number}/{len(split['train'])}] {case_id}: failed, {describe_error(error)}")
    return failed


def main(argv=None) -> int:
    setup_safe_logging()
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preprocessed", type=Path, default=settings.storage_dir / "preprocessed")
    parser.add_argument("--setup-only", action="store_true")
    parser.add_argument("--overwrite-drafts", action="store_true")
    args = parser.parse_args(argv)
    split = fibrosis.load_split()
    out = fibrosis.labeling_dir(settings.storage_dir)
    setup(args.preprocessed, out, split)
    print(f"labelling folders: {out}")
    if args.setup_only:
        return 0
    segmenter = medsam2.MedSam2Model(settings.data_dir / "models", settings.device)
    failed = make_drafts(segmenter, args.preprocessed, out, split, args.overwrite_drafts)
    print(f"model: {segmenter.info.name} {segmenter.info.version}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
