import sys

import numpy as np
import pytest
import SimpleITK as sitk

from lungvfm import fibrosis
from lungvfm.config import REPO_ROOT
from lungvfm.io.nifti import array_to_image, write_image

sys.path.insert(0, str(REPO_ROOT / "data"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import make_draft_fibrosis as drafts  # noqa: E402
import osic_select  # noqa: E402
import tn3_to_nnunet as convert  # noqa: E402


def meta(i, z=1.0, suspect=False, status="ok"):
    return {"case_id": f"case-{i:02d}", "status": status, "lung_status": "ok",
            "hu_suspect": suspect, "spacing_mm": [0.7, 0.7, z]}  # fmt: skip


def test_selection_skips_suspect_cases_and_prefers_thin_slices():
    metas = [meta(i, z=1.0 + i / 10) for i in range(22)]
    metas += [meta(30, z=0.5, suspect=True), meta(31, z=0.5, status="error")]
    cases, counts = osic_select.select(metas)
    assert len(cases) == 20 and "case-30" not in cases and "case-21" not in cases
    assert counts["excluded_hu_suspect"] == 1 and counts["usable"] == 22
    split = osic_select.split_cases(cases)
    assert split == osic_select.split_cases(cases[::-1])
    assert len(split["train"]) == len(split["test"]) == 10
    assert not set(split["train"]) & set(split["test"])


def lung_and_ct():
    ct = np.full((30, 64, 64), -850, dtype=np.int16)
    lung = np.zeros((30, 64, 64), dtype=np.uint8)
    lung[5:25, 8:56, 8:56] = 1
    ct[8, 10:30, 10:14] = -400  # dense, next to the pleura
    ct[20, 30:36, 30:36] = -400  # dense, central, upper lung
    return lung, ct


def test_candidates_are_dense_subpleural_or_basal():
    lung, ct = lung_and_ct()
    region = fibrosis.candidate_region(ct, lung, (1.0, 1.0, 1.0))
    assert region[8].any() and not region[20].any()
    assert fibrosis.slice_boxes(region[8], (1.0, 1.0, 1.0)) == []  # 80 mm2 is too small
    assert fibrosis.slice_boxes(region[8], (2.0, 2.0, 1.0)) == [(10, 10, 14, 30)]
    slices = fibrosis.planned_slices(lung)
    assert len(slices) == 12 and 5 <= slices[0] < slices[-1] <= 24


class FakeSegmenter:
    def __init__(self):
        self.prompted = []

    def segment(self, ct, boxes):
        self.prompted += [b.start[2] for b in boxes.values()]
        masks = {}
        for number, box in boxes.items():
            mask = np.zeros(ct.shape, bool)
            mask[:, box.start[1] : box.end[1], box.start[0] : box.end[0]] = True
            masks[number] = mask
        return type("S", (), {"masks": masks})()


@pytest.fixture
def cases(tmp_path):
    preprocessed, out = tmp_path / "preprocessed", tmp_path / "labeling"
    lung, ct = lung_and_ct()
    ct[:, 8:56, 8:20] = -400
    split = {"train": ["case-a"], "test": ["case-b"]}
    for name in ("case-a", "case-b"):
        image = sitk.GetImageFromArray(ct)
        image.SetSpacing((2.0, 2.0, 1.5))
        write_image(image, preprocessed / name / "image.nii.gz")
        write_image(array_to_image(lung, image), preprocessed / name / "lung_mask.nii.gz")
    drafts.setup(preprocessed, out, split)
    return preprocessed, out, split


def test_drafts_exist_for_training_cases_only(cases):
    preprocessed, out, split = cases
    segmenter = FakeSegmenter()
    assert drafts.make_drafts(segmenter, preprocessed, out, split) == 0
    assert (out / "train" / "case-a" / "draft.nii.gz").is_file()
    assert not (out / "test" / "case-b" / "draft.nii.gz").exists()
    assert (out / "test" / "case-b" / "ct.nii.gz").is_file()
    draft = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "train" / "case-a" / "draft.nii.gz")))
    planned = {int(r["slice"]) for r in fibrosis.read_progress(out / "labels_progress.csv")
               if r["case_id"] == "case-a"}  # fmt: skip
    assert set(np.flatnonzero(draft.any(axis=(1, 2)))) <= planned
    assert set(segmenter.prompted) <= planned


def mark_done(out, case_id, slices):
    path = out / "labels_progress.csv"
    rows = path.read_text().splitlines()
    for i, row in enumerate(rows):
        fields = row.split(",")
        if fields[0] == case_id and int(fields[2]) in slices:
            fields[3] = "1"
            rows[i] = ",".join(fields)
    path.write_text("\n".join(rows) + "\n")


def test_only_slices_marked_done_become_labels(cases, tmp_path):
    preprocessed, out, split = cases
    for part, names in split.items():
        for name in names:
            image = sitk.ReadImage(str(out / part / name / "ct.nii.gz"))
            label = np.zeros(sitk.GetArrayFromImage(image).shape, np.uint8)
            label[:, 8:20, 8:20] = 1
            write_image(array_to_image(label, image), out / part / name / "label.nii.gz")
    with pytest.raises(convert.LabelError, match="done"):
        convert.convert(out, tmp_path / "nn", split)
    assert not (tmp_path / "nn").exists()
    first = int(fibrosis.read_progress(out / "labels_progress.csv")[0]["slice"])
    mark_done(out, "case-a", {first})
    mark_done(out, "case-b", {first})
    assert convert.convert(out, tmp_path / "nn", split) == 2
    label = sitk.GetArrayFromImage(
        sitk.ReadImage(str(tmp_path / "nn" / "labelsTr" / "case-a.nii.gz"))
    )
    assert set(np.unique(label[first])) == {0, 1}
    assert (np.delete(label, first, axis=0) == 2).all()
    assert (tmp_path / "nn" / "imagesTs" / "case-b_0000.nii.gz").is_file()
    assert '"ignore": 2' in (tmp_path / "nn" / "dataset.json").read_text()


def test_setup_never_overwrites_the_progress_file(cases):
    preprocessed, out, split = cases
    (out / "labels_progress.csv").write_text("case_id,split,slice,done,annotator,note\nmine\n")
    drafts.setup(preprocessed, out, split)
    assert "mine" in (out / "labels_progress.csv").read_text()
