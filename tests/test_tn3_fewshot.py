import sys

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from torch import nn

from lungvfm.config import REPO_ROOT
from lungvfm.io.nifti import write_image
from lungvfm.models import fewshot
from lungvfm.schemas import ModelInfo

sys.path.insert(0, str(REPO_ROOT / "eval"))
import tn3_fibrosis as tn3  # noqa: E402


class Toy(nn.Module):
    """Two channels at stride 4 that keep the intensity, so the head can learn."""

    def forward(self, hu):
        x = nn.functional.avg_pool3d((hu + 700) / 300, 4)
        return torch.cat([x, -x], 1)


def toy():
    return fewshot.Extractor(ModelInfo(name="toy", version="t"), 2, Toy())


def test_labelled_slices_survive_thin_slice_resampling():
    label = np.zeros((90, 20, 20), np.uint8)
    label[:, 5:10, 5:10] = 1
    out = fewshot.working_labels(label, [1, 44], (1.5, 1.5, 0.5))  # 3 input slices per output one
    known = torch.nonzero((out != 2).any(dim=2).any(dim=1)).flatten().tolist()
    assert known == [0, 15]
    assert set(out[0].unique().tolist()) == {0, 1}


def test_head_learns_only_from_labelled_voxels(monkeypatch):
    monkeypatch.setattr(fewshot, "PATCH", 32)
    ct = np.full((40, 40, 40), -850.0, np.float32)
    ct[:, :, :20] = -350
    label = (ct > -600).astype(np.uint8)
    spacing = (1.5, 1.5, 1.5)
    case = (fewshot.to_working(ct, spacing), fewshot.working_labels(label, [10, 30], spacing))
    head = fewshot.train_head(toy(), [case], 40, 1e-2, 0, "cpu", width=8)
    mask = fewshot.predict(toy(), head, ct, spacing, "cpu")
    assert mask.shape == ct.shape
    assert tn3.scores(mask, label, np.ones_like(label), [20])["dice"] > 0.8


def test_loss_ignores_unlabelled_voxels():
    logits = torch.zeros(1, 2, 2, 2, 2)
    labels = torch.full((1, 2, 2, 2), 2, dtype=torch.long)
    labels[0, 0] = 0
    changed = logits.clone()
    changed[:, :, 1] = 9.0  # only where labels are IGNORE
    changed[:, 0, 1] = -9.0
    assert fewshot.loss_on_labelled(logits, labels) == pytest.approx(
        fewshot.loss_on_labelled(changed, labels)
    )


def test_scores_leave_out_ignore_and_unlabelled_slices():
    label = np.zeros((3, 4, 4), np.uint8)
    label[1, 0] = 1
    label[1, 1] = 2
    pred = np.zeros_like(label)
    pred[1, :2] = 1  # half on fibrosis, half on ignore
    pred[0] = 1  # unlabelled slice
    result = tn3.scores(pred, label, np.ones_like(label), [1])
    assert result["dice"] == 1.0 and result["percent_truth"] == pytest.approx(100 / 3)
    assert np.isnan(tn3.scores(pred * 0, label * 0, np.ones_like(label), [1])["dice"])


def test_report_needs_every_test_case_and_label(tmp_path):
    labels, preprocessed, preds = tmp_path / "labels", tmp_path / "pre", tmp_path / "pred"
    volume = np.ones((4, 8, 8), np.uint8)
    image = sitk.GetImageFromArray(volume)
    write_image(image, preprocessed / "case-a" / "lung_mask.nii.gz")
    labels.mkdir()
    (labels / "labels_progress.csv").write_text(
        "case_id,split,slice,done,annotator,note\ncase-a,test,1,0,,\n"
    )
    with pytest.raises(ValueError, match="not labelled"):
        tn3.collect(preds, labels, preprocessed, ["case-a"])
    (labels / "labels_progress.csv").write_text(
        "case_id,split,slice,done,annotator,note\ncase-a,test,1,1,,\n"
    )
    write_image(image, labels / "test" / "case-a" / "label.nii.gz")
    (preds / "toy" / "k5_seed0").mkdir(parents=True)
    with pytest.raises(ValueError, match="missing"):
        tn3.collect(preds, labels, preprocessed, ["case-a"])
    for seed in (0, 1):
        write_image(image, preds / "toy" / f"k5_seed{seed}" / "case-a.nii.gz")
    table = tn3.summarise(tn3.collect(preds, labels, preprocessed, ["case-a"]))
    assert table[0]["seeds"] == 2 and table[0]["dice_mean"] == 1.0
    tn3.write_report(tn3.collect(preds, labels, preprocessed, ["case-a"]), table, tmp_path / "out")
    assert "| toy | 5 | 2 | 1 | 1.000 ± 0.000" in (tmp_path / "out" / "tn3.md").read_text()


def test_training_subset_is_seeded_and_from_the_training_list():
    cases = [f"c{i}" for i in range(10)]
    assert tn3.training_cases(cases, 5, 1) == tn3.training_cases(cases[::-1], 5, 1)
    assert len(set(tn3.training_cases(cases, 5, 0)) & set(cases)) == 5
    assert tn3.training_cases(cases, 10, 2) == cases
