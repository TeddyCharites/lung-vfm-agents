import json
import sys

import nibabel as nib
import numpy as np
import pytest
import torch

from lungvfm import tools
from lungvfm.config import REPO_ROOT
from lungvfm.models import ct_clip
from lungvfm.verify import rules

sys.path.insert(0, str(REPO_ROOT / "eval"))
import tn2_screening as tn2  # noqa: E402


class FakeEncoder:
    """The "image" direction is axis 0; sentences saying something is absent point the other way."""

    device = "cpu"
    temperature = 2.0
    info = ct_clip.model_info("a" * 64)

    def __init__(self, *_):
        pass

    def image(self, volume):
        return torch.tensor([1.0, 0.0])

    def texts(self, sentences):
        absent = [(" no " in f" {s.lower()} ") or "not present" in s for s in sentences]
        return torch.tensor([[-1.0, 0.0] if a else [1.0, 0.0] for a in absent])


def _write_ct(path, shape=(8, 8, 4), spacing=(0.75, 0.75, 1.5), value=-1000):
    data = np.full(shape, value, dtype=np.int16)
    nib.save(nib.Nifti1Image(data, np.diag([*spacing, 1])), path)
    return path


@pytest.fixture
def small_volume(monkeypatch):
    original = ct_clip.prepare_volume
    monkeypatch.setattr(
        ct_clip, "prepare_volume", lambda hu, spacing: original(hu, spacing, (16, 16, 8))
    )


def test_volume_preparation_resamples_clips_crops_and_pads():
    hu = np.full((10, 20, 4), 3000.0, dtype=np.float32)
    out = ct_clip.prepare_volume(hu, (1.5, 0.75, 3.0), target_shape=(16, 16, 12))
    assert out.shape == (1, 12, 16, 16)  # (1, z, x, y)
    # x: 10*1.5/0.75 = 20 -> cropped to 16; y: 20 -> cropped to 16; z: 4*3/1.5 = 8 -> padded
    assert torch.all(out[0, 2:10] == 1.0)  # clipped to 1000 HU
    assert torch.all(out[0, :2] == -1.0) and torch.all(out[0, 10:] == -1.0)


def test_load_volume_rejects_values_that_are_not_hu(tmp_path):
    with pytest.raises(ValueError):
        ct_clip.load_volume(_write_ct(tmp_path / "raw.nii.gz", value=24))


def test_probability_is_the_mean_over_the_prompt_pairs():
    prompts = ct_clip.load_prompts()
    assert set(prompts) == {"lung_nodule", "pulmonary_fibrosis"}
    assert all(3 <= len(pairs) <= 5 for pairs in prompts.values())
    result = ct_clip.score(FakeEncoder(), torch.zeros(1, 2, 2, 2), prompts)
    expected = float(torch.softmax(torch.tensor([2.0, -2.0]), 0)[0])
    assert result["lung_nodule"] == pytest.approx(expected)


def test_tool_is_unavailable_without_weights(tmp_path):
    inp = tools.ToolInput(
        study_id="s", image_path=tmp_path / "ct.nii.gz", output_dir=tmp_path,
        models_dir=tmp_path / "models", device="cpu", truth_root=tmp_path,
    )  # fmt: skip
    result = tools.screen_ct_clip(inp)
    assert result.status == "model_unavailable" and result.abnormalities == []


def test_tool_probabilities_drive_the_screening_rule(tmp_path, monkeypatch, small_volume):
    monkeypatch.setattr(ct_clip, "CtClipEncoder", FakeEncoder)
    inp = tools.ToolInput(
        study_id="s", image_path=_write_ct(tmp_path / "ct.nii.gz"), output_dir=tmp_path,
        models_dir=tmp_path, device="cpu", truth_root=tmp_path,
    )  # fmt: skip
    result = tools.run_tool("screen_ct_clip", inp)
    assert result.status == "ok" and result.model.version.startswith("a2a155c6+")
    by_name = {a.name: a for a in result.abnormalities}
    assert by_name[rules_name()].probability > 0.9
    assert by_name[rules_name()].present is None  # no threshold has been chosen


def rules_name() -> str:
    assert '"lung_nodule"' in open(rules.__file__, encoding="utf-8").read()
    return "lung_nodule"


def _listing(n_per_cell=4):
    return [
        {"volume": f"valid_{a}{b}{i}_a_1.nii.gz", "nodule": a, "fibrosis": b}
        for a in (0, 1)
        for b in (0, 1)
        for i in range(n_per_cell)
    ]


def test_halves_are_disjoint_balanced_and_reproducible():
    volumes = _listing()
    halves = tn2.split_halves(volumes)
    assert halves == tn2.split_halves(volumes[::-1])
    assert not set(halves["calibration"]) & set(halves["test"])
    for half in halves.values():
        chosen = [v for v in volumes if v["volume"] in half]
        assert sum(v["nodule"] for v in chosen) == 4 and len(chosen) == 8


def test_threshold_comes_from_the_calibration_half_only():
    volumes = _listing()
    halves = tn2.split_halves(volumes)
    scores = {}
    for v in volumes:
        shift = 0.0 if v["volume"] in halves["calibration"] else 0.3
        scores[v["volume"]] = {
            "lung_nodule": 0.2 + 0.4 * v["nodule"] + shift,
            "pulmonary_fibrosis": 0.2 + 0.4 * v["fibrosis"],
        }
    nodule = tn2.evaluate(volumes, scores, halves)[0]
    assert nodule["threshold"] == pytest.approx(0.6)
    assert nodule["auc"] == 1.0 and nodule["sensitivity"] == 1.0 and nodule["specificity"] == 1.0
    scores = {k: {a: p + 0.3 for a, p in v.items()} if k in halves["test"] else v
              for k, v in scores.items()}  # fmt: skip
    assert tn2.evaluate(volumes, scores, halves)[0]["specificity"] == 0.0


def test_scoring_deletes_only_scored_images_and_report_waits_for_all(tmp_path, small_volume):
    images, out = tmp_path / "images", tmp_path / "scores"
    images.mkdir()
    _write_ct(images / "good.nii.gz")
    _write_ct(images / "bad.nii.gz", value=24)
    assert tn2.score_folder(FakeEncoder(), images, out, delete=True) == (1, 1)
    assert not (images / "good.nii.gz").exists() and (images / "bad.nii.gz").exists()
    assert json.loads((out / "good.json").read_text())["axcodes"] == "RAS"
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps({"volumes": [{"volume": "good.nii.gz", "nodule": 1,
                                                "fibrosis": 0}, {"volume": "bad.nii.gz",
                                                "nodule": 0, "fibrosis": 0}]}))  # fmt: skip
    split = tmp_path / "split.json"
    assert tn2.report(out, tmp_path, split, listing, allow_missing=False) == 1
    assert not split.exists() and not (tmp_path / "tn2.md").exists()


def test_unused_checkpoint_keys_are_ignored_and_real_mismatches_are_not():
    extra = ["to_text_latent_extra.weight", "to_visual_latent_extra.weight",
             "text_transformer.pooler.dense.weight",
             "text_transformer.embeddings.position_ids"]  # fmt: skip
    assert ct_clip.key_mismatch([], extra) == ([], [])
    bad = ct_clip.key_mismatch(["to_text_latent.weight"], ["visual_transformer.x"])
    assert bad == (["to_text_latent.weight"], ["visual_transformer.x"])


def test_full_report_is_written_from_complete_scores(tmp_path):
    volumes = _listing()
    listing, out = tmp_path / "list.json", tmp_path / "scores"
    listing.write_text(json.dumps({"volumes": volumes}))
    out.mkdir()
    for v in volumes:
        record = {"tag": "t", "axcodes": "LPS", "peak_vram_mb": 100.0,
                  "probabilities": {"lung_nodule": 0.2 + 0.5 * v["nodule"],
                                    "pulmonary_fibrosis": 0.2 + 0.5 * v["fibrosis"]}}  # fmt: skip
        (out / f"{v['volume'].removesuffix('.nii.gz')}.json").write_text(json.dumps(record))
    assert tn2.report(out, tmp_path, tmp_path / "split.json", listing, False) == 0
    text = (tmp_path / "tn2.md").read_text(encoding="utf-8")
    assert "lung_nodule" in text and "LPS" in text and "1.000" in text


def test_already_scored_volumes_are_not_downloaded_again(tmp_path):
    sys.path.insert(0, str(REPO_ROOT / "data"))
    import download_ct_rate as download

    (tmp_path / "a.json").write_text(json.dumps({"probabilities": {}}))
    (tmp_path / "b.json").write_text(json.dumps({"error": "ValueError"}))
    assert download.scored(tmp_path, "a.nii.gz")
    assert not download.scored(tmp_path, "b.nii.gz")
    assert not download.scored(None, "a.nii.gz")
    assert download.with_retries(lambda: 1 / 0, attempts=2, wait_s=0) is None
