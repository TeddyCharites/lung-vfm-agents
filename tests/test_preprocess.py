"""Resampling, windowing, lung segmentation (fake lungmask) and the batch runner."""

import json

import numpy as np
import pytest
import SimpleITK as sitk

from dicom_helpers import write_series
from lungvfm.config import load_settings
from lungvfm.io.case_id import MissingSaltError
from lungvfm.preprocess import lungs as lungs_module
from lungvfm.preprocess import run as runner
from lungvfm.preprocess.lungs import ModelLoadError, segment_lungs
from lungvfm.preprocess.resample import resample_image, window_hu
from lungvfm.schemas import PreprocessResult

SALT = "test-salt-not-secret"


@pytest.fixture(autouse=True)
def tiny_phantoms_are_allowed(monkeypatch):
    """Test images are a few mL; the real minimum lung volume is tested on its own."""
    monkeypatch.setattr(lungs_module, "MIN_LUNG_VOLUME_ML", 0.0)


def make_image(shape=(10, 12, 14), spacing=(0.5, 0.5, 2.0), direction=None, value=None):
    array = value if value is not None else np.arange(np.prod(shape)).reshape(shape) % 200 - 700
    image = sitk.GetImageFromArray(np.asarray(array, dtype=np.int16))
    image.SetSpacing(spacing)
    image.SetOrigin((5.0, -3.0, 20.0))
    if direction:
        image.SetDirection(direction)
    return image


# ---- resample / window ----------------------------------------------------------------------


def test_resample_changes_spacing_and_keeps_geometry():
    direction = (0, -1, 0, 1, 0, 0, 0, 0, 1)  # rotated, not identity
    image = make_image(direction=direction)
    out = resample_image(image, (1.0, 1.0, 1.0))
    assert out.GetSpacing() == (1.0, 1.0, 1.0)
    assert out.GetSize() == (7, 6, 20)  # 14*0.5, 12*0.5, 10*2.0
    assert out.GetDirection() == image.GetDirection()

    # same physical extent: the lower voxel edge (centre - half a voxel) does not move
    def lower_edge(img):
        half = 0.5 * np.array(img.GetSpacing())
        return np.array(img.GetOrigin()) - np.array(img.GetDirection()).reshape(3, 3) @ half

    assert lower_edge(out) == pytest.approx(lower_edge(image))
    assert out.GetPixelID() == image.GetPixelID()


def test_resample_linear_keeps_hu_range_and_constant_image():
    flat = resample_image(make_image(value=np.full((10, 12, 14), -850)), (1, 1, 1))
    assert np.unique(sitk.GetArrayFromImage(flat)).tolist() == [-850]
    out = sitk.GetArrayFromImage(resample_image(make_image(), (1, 1, 1)))
    assert out.min() >= -1024 and out.max() <= -500  # nothing outside the input range


def test_resample_mask_stays_integer_labels():
    mask = make_image(value=np.random.default_rng(0).integers(0, 6, (10, 12, 14)))
    out = sitk.GetArrayFromImage(resample_image(mask, (1, 1, 1), is_mask=True))
    assert set(np.unique(out)) <= {0, 1, 2, 3, 4, 5}


def test_window_hu():
    array = np.array([-2000, -1350, -600, 150, 400])
    assert window_hu(array, -1350, 150).tolist() == [-1350, -1350, -600, 150, 150]
    scaled = window_hu(array, -1350, 150, normalize=True)
    assert scaled.dtype == np.float32 and scaled.min() == 0.0 and scaled.max() == 1.0
    with pytest.raises(ValueError):
        window_hu(array, 10, 10)


# ---- lungs ----------------------------------------------------------------------------------


class FakeInferer:
    lung_fraction = 1.0  # share of x columns that R231 calls lung (the rest is "missed")

    def __init__(self, name, fail=None):
        self.name, self.fail = name, fail

    def apply(self, image):
        if self.fail:
            raise self.fail
        shape = sitk.GetArrayViewFromImage(image).shape
        if self.name == "R231":
            lung = np.zeros(shape, dtype=np.uint8)
            lung[..., : int(shape[-1] * self.lung_fraction)] = 1
            return lung
        # five contiguous slabs along y, so each lobe is one connected component
        y = np.indices(shape)[1]
        return (y * 5 // shape[1] + 1).astype(np.uint8)


def fake_factory(fail_by_name=None, calls=None):
    fail_by_name = fail_by_name or {}

    def factory(name, fill, force_cpu):
        if calls is not None:
            calls.append((name, force_cpu))
        err = fail_by_name.get(name)
        if isinstance(err, ModelLoadError):
            raise err
        if err is not None and force_cpu and "CUDA" in str(err):
            err = None  # a CUDA problem disappears on CPU
        return FakeInferer(name, err)

    return factory


def test_segment_lungs_ok_has_volumes_and_model_version():
    image = make_image(spacing=(1.0, 1.0, 1.0), shape=(10, 10, 10))
    out = segment_lungs(image, "cpu", lobe_timeout_s=None, factory=fake_factory())
    assert out.status == "ok" and out.lobes_status == "ok" and out.device == "cpu"
    assert out.model.name.startswith("lungmask") and out.model.version
    assert out.lung_volume_ml == 1.0  # 1000 voxels of 1 mm^3
    assert out.lobe_fill == "nearest" and out.lobe_filled_percent == 0.0
    assert out.lobes_outside_lung_fraction == 0.0 and not out.lobe_lung_mismatch
    assert sum(out.lobe_volumes_ml.values()) == pytest.approx(1.0, abs=0.1)
    assert set(out.lobe_volumes_ml) == {"LUL", "LLL", "RUL", "RML", "RLL"}


def test_lobe_failure_keeps_lungs_and_lobes_unknown():
    out = segment_lungs(
        make_image(),
        "cpu",
        lobe_timeout_s=None,
        factory=fake_factory({"LTRCLobes": RuntimeError("boom")}),
    )
    assert out.status == "ok" and out.lung_mask is not None
    assert out.lobes_status == "unknown" and out.lobe_mask is None and out.lobe_volumes_ml == {}
    assert any("lobes unknown" in w for w in out.warnings)


def test_missing_weights_means_model_unavailable():
    out = segment_lungs(
        make_image(),
        "cpu",
        lobe_timeout_s=None,
        factory=fake_factory({"R231": ModelLoadError("no weights")}),
    )
    assert out.status == "model_unavailable" and out.lung_mask is None and out.lobe_mask is None


def test_cuda_error_falls_back_to_cpu_and_records_device(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    calls = []
    cuda_error = RuntimeError("CUDA error: no kernel image is available")
    out = segment_lungs(
        make_image(), "cuda", lobe_timeout_s=None, factory=fake_factory({"R231": cuda_error}, calls)
    )
    assert out.status == "ok" and out.device == "cpu"
    assert ("R231", False) in calls and ("R231", True) in calls
    assert any("fell back to CPU" in w for w in out.warnings)
    assert out.peak_vram_mb is None  # nothing measured when the run ended on CPU


def test_non_cuda_error_is_an_error_not_a_fallback():
    out = segment_lungs(
        make_image(),
        "cpu",
        lobe_timeout_s=None,
        factory=fake_factory({"R231": ValueError("bad input")}),
    )
    assert out.status == "error" and "ValueError" in out.error and out.lung_mask is None
    assert "bad input" not in out.error  # third-party text is never kept


def test_cuda_requested_but_missing_uses_cpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = segment_lungs(make_image(), "cuda", lobe_timeout_s=None, factory=fake_factory())
    assert out.device == "cpu" and any("none is available" in w for w in out.warnings)


# ---- runner ---------------------------------------------------------------------------------


@pytest.fixture
def salted(tmp_path):
    environ = {"STORAGE_DIR": str(tmp_path / "st"), "DEVICE": "cpu", "CASE_ID_SALT": SALT}
    return load_settings(env_file=None, environ=environ)


def fake_segment(image, device, **_):
    return segment_lungs(image, "cpu", lobe_timeout_s=None, factory=fake_factory())


def test_run_end_to_end_skip_and_no_patient_data(tmp_path, salted):
    root = tmp_path / "in"
    write_series(root / "scan_DOE_JANE", n=32, patient="DOE^JANE")
    (root / "nifti").mkdir()
    padded = np.full((8, 8, 8), -500, dtype=np.int16)
    padded[0] = -2048
    sitk.WriteImage(make_image(value=padded), str(root / "nifti" / "one.nii.gz"))
    out = tmp_path / "out"

    counts = runner.run(root, out, salted, segment=fake_segment)
    assert counts == {"done": 2, "skipped": 0, "failed": 0}
    cases = [d for d in out.iterdir() if d.is_dir()]
    assert len(cases) == 2
    metas = {}
    for case in cases:
        assert (case / "image.nii.gz").exists() and (case / "lung_mask.nii.gz").exists()
        metas[case.name] = PreprocessResult.model_validate_json((case / "meta.json").read_text())
    dicom_meta = next(m for m in metas.values() if m.source_format == "dicom")
    nifti_meta = next(m for m in metas.values() if m.source_format == "nifti")
    assert nifti_meta.clamped_voxels == 64 and dicom_meta.clamped_voxels == 0
    assert dicom_meta.anonymized is True and nifti_meta.anonymized == "not_applicable"
    assert dicom_meta.lobes_status == "ok" and dicom_meta.device == "cpu"
    assert dicom_meta.spacing_mm == pytest.approx((0.8, 0.7, 1.0))  # original spacing kept
    everything = "".join(p.read_text() for p in out.rglob("meta.json"))
    assert "DOE" not in everything and "scan_" not in everything

    again = runner.run(root, out, salted, segment=fake_segment)
    assert again == {"done": 0, "skipped": 2, "failed": 0}


def test_case_with_failed_lungs_or_lobes_is_not_finished(tmp_path):
    meta = tmp_path / "meta.json"
    for lung, lobes, finished in (
        ("ok", "ok", True), ("error", "unknown", False), ("ok", "timeout", False),
    ):  # fmt: skip
        meta.write_text(json.dumps({"status": "ok", "lung_status": lung, "lobes_status": lobes}))
        assert runner.is_finished(tmp_path) is finished


def test_dicom_folder_is_one_case_even_if_first_file_is_not_dicom(tmp_path):
    folder = tmp_path / "study"
    write_series(folder, n=3, patient="DOE^JANE")
    (folder / "0_readme.txt").write_text("not dicom")
    assert list(runner.discover_cases(tmp_path)) == [folder]


def test_run_limit_and_failed_case_is_logged_without_path(tmp_path, salted):
    root = tmp_path / "in"
    root.mkdir()
    (root / "bad_DOE.nii.gz").write_bytes(b"not an image")
    sitk.WriteImage(make_image(shape=(8, 8, 8)), str(root / "good.nii.gz"))
    out = tmp_path / "out"
    counts = runner.run(root, out, salted, segment=fake_segment)
    assert counts == {"done": 1, "skipped": 0, "failed": 1}
    log = (out / "errors.jsonl").read_text()
    assert "DOE" not in log and str(tmp_path) not in log
    assert json.loads(log.splitlines()[0])["case"].startswith("case-")

    out2 = tmp_path / "out2"
    sitk.WriteImage(make_image(shape=(8, 8, 8)), str(root / "good2.nii.gz"))
    assert runner.run(root, out2, salted, limit=1, segment=fake_segment)["failed"] == 1


def test_run_without_salt_stops_with_instructions(tmp_path):
    settings = load_settings(
        env_file=None, environ={"STORAGE_DIR": str(tmp_path / "st"), "DEVICE": "cpu"}
    )
    root = tmp_path / "in"
    root.mkdir()
    sitk.WriteImage(make_image(shape=(8, 8, 8)), str(root / "a.nii.gz"))
    with pytest.raises(MissingSaltError, match="secrets.token_hex"):
        runner.run(root, tmp_path / "out", settings, segment=fake_segment)
    assert not (tmp_path / "out" / "errors.jsonl").exists()


def test_failed_case_leaves_no_half_written_folder(tmp_path, salted):
    root = tmp_path / "in"
    root.mkdir()
    sitk.WriteImage(make_image(shape=(8, 8, 8)), str(root / "a.nii.gz"))

    def crash(image, device, **_):
        raise RuntimeError("segmentation crashed")

    out = tmp_path / "out"
    assert runner.run(root, out, salted, segment=crash)["failed"] == 1
    assert [p.name for p in out.iterdir()] == ["errors.jsonl"]


# ---- HU plausibility (hu_suspect) -----------------------------------------------------------


def body_phantom(offset=0, shape=(6, 64, 64), padded_corners=True):
    """Lung (-850) inside soft tissue (+40) inside air (-1000); optional -2048 FOV corners."""
    z, y, x = np.indices(shape)
    r = np.hypot(y - 31.5, x - 31.5)
    hu = np.where(r < 30, 40, -1000)
    hu = np.where(r < 22, -850, hu)
    if padded_corners:
        hu = np.where(r >= 32, -2048, hu)
    lung = (r < 22).astype(np.uint8)
    image = make_image(value=hu + offset, spacing=(1.0, 1.0, 1.0))
    mask = sitk.GetImageFromArray(lung)
    mask.CopyInformation(image)
    return image, mask


def check(offset=0, **kw):
    from lungvfm.io.readers import clamp_below_air
    from lungvfm.preprocess.qc import check_hu

    image, mask = body_phantom(offset, **kw)
    image, clamped, fraction = clamp_below_air(image)
    return check_hu(image, mask, fraction), clamped, fraction


def test_normal_scan_with_fov_padding_is_not_suspect():
    result, clamped, fraction = check()
    assert clamped > 0 and fraction == 0.0  # padding sits in the corners, outside the ellipse
    assert not result.suspect and result.lung_median_hu == -850.0 and not result.reasons


def test_scan_shifted_by_minus_1000_is_suspect():
    result, _, fraction = check(offset=-1000)
    assert fraction > 0.5 and result.suspect
    assert result.lung_median_hu == -1024.0  # the clamp hides the real values: exactly the trap
    assert len(result.reasons) == 2 and all("hu_suspect" in r for r in result.reasons)


def test_lung_median_outside_range_is_suspect_even_without_clamping():
    result, _, fraction = check(offset=+300, padded_corners=False)  # lung -550: too bright
    assert fraction == 0.0 and result.suspect and result.lung_median_hu == -550.0
    assert len(result.reasons) == 1 and "median HU" in result.reasons[0]


def test_tiny_or_missing_lung_mask_is_not_judged():
    from lungvfm.preprocess.qc import check_hu

    image, _ = body_phantom()
    assert check_hu(image, None, 0.0).lung_median_hu is None
    empty = sitk.GetImageFromArray(np.zeros((6, 64, 64), dtype=np.uint8))
    empty.CopyInformation(image)
    assert not check_hu(image, empty, 0.0).suspect


def test_run_writes_hu_suspect_to_meta(tmp_path, salted):
    root = tmp_path / "in"
    root.mkdir()
    bad, _ = body_phantom(offset=-1000)
    sitk.WriteImage(bad, str(root / "shifted.nii.gz"))
    good, _ = body_phantom()
    sitk.WriteImage(good, str(root / "good.nii.gz"))

    def segment(image, device, **_):  # fake lungs: the phantom's lung disc
        out = segment_lungs(image, "cpu", lobe_timeout_s=None, factory=fake_factory())
        r = np.hypot(*(np.indices(sitk.GetArrayViewFromImage(image).shape)[1:] - 31.5))
        mask = sitk.GetImageFromArray((r < 22).astype(np.uint8))
        mask.CopyInformation(image)
        out.lung_mask = mask
        return out

    out = tmp_path / "out"
    assert runner.run(root, out, salted, segment=segment)["done"] == 2
    metas = [PreprocessResult.model_validate_json(p.read_text()) for p in out.rglob("meta.json")]
    assert sorted(m.hu_suspect for m in metas) == [False, True]
    suspect = next(m for m in metas if m.hu_suspect)
    assert suspect.clamped_fov_fraction > 0.5 and any("hu_suspect" in w for w in suspect.warnings)


def test_summary_counts_clean_suspect_and_error(tmp_path):
    from lungvfm.preprocess.summary import summarize

    def meta(case, **kw):
        folder = tmp_path / case
        folder.mkdir()
        base = {"case_id": case, "status": "ok", "lung_status": "ok", "lobes_status": "ok"}
        (folder / "meta.json").write_text(json.dumps(base | kw))

    meta("case-a")
    meta("case-b")
    meta("case-c", hu_suspect=True)
    meta("case-d", lobes_status="unknown")
    meta("case-f", lobes_status="timeout")
    meta("case-e", status="error")
    (tmp_path / "errors.jsonl").write_text('{"case": "input-1", "error": "x"}\n' * 2)
    result = summarize(tmp_path)
    assert (result["clean"], result["hu_suspect"], result["error"]) == (4, 1, 2)  # e and input-1
    assert result["clean_but_lobes_timeout"] == 1 and result["lobes_timeout_cases"] == ["case-f"]
    assert result["hu_suspect_cases"] == ["case-c"]
    assert result["lung_failed_cases"] == ["case-d"]


# ---- lobe timeout (child process) -------------------------------------------------------------


def slow_lobe_runner(image, device, out):
    """Stands in for a lungmask fusion step that never finishes."""
    import time

    time.sleep(120)


def quick_lobe_runner(image, device, out):
    shape = sitk.GetArrayViewFromImage(image).shape
    out.warnings.append("from child")
    return (np.arange(np.prod(shape)).reshape(shape) % 5 + 1).astype(np.uint8)


def crashing_lobe_runner(image, device, out):
    raise ValueError("lobe model exploded")


def lungs_only_segment(runner, timeout):
    def segment(image, device, **_):
        return segment_lungs(
            image, "cpu", factory=fake_factory(), lobe_timeout_s=timeout, lobe_runner=runner
        )

    return segment


def test_lobe_timeout_keeps_lungs_and_kills_the_child():
    import time

    start = time.perf_counter()
    out = segment_lungs(
        make_image(), "cpu", factory=fake_factory(), lobe_timeout_s=3, lobe_runner=slow_lobe_runner
    )
    assert time.perf_counter() - start < 60  # the 120 s sleep was cut short
    assert out.status == "ok" and out.lung_mask is not None and out.lung_volume_ml > 0
    assert out.lobes_status == "timeout" and out.lobe_mask is None and out.lobe_volumes_ml == {}
    assert any("lobes timeout" in w for w in out.warnings)


def test_lobe_child_returns_mask_and_warnings():
    out = segment_lungs(
        make_image(),
        "cpu",
        factory=fake_factory(),
        lobe_timeout_s=60,
        lobe_runner=quick_lobe_runner,
    )
    assert out.lobes_status == "ok" and set(out.lobe_volumes_ml) == {
        "LUL",
        "LLL",
        "RUL",
        "RML",
        "RLL",
    }
    assert "from child" in out.warnings


def test_lobe_child_error_is_unknown_not_timeout():
    out = segment_lungs(
        make_image(), "cpu", factory=fake_factory(), lobe_timeout_s=60,
        lobe_runner=crashing_lobe_runner,
    )  # fmt: skip
    assert out.status == "ok" and out.lobes_status == "unknown" and out.lobes_timed_out is False
    assert any("lobes unknown" in w for w in out.warnings)


def test_run_goes_on_after_a_lobe_timeout_and_records_it(tmp_path, salted):
    root = tmp_path / "in"
    root.mkdir()
    for name in ("a.nii.gz", "b.nii.gz"):
        sitk.WriteImage(make_image(shape=(8, 8, 8)), str(root / name))
    out = tmp_path / "out"
    segment = lungs_only_segment(slow_lobe_runner, 2)
    assert runner.run(root, out, salted, segment=segment) == {"done": 2, "skipped": 0, "failed": 0}
    metas = [PreprocessResult.model_validate_json(p.read_text()) for p in out.rglob("meta.json")]
    assert all(m.lobes_status == "timeout" and m.lung_status == "ok" for m in metas)
    assert all(m.lung_mask_path and not m.lobe_mask_path for m in metas)
    assert all(any("lobes timeout" in w for w in m.warnings) for m in metas)
    from lungvfm.preprocess.summary import summarize

    assert summarize(out)["clean_but_lobes_timeout"] == 2


def test_schema_timeout_status_cannot_carry_lobes():
    with pytest.raises(Exception, match="lobes_status=timeout"):
        schemas_preprocess(lobes_status="timeout", lobe_volumes_ml={"RUL": 1.0})


def schemas_preprocess(**kw):
    base = {
        "case_id": "c", "status": "ok", "image_path": "/s/i.nii.gz",
        "lung_status": "ok", "lung_model": {"name": "m", "version": "1"},
    }  # fmt: skip
    return PreprocessResult(**(base | kw))


# ---- option B: LTRCLobes without fusion + nearest fill; lobe_lung_mismatch ----------------------


def test_fill_unlabelled_nearest_fills_only_lung_voxels_and_keeps_outside_labels():
    from lungvfm.preprocess.lungs import fill_unlabelled_nearest

    lung = np.zeros((4, 20, 20), bool)
    lung[:, 2:18, 2:18] = True
    lobes = np.zeros((4, 20, 20), np.uint8)
    lobes[:, 2:18, 2:10] = 1  # gap at x = 10, 11 inside the lung
    lobes[:, 2:18, 12:18] = 2
    lobes[:, 0, 0] = 3  # label outside the lung: must stay, nothing is clipped to R231
    out, filled = fill_unlabelled_nearest(lobes, lung)
    assert filled == 4 * 16 * 2 and (out[lung] > 0).all()
    assert out[0, 5, 10] == 1 and out[0, 5, 11] == 2  # nearest labelled voxel
    assert out[0, 0, 0] == 3 and out[0, 19, 19] == 0  # outside labels kept, empty stays empty
    assert fill_unlabelled_nearest(lobes, np.zeros_like(lung))[1] == 0


def test_segment_lungs_fills_gaps_and_reports_percent():
    image = make_image(spacing=(1.0, 1.0, 1.0), shape=(10, 10, 10))

    class GappyLobes(FakeInferer):
        def apply(self, image):
            labels = super().apply(image)
            if self.name == "LTRCLobes":
                labels[:, :, 8:] = 0  # unlabelled stripe at one side of the lung
            return labels

    def factory(name, fill, force_cpu):
        return GappyLobes(name)

    out = segment_lungs(image, "cpu", factory=factory, lobe_timeout_s=None)
    assert out.lobe_fill == "nearest" and out.lobe_filled_percent == 20.0
    assert (sitk.GetArrayViewFromImage(out.lobe_mask) > 0).all()  # no unlabelled lung voxel left


def test_lobe_lung_mismatch_when_lobes_lie_outside_r231(monkeypatch):
    image = make_image(spacing=(1.0, 1.0, 1.0), shape=(10, 10, 10))
    monkeypatch.setattr(FakeInferer, "lung_fraction", 0.5)  # R231 "misses" the right half
    out = segment_lungs(image, "cpu", factory=fake_factory(), lobe_timeout_s=None)
    assert out.lobes_outside_lung_fraction == 0.5 and out.lobe_lung_mismatch
    assert any("lobe_lung_mismatch" in w for w in out.warnings)
    # the fraction is measured on the raw labels; the final lobe mask is clipped to the lungs
    lobes = sitk.GetArrayViewFromImage(out.lobe_mask)
    assert (lobes[..., 5:] == 0).all() and (lobes[..., :5] > 0).all()
    assert out.lung_volume_ml == 0.5


def test_lobe_lung_mismatch_threshold_is_5_percent(monkeypatch):
    image = make_image(spacing=(1.0, 1.0, 1.0), shape=(10, 10, 100))
    monkeypatch.setattr(FakeInferer, "lung_fraction", 0.96)  # 4% outside: below the limit
    assert not segment_lungs(
        image, "cpu", factory=fake_factory(), lobe_timeout_s=None
    ).lobe_lung_mismatch
    monkeypatch.setattr(FakeInferer, "lung_fraction", 0.94)  # 6% outside
    assert segment_lungs(
        image, "cpu", factory=fake_factory(), lobe_timeout_s=None
    ).lobe_lung_mismatch


def test_meta_and_summary_carry_lung_mask_qc(tmp_path, salted, monkeypatch):
    from lungvfm.preprocess.summary import summarize

    root = tmp_path / "in"
    root.mkdir()
    sitk.WriteImage(make_image(shape=(8, 8, 8)), str(root / "a.nii.gz"))
    monkeypatch.setattr(FakeInferer, "lung_fraction", 0.5)
    out = tmp_path / "out"
    assert runner.run(root, out, salted, segment=fake_segment)["done"] == 1
    meta = PreprocessResult.model_validate_json(next(out.rglob("meta.json")).read_text())
    assert meta.lobe_fill == "nearest" and meta.lobe_lung_mismatch
    assert meta.lobes_outside_lung_fraction == 0.5 and meta.lobe_filled_percent is not None
    summary = summarize(out)
    assert summary["clean"] == 1 and summary["lobe_lung_mismatch"] == 1
    # a suspect lobe mask keeps the case in TN3 (lung mask only) but not in lobe analyses
    assert summary["clean_for_tn3"] == 1 and summary["clean_for_lobe_analysis"] == 0
    assert len(summary["lobe_lung_mismatch_cases"]) == 1


# ---- clip to lung -> largest component per lobe -> nearest fill --------------------------------


def test_keep_largest_in_lung_ignores_a_bigger_blob_outside():
    from lungvfm.preprocess.lungs import keep_largest_in_lung

    lung = np.zeros((10, 20, 20), bool)
    lung[:, :10] = True
    raw = np.zeros((10, 20, 20), np.uint8)
    raw[:, 12:20] = 5  # "mattress": outside the lungs and much bigger than the real lobe
    raw[2:6, 2:6, 2:6] = 5  # the real right lower lobe
    raw[8, 8, 8] = 5  # a stray fragment inside the lung
    kept = keep_largest_in_lung(raw, lung)
    assert (kept[2:6, 2:6, 2:6] == 5).all() and kept.sum() == 5 * 4**3
    assert not kept[~lung].any()


def test_segment_lungs_recovers_lobe_when_raw_label_is_outside():
    image = make_image(spacing=(1.0, 1.0, 1.0), shape=(10, 20, 20))

    class Mattress(FakeInferer):
        def apply(self, image):
            shape = sitk.GetArrayViewFromImage(image).shape
            if self.name == "R231":
                lung = np.zeros(shape, np.uint8)
                lung[:, :10] = 1
                return lung
            raw = np.zeros(shape, np.uint8)
            raw[:, :10, :10] = 3
            raw[:, :6, 10:] = 5  # real RLL inside the lung (600 voxels)
            raw[:, 6:7, 10:] = 1  # the other lobes, 100 voxels each
            raw[:, 8:9, 10:] = 2
            raw[:, 9:10, 10:] = 4
            raw[:, 12:, :] = 5  # bigger blob on the table (1600 voxels)
            return raw

    out = segment_lungs(image, "cpu", factory=lambda n, f, c: Mattress(n), lobe_timeout_s=None)
    assert out.lobe_volumes_ml["RLL"] > 0.5 and out.lobe_volumes_ml["RUL"] >= 1.0
    assert out.lobes_outside_lung_fraction == 0.4571 and out.lobe_lung_mismatch  # 1600 of 3500
    assert out.lobe_filled_percent == 5.0  # the 100 lung voxels no lobe covered


def test_ltrclobes_is_built_without_lungmask_postprocessing(monkeypatch):
    import lungmask

    from lungvfm.preprocess.lungs import _lungmask_factory

    seen = {}
    monkeypatch.setattr(lungmask, "LMInferer", lambda **kw: seen.update({kw["modelname"]: kw}))
    for name in ("R231", "LTRCLobes"):
        _lungmask_factory(name, None, True)
    assert seen["R231"]["volume_postprocessing"] is True
    assert seen["LTRCLobes"]["volume_postprocessing"] is False


# ---- rule 4: nothing identifying in logs or output files ---------------------------------------

LEAKY = "cannot open /data/NGUYEN VAN A/1.2.840.113619.2.55.3.6789/slice.dcm for NGUYEN VAN A"
LEAKS = ("NGUYEN", "VAN A", "1.2.840", "slice.dcm", "/data")


def test_redact_and_describe_error_hide_paths_uids_and_third_party_text():
    from lungvfm.safelog import SafeError, describe_error, redact

    assert not any(word in redact(LEAKY) for word in LEAKS)
    assert redact(r"bad file C:\Users\NGUYEN VAN A\x.dcm") == "bad file <path>"
    assert redact("uid 1.2.840.10008.5.1 and lungmask 0.2.22") == "uid <uid> and lungmask 0.2.22"
    # a relative path with spaces would survive a regex, so third-party text is dropped entirely
    text = describe_error(RuntimeError("cannot open NGUYEN VAN A/x.raw"))
    assert text == "RuntimeError"
    assert describe_error(SafeError("slices are missing")) == "SafeError: slices are missing"


@pytest.mark.parametrize("where", ["segment", "lobes"])
def test_exception_with_a_patient_path_never_reaches_logs_or_files(tmp_path, salted, caplog, where):
    root = tmp_path / "in"
    root.mkdir()
    sitk.WriteImage(make_image(shape=(8, 8, 8)), str(root / "NGUYEN_VAN_A.nii.gz"))

    def segment(image, device, **_):
        if where == "segment":
            raise RuntimeError(LEAKY)
        fail = fake_factory({"LTRCLobes": RuntimeError(LEAKY)})
        return segment_lungs(image, "cpu", factory=fail, lobe_timeout_s=None)

    out = tmp_path / "out"
    with caplog.at_level("INFO"):
        runner.run(root, out, salted, segment=segment)
    written = "".join(p.read_text() for p in out.rglob("*") if p.suffix in (".json", ".jsonl"))
    assert not any(word in written + caplog.text for word in LEAKS)
    assert "RuntimeError" in written and "RuntimeError" in caplog.text
    assert "case-" in caplog.text  # the case is still identifiable to us


def test_log_filter_hides_third_party_messages_and_tracebacks():
    import logging

    from lungvfm.safelog import RedactingFilter

    def record(name, level, msg, exc=None):
        r = logging.LogRecord(name, level, __file__, 1, msg, (), exc)
        return r, RedactingFilter().filter(r)

    r, kept = record("pydicom", logging.WARNING, "Invalid value for PN: 'NGUYEN^VAN'")
    assert kept and "NGUYEN" not in r.getMessage()
    assert record("lungmask", logging.INFO, LEAKY)[1] is False
    error = (RuntimeError, RuntimeError(LEAKY), None)
    r, _ = record("lungvfm.x", logging.ERROR, LEAKY, error)
    assert not any(w in r.getMessage() for w in LEAKS) and r.exc_info is None


def test_unreadable_case_is_logged_by_a_non_identifying_key(tmp_path, salted):
    root = tmp_path / "in"
    folder = root / "NGUYEN_VAN_A"
    write_series(folder, n=3)  # too few slices: fails before it has a case_id
    out = tmp_path / "out"
    assert runner.run(root, out, salted, segment=fake_segment)["failed"] == 1
    line = json.loads((out / "errors.jsonl").read_text())
    assert line["case"].startswith("input-") and "NGUYEN" not in line["error"]
    assert "No usable CT series" in line["error"]  # our own reason is kept


# ---- rule 2: no result that looks fine but is not ----------------------------------------------


def test_tiny_or_empty_lung_mask_is_an_error_with_a_reason(monkeypatch):
    monkeypatch.setattr(lungs_module, "MIN_LUNG_VOLUME_ML", 500.0)
    image = make_image(spacing=(1.0, 1.0, 1.0), shape=(10, 10, 10))  # 1 mL of "lung"
    for fraction in (1.0, 0.0):
        monkeypatch.setattr(FakeInferer, "lung_fraction", fraction)
        out = segment_lungs(image, "cpu", factory=fake_factory(), lobe_timeout_s=None)
        assert out.status == "error" and "below the 500 mL minimum" in out.error
        assert out.lung_mask is None and out.lobe_mask is None and out.lung_volume_ml is None
        assert out.model is not None  # rule 3: the model that failed is still named


def test_lung_volume_at_the_minimum_passes(monkeypatch):
    monkeypatch.setattr(lungs_module, "MIN_LUNG_VOLUME_ML", 500.0)
    image = make_image(spacing=(10.0, 10.0, 1.0), shape=(10, 10, 50))  # 500 mL
    out = segment_lungs(image, "cpu", factory=fake_factory(), lobe_timeout_s=None)
    assert out.status == "ok" and out.lung_volume_ml == 500.0


def test_an_empty_lobe_means_lobes_unknown():
    class NoRML(FakeInferer):
        def apply(self, image):
            labels = super().apply(image)
            if self.name == "LTRCLobes":
                labels[labels == 4] = 3
            return labels

    out = segment_lungs(make_image(), "cpu", factory=lambda n, f, c: NoRML(n), lobe_timeout_s=None)
    assert out.status == "ok" and out.lobes_status == "unknown"
    assert out.lobe_mask is None and out.lobe_volumes_ml == {} and out.lobe_fill is None
    assert any("empty lobe(s) RML" in w for w in out.warnings)


def test_meta_and_summary_for_failed_lungs(tmp_path, salted, monkeypatch):
    from lungvfm.preprocess.summary import summarize

    monkeypatch.setattr(lungs_module, "MIN_LUNG_VOLUME_ML", 500.0)
    root = tmp_path / "in"
    root.mkdir()
    sitk.WriteImage(make_image(shape=(8, 8, 8)), str(root / "a.nii.gz"))
    out = tmp_path / "out"
    runner.run(root, out, salted, segment=fake_segment)
    meta = PreprocessResult.model_validate_json(next(out.rglob("meta.json")).read_text())
    assert meta.status == "ok" and meta.lung_status == "error" and meta.lung_model is not None
    assert meta.lung_mask_path is None and any("minimum" in w for w in meta.warnings)
    result = summarize(out)
    assert (result["clean"], result["clean_for_tn3"], result["clean_for_lobe_analysis"]) == (
        1,
        0,
        0,
    )


# ---- errors.jsonl and wrong directories --------------------------------------------------------


def test_rerun_does_not_count_an_error_twice_and_a_fixed_case_leaves(tmp_path, salted):
    from lungvfm.preprocess.summary import summarize

    root = tmp_path / "in"
    root.mkdir()
    sitk.WriteImage(make_image(shape=(8, 8, 8)), str(root / "a.nii.gz"))

    def crash(image, device, **_):
        raise RuntimeError("x")

    out = tmp_path / "out"
    for _ in range(3):
        runner.run(root, out, salted, segment=crash)
    assert len((out / "errors.jsonl").read_text().splitlines()) == 1
    assert summarize(out)["error"] == 1
    runner.run(root, out, salted, segment=fake_segment)
    assert not (out / "errors.jsonl").exists() and summarize(out)["error"] == 0


def test_summary_of_old_duplicated_log_counts_each_case_once(tmp_path):
    from lungvfm.preprocess.summary import summarize

    (tmp_path / "errors.jsonl").write_text('{"case": "#15", "error": "x"}\n' * 3)
    assert summarize(tmp_path)["error"] == 1


def test_wrong_directories_are_errors_not_zeros(tmp_path, salted, capsys):
    from lungvfm.preprocess import summary
    from lungvfm.safelog import SafeError

    (tmp_path / "empty").mkdir()
    for wrong in (tmp_path / "nope", tmp_path / "empty"):
        assert summary.main([str(wrong)]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and "Check the path" in captured.err
    with pytest.raises(SafeError, match="does not exist"):
        runner.run(tmp_path / "nope", tmp_path / "o", salted)
    with pytest.raises(SafeError, match="case found"):
        runner.run(tmp_path / "empty", tmp_path / "o", salted)
