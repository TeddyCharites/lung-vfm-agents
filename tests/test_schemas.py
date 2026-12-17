import pytest
from pydantic import ValidationError

from lungvfm import schemas, tools
from lungvfm.tool_io import ToolInput

MODEL = {"name": "m", "version": "1"}


def test_unavailable_result_cannot_carry_values():
    with pytest.raises(ValidationError, match="must not carry results"):
        schemas.FibrosisSegmentResult(
            study_id="CT-x", model=MODEL, status="model_unavailable", fibrosis_percent=3.0
        )


def test_unknown_status_rejected():
    with pytest.raises(ValidationError):
        schemas.NoduleDetectResult(study_id="CT-x", model=MODEL, status="fake")


def test_tool_crash_becomes_error(tmp_path):
    inp = ToolInput(
        study_id="CT-x", image_path=tmp_path / "missing.nii.gz", output_dir=tmp_path,
        truth_root=tmp_path, synthetic=True,
    )  # fmt: skip
    result = tools.run_tool("detect_nodules", inp)
    assert result.status == "error" and result.boxes == []
    assert result.model.name == "retinanet3d-stub"


def _preprocess(**kw):
    base = {"case_id": "case-ab12", "status": "ok", "image_path": "/s/case-ab12/image.nii.gz"}
    return schemas.PreprocessResult(**(base | kw))


def test_preprocess_without_lungmask_keeps_image_but_no_lobes():
    result = _preprocess(lung_status="model_unavailable")
    assert result.lobes_status == "unknown" and result.lobe_volumes_ml == {}
    with pytest.raises(ValidationError, match="must not carry lung results"):
        _preprocess(lung_status="error", lung_volume_ml=4000.0)


def test_preprocess_ok_lungs_need_model_version():
    with pytest.raises(ValidationError, match="lung_model"):
        _preprocess(lung_status="ok")
    ok = _preprocess(lung_status="ok", lung_model=MODEL, lung_volume_ml=4100.5, lobes_status="ok",
                     lobe_volumes_ml={"RUL": 700.0}, lung_mask_path="/s/m.nii.gz")  # fmt: skip
    assert ok.anonymized is False  # default: never claimed unless the function ran


def test_preprocess_lobes_unknown_cannot_carry_lobes():
    with pytest.raises(ValidationError, match="lobes_status=unknown"):
        _preprocess(lung_status="ok", lung_model=MODEL, lobe_volumes_ml={"RUL": 1.0})


def test_preprocess_error_has_no_paths():
    with pytest.raises(ValidationError, match="status=error"):
        _preprocess(status="error")
    assert schemas.PreprocessResult(case_id="c", status="error", error="bad").image_path is None


def test_preprocess_records_irregular_slices():
    assert _preprocess(slice_irregular=True).slice_irregular
    assert _preprocess().slice_irregular is False
