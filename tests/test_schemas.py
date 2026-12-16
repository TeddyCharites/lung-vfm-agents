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
        truth_root=tmp_path,
    )  # fmt: skip
    result = tools.run_tool("detect_nodules", inp)
    assert result.status == "error" and result.boxes == []
    assert result.model.name == "retinanet3d-stub"
