import shutil

import pytest

from lungvfm.config import load_settings
from lungvfm.mcp_server.client import ToolCallError, ToolClient
from lungvfm.mcp_server.server import TOOL_NAMES, build_server
from lungvfm.synthetic import make_synthetic_ct

STUDY = "CT-0123abcd"


@pytest.fixture
def settings(tmp_path):
    environ = {"DATA_DIR": str(tmp_path / "data"), "STORAGE_DIR": str(tmp_path / "storage"),
               "DEVICE": "cpu"}  # fmt: skip
    return load_settings(env_file=None, environ=environ)


@pytest.fixture
def client(settings):
    case = settings.storage_dir / "cases" / STUDY
    case.mkdir(parents=True)
    source = make_synthetic_ct(settings.storage_dir / "demo", 0)
    shutil.copy(source, case / "ct.nii.gz")
    return ToolClient(build_server(settings))


def test_server_lists_the_nine_tools_with_descriptions(client):
    tools = client.tools()
    assert set(tools) == set(TOOL_NAMES) and len(tools) == 9
    assert all(len(description) > 40 for description in tools.values())


def test_tools_run_through_the_protocol(client):
    detection = client.call("detect_nodules", study_id=STUDY)
    assert detection["status"] == "stub" and detection["model"]["version"]
    assert detection["runtime_s"] is not None
    segmentation = client.call("segment_nodule_medsam2", study_id=STUDY, boxes=detection["boxes"])
    screening = client.call("screen_ct_clip", study_id=STUDY)
    compared = client.call(
        "compare_findings", detection=detection, segmentation=segmentation, screening=screening
    )
    assert len(compared["findings"]) == len(segmentation["nodules"])
    nnunet = client.call("segment_fibrosis_nnunet", study_id=STUDY)
    assert nnunet["status"] == "model_unavailable" and nnunet["fibrosis_percent"] is None


@pytest.mark.parametrize("study_id", ["../../etc", "CT-zzzzzzzz", "CT-00000000"])
def test_a_caller_cannot_point_a_tool_elsewhere(client, study_id):
    with pytest.raises(ToolCallError):
        client.call("detect_nodules", study_id=study_id)


def test_search_without_an_index_says_unavailable(client):
    result = client.call("search_guidelines", study_id=STUDY, query="nodule follow-up")
    assert result["status"] == "model_unavailable" and result["hits"] == []
