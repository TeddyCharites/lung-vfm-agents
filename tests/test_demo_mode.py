import json

from lungvfm.tools import TOOL_REGISTRY
from lungvfm.ui.app import build_app, demo_cases, launch_app


def test_demo_mode_reuses_vision_results_and_runs_the_agents(
    settings, synthetic_ct, tmp_path, monkeypatch
):
    from lungvfm.service import persistent_runner

    runner = persistent_runner(settings)
    source = runner.start(synthetic_ct)
    demo = tmp_path / "demo_cases"
    runner.export_demo(source["study_id"], demo / "case_a")
    stored = json.loads((demo / "case_a" / "precomputed.json").read_text())
    assert stored["detect_nodules"]["boxes"]
    assert "/" not in stored["segment_nodule_medsam2"]["mask_path"]
    assert demo_cases(demo) == ["case_a"]

    # Any vision tool call would fail: none of them may run
    for name in list(TOOL_REGISTRY):
        if name != "search_guidelines":
            monkeypatch.delitem(TOOL_REGISTRY, name)
    offline = settings.model_copy(update={"demo_mode": True})
    handlers = {fn.name: fn.fn for fn in build_app(offline, demo).fns.values()}
    outputs = handlers["analyse"]("case_a")
    study_id, rows, report = outputs[0], outputs[4], outputs[5]
    assert study_id and study_id != source["study_id"] and len(rows) == 3
    assert "nháp" in report and outputs[3] is not None
    assert handlers["ask"](study_id, "Nốt?")


def test_demo_mode_refuses_names_outside_the_list(settings, tmp_path, monkeypatch):
    monkeypatch.setattr("gradio.Warning", lambda message: None)
    offline = settings.model_copy(update={"demo_mode": True})
    handlers = {fn.name: fn.fn for fn in build_app(offline, tmp_path).fns.values()}
    assert handlers["analyse"]("../../etc")[0] == ""


def test_listening_on_every_interface_needs_a_password(settings):
    import pytest

    with pytest.raises(ValueError, match="GRADIO_USER"):
        launch_app(settings, server_name="0.0.0.0", prevent_thread_lock=True)
