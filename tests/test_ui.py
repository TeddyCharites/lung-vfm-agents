import gradio as gr
import pytest
import SimpleITK as sitk
from PIL import ImageDraw

from lungvfm.agents.graph import CaseRunner
from lungvfm.config import load_settings
from lungvfm.ui.app import build_app, findings_table, launch_app
from lungvfm.ui.render import render_slice


def test_app_builds(settings):
    assert build_app(settings) is not None


def test_render_and_table(settings, synthetic_ct):
    state = CaseRunner(settings).start(synthetic_ct)
    image = render_slice(state["preprocess"]["image_path"], state["model_outputs"], 48)
    assert image.shape == (512, 512, 3) and image.dtype.name == "uint8"
    assert all("MÔ PHỎNG" in row[0] for row in findings_table(state))


def test_orientation_letters(settings, synthetic_ct, monkeypatch):
    drawn = {}
    original = ImageDraw.ImageDraw.text

    def record(self, xy, text, *args, **kwargs):
        drawn[text] = xy
        return original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    render_slice(str(synthetic_ct), {}, 48)

    assert drawn["R"][0] < 256 < drawn["L"][0]
    assert drawn["A"][1] < 256 < drawn["P"][1]


def test_clicking_a_row_jumps_to_the_nodule_slice(settings, synthetic_ct):
    app = build_app(settings)
    handlers = {fn.name: fn.fn for fn in app.fns.values()}
    created = handlers["analyse"](str(synthetic_ct))
    study_id, rows = created[0], created[4]
    masks = sitk.GetArrayFromImage(sitk.ReadImage(str(synthetic_ct.parent / "nodules.nii.gz")))

    # Reversed order, as after sorting the table
    for row in reversed(rows):
        event = gr.SelectData(None, {"index": [0, 0], "value": row[0], "row_value": row})
        index = handlers["jump_to_row"](study_id, event)["value"]
        assert index == row[1]
        number = int(row[0].split(" ")[0].removeprefix("nodule_"))
        assert (masks[index] == number).any()


def test_failed_analysis_clears_previous_case(settings, synthetic_ct, tmp_path):
    handlers = {fn.name: fn.fn for fn in build_app(settings).fns.values()}
    assert handlers["analyse"](str(synthetic_ct))[0]
    broken = tmp_path / "broken.nii.gz"
    broken.write_text("not an image")

    outputs = handlers["analyse"](str(broken))

    assert outputs[0] == "" and outputs[3] is None and outputs[5] == ""
    assert len(outputs[4]) == 0 and outputs[7]["interactive"] is False


@pytest.mark.parametrize("only", ["GRADIO_USER", "GRADIO_PASSWORD"])
def test_half_configured_auth_is_rejected(tmp_path, only):
    environ = {"STORAGE_DIR": str(tmp_path), "DEVICE": "cpu", only: "x"}
    with pytest.raises(ValueError, match="both"):
        launch_app(load_settings(env_file=None, environ=environ), prevent_thread_lock=True)


def test_uploaded_files_do_not_stay_in_the_gradio_cache(settings):
    from lungvfm.ui.app import CACHE_SECONDS, build_app

    assert build_app(settings).delete_cache == (CACHE_SECONDS, CACHE_SECONDS)
    assert CACHE_SECONDS <= 600
