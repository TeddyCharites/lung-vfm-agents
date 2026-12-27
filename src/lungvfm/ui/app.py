"""Gradio demo: load a case, view slices, read the draft and approve it."""

import logging
import os
from pathlib import Path

import gradio as gr
import pandas as pd

from lungvfm.agents.graph import ApprovalRejected, ImageReadError, ReviewStateError
from lungvfm.agents.llm import LLMOutputError, LLMQuotaError
from lungvfm.agents.report import SIMULATED_LABEL, thousands_warning
from lungvfm.config import REPO_ROOT, Settings, load_settings
from lungvfm.service import persistent_runner
from lungvfm.synthetic import make_synthetic_ct
from lungvfm.ui.render import render_slice, slice_count

logger = logging.getLogger(__name__)
DEMO_DIR = REPO_ROOT / "demo_cases"  # filled by scripts/export_demo.py, never committed
HEADERS = [
    "Phát hiện",
    "Lát",
    "Thùy",
    "Trục dài (mm)",
    "Thể tích (mm³)",
    "HU",
    "Độ chắc chắn",
    "Cờ",
]
SIMULATED_BANNER = (
    f"<div style='background:#b00020;color:white;padding:12px;font-size:1.3em;font-weight:bold;"
    f"text-align:center'>{SIMULATED_LABEL}</div>"
)


def nodule_slices(model_outputs: dict) -> dict[str, int]:
    """Finding id -> slider index of the middle slice of its detector box."""
    return {
        f"nodule_{item['id']}": (item["box"]["start"][2] + item["box"]["end"][2] - 1) // 2
        for item in model_outputs["detect_nodules"]["boxes"]
    }


def findings_table(state: dict) -> list[list]:
    mark = f" ({SIMULATED_LABEL})" if state["draft_report"]["simulated"] else ""
    slices = nodule_slices(state["model_outputs"])
    return [
        [
            f["id"] + mark,
            slices[f["id"]],
            f["values"]["lobe"],
            f["values"]["diameter_mm"],
            f["values"]["volume_mm3"],
            f["values"]["mean_hu"],
            f["confidence"],
            ", ".join(f["flags"]),
        ]
        for f in state["findings"]
    ]


def status_text(state: dict) -> str:
    lines = [f"**{state['study_id']}** · trạng thái: `{state['status']}`", ""]
    for name, out in state["model_outputs"].items():
        model = out["model"]
        lines.append(f"- {name}: `{out['status']}` ({model['name']} {model['version']})")
    if state["critic_issues"]:
        lines += ["", "**Critic còn lỗi chưa sửa được:**"]
        lines += [f"- {issue}" for issue in state["critic_issues"]]
    if state.get("draft_warnings"):
        lines += ["", "**Kiểm tra bằng code (cấu hình không có Critic):**"]
        lines += [f"- {issue}" for issue in state["draft_warnings"]]
    if state["verifier_warnings"]:
        lines += ["", "**Cảnh báo của Verifier:**"]
        lines += [f"- {warning}" for warning in state["verifier_warnings"]]
    review = state.get("review")
    if review:
        lines += ["", f"Người duyệt: {review['reviewer']}"]
        for flag in review["missing_flags"]:
            where = flag["finding_id"] or "cả ca"
            lines.append(f"Cảnh báo: bản duyệt đã bỏ cờ của {where}: {flag['message']}")
        lines += [f"Cảnh báo: {thousands_warning(t)}" for t in review["thousands_separated"]]
        claim = "Cảnh báo: bản duyệt có câu khẳng định chẩn đoán"
        lines += [f"{claim}: {sentence}" for sentence in review["forbidden_claims"]]
        if review["unsupported_numbers"]:
            numbers = ", ".join(f"{n:g}" for n in review["unsupported_numbers"])
            lines.append(f"Cảnh báo: số trong bản sửa không có trong kết quả công cụ: {numbers}")
    return "\n".join(lines)


def warn(message: str, outputs: int):
    """Show a toast and leave every output as it is (gr.Error would mark them all "Error")."""
    gr.Warning(message)
    updates = tuple(gr.update() for _ in range(outputs))
    return updates[0] if outputs == 1 else updates


CACHE_SECONDS = 600


def demo_cases(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.iterdir() if (p / "precomputed.json").is_file())


def build_app(settings: Settings | None = None, demo_dir: Path = DEMO_DIR) -> gr.Blocks:
    settings = settings or load_settings()
    runner = persistent_runner(settings)

    def create_synthetic():
        return str(make_synthetic_ct(settings.storage_dir / "demo", settings.synthetic_seed))

    def cleared(message: str):
        """Remove the previous case so it cannot be approved by mistake."""
        gr.Warning(message)
        return (
            "",
            "",
            gr.update(value=0, interactive=False),
            None,
            pd.DataFrame(columns=HEADERS),
            "",
            "",
            gr.update(interactive=False),
        )

    def analyse(path, models="vfm", agents="multi"):
        if not path:
            return warn("Hãy chọn ca demo, tải ảnh .nii.gz hoặc tạo ca tổng hợp trước.", 8)
        config = {"models": models, "agents": agents}
        try:
            if settings.demo_mode:
                if path not in demo_cases(demo_dir):  # a name from the list, not a path
                    return cleared("Không có ca demo này.")
                state = runner.start_demo(demo_dir / path, config)
            else:
                state = runner.start(path, config)
        except Exception as error:
            # Only the type: the message may contain the uploaded file name
            logger.warning("Analysis failed: %s", type(error).__name__)
            if isinstance(error, ImageReadError):
                return cleared("Không phân tích được ảnh. Cần tệp NIfTI hợp lệ.")
            if isinstance(error, LLMQuotaError):
                return cleared("Đã hết hạn mức gọi LLM, thử lại sau.")
            if isinstance(error, LLMOutputError):
                return cleared("Không soạn được báo cáo: LLM trả kết quả sai định dạng.")
            return cleared(f"Lỗi khi phân tích ({type(error).__name__}).")
        image_path = state["preprocess"]["image_path"]
        outputs = state["model_outputs"]
        count = slice_count(image_path)
        # Open on the largest nodule
        slices = nodule_slices(outputs)
        if state["findings"]:
            largest = max(state["findings"], key=lambda f: f["values"]["diameter_mm"])
            index = slices[largest["id"]]
        else:
            index = count // 2
        report = state["draft_report"]
        return (
            state["study_id"],
            SIMULATED_BANNER if report["simulated"] else "",
            gr.update(maximum=count - 1, value=index, interactive=True),
            render_slice(image_path, outputs, index),
            findings_table(state),
            report["text"],
            status_text(state),
            gr.update(interactive=True),
        )

    def show_slice(study_id, index):
        if not study_id:
            return gr.update()
        state = runner.state(study_id)
        return render_slice(state["preprocess"]["image_path"], state["model_outputs"], int(index))

    def jump_to_row(study_id, event: gr.SelectData):
        # Use the row's own values: the row number changes when the table is sorted
        if not study_id or not event.row_value:
            return gr.update()
        finding_id = str(event.row_value[0]).split(" ")[0]
        index = nodule_slices(runner.state(study_id)["model_outputs"]).get(finding_id)
        return gr.update() if index is None else gr.update(value=index)

    def approve(study_id, reviewer, text):
        if not study_id:
            return warn("Chưa có ca nào được phân tích.", 2)
        if not reviewer.strip():
            return warn("Nhập tên người duyệt.", 2)
        if not text.strip():
            return warn("Báo cáo đang trống.", 2)
        if runner.state(study_id)["status"] != "awaiting_review":
            return warn("Ca này không ở trạng thái chờ duyệt.", 2)
        decision = {"approved": True, "reviewer": reviewer.strip(), "edited_text": text}
        try:
            state = runner.review(study_id, decision)
        except ApprovalRejected as rejection:
            return warn(str(rejection), 2)
        return status_text(state), gr.update(interactive=False)

    def ask(study_id, question):
        if not study_id:
            return warn("Chưa có ca nào được phân tích.", 1)
        if not question.strip():
            return warn("Nhập câu hỏi.", 1)
        try:
            return runner.ask(study_id, question.strip())
        except (ReviewStateError, LLMQuotaError, LLMOutputError) as error:
            logger.warning("Question failed: %s", type(error).__name__)
            return warn("Không trả lời được câu hỏi này.", 1)

    with gr.Blocks(
        title="lung-vfm-agents (demo)",
        analytics_enabled=False,
        # Uploads are cached under their original file name, which may contain a patient name:
        # every CACHE_SECONDS delete files older than that (Gradio also clears them on shutdown).
        delete_cache=(CACHE_SECONDS, CACHE_SECONDS),
    ) as app:
        gr.Markdown(
            "# Phân tích CT phổi (bản demo khung)\nCông cụ nghiên cứu, không dùng để chẩn đoán."
        )
        banner = gr.HTML()
        study = gr.State("")
        with gr.Row():
            if settings.demo_mode:
                gr.Markdown("**Chế độ demo:** kết quả mô hình ảnh được tính sẵn.")
                upload = gr.Dropdown(demo_cases(demo_dir), label="Ca demo", value=None)
            else:
                upload = gr.File(
                    label="Ảnh CT (.nii.gz)", file_types=[".nii", ".gz"], type="filepath"
                )
            with gr.Column():
                models = gr.Dropdown(["vfm", "baseline", "both"], value="vfm", label="Mô hình")
                agents = gr.Dropdown(
                    ["multi", "single", "multi_no_verifier", "multi_no_critic"],
                    value="multi",
                    label="Tác tử",
                )
                synth = gr.Button("Tạo ca tổng hợp", visible=not settings.demo_mode)
                run = gr.Button("Phân tích", variant="primary")
        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Lát cắt axial", type="numpy", interactive=False)
                slider = gr.Slider(0, 1, value=0, step=1, label="Lát", interactive=False)
            with gr.Column():
                status = gr.Markdown()
                table = gr.Dataframe(
                    headers=HEADERS,
                    label="Phát hiện (bấm một dòng để xem lát của nốt)",
                    interactive=False,
                    wrap=True,
                )
        report = gr.Textbox(label="Báo cáo nháp (bác sĩ có thể sửa)", lines=22)
        with gr.Row():
            reviewer = gr.Textbox(label="Người duyệt")
            approve_button = gr.Button("Bác sĩ duyệt", variant="primary", interactive=False)

        with gr.Row():
            question = gr.Textbox(label="Hỏi về ca này (không nhập tên hay mã bệnh nhân)")
            answer = gr.Textbox(label="Trả lời", interactive=False)
        ask_button = gr.Button("Hỏi")

        synth.click(create_synthetic, outputs=upload)
        ask_button.click(ask, inputs=[study, question], outputs=answer)
        run.click(
            analyse,
            inputs=[upload, models, agents],
            outputs=[study, banner, slider, image, table, report, status, approve_button],
        )
        # Changing the slider redraws the image
        slider.change(show_slice, inputs=[study, slider], outputs=image)
        table.select(jump_to_row, inputs=study, outputs=slider)
        approve_button.click(
            approve, inputs=[study, reviewer, report], outputs=[status, approve_button]
        )
    return app


def launch_app(settings: Settings, **launch_kwargs) -> gr.Blocks:
    """Build and launch the app with the options every launch needs."""
    auth = None
    if bool(settings.gradio_user) != bool(settings.gradio_password):
        raise ValueError("Set both GRADIO_USER and GRADIO_PASSWORD, or neither.")
    if settings.gradio_user:
        auth = (settings.gradio_user, settings.gradio_password.get_secret_value())
    server = launch_kwargs.get("server_name") or os.environ.get("GRADIO_SERVER_NAME", "")
    if server == "0.0.0.0" and not auth:
        raise ValueError("Set GRADIO_USER and GRADIO_PASSWORD before listening on 0.0.0.0.")
    app = build_app(settings)
    # Gradio only serves files from cwd and the temp directory unless listed here
    app.queue().launch(
        auth=auth, allowed_paths=[str(settings.storage_dir / "demo")], **launch_kwargs
    )
    return app


def main() -> None:
    launch_app(load_settings())


if __name__ == "__main__":
    main()
