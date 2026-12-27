"""Figures for the report, drawn only from the files in eval/results. Output: reports/figures/.

A figure whose result file does not exist is skipped, never filled with made-up values.
TN5 runs with the fake LLM are not drawn: their rates follow from the code.

  uv run python scripts/make_figures.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lungvfm.config import REPO_ROOT  # noqa: E402

COLOURS = ("#257de0", "#f47230", "#00b894")  # first categorical slots of a validated palette
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def axes(title: str, width: float = 7.0):
    figure, ax = plt.subplots(figsize=(width, 4.0), dpi=200)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return figure, ax


def save(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def bars(ax, labels: list[str], series: dict[str, list[float]], fmt: str, errors=None) -> None:
    width = 0.8 / len(series)
    for index, (name, values) in enumerate(series.items()):
        x = [i + (index - (len(series) - 1) / 2) * width for i in range(len(labels))]
        drawn = ax.bar(x, values, width * 0.92, color=COLOURS[index], label=name,
                       yerr=errors, error_kw={"ecolor": MUTED, "capsize": 3})  # fmt: skip
        ax.bar_label(drawn, fmt=fmt, fontsize=8, color=TEXT, padding=2)
    ax.set_xticks(range(len(labels)), labels)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8, ncols=len(series), loc="upper left")


def froc(results: Path, out: Path) -> Path:
    table = read(results / "froc_pipeline_check.csv")
    rows = [r for r in table if r["fp_per_scan"] != "CPM"]
    fp = [float(r["fp_per_scan"]) for r in rows]
    sensitivity = [float(r["sensitivity"]) for r in rows]
    figure, ax = axes(f"FROC – KIỂM TRA PIPELINE, không độc lập ({rows[0]['n_scans']} ca LUNA16)")
    ax.plot(fp, sensitivity, color=COLOURS[0], linewidth=2, marker="o", markersize=6)
    for x, y in zip(fp, sensitivity, strict=True):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color=TEXT)  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.set_xticks(fp, [f"{v:g}" for v in fp])
    ax.set_ylim(0.7, 1.04)
    ax.set_xlabel("Dương tính giả / ca", color=MUTED, fontsize=9)
    ax.set_ylabel("Độ nhạy", color=MUTED, fontsize=9)
    save(figure, out / "froc_pipeline_check.png")
    return out / "froc_pipeline_check.png"


def rag(results: Path, out: Path) -> Path:
    rows = read(results / "rag_eval_summary.csv")
    figure, ax = axes(f"Tìm hướng dẫn lâm sàng ({rows[0]['n_scored']} câu, đáp án do AI soạn)")
    keys = (("top1_citation_acc", "Top-1"), ("top3_citation_acc", "Top-3"),
            ("recall3_doc_page", "Recall@3 (tài liệu+trang)"))  # fmt: skip
    series = {name: [float(r[key]) for r in rows] for key, name in keys}
    bars(ax, [r["config"] for r in rows], series, "%.2f")
    ax.set_ylim(0, 1.15)
    save(figure, out / "rag_retrieval.png")
    return out / "rag_retrieval.png"


def tn1(results: Path, out: Path) -> list[Path]:
    """Test table if it exists, otherwise validation, named as such."""
    split = "test" if (results / "tn1.csv").is_file() else "val"
    rows = read(results / ("tn1.csv" if split == "test" else "tn1_val.csv"))
    names = {"box": "Hộp RetinaNet", "hu": "Ngưỡng HU", "medsam2": "MedSAM2"}
    labels = [names[r["method"]] for r in rows]
    note = f"TN1, tập {split.upper()} ({rows[0]['n_cases']} ca, {rows[0]['n_matched']} nốt)"
    written = []
    for key, sd, title, fmt, stem in (
        ("dice_mean", "dice_sd", "Dice", "%.3f", "dice"),
        ("err_mm_mean", "err_mm_sd", "Sai số đường kính (mm)", "%.2f", "diameter_error"),
    ):
        figure, ax = axes(f"{title} – {note}", 5.5)
        bars(ax, labels, {title: [float(r[key]) for r in rows]}, fmt)
        ax.set_xlabel(
            "Độ lệch chuẩn: " + ", ".join(f"{float(r[sd]):.2f}" for r in rows),
            color=MUTED,
            fontsize=8,
        )
        ax.margins(y=0.15)
        path = out / f"tn1_{split}_{stem}.png"
        save(figure, path)
        written.append(path)
    return written


def tn2(results: Path, out: Path) -> Path:
    rows = read(results / "tn2.csv")
    figure, ax = axes("TN2 – CT-CLIP zero-shot trên CT-RATE (AUC, KTC 95%)", 5.0)
    values = [float(r["auc"]) for r in rows]
    errors = [
        [v - float(r["auc_low"]) for v, r in zip(values, rows, strict=True)],
        [float(r["auc_high"]) - v for v, r in zip(values, rows, strict=True)],
    ]
    bars(ax, [r["abnormality"] for r in rows], {"AUC": values}, "%.3f", errors)
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle="--")
    ax.set_ylim(0, 1.1)
    save(figure, out / "tn2_auc.png")
    return out / "tn2_auc.png"


def main(results: Path = REPO_ROOT / "eval" / "results",
         out: Path = REPO_ROOT / "reports" / "figures") -> int:  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    for draw in (froc, rag, tn1, tn2):
        try:
            written = draw(results, out)
        except FileNotFoundError as missing:
            print(f"{draw.__name__}: skipped, {Path(missing.filename).name} does not exist")
            continue
        for path in written if isinstance(written, list) else [written]:
            print(path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
