"""Supplementary numbers for TN2, computed after the test table from the saved scores.

They do not replace the planned result: they show how much it depends on the split and whether a
score is specific to its own abnormality. Nothing is tuned.

  uv run python eval/tn2_extra.py
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from tn2_screening import LISTING, SPLIT, TASKS, auc_interval, read_scores

from lungvfm.config import REPO_ROOT, load_settings


def rows(volumes: list[dict], scores: dict, halves: dict) -> list[tuple]:
    by_name = {v["volume"]: v for v in volumes}
    groups = {
        "nửa hiệu chỉnh": halves["calibration"],
        "nửa test": halves["test"],
        "cả hai nửa": halves["calibration"] + halves["test"],
    }
    out = []
    for group, names in groups.items():
        names = [n for n in names if n in scores]
        for score_of, prompt in TASKS.items():
            values = np.array([scores[n][prompt] for n in names])
            for label_of in TASKS:
                labels = np.array([by_name[n][label_of] for n in names])
                out.append(
                    (group, score_of, label_of, len(names), roc_auc_score(labels, values),
                     *auc_interval(labels, values))
                )  # fmt: skip
    return out


def main(out: Path = REPO_ROOT / "eval" / "results" / "tn2_extra.md") -> None:
    volumes = json.loads(LISTING.read_text(encoding="utf-8"))["volumes"]
    halves = json.loads(SPLIT.read_text(encoding="utf-8"))["halves"]
    scores, _, tags, _ = read_scores(load_settings().storage_dir / "tn2" / "scores", volumes)
    lines = [
        "# TN2 – phân tích bổ sung (tính sau bảng test, không tinh chỉnh gì)",
        "",
        f"- Mô hình, prompt, tiền xử lý: {', '.join(sorted(tags))}",
        "",
        "| Tập | Điểm của | Nhãn | Số ca | AUC (KTC 95%) |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {g} | {s} | {label} | {n} | {auc:.3f} ({low:.3f}-{high:.3f}) |"
        for g, s, label, n, auc, low, high in rows(volumes, scores, halves)
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
