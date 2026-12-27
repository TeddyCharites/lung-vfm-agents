"""TN1 supplement: MedSAM2 minus the HU threshold, paired on the same matched nodules (test split).

Uses the per-case results saved by eval/tn1_nodule.py and the HU threshold chosen on validation;
no model is run. 95% interval: bootstrap over patients (one CT per patient).

  uv run python eval/tn1_paired.py
"""

import json
from pathlib import Path

import numpy as np
from tn1_nodule import THRESHOLD_FILE, bootstrap_ci

from lungvfm.config import REPO_ROOT, load_settings


def differences(cases: list[dict], threshold: int) -> dict:
    """{metric: (mean, low, high)} of MedSAM2 minus the threshold baseline."""
    out = {}
    for metric in ("dice", "err_mm"):
        groups = [
            [r[f"medsam2_{metric}"] - r[f"hu{threshold}_{metric}"] for r in c["matched"]]
            for c in cases
        ]
        values = [v for g in groups for v in g]
        out[metric] = (float(np.mean(values)), *bootstrap_ci(groups))
    return out


def main(results: Path = REPO_ROOT / "eval" / "results") -> None:
    chosen = json.loads((results / THRESHOLD_FILE).read_text(encoding="utf-8"))
    split = json.loads((REPO_ROOT / "configs/splits/lidc_tn1.json").read_text(encoding="utf-8"))
    cache = load_settings().storage_dir / "tn1" / chosen["tag"]
    paths = [cache / f"{c['series_uid']}.json" for c in split["cases"] if c["split"] == "test"]
    # Cases refused by preprocessing have no saved result, as in the main table
    cases = [json.loads(p.read_text(encoding="utf-8")) for p in paths if p.is_file()]
    threshold = chosen["hu_threshold"]
    found = differences(cases, threshold)
    matched = sum(len(c["matched"]) for c in cases)
    means = {
        name: float(np.mean([r[f"{name}_dice"] for c in cases for r in c["matched"]]))
        for name in ("medsam2", f"hu{threshold}")
    }
    lines = [
        "# TN1 – chênh lệch theo cặp, tập test (phân tích bổ sung sau bảng chính)",
        "",
        f"- MedSAM2 trừ ngưỡng {threshold} HU, cùng nốt; {len(cases)} ca, {matched} nốt ghép được; "
        "bootstrap 2000 lần theo bệnh nhân, seed 0.",
        f"- Mô hình và cấu hình: {chosen['tag']}",
        f"- Kiểm tra khớp bảng chính: Dice MedSAM2 {means['medsam2']:.3f}, ngưỡng HU "
        f"{means[f'hu{threshold}']:.3f}.",
        "- Chỉ trên nốt bộ phát hiện tìm được; chưa loại trừ MedSAM2 đã huấn luyện trên LIDC.",
        "",
        "| Chỉ số | Chênh lệch trung bình | KTC 95% |",
        "|---|---|---|",
        "| Dice (dương = MedSAM2 tốt hơn) | {:+.3f} | [{:+.3f}, {:+.3f}] |".format(*found["dice"]),
        "| Sai số đường kính, mm (âm = MedSAM2 tốt hơn) | {:+.2f} | [{:+.2f}, {:+.2f}] |".format(
            *found["err_mm"]
        ),
    ]
    text = "\n".join(lines) + "\n"
    (results / "tn1_paired.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
