"""Thresholds of the HU/shape rules on LIDC validation, then precision per level on test (once).

The rules and the selection procedure were written in design.md 4.2.3 before any feature was
computed. TN1 saved no box or mask, so `extract` reruns the same detector and segmenter with the
same patch and refuses a case whose nodules do not reproduce the saved ones: the correct/incorrect
labels are the saved TN1 ones.

  uv run python eval/tn1_hu_rules.py extract --split val
  uv run python eval/tn1_hu_rules.py select
  uv run python eval/tn1_hu_rules.py extract --split test
  uv run python eval/tn1_hu_rules.py test
"""

import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from tn1_nodule import THRESHOLD_FILE, cache_tag, wilson

from lungvfm.config import REPO_ROOT, load_settings
from lungvfm.io.readers import identify_case
from lungvfm.models import measure, medsam2, retinanet
from lungvfm.safelog import describe_error, setup_safe_logging
from lungvfm.schemas import Nodule
from lungvfm.verify.rules import hu_shape_fails, nodule_flags, nodule_level

FILL_GRID = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
ELONGATION_GRID = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
OUTSIDE_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
MIN_PER_GROUP = 10
HU_KEYS = ("hu_box_fill", "hu_elongation", "hu_outside_fraction")
RESULTS = REPO_ROOT / "eval" / "results"
CHOSEN = "tn1_hu_rules_thresholds.json"
# The confidence table of tn1.md: the test run must cover exactly these detections
TN1_DETECTIONS, TN1_CORRECT = 93 + 1 + 41 + 1, 93 + 1


def same_nodule(saved: dict, again: dict) -> bool:
    return (
        abs(saved["volume_mm3"] - again["volume_mm3"]) <= 0.01 * saved["volume_mm3"]
        and abs(saved["mean_hu"] - again["mean_hu"]) <= 2
        and abs(saved["mask_box_iou"] - again["mask_box_iou"]) <= 0.01
    )


def choose(detections: list[dict], defaults) -> dict:
    """`detections`: {"nodule": Nodule, "correct": bool}. Highest Youden index of the HU flag;
    ties go to the fewest flags, then to the loosest thresholds."""
    n_correct = sum(bool(d["correct"]) for d in detections)
    n_incorrect = len(detections) - n_correct
    names = ("min_hu_box_fill", "max_hu_elongation", "max_hu_outside_fraction")
    choice = {k: getattr(defaults, k) for k in names}
    choice |= {"n_correct": n_correct, "n_incorrect": n_incorrect, "changed": False}
    if min(n_correct, n_incorrect) < MIN_PER_GROUP:
        return choice | {"reason": f"fewer than {MIN_PER_GROUP} in a group: default kept"}
    grid = []
    for values in itertools.product(FILL_GRID, ELONGATION_GRID, OUTSIDE_GRID):
        thresholds = defaults.model_copy(update=dict(zip(names, values, strict=True)))
        flagged = {True: [], False: []}
        for d in detections:
            flagged[bool(d["correct"])].append(hu_shape_fails(d["nodule"], thresholds))
        youden = float(np.mean(flagged[False]) - np.mean(flagged[True]))
        count = sum(flagged[True]) + sum(flagged[False])
        grid.append(((round(youden, 9), -count, -values[0], values[1], values[2]), values, flagged))
    best, values, flagged = max(grid, key=lambda g: g[0])
    if best[0] <= 0:
        return choice | {"youden": best[0], "reason": "no grid point separates: default kept"}
    return choice | dict(zip(names, values, strict=True)) | {
        "changed": True,
        "youden": best[0],
        "flagged_incorrect": f"{sum(flagged[False])}/{n_incorrect}",
        "flagged_correct": f"{sum(flagged[True])}/{n_correct}",
        "reason": "highest Youden index on validation",
    }  # fmt: skip


def precision_gap(cases: list[list[tuple[str, bool]]], seed: int = 0, n: int = 2000):
    """Precision of "high" minus "medium", with a 95% interval resampling patients."""

    def gap(chosen) -> float:
        rows = [r for c in chosen for r in c]
        means = [[ok for level, ok in rows if level == name] for name in ("high", "medium")]
        return float(np.mean(means[0]) - np.mean(means[1])) if all(means) else np.nan

    rng = np.random.default_rng(seed)
    samples = [gap([cases[i] for i in rng.integers(0, len(cases), len(cases))]) for _ in range(n)]
    samples = [s for s in samples if not np.isnan(s)]
    low, high = np.percentile(samples, [2.5, 97.5]) if samples else (np.nan, np.nan)
    return gap(cases), float(low), float(high), len(samples)


def split_uids(name: str) -> list[str]:
    split = json.loads((REPO_ROOT / "configs/splits/lidc_tn1.json").read_text(encoding="utf-8"))
    return [c["series_uid"] for c in split["cases"] if c["split"] == name]


def folders(settings) -> tuple[Path, Path, str]:
    tag = json.loads((RESULTS / THRESHOLD_FILE).read_text(encoding="utf-8"))["tag"]
    return settings.storage_dir / "tn1" / tag, settings.storage_dir / "tn1_hu" / tag, tag


def extract(settings, split: str) -> int:
    saved_dir, out, tag = folders(settings)
    out.mkdir(parents=True, exist_ok=True)
    models = settings.data_dir / "models"
    detector = retinanet.RetinaNetModel(models, settings.device)
    segmenter = medsam2.MedSam2Model(models, settings.device)
    loaded = cache_tag(
        detector.info.version, segmenter.info.version, settings.detector.score_threshold
    )
    if loaded != tag:
        print("Models or settings differ from the saved TN1 run.", file=sys.stderr)
        return 2
    uids = [u for u in split_uids(split) if (saved_dir / f"{u}.json").is_file()]
    failed = 0
    for number, uid in enumerate(uids, start=1):
        try:
            record = json.loads((saved_dir / f"{uid}.json").read_text(encoding="utf-8"))
            folder = settings.data_dir / "lidc" / "dicom" / uid
            case_dir = settings.storage_dir / "preprocessed_lidc" / identify_case(
                folder, settings.case_id_salt
            )  # fmt: skip
            image = sitk.ReadImage(str(case_dir / "image.nii.gz"))
            ct, spacing = sitk.GetArrayFromImage(image), image.GetSpacing()
            found = detector.detect(image, patch_size=tuple(record["patch_size"]))
            boxes = retinanet.nodule_boxes(image, found.boxes, settings.detector.score_threshold)
            masks = segmenter.segment(ct, {b.id: b.box for b in boxes}).masks
            if len(boxes) != len(record["detections"]):
                raise ValueError("The number of boxes differs from the saved TN1 result")
            features = []
            for box, old in zip(boxes, record["detections"], strict=True):
                mask = masks.get(box.id)
                has_mask = mask is not None and bool(mask.any())
                if has_mask != (old["nodule"] is not None):
                    raise ValueError("A mask appeared or vanished since the saved TN1 result")
                if not has_mask:
                    features.append(None)
                    continue
                again = measure.nodule_measurements(mask, ct, spacing, box.box)
                if not same_nodule(old["nodule"], again):
                    raise ValueError("A nodule differs from the saved TN1 result")
                features.append({k: again[k] for k in HU_KEYS})
            np.savez_compressed(out / f"{uid}.npz", **{str(i): m for i, m in masks.items()})
            saved_boxes = [b.model_dump(mode="json") for b in boxes]
            (out / f"{uid}.json").write_text(
                json.dumps({"features": features, "boxes": saved_boxes}), encoding="utf-8"
            )
            print(f"[{number}/{len(uids)}] boxes {len(boxes)} reproduced", flush=True)
        except Exception as error:  # noqa: BLE001  go on; a missing case blocks the next step
            failed += 1
            print(f"case {number} failed: {describe_error(error)}", file=sys.stderr)
    print(f"{split}: {len(uids) - failed}/{len(uids)} cases extracted")
    return 1 if failed else 0


def load_cases(settings, split: str) -> list[dict]:
    """Saved TN1 records with the HU features added. Every saved case must have been extracted."""
    saved_dir, features_dir, _ = folders(settings)
    cases = []
    for uid in split_uids(split):
        if not (saved_dir / f"{uid}.json").is_file():
            continue  # refused by preprocessing, as in the TN1 tables
        record = json.loads((saved_dir / f"{uid}.json").read_text(encoding="utf-8"))
        added = json.loads((features_dir / f"{uid}.json").read_text(encoding="utf-8"))
        detections = [
            {"nodule": Nodule.model_validate(d["nodule"] | f), "correct": d["correct"]}
            for d, f in zip(record["detections"], added["features"], strict=True)
            if d["nodule"] is not None
        ]
        cases.append({"detections": detections, "lobes_usable": record.get("lobes_usable", True)})
    return cases


def committed(*paths: Path) -> bool:
    """True if every file is tracked by git and unchanged since the last commit."""
    for path in paths:
        for args in (["ls-files", "--error-unmatch"], ["diff", "--quiet", "HEAD", "--"]):
            command = ["git", "-C", str(REPO_ROOT), *args, str(path)]
            if subprocess.run(command, capture_output=True).returncode:
                return False
    return True


def select(settings) -> int:
    if (RESULTS / "tn1_levels.md").is_file():
        print("The test set was already evaluated: thresholds stay locked.", file=sys.stderr)
        return 2
    cases = load_cases(settings, "val")
    choice = choose([d for c in cases for d in c["detections"]], settings.verifier)
    choice |= {"n_val_cases": len(cases), "tag": folders(settings)[2]}
    (RESULTS / CHOSEN).write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print(json.dumps(choice, indent=1))
    return 0


def test(settings) -> int:
    if (RESULTS / "tn1_levels.md").is_file():
        print("The test set was already evaluated: tn1_levels.md exists.", file=sys.stderr)
        return 2
    if not committed(RESULTS / CHOSEN, REPO_ROOT / "configs" / "default.yaml"):
        print("Commit the thresholds and configs/default.yaml first.", file=sys.stderr)
        return 2
    chosen = json.loads((RESULTS / CHOSEN).read_text(encoding="utf-8"))
    if chosen["tag"] != folders(settings)[2]:
        print("The thresholds were chosen with other models or settings.", file=sys.stderr)
        return 2
    names = ("min_hu_box_fill", "max_hu_elongation", "max_hu_outside_fraction")
    thresholds = settings.verifier.model_copy(update={k: chosen[k] for k in names})
    if thresholds != settings.verifier:
        print("configs/default.yaml differs from the locked thresholds.", file=sys.stderr)
        return 2
    cases = load_cases(settings, "test")
    rows = [
        [
            (nodule_level(nodule_flags(d["nodule"], thresholds), True), bool(d["correct"]))
            for d in c["detections"]
        ]
        for c in cases
        if c["lobes_usable"]  # the same detections as the confidence table of tn1.md
    ]
    flat = [r for c in rows for r in c]
    if (len(flat), sum(ok for _, ok in flat)) != (TN1_DETECTIONS, TN1_CORRECT):
        print("The detections differ from the confidence table of tn1.md.", file=sys.stderr)
        return 2
    difference, low, high, used = precision_gap(rows)
    verdict = (
        "Không ước lượng được: một trong hai mức không có phát hiện nào."
        if np.isnan(difference)
        else "Mức cao có precision tốt hơn mức trung bình (khoảng tin cậy nằm trên 0)."
        if low > 0
        else "KHÔNG cho thấy mức cao có precision tốt hơn mức trung bình."
    )
    lines = [
        "# TN1 – precision theo mức tin cậy với luật HU và hình thái, tập test",
        "",
        "- Phân tích bổ sung: luật được thêm SAU khi đã xem kết quả TN1 test; chạy test một lần.",
        f"- Ngưỡng khóa trên validation ({chosen['n_val_cases']} ca, {chosen['n_correct']} đúng / "
        f"{chosen['n_incorrect']} sai; kém chắc chắn): lấp đầy >= {chosen[names[0]]}, độ dài "
        f"<= {chosen[names[1]]}, ngoài hộp <= {chosen[names[2]]}; {chosen['reason']}.",
        f"- {len(cases)} ca, {len(flat)} phát hiện (bỏ ca thiếu hoặc nghi ngờ mask thùy, như "
        "bảng trong tn1.md); đúng = ghép được nốt chuẩn và Dice >= 0.5.",
        f"- Mô hình và cấu hình: {chosen['tag']}",
        "",
        "| Mức tin cậy | Precision [95% CI Wilson] |",
        "|---|---|",
    ]
    table = [["level", "correct", "total", "n_cases", "seed", "tag"]]
    for name in ("high", "medium", "low"):
        values = [ok for level, ok in flat if level == name]
        lines.append(f"| {name} | {wilson(sum(values), len(values))} |")
        table.append([name, sum(values), len(values), len(cases), 0, chosen["tag"]])
    with open(RESULTS / "tn1_levels.csv", "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(table)
    lines += [
        "",
        verdict
        if np.isnan(difference)
        else f"Cao trừ trung bình: {difference:+.3f}, KTC 95% [{low:+.3f}, {high:+.3f}] "
        f"(bootstrap theo bệnh nhân, {used} mẫu có đủ hai mức, seed 0). {verdict}",
    ]
    text = "\n".join(lines) + "\n"
    (RESULTS / "tn1_levels.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("extract", "select", "test"))
    parser.add_argument("--split", choices=("val", "test"))
    args = parser.parse_args(argv)
    setup_safe_logging()
    settings = load_settings()
    if args.step == "extract":
        if not args.split:
            parser.error("extract needs --split")
        if args.split == "test" and not (RESULTS / CHOSEN).is_file():
            parser.error("lock the thresholds on validation first")
        return extract(settings, args.split)
    return select(settings) if args.step == "select" else test(settings)


if __name__ == "__main__":
    sys.exit(main())
