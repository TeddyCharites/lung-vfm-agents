"""FROC + CPM of the RetinaNet bundle on LUNA16 subset0: a PIPELINE CHECK ONLY.

The bundle was trained and validated on LUNA16, so these numbers are not an independent evaluation
and must not be reported as detection performance (CLAUDE.md rule 5).

    uv run python eval/nodule_froc.py --check 2   # compare box centres with annotations first
    uv run python eval/nodule_froc.py             # all cases; finished ones are cached

Matching follows the official noduleCADEvaluationLUNA16.py (LUNA16 evaluationScript.zip, Zenodo
3723295): a box hits a nodule if its centre is closer than the nodule radius; boxes on excluded
findings (diameter -1 counts as 10 mm) are ignored; extra hits on one nodule are ignored; at most
100 boxes per scan. CPM = mean sensitivity at 1/8, 1/4, 1/2, 1, 2, 4, 8 false positives per scan.
"""

import argparse
import csv
import json
import logging
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import monai
import numpy as np
import SimpleITK as sitk
import torch

from lungvfm.config import REPO_ROOT, load_settings
from lungvfm.io.readers import clamp_below_air
from lungvfm.models import retinanet
from lungvfm.safelog import describe_error, setup_safe_logging

FP_RATES = (0.125, 0.25, 0.5, 1, 2, 4, 8)
MAX_MARKS = 100
RESULT_NAME = "froc_pipeline_check"
NOTE = (
    "KIỂM TRA PIPELINE, không phải kết quả đánh giá độc lập: bundle được huấn luyện và chọn "
    "mô hình trên LUNA16."
)


def read_annotations(path: Path) -> dict[str, list[tuple[np.ndarray, float]]]:
    """seriesuid -> [(centre in LPS mm, diameter mm)]."""
    result: dict = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            centre = np.array([float(row[k]) for k in ("coordX", "coordY", "coordZ")])
            result.setdefault(row["seriesuid"], []).append((centre, float(row["diameter_mm"])))
    return result


def match_case(candidates: list, nodules: list, excluded: list) -> tuple[list, list]:
    """candidates: [(centre, score)]. Returns (best score or None per nodule, false-positive
    scores)."""
    candidates = sorted(candidates, key=lambda c: -c[1])[:MAX_MARKS]
    centres = np.array([c for c, _ in candidates], dtype=float).reshape(-1, 3)
    used = np.zeros(len(candidates), dtype=bool)

    def inside(centre, diameter):
        radius = (diameter if diameter >= 0 else 10.0) / 2
        return np.flatnonzero(((centres - centre) ** 2).sum(axis=1) < radius**2)

    hits = []
    for centre, diameter in nodules:
        matched = inside(centre, diameter)
        used[matched] = True
        hits.append(max((candidates[i][1] for i in matched), default=None))
    for centre, diameter in excluded:
        used[inside(centre, diameter)] = True
    return hits, [score for (_, score), u in zip(candidates, used, strict=True) if not u]


def froc_curve(hits: list, false_positives: list, n_scans: int) -> tuple[np.ndarray, np.ndarray]:
    """(false positives per scan, sensitivity) at every score threshold, starting at (0, 0)."""
    detected = [s for s in hits if s is not None]
    thresholds = np.unique(np.array(detected + list(false_positives), dtype=float))[::-1]
    found, wrong = np.sort(detected), np.sort(false_positives)
    fps = [(len(wrong) - np.searchsorted(wrong, t)) / n_scans for t in thresholds]
    sens = [(len(found) - np.searchsorted(found, t)) / len(hits) for t in thresholds]
    return np.array([0.0, *fps]), np.array([0.0, *sens])


def cpm(fps: np.ndarray, sens: np.ndarray) -> tuple[list[float], float]:
    values = np.interp(FP_RATES, fps, sens).tolist()
    return values, float(np.mean(values))


def load_ct(path: Path) -> sitk.Image:
    return clamp_below_air(sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS"))[0]


def detect_cached(path: Path, model, cache: Path, patch: tuple | None) -> dict:
    """Detection of one scan, stored as JSON so an interrupted run resumes."""
    target = cache / f"{path.stem}.json"
    if target.is_file():
        saved = json.loads(target.read_text(encoding="utf-8"))
        if patch is None or tuple(saved["patch_size"]) == patch:
            return saved
    found = model.detect(load_ct(path), patch)
    saved = {
        "model": model.info.model_dump(),
        "patch_size": list(found.patch_size),
        "peak_vram_mb": found.peak_vram_mb,
        "runtime_s": found.runtime_s,
        "boxes": [b._asdict() for b in found.boxes],
    }
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(saved), encoding="utf-8")
    tmp.replace(target)
    return saved


def print_check(uid: str, saved: dict, nodules: list, threshold: float) -> None:
    """For every annotated nodule: the best box inside it, or the nearest box if none."""
    patch = "x".join(map(str, saved["patch_size"]))
    vram = saved["peak_vram_mb"]
    memory = "n/a" if vram is None else f"{vram:.0f} MB"
    count = sum(b["score"] >= threshold for b in saved["boxes"])
    print(f"\n{uid}\n  patch {patch}, {saved['runtime_s']:.1f} s, peak VRAM {memory}, "
          f"{count} boxes >= {threshold}")  # fmt: skip
    for centre, diameter in nodules:
        distances = [np.linalg.norm(np.array(b["center_mm"]) - centre) for b in saved["boxes"]]
        print(f"  annotation centre LPS {np.round(centre, 1).tolist()}, d={diameter:.1f} mm")
        if not distances:
            print("    no box")
            continue
        inside = [i for i, d in enumerate(distances) if d < diameter / 2]
        index = inside[0] if inside else int(np.argmin(distances))  # boxes are sorted by score
        box = saved["boxes"][index]
        print(f"    box centre LPS {np.round(box['center_mm'], 1).tolist()}, "
              f"score {box['score']:.2f}, distance {distances[index]:.2f} mm, "
              f"distance/radius {distances[index] / (diameter / 2):.2f}"
              f"{'  HIT' if inside else '  MISS'}")  # fmt: skip


CSV_NOTE = "pipeline_check_not_independent"


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True)  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def write_results(out: Path, rows: list, hits: list, false_positives: list, n_scans: int) -> None:
    fps, sens = froc_curve(hits, false_positives, n_scans)
    values, score = cpm(fps, sens)
    models = sorted({f"{r['model']} {r['version']}" for r in rows})
    patches = Counter(r["patch_size"] for r in rows)
    vrams = [r["peak_vram_mb"] for r in rows if r["peak_vram_mb"] is not None]
    used = ", ".join(f"{p} ({n} ca)" for p, n in patches.most_common())
    lines = [
        "# FROC kiểm tra pipeline: RetinaNet trên LUNA16 subset0",
        "",
        f"**{NOTE}**",
        "",
        f"- Mô hình: {', '.join(models)}",
        f"- Ngày lập bảng: {date.today().isoformat()}; commit: {git_commit()}; "
        f"INFERENCE_REVISION {retinanet.INFERENCE_REVISION}; MONAI {monai.__version__}; "
        f"torch {torch.__version__}",
        f"- Số ca: {n_scans}; số nốt: {len(hits)}; seed: không dùng (suy luận tất định về dữ liệu)",
        f"- Patch thực dùng: {used}; patch trong config bundle: "
        + "x".join(map(str, retinanet.CONFIG_PATCH)),
        f"- VRAM tối đa: {f'{max(vrams):.0f} MB' if vrams else 'n/a'}; thời gian trung bình: "
        f"{np.mean([r['runtime_s'] for r in rows]):.1f} s/ca",
        "- Ghép nốt và loại trừ: theo noduleCADEvaluationLUNA16.py và annotations_excluded.csv "
        "(gói evaluationScript.zip của LUNA16, Zenodo 3723295)",
        "",
        "| Dương tính giả / ca | " + " | ".join(f"{r:g}" for r in FP_RATES) + " | CPM |",
        "|---" * (len(FP_RATES) + 2) + "|",
        "| Độ nhạy | " + " | ".join(f"{v:.3f}" for v in values) + f" | {score:.3f} |",
        "",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{RESULT_NAME}.md").write_text("\n".join(lines), encoding="utf-8")
    with open(out / f"{RESULT_NAME}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["fp_per_scan", "sensitivity", "n_scans", "n_nodules", "model", "patches", "note"]
        )
        for rate, value in [*zip(FP_RATES, values, strict=True), ("CPM", score)]:
            row = [rate, f"{value:.4f}", n_scans, len(hits), "; ".join(models), used]
            writer.writerow([*row, CSV_NOTE])
    with open(out / f"{RESULT_NAME}_cases.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*rows[0], "note"])
        writer.writeheader()
        writer.writerows(row | {"note": CSV_NOTE} for row in rows)
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", type=int, metavar="N", help="only compare N cases, no FROC")
    parser.add_argument("--patch", type=int, nargs=3, help="fix the sliding window (x y z)")
    args = parser.parse_args(argv)
    setup_safe_logging()
    settings = load_settings()
    data = settings.data_dir / "luna16"
    scans = sorted((data / "subset0").glob("*.mhd"))
    included = read_annotations(data / "annotations.csv")
    excluded = read_annotations(data / "annotations_excluded.csv")
    if not scans:
        print("No .mhd files in $DATA_DIR/luna16/subset0", file=sys.stderr)
        return 2
    if args.check:  # the cases with the largest nodules
        scans = [s for s in scans if s.stem in included]
        scans = sorted(scans, key=lambda s: -max(d for _, d in included[s.stem]))[: args.check]

    model = retinanet.RetinaNetModel(settings.data_dir / "models", settings.device)
    tag = f"{model.info.version.replace(':', '-')}_r{retinanet.INFERENCE_REVISION}"
    cache = settings.storage_dir / "froc" / tag
    cache.mkdir(parents=True, exist_ok=True)
    patch = tuple(args.patch) if args.patch else None
    rows, hits, false_positives, failed = [], [], [], 0
    for number, scan in enumerate(scans, start=1):
        try:
            saved = detect_cached(scan, model, cache, patch)
        except Exception as error:  # noqa: BLE001  go on, but no table from a partial set
            failed += 1
            print(f"{scan.stem} failed: {describe_error(error)}", file=sys.stderr)
            continue
        nodules = included.get(scan.stem, [])
        if args.check:
            print_check(scan.stem, saved, nodules, settings.detector.score_threshold)
            continue
        candidates = [(b["center_mm"], b["score"]) for b in saved["boxes"]]
        found, wrong = match_case(candidates, nodules, excluded.get(scan.stem, []))
        hits += found
        false_positives += wrong
        rows.append({
            "seriesuid": scan.stem,  # public LUNA16 identifier
            "model": saved["model"]["name"],
            "version": saved["model"]["version"],
            "patch_size": "x".join(map(str, saved["patch_size"])),
            "peak_vram_mb": saved["peak_vram_mb"],
            "runtime_s": saved["runtime_s"],
            "nodules": len(nodules),
            "nodules_found": sum(s is not None for s in found),
        })  # fmt: skip
        done = f"[{number}/{len(scans)}] {rows[-1]['nodules_found']}/{len(nodules)} nodules"
        print(f"{done}, patch {rows[-1]['patch_size']}, {saved['runtime_s']:.1f} s", flush=True)
    if failed:
        print(f"{failed} scans failed: no FROC table written. Run again.", file=sys.stderr)
        return 1
    if not args.check:
        write_results(REPO_ROOT / "eval" / "results", rows, hits, false_positives, len(scans))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
