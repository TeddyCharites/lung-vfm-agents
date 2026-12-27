"""TN1 (design.md 5.7): nodule segmentation and size on LIDC-IDRI cases outside LUNA16.

    uv run python eval/tn1_nodule.py --split val --limit 2 --overlays 2   # trial run first
    uv run python eval/tn1_nodule.py --split val                          # picks the HU threshold
    uv run python eval/tn1_nodule.py --split test                         # uses that threshold

Needs: the preprocessed LIDC cases (--preprocessed), the outlines from
data/lidc_dump_annotations.py, the RetinaNet and MedSAM2 weights.

Reference: voxels outlined by at least 3 radiologists, nodules of mean diameter >= 3 mm. Methods
compared on the same detector boxes matched to a reference nodule: the box itself, HU threshold +
largest connected component inside the box, and MedSAM2. All diameters are measured the same way
(longest and short axis on the largest axial slice, mean of the two, not rounded).
"""

import argparse
import csv
import itertools
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from PIL import Image, ImageDraw
from scipy import ndimage

from lungvfm.config import REPO_ROOT, load_settings
from lungvfm.io.case_id import make_case_id
from lungvfm.io.readers import identify_case
from lungvfm.models import measure, medsam2, retinanet
from lungvfm.preprocess.lungs import LOBE_LABELS
from lungvfm.safelog import describe_error, setup_safe_logging
from lungvfm.schemas import Box3D, Nodule
from lungvfm.verify.rules import nodule_flags, nodule_level

MIN_READERS = 3
MIN_DIAMETER_MM = 3.0
CORRECT_DICE = 0.5  # design.md 4.2.3
# Candidates for the HU baseline; the one with the best mean Dice on validation is used
HU_THRESHOLDS = (-700, -600, -500, -400, -300, -200)
THRESHOLD_FILE = "tn1_hu_threshold.json"
METHODS = ("box", "hu", "medsam2")
# Bump when this script changes what a cached per-case result contains
# The HU features added to Nodule on 28/12 do not bump it: tn1_hu_rules.py finds the saved results
# by this tag and computes those features itself
EVAL_REVISION = 2


# ---------- reference masks ----------
def slice_geometry(folder: Path) -> list[dict]:
    """Position, orientation and pixel size of every CT slice of a series folder."""
    slices = []
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except pydicom.errors.InvalidDicomError:
            continue
        if "ImagePositionPatient" not in ds:
            continue
        slices.append(
            {
                "position": np.array(ds.ImagePositionPatient, float),
                "orientation": np.array(ds.ImageOrientationPatient, float),
                "spacing": np.array(ds.PixelSpacing, float),  # (row, column)
            }
        )
    return slices


def contour_indices(points: list, geometry: dict, image: sitk.Image) -> np.ndarray:
    """(row, column) outline points of one DICOM slice -> continuous (x, y, z) image indices."""
    row_dir, col_dir = geometry["orientation"][:3], geometry["orientation"][3:]
    spacing_row, spacing_col = geometry["spacing"]
    return np.array(
        [
            image.TransformPhysicalPointToContinuousIndex(
                (
                    geometry["position"]
                    + column * spacing_col * row_dir
                    + row * spacing_row * col_dir
                ).tolist()
            )
            for row, column in points
        ]
    )


def reader_mask(annotation: dict, slices: list[dict], image: sitk.Image) -> np.ndarray:
    """Mask (z, y, x) of one radiologist. LIDC draws the outline just outside the nodule, so the
    outline pixels are not part of it. Contours flagged as exclusion cut holes."""
    size_x, size_y, size_z = image.GetSize()
    mask = np.zeros((size_z, size_y, size_x), dtype=bool)
    for contour in sorted(annotation["contours"], key=lambda c: not c["inclusion"]):
        geometry = min(slices, key=lambda s: abs(s["position"][2] - contour["z"]))
        indices = contour_indices(contour["points"], geometry, image)
        k = int(round(float(indices[:, 2].mean())))
        if not 0 <= k < size_z:
            continue
        canvas = Image.new("1", (size_x, size_y), 0)
        # 11.999999999 must be pixel 12: PIL truncates, so drop the floating-point noise first
        outline = [(float(x), float(y)) for x, y in np.round(indices[:, :2], 3)]
        if len(outline) >= 3:
            ImageDraw.Draw(canvas).polygon(outline, fill=1, outline=0)
        filled = np.asarray(canvas, dtype=bool)
        mask[k] = mask[k] | filled if contour["inclusion"] else mask[k] & ~filled
    return mask


def consensus(masks: list[np.ndarray], min_readers: int = MIN_READERS) -> np.ndarray:
    return np.sum(masks, axis=0) >= min_readers


# ---------- methods and metrics ----------
def dice(a: np.ndarray, b: np.ndarray) -> float:
    total = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / total) if total else 0.0


def mean_diameter(mask: np.ndarray, spacing) -> float:
    long_axis, short_axis = measure.axial_diameters(mask, spacing)
    return (long_axis + short_axis) / 2


def box_mask(shape: tuple, box: Box3D) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    (x0, y0, z0), (x1, y1, z1) = box.start, box.end
    mask[z0:z1, y0:y1, x0:x1] = True
    return mask


def box_diameter(box: Box3D, spacing) -> float:
    """What the detector box alone says: mean of its two in-plane sides."""
    return float(np.mean([(box.end[i] - box.start[i]) * spacing[i] for i in (0, 1)]))


def hu_mask(ct: np.ndarray, box: Box3D, threshold: float) -> np.ndarray:
    """Largest connected region above `threshold` inside the box."""
    inside = (ct > threshold) & box_mask(ct.shape, box)
    labels, count = ndimage.label(inside, structure=np.ones((3, 3, 3)))
    if count == 0:
        return inside
    return labels == np.bincount(labels.ravel())[1:].argmax() + 1


def match_boxes(centres: list, truths: list, spacing) -> dict[int, int]:
    """{box index: nodule index}. A box matches a nodule if its centre is closer than the
    nodule's long radius; boxes are taken in score order, each nodule once."""
    matches: dict[int, int] = {}
    scale = np.array(spacing, float)
    properties = []
    for truth in truths:
        centroid = np.argwhere(truth).mean(axis=0)[::-1]  # (x, y, z)
        properties.append((centroid * scale, measure.axial_diameters(truth, spacing)[0] / 2))
    for box_index, centre in enumerate(centres):
        distances = [
            (np.linalg.norm(np.array(centre) * scale - c), n)
            for n, (c, radius) in enumerate(properties)
            if n not in matches.values() and np.linalg.norm(np.array(centre) * scale - c) < radius
        ]
        if distances:
            matches[box_index] = min(distances)[1]
    return matches


def voxel_centre(box: Box3D) -> list[float]:
    return [(box.start[i] + box.end[i] - 1) / 2 for i in range(3)]


def reader_agreement(masks: list[np.ndarray], spacing) -> tuple[float, float]:
    """Mean pairwise Dice and mean pairwise diameter difference of the radiologists."""
    pairs = list(itertools.combinations(masks, 2))
    overlaps = [dice(a, b) for a, b in pairs]
    gaps = [abs(mean_diameter(a, spacing) - mean_diameter(b, spacing)) for a, b in pairs]
    return float(np.mean(overlaps)), float(np.mean(gaps))


def evaluate_case(
    ct: np.ndarray, spacing, boxes: list, readers: list, masks: dict, lobes, thresholds
) -> dict:
    """`boxes`: detector NoduleBox list, best first. `readers`: per nodule, the reader masks and
    texture ratings. `masks`: {box id: MedSAM2 mask}."""
    nodules = []
    for entry in readers:
        if len(entry["masks"]) < MIN_READERS:
            continue
        truth = consensus(entry["masks"])
        if truth.any() and mean_diameter(truth, spacing) >= MIN_DIAMETER_MM:
            nodules.append(entry | {"truth": truth})
    matches = match_boxes(
        [voxel_centre(b.box) for b in boxes], [n["truth"] for n in nodules], spacing
    )

    matched, detections = [], []
    for index, box in enumerate(boxes):
        sam = masks.get(box.id, np.zeros(ct.shape, dtype=bool))
        correct = False
        if index in matches:
            nodule = nodules[matches[index]]
            truth, truth_mm = nodule["truth"], mean_diameter(nodule["truth"], spacing)
            agreement = reader_agreement(nodule["masks"], spacing)
            row = {
                "truth_mm": truth_mm,
                "texture_median": float(np.median(nodule["textures"])),
                "n_readers": len(nodule["masks"]),
                "reader_dice": agreement[0],
                "reader_diff_mm": agreement[1],
                "box_dice": dice(box_mask(ct.shape, box.box), truth),
                "box_err_mm": abs(box_diameter(box.box, spacing) - truth_mm),
                "medsam2_dice": dice(sam, truth),
                "medsam2_err_mm": abs(mean_diameter(sam, spacing) - truth_mm),
                "medsam2_empty": not sam.any(),
            }
            for threshold in thresholds:
                baseline = hu_mask(ct, box.box, threshold)
                row[f"hu{threshold}_dice"] = dice(baseline, truth)
                row[f"hu{threshold}_err_mm"] = abs(mean_diameter(baseline, spacing) - truth_mm)
            matched.append(row)
            correct = row["medsam2_dice"] >= CORRECT_DICE
        confidence = None
        if sam.any():
            nodule_fields = Nodule(
                id=box.id,
                box_source="retinanet3d",
                lobe=measure.majority_lobe(sam, lobes, LOBE_LABELS),
                **measure.nodule_measurements(sam, ct, spacing, box.box),
            )
            confidence = nodule_fields
        detections.append({"nodule": confidence, "correct": correct})
    return {"n_nodules": len(nodules), "matched": matched, "detections": detections}


# ---------- threshold selection (validation only) ----------
# Fixed before looking at any result, so the choice cannot follow the numbers
SCORE_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))
IOU_GRID = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)
OUTSIDE_GRID = (0.1, 0.2, 0.3, 0.4, 0.5)
MIN_PER_GROUP = 10  # correct and incorrect masks needed before a default is replaced


def score_table(cases: list[dict]) -> list[dict]:
    """`cases`: {"n_nodules": int, "boxes": [(score, matched), ...]}. One row per threshold."""
    total = sum(c["n_nodules"] for c in cases)
    rows = []
    for t in SCORE_GRID:
        kept = [matched for c in cases for score, matched in c["boxes"] if score >= t]
        tp = sum(kept)
        rows.append(
            {
                "threshold": t,
                "tp": tp,
                "fp": len(kept) - tp,
                "sensitivity": tp / total if total else 0.0,
                "precision": tp / len(kept) if kept else 0.0,
                "f1": 2 * tp / (len(kept) + total) if kept or total else 0.0,
            }
        )
    return rows


def best_score_threshold(rows: list[dict]) -> float:
    """Highest F1; a tie goes to the higher threshold (fewer boxes)."""
    return max(rows, key=lambda r: (r["f1"], r["threshold"]))["threshold"]


def mask_box_youden(detections: list[dict], min_iou: float, max_outside: float) -> float:
    """How well "mask_box_disagree" separates incorrect masks from correct ones."""
    flagged = {True: [], False: []}
    for d in detections:
        nodule = d["nodule"]
        flag = nodule["mask_box_iou"] < min_iou or nodule["mask_outside_box_fraction"] > max_outside
        flagged[bool(d["correct"])].append(flag)
    return float(np.mean(flagged[False]) - np.mean(flagged[True]))


def choose_verifier(cases: list[dict], defaults) -> dict:
    detections = [d for c in cases for d in c["detections"] if d["nodule"] is not None]
    n_correct = sum(bool(d["correct"]) for d in detections)
    choice = {
        "min_box_iou": defaults.min_box_iou,
        "outside_box_fraction": defaults.outside_box_fraction,
        "n_correct": n_correct,
        "n_incorrect": len(detections) - n_correct,
        "changed": False,
    }
    if min(n_correct, len(detections) - n_correct) < MIN_PER_GROUP:
        choice["reason"] = f"fewer than {MIN_PER_GROUP} correct or incorrect masks: default kept"
        return choice
    default_j = mask_box_youden(detections, defaults.min_box_iou, defaults.outside_box_fraction)
    grid = [(mask_box_youden(detections, i, o), i, o) for i in IOU_GRID for o in OUTSIDE_GRID]
    best_j = max(j for j, _, _ in grid)
    choice |= {"youden_default": default_j, "youden_best": best_j}
    if best_j <= default_j + 1e-9:
        choice["reason"] = "no grid point separates better than the default"
        return choice
    # Among equally good points, the one nearest the default
    _, iou, outside = min(
        (g for g in grid if g[0] >= best_j - 1e-9),
        key=lambda g: abs(g[1] - defaults.min_box_iou) + abs(g[2] - defaults.outside_box_fraction),
    )
    choice |= {"min_box_iou": iou, "outside_box_fraction": outside, "changed": True}
    choice["reason"] = "highest Youden index on validation"
    return choice


def select_score_threshold(cases, settings, preprocessed, lidc, results_dir) -> int:
    """Detector only, on the validation cases: F1 of box matches against consensus nodules."""
    detector = retinanet.RetinaNetModel(settings.data_dir / "models", settings.device)
    refused = preprocessing_errors(preprocessed)
    found_cases, skipped, failed = [], 0, 0
    for number, case in enumerate(cases, start=1):
        uid = case["series_uid"]
        try:
            folder = lidc / "dicom" / uid
            if rejection(folder, preprocessed, refused, settings.case_id_salt):
                skipped += 1
                continue
            case_dir = preprocessed / identify_case(folder, settings.case_id_salt)
            meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
            if meta.get("hu_suspect"):
                skipped += 1
                continue
            image = sitk.ReadImage(str(case_dir / "image.nii.gz"))
            readers = read_outlines(lidc, uid, folder, image)
            found = detector.detect(image)
            boxes = retinanet.nodule_boxes(image, found.boxes, SCORE_GRID[0])
            ct = sitk.GetArrayFromImage(image)
            spacing = image.GetSpacing()
            truths = [
                truth
                for entry in readers
                if (truth := consensus(entry["masks"])).any()
                and mean_diameter(truth, spacing) >= MIN_DIAMETER_MM
            ]
            del ct
            matches = match_boxes([voxel_centre(b.box) for b in boxes], truths, spacing)
            pairs = [(b.detector_score, i in matches) for i, b in enumerate(boxes)]
            found_cases.append({"n_nodules": len(truths), "boxes": pairs})
            print(f"[{number}/{len(cases)}] nodules {len(truths)}, boxes {len(boxes)}", flush=True)
        except Exception as error:  # noqa: BLE001  go on, the count is reported
            failed += 1
            print(f"case {number} failed: {describe_error(error)}", file=sys.stderr)
    if not found_cases:
        return 1
    rows = score_table(found_cases)
    chosen = {
        "score_threshold": best_score_threshold(rows),
        "rule": "highest F1 on validation, tie to the higher threshold",
        "detector": detector.info.version,
        "n_val_cases": len(found_cases),
        "n_skipped": skipped,
        "n_failed": failed,
        "table": rows,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "tn1_score_threshold.json").write_text(
        json.dumps(chosen, indent=1), encoding="utf-8"
    )
    print(f"score threshold {chosen['score_threshold']}")
    return 0


def read_outlines(lidc: Path, uid: str, folder: Path, image) -> list[dict]:
    """Reader masks and texture ratings of the nodules outlined by at least MIN_READERS."""
    outlines = json.loads((lidc / "annotations" / f"{uid}.json").read_text())
    slices = slice_geometry(folder)
    return [
        {
            "masks": [reader_mask(a, slices, image) for a in n["annotations"]],
            "textures": [a["texture"] for a in n["annotations"]],
        }
        for n in outlines["nodules"]
        if len(n["annotations"]) >= MIN_READERS
    ]


# ---------- summary ----------
def bootstrap_ci(groups: list[list[float]], seed: int = 0, n: int = 2000) -> tuple[float, float]:
    """95% interval of the mean, resampling whole patients."""
    groups = [g for g in groups if g]
    if not groups:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = [
        np.mean(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
        for _ in range(n)
    ]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def choose_threshold(cases: list[dict]) -> int:
    def score(threshold: int) -> float:
        values = [r[f"hu{threshold}_dice"] for c in cases for r in c["matched"]]
        return float(np.mean(values)) if values else -1.0

    return max(HU_THRESHOLDS, key=score)


def lobes_usable(meta: dict) -> bool:
    """A missing or suspect lobe mask would flag every nodule "lobe_uncertain" (W1-2 note)."""
    return meta.get("lobes_status") == "ok" and not meta.get("lobe_lung_mismatch")


def cache_tag(detector: str, segmenter: str, score_threshold: float) -> str:
    """Everything that changes a per-case result."""
    low, high = medsam2.HU_WINDOW
    return (
        f"{detector}_r{retinanet.INFERENCE_REVISION}_{segmenter}_s{score_threshold}"
        f"_w{low:g}to{high:g}_m{medsam2.MIN_MARGIN_SLICES}_e{EVAL_REVISION}"
    ).replace(":", "-")


def summarise(cases: list[dict], threshold: int, verifier) -> dict:
    keys = {"box": "box", "hu": f"hu{threshold}", "medsam2": "medsam2"}
    methods = {}
    for name, key in keys.items():
        row = {}
        for metric, suffix in (("dice", "_dice"), ("err_mm", "_err_mm")):
            groups = [[r[key + suffix] for r in c["matched"]] for c in cases]
            values = [v for g in groups for v in g]
            row[metric] = (
                float(np.mean(values)) if values else math.nan,
                float(np.std(values)) if values else math.nan,
                bootstrap_ci(groups),
            )
        methods[name] = row
    matched = [r for c in cases for r in c["matched"]]
    levels: dict[str, list[bool]] = {"high": [], "medium": [], "low": []}
    for case in cases:
        if not case.get("lobes_usable", True):
            continue
        for detection in case["detections"]:
            if detection["nodule"] is None:
                continue
            nodule = Nodule.model_validate(detection["nodule"])
            level = nodule_level(nodule_flags(nodule, verifier), nodule.hu_box_fill is not None)
            levels[level].append(detection["correct"])
    return {
        "methods": methods,
        "n_cases": len(cases),
        "n_nodules": sum(c["n_nodules"] for c in cases),
        "n_matched": len(matched),
        "n_boxes": sum(len(c["detections"]) for c in cases),
        "n_empty": sum(r["medsam2_empty"] for r in matched),
        "reader_dice": float(np.mean([r["reader_dice"] for r in matched])) if matched else math.nan,
        "reader_diff_mm": (
            float(np.mean([r["reader_diff_mm"] for r in matched])) if matched else math.nan
        ),
        "levels": {k: (sum(v), len(v)) for k, v in levels.items()},
        "n_no_mask": sum(d["nodule"] is None for c in cases for d in c["detections"]),
        "n_lobes_unusable": sum(not c.get("lobes_usable", True) for c in cases),
        "patches": sorted(
            {"x".join(map(str, c["patch_size"])) for c in cases if "patch_size" in c}
        ),
    }


def wilson(successes: int, n: int) -> str:
    if n == 0:
        return "n/a (0)"
    z, p = 1.96, successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{p:.2f} ({successes}/{n}; 95% CI {centre - half:.2f}-{centre + half:.2f})"


def write_results(out: Path, name: str, summary: dict, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    labels = {"box": "Hộp RetinaNet", "hu": f"Ngưỡng {meta['threshold']} HU", "medsam2": "MedSAM2"}
    lines = [
        f"# TN1: phân đoạn và đo nốt trên LIDC ngoài LUNA16 (tập {meta['split']})",
        "",
        f"- Mô hình: {meta['detector']}; {meta['segmenter']}",
        f"- Số ca: {summary['n_cases']}; loại do hu_suspect: {meta['hu_suspect']}; loại do tiền "
        f"xử lý từ chối: {meta['rejected']} ({meta['rejected_reasons'] or 'không'}); "
        f"seed chia tập: {meta['seed']}",
        f"- Patch RetinaNet thực dùng: {', '.join(summary['patches']) or 'n/a'}; hộp không có "
        f"mask MedSAM2: {summary['n_no_mask']}; ca thiếu hoặc nghi ngờ mask thùy (không tính "
        f"vào bảng mức tin cậy): {summary['n_lobes_unusable']}",
        f"- Nốt chuẩn (>= {MIN_READERS} bác sĩ, >= {MIN_DIAMETER_MM:g} mm): "
        f"{summary['n_nodules']}; ghép được với hộp: {summary['n_matched']}; "
        f"số hộp (điểm >= {meta['score_threshold']}): {summary['n_boxes']}",
        f"- Ngưỡng HU chọn trên validation trong {list(HU_THRESHOLDS)}; cửa sổ MedSAM2: "
        f"{medsam2.HU_WINDOW}",
        f"- Mask MedSAM2 rỗng trên nốt ghép được: {summary['n_empty']} (tính Dice 0)",
        "- Dice và sai số chỉ tính trên nốt mà bộ phát hiện tìm được.",
        "- Hạn chế: chưa loại trừ MedSAM2 đã huấn luyện trên LIDC; hộp trúng nốt dưới "
        f"{MIN_READERS} bác sĩ được tính là sai; mức tin cậy theo cùng quy tắc với Verifier.",
        "",
        "| Phương pháp | Dice (TB ± ĐLC) [95% CI] | Sai số đường kính TB, mm [95% CI] |",
        "|---|---|---|",
    ]
    for method, row in summary["methods"].items():
        (d, ds, dci), (e, es, eci) = row["dice"], row["err_mm"]
        lines.append(
            f"| {labels[method]} | {d:.3f} ± {ds:.3f} [{dci[0]:.3f}, {dci[1]:.3f}] "
            f"| {e:.2f} ± {es:.2f} [{eci[0]:.2f}, {eci[1]:.2f}] |"
        )
    lines += [
        f"| Đồng thuận từng cặp bác sĩ (tham chiếu) | {summary['reader_dice']:.3f} "
        f"| {summary['reader_diff_mm']:.2f} |",
        "",
        "| Mức tin cậy | Precision |",
        "|---|---|",
    ]
    lines += [f"| {k} | {wilson(*v)} |" for k, v in summary["levels"].items()]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "dice_mean", "dice_sd", "err_mm_mean", "err_mm_sd", "n_matched",
                         "n_cases", "seed", "detector", "segmenter"])  # fmt: skip
        for method, row in summary["methods"].items():
            writer.writerow(
                [method, f"{row['dice'][0]:.4f}", f"{row['dice'][1]:.4f}",
                 f"{row['err_mm'][0]:.4f}", f"{row['err_mm'][1]:.4f}", summary["n_matched"],
                 summary["n_cases"], meta["seed"], meta["detector"], meta["segmenter"]]
            )  # fmt: skip


def save_overlay(path: Path, ct: np.ndarray, box: Box3D, mask: np.ndarray) -> None:
    """Lung-window crop around the box: MedSAM2 mask in red, detector box in blue."""
    z = (box.start[2] + box.end[2] - 1) // 2
    low, high = medsam2.HU_WINDOW
    grey = np.clip((ct[z].astype(float) - low) / (high - low) * 255, 0, 255).astype(np.uint8)
    rgb = np.stack([grey] * 3, axis=-1)
    rgb[mask[z]] = (rgb[mask[z]] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
    image = Image.fromarray(rgb)
    (x0, y0), (x1, y1) = box.start[:2], box.end[:2]
    ImageDraw.Draw(image).rectangle([x0, y0, x1 - 1, y1 - 1], outline=(0, 128, 255))
    pad = 40
    crop = image.crop((max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad))
    crop.resize((crop.width * 4, crop.height * 4), Image.NEAREST).save(path)


def preprocessing_errors(preprocessed: Path) -> dict[str, str]:
    """{case or input id: reason} of the cases the preprocessing run refused."""
    path = preprocessed / "errors.jsonl"
    if not path.is_file():
        return {}
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {i["case"]: i["error"] for i in items}


def rejection(folder: Path, preprocessed: Path, refused: dict, salt) -> str | None:
    """Why preprocessing refused this series, or None. A case that was simply not processed yet
    is not "refused": it stays a failure, so no table is written from a partial set."""
    ids = [make_case_id(str(folder.resolve()), salt).replace("case-", "input-")]
    try:
        case_id = identify_case(folder, salt)
        if (preprocessed / case_id / "meta.json").is_file():
            return None
        ids.append(case_id)
    except Exception:  # noqa: BLE001  unreadable series: only an error entry can explain it
        pass
    return next((refused[i] for i in ids if i in refused), None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--preprocessed", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="trial run: no result files")
    parser.add_argument("--overlays", type=int, default=0, help="save N overlay images")
    parser.add_argument(
        "--select-score", action="store_true", help="val only: choose the detector threshold"
    )
    args = parser.parse_args(argv)
    setup_safe_logging()
    settings = load_settings()
    preprocessed = args.preprocessed or settings.storage_dir / "preprocessed_lidc"
    lidc = settings.data_dir / "lidc"
    split = json.loads((REPO_ROOT / "configs/splits/lidc_tn1.json").read_text(encoding="utf-8"))
    cases = [c for c in split["cases"] if c["split"] == args.split]
    results_dir = REPO_ROOT / "eval" / "results"
    threshold_file = results_dir / THRESHOLD_FILE
    if args.select_score:
        if args.split != "val":
            print("Thresholds are chosen on the validation split only.", file=sys.stderr)
            return 2
        return select_score_threshold(cases, settings, preprocessed, lidc, results_dir)
    if args.split == "test" and (results_dir / "tn1.md").is_file():
        print("The test set was already evaluated: eval/results/tn1.md exists.", file=sys.stderr)
        return 2
    if args.split == "test" and not threshold_file.is_file():
        print("Run --split val first: it chooses the HU threshold.", file=sys.stderr)
        return 2

    models_dir = settings.data_dir / "models"
    detector = retinanet.RetinaNetModel(models_dir, settings.device)
    segmenter = medsam2.MedSam2Model(models_dir, settings.device)
    score_threshold = settings.detector.score_threshold
    tag = cache_tag(detector.info.version, segmenter.info.version, score_threshold)
    if args.split == "test":
        chosen = json.loads(threshold_file.read_text(encoding="utf-8"))
        if chosen.get("tag") != tag:
            print(
                "The HU threshold was chosen with other models or settings: run --split val again.",
                file=sys.stderr,
            )
            return 2
    cache = settings.storage_dir / "tn1" / tag
    cache.mkdir(parents=True, exist_ok=True)

    done, suspect, failed, overlays = [], 0, 0, args.overlays
    rejected: list[str] = []  # reasons of cases preprocessing refused
    refused = preprocessing_errors(preprocessed)
    for number, case in enumerate(cases[: args.limit], start=1):
        uid = case["series_uid"]  # public TCIA identifier
        try:
            folder = lidc / "dicom" / uid
            reason = rejection(folder, preprocessed, refused, settings.case_id_salt)
            if reason:
                rejected.append(reason)
                continue
            case_dir = preprocessed / identify_case(folder, settings.case_id_salt)
            meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
            if meta.get("hu_suspect"):
                suspect += 1
                continue
            target = cache / f"{uid}.json"
            if target.is_file() and not overlays:
                done.append(json.loads(target.read_text(encoding="utf-8")))
                continue
            image = sitk.ReadImage(str(case_dir / "image.nii.gz"))
            ct, spacing = sitk.GetArrayFromImage(image), image.GetSpacing()
            lobe_path = case_dir / "lobe_mask.nii.gz"
            lobes = (
                sitk.GetArrayFromImage(sitk.ReadImage(str(lobe_path)))
                if lobe_path.is_file()
                else None
            )
            readers = read_outlines(lidc, uid, folder, image)
            found = detector.detect(image)
            boxes = retinanet.nodule_boxes(image, found.boxes, score_threshold)
            segmented = segmenter.segment(ct, {b.id: b.box for b in boxes})
            result = evaluate_case(
                ct, spacing, boxes, readers, segmented.masks, lobes, HU_THRESHOLDS
            )
            for detection in result["detections"]:
                if detection["nodule"] is not None:
                    detection["nodule"] = detection["nodule"].model_dump(mode="json")
            result |= {"series_uid": uid, "peak_vram_mb": segmented.peak_vram_mb,
                       "lobes_usable": lobes_usable(meta), "patch_size": list(found.patch_size),
                       "detect_s": found.runtime_s, "segment_s": segmented.runtime_s}  # fmt: skip
            target.write_text(json.dumps(result), encoding="utf-8")
            done.append(result)
            for box in boxes:
                if overlays and box.id in segmented.masks:
                    folder_out = settings.storage_dir / "tn1" / "overlays"
                    folder_out.mkdir(parents=True, exist_ok=True)
                    save_overlay(folder_out / f"{uid[-12:]}_{box.id}.png", ct, box.box,
                                 segmented.masks[box.id])  # fmt: skip
                    overlays -= 1
            print(
                f"[{number}/{len(cases)}] nodules {result['n_nodules']}, matched "
                f"{len(result['matched'])}, boxes {len(boxes)}, detect {found.runtime_s:.1f} s, "
                f"segment {segmented.runtime_s:.1f} s, VRAM {segmented.peak_vram_mb or 0:.0f} MB",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001  go on, but no table from a partial set
            failed += 1
            print(f"case {number} failed: {describe_error(error)}", file=sys.stderr)
    if args.limit is not None:
        return 1 if failed else 0
    if failed:
        print(f"{failed} cases failed: no result table written. Run again.", file=sys.stderr)
        return 1
    if args.split == "val":
        threshold = choose_threshold(done)
        results_dir.mkdir(parents=True, exist_ok=True)
        provenance = {"hu_threshold": threshold, "tag": tag, "n_val_cases": len(done)}
        threshold_file.write_text(json.dumps(provenance), encoding="utf-8")
        verifier = choose_verifier(done, settings.verifier)
        (results_dir / "tn1_verifier_thresholds.json").write_text(
            json.dumps(verifier, indent=1), encoding="utf-8"
        )
    else:
        threshold = json.loads(threshold_file.read_text(encoding="utf-8"))["hu_threshold"]
    meta = {
        "split": args.split,
        "seed": split["seed"],
        "threshold": threshold,
        "score_threshold": score_threshold,
        "hu_suspect": suspect,
        "rejected": len(rejected),
        "rejected_reasons": "; ".join(f"{r} x{rejected.count(r)}" for r in sorted(set(rejected))),
        "detector": f"{detector.info.name} {detector.info.version}",
        "segmenter": f"{segmenter.info.name} {segmenter.info.version}",
    }
    name = "tn1" if args.split == "test" else "tn1_val"
    write_results(results_dir, name, summarise(done, threshold, settings.verifier), meta)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
