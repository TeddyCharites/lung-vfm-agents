"""Benchmark lungmask lobe options on preprocessed cases (read-only on the inputs).

  time:  python scripts/bench_lobes.py time <case dir> [--device cuda|cpu]
         times R231, LTRCLobes without fill model, and LTRCLobes + R231 fusion, and shows how long
         each `lungmask.utils.postprocessing` call (CPU connected components) takes.
  dice:  python scripts/bench_lobes.py dice <preprocessed dir> --out eval/results/lobes_fusion
         for cases that already have lobes from the fusion run, recompute lobes WITHOUT fusion (A)
         and with a nearest-label fill (B), and compare each with the fusion result: per-lobe Dice
         (agreement between options, not accuracy against a gold standard), share of lung-mask
         voxels that get a lobe label, runtime of each option.

  clip:  python scripts/bench_lobes.py clip <preprocessed dir with fusion lobes>
         compare the current pipeline lobes with the stored fusion lobes and with option B.

A case dir is `<preprocessed>/case-xxxx/` holding image.nii.gz, lung_mask.nii.gz, lobe_mask.nii.gz.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from lungmask import LMInferer, utils

from lungvfm.preprocess.lungs import LOBE_LABELS, fill_unlabelled_nearest, segment_lungs

PP_LOG: list[tuple[float, tuple]] = []
_original_pp = utils.postprocessing


def _timed_pp(*args, **kwargs):
    start = time.perf_counter()
    result = _original_pp(*args, **kwargs)
    PP_LOG.append((time.perf_counter() - start, tuple(args[0].shape)))
    return result


utils.postprocessing = _timed_pp  # LMInferer calls utils.postprocessing through the module


def run(model: str, fill: str | None, image: sitk.Image, device: str) -> tuple[np.ndarray, dict]:
    PP_LOG.clear()
    t0 = time.perf_counter()
    inferer = LMInferer(
        modelname=model, fillmodel=fill, force_cpu=device == "cpu", tqdm_disable=True
    )
    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()
    mask = inferer.apply(image)
    total = time.perf_counter() - t1
    pp = [round(t, 1) for t, _ in PP_LOG]
    info = {
        "model": model, "fill": fill, "load_s": round(t_load, 1), "apply_s": round(total, 1),
        "postprocessing_calls_s": pp, "postprocessing_total_s": round(sum(pp), 1),
        "inference_s_approx": round(total - sum(pp), 1),
    }  # fmt: skip
    del inferer
    if device != "cpu":
        torch.cuda.empty_cache()
    return mask, info


def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    both = a.sum() + b.sum()
    return None if both == 0 else float(2 * np.logical_and(a, b).sum() / both)


def cmd_time(args) -> None:
    image = sitk.ReadImage(str(args.case / "image.nii.gz"))
    print(f"image size (x,y,z) {image.GetSize()} device {args.device}", flush=True)
    for model, fill in (("R231", None), ("LTRCLobes", None), ("LTRCLobes", "R231")):
        _, info = run(model, fill, image, args.device)
        print(json.dumps(info), flush=True)


def cmd_dice(args) -> None:
    rows = []
    for case in sorted(args.root.glob("case-*")):
        meta = json.loads((case / "meta.json").read_text())
        if meta.get("lobes_status") != "ok" or meta.get("hu_suspect"):
            continue
        image = sitk.ReadImage(str(case / "image.nii.gz"))
        fused = sitk.GetArrayFromImage(sitk.ReadImage(str(case / "lobe_mask.nii.gz")))
        lung = sitk.GetArrayFromImage(sitk.ReadImage(str(case / "lung_mask.nii.gz"))) > 0
        plain, info = run("LTRCLobes", None, image, args.device)
        t0 = time.perf_counter()
        # as the fusion does, clip to the R231 lung mask first, then fill (the pipeline itself no
        # longer clips; this keeps the numbers comparable with the fusion result)
        filled, _ = fill_unlabelled_nearest(np.where(lung, plain, 0), lung)
        fill_s = round(time.perf_counter() - t0, 1)
        row = {
            "case_id": meta["case_id"], "nofusion_s": info["apply_s"], "nearest_fill_s": fill_s,
            "fusion_runtime_s": meta.get("runtime_s"),
            "lung_labelled_fusion": round(float(((fused > 0) & lung).sum() / lung.sum()), 4),
            "lung_labelled_nofusion": round(float(((plain > 0) & lung).sum() / lung.sum()), 4),
            "lung_labelled_nearest": round(float(((filled > 0) & lung).sum() / lung.sum()), 4),
        }  # fmt: skip
        for label, lobe in LOBE_LABELS.items():
            for name, other in (("nofusion", plain), ("nearest", filled)):
                d = dice(fused == label, other == label)
                row[f"dice_{name}_{lobe}"] = None if d is None else round(d, 4)
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_csv(rows, args.out)


def cmd_clip(args) -> None:
    """Compare the pipeline's lobes (raw LTRCLobes, clip to lung, largest component, fill) with the
    fusion result stored in the case dirs and with option B (post-processed LTRCLobes + fill)."""
    rows = []
    for case in sorted(args.root.glob("case-*")):
        meta = json.loads((case / "meta.json").read_text())
        if meta.get("lobes_status") != "ok" or meta.get("hu_suspect"):
            continue
        image = sitk.ReadImage(str(case / "image.nii.gz"))
        fused = sitk.GetArrayFromImage(sitk.ReadImage(str(case / "lobe_mask.nii.gz")))
        start = time.perf_counter()
        out = segment_lungs(image, args.device)
        seconds = round(time.perf_counter() - start, 1)
        new = sitk.GetArrayFromImage(out.lobe_mask)
        lung = sitk.GetArrayFromImage(out.lung_mask) > 0
        post, _ = run("LTRCLobes", None, image, args.device)
        option_b, _ = fill_unlabelled_nearest(np.where(lung, post, 0), lung)
        voxel_ml = float(np.prod(image.GetSpacing())) / 1000
        row = {
            "case_id": meta["case_id"], "seconds": seconds,
            "raw_outside_fraction": out.lobes_outside_lung_fraction,
            "filled_percent": out.lobe_filled_percent,
        }  # fmt: skip
        for label, lobe in LOBE_LABELS.items():
            row[f"ml_{lobe}"] = round(float((new == label).sum()) * voxel_ml)
            row[f"ml_fusion_{lobe}"] = round(float((fused == label).sum()) * voxel_ml)
            row[f"ml_b_{lobe}"] = round(float((option_b == label).sum()) * voxel_ml)
            for name, other in (("fusion", fused), ("b", option_b)):
                d = dice(new == label, other == label)
                row[f"dice_{name}_{lobe}"] = None if d is None else round(d, 4)
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_csv(rows, args.out)


def write_csv(rows: list[dict], out: Path) -> None:
    if rows:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.with_suffix(".csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {out.with_suffix('.csv')} ({len(rows)} cases)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("time")
    t.add_argument("case", type=Path)
    d = sub.add_parser("dice")
    d.add_argument("root", type=Path)
    d.add_argument("--out", type=Path, default=Path("eval/results/lobes_fusion"))
    c = sub.add_parser("clip")
    c.add_argument("root", type=Path)
    c.add_argument("--out", type=Path, default=Path("eval/results/lobes_clip"))
    for p in (t, d, c):
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    {"time": cmd_time, "dice": cmd_dice, "clip": cmd_clip}[args.cmd](args)


if __name__ == "__main__":
    main()
