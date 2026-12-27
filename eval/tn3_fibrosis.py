"""TN3: fibrosis segmentation from few labelled cases, scored on hand-labelled slices only.

  uv run python eval/tn3_fibrosis.py zeroshot                                  # method A
  uv run python eval/tn3_fibrosis.py fewshot --extractor ct_fm --k 5 --seed 0  # method B
  bash scripts/train_nnunet_tn3.sh                                             # baseline
  uv run python eval/tn3_fibrosis.py report

Predictions are written to STORAGE_DIR/tn3/pred/<method>/<run>/<case_id>.nii.gz on the grid of the
case. Steps and learning rate are fixed here before any test label exists; nothing is tuned.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from lungvfm import fibrosis
from lungvfm.config import REPO_ROOT, load_settings
from lungvfm.io.nifti import array_to_image, write_image
from lungvfm.models import fewshot, medsam2
from lungvfm.safelog import setup_safe_logging

STEPS, LR, K_VALUES, SEEDS = 300, 1e-3, (5, 10), (0, 1, 2)


def read(path: Path):
    image = sitk.ReadImage(str(path))
    return image, sitk.GetArrayFromImage(image)


def done_labels(labels_dir: Path, part: str, case_id: str, rows):
    """(label array, done slices). Raises if the case has no finished label."""
    done = fibrosis.done_slices(rows, case_id)
    path = labels_dir / part / case_id / "label.nii.gz"
    if not done or not path.is_file():
        raise ValueError(f"{case_id}: not labelled yet (label.nii.gz and done=1 rows)")
    return read(path)[1], done


def training_cases(cases: list[str], k: int, seed: int) -> list[str]:
    order = np.random.default_rng(seed).permutation(len(cases))[:k]
    return sorted(sorted(cases)[i] for i in order)


def scores(pred, label, lung, done: list[int]) -> dict:
    """Pooled over the labelled slices; voxels marked ignore are left out."""
    valid = (label[done] != fibrosis.LABEL_IGNORE) & (lung[done] > 0)
    truth = (label[done] == fibrosis.LABEL_FIBROSIS) & valid
    found = (pred[done] > 0) & valid
    total = truth.sum() + found.sum()
    lung_voxels = max(1, valid.sum())
    return {
        "dice": float(2 * (truth & found).sum() / total) if total else float("nan"),
        "percent_truth": float(100 * truth.sum() / lung_voxels),
        "percent_pred": float(100 * found.sum() / lung_voxels),
    }


def zeroshot(segmenter, ct, lung, spacing) -> np.ndarray:
    """Candidate regions prompt MedSAM2 slice by slice; the union, inside the lungs."""
    from make_draft_fibrosis import draft_case

    return draft_case(segmenter, ct, lung, spacing, list(np.flatnonzero(lung.any(axis=(1, 2)))))


def run_predictions(settings, args) -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    split = fibrosis.load_split()
    preprocessed = args.preprocessed
    out = settings.storage_dir / "tn3" / "pred"
    start = time.perf_counter()
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    if args.command == "zeroshot":
        model = medsam2.MedSam2Model(settings.data_dir / "models", args.device)
        folder = out / "zeroshot" / "k0_seed0"
    else:
        labels_dir = fibrosis.labeling_dir(settings.storage_dir)
        rows = fibrosis.read_progress(labels_dir / "labels_progress.csv")
        chosen = training_cases(split["train"], args.k, args.seed)
        cases = []
        for case_id in chosen:  # training labels only; test labels are never opened here
            label, done = done_labels(labels_dir, "train", case_id, rows)
            image, ct = read(preprocessed / case_id / "image.nii.gz")
            spacing = image.GetSpacing()
            cases.append(
                (fewshot.to_working(ct, spacing), fewshot.working_labels(label, done, spacing))
            )
        extractor = fewshot.load_extractor(
            args.extractor, settings.data_dir / "models", args.device
        )
        head = fewshot.train_head(extractor, cases, args.steps, LR, args.seed, args.device)
        folder = out / args.extractor / f"k{args.k}_seed{args.seed}"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(head.state_dict(), folder / "head.pt")
        print(f"trained on {len(cases)} cases, {time.perf_counter() - start:.0f} s")
    for case_id in split["test"]:
        image, ct = read(preprocessed / case_id / "image.nii.gz")
        spacing = image.GetSpacing()
        if args.command == "zeroshot":
            lung = read(preprocessed / case_id / "lung_mask.nii.gz")[1]
            mask = zeroshot(model, ct, lung, spacing)
        else:
            mask = fewshot.predict(extractor, head, ct, spacing, args.device)
        write_image(array_to_image(mask, image), folder / f"{case_id}.nii.gz")
        print(f"{case_id}: done")
    if args.device.startswith("cuda"):
        print(f"peak VRAM {torch.cuda.max_memory_allocated() // 2**20} MB")
    print(f"total {time.perf_counter() - start:.0f} s, predictions in {folder}")


def collect(pred_root: Path, labels_dir: Path, preprocessed: Path, test: list[str]) -> list[dict]:
    rows = fibrosis.read_progress(labels_dir / "labels_progress.csv")
    truth = {}
    for case_id in test:
        label, done = done_labels(labels_dir, "test", case_id, rows)
        lung = read(preprocessed / case_id / "lung_mask.nii.gz")[1]
        truth[case_id] = (label, lung, done)
    records = []
    for folder in sorted(pred_root.glob("*/k*_seed*")):
        missing = [c for c in test if not (folder / f"{c}.nii.gz").is_file()]
        if missing:
            raise ValueError(f"{folder.parent.name}/{folder.name}: {len(missing)} cases missing")
        k, seed = folder.name.removeprefix("k").split("_seed")
        for case_id, (label, lung, done) in truth.items():
            pred = read(folder / f"{case_id}.nii.gz")[1]
            if pred.shape != label.shape:
                raise ValueError(f"{folder.name}/{case_id}: prediction on another grid")
            records.append(
                {"method": folder.parent.name, "k": int(k), "seed": int(seed), "case_id": case_id,
                 "slices": len(done), **scores(pred, label, lung, done)}
            )  # fmt: skip
    return records


def summarise(records: list[dict]) -> list[dict]:
    """Mean per run over cases, then mean and standard deviation over seeds."""
    table = []
    for method, k in sorted({(r["method"], r["k"]) for r in records}):
        mine = [r for r in records if (r["method"], r["k"]) == (method, k)]
        seeds = sorted({r["seed"] for r in mine})
        dice, error, empty = [], [], 0
        for seed in seeds:
            run = [r for r in mine if r["seed"] == seed]
            defined = [r["dice"] for r in run if not np.isnan(r["dice"])]
            empty += len(run) - len(defined)
            dice.append(np.mean(defined) if defined else np.nan)
            error.append(np.mean([abs(r["percent_pred"] - r["percent_truth"]) for r in run]))
        row = {"method": method, "k": k, "seeds": len(seeds)}
        row["cases"] = len({r["case_id"] for r in mine})
        row |= {"dice_mean": float(np.mean(dice)), "dice_std": float(np.std(dice))}
        row |= {"percent_error_mean": float(np.mean(error))}
        row |= {"percent_error_std": float(np.std(error)), "dice_undefined": empty}
        table.append(row)
    return table


def write_report(records, table, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("tn3_cases.csv", records), ("tn3.csv", table)):
        with open(out / name, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    lines = [
        "# TN3 – Phân đoạn xơ phổi với ít nhãn",
        "",
        "Chỉ số tính trên các lát gán tay của tập test, gộp theo ca. Nhãn do sinh viên gán, "
        "không phải bác sĩ. Đầu dò: "
        f"{STEPS} bước, lr {LR}, không tinh chỉnh trên test.",
        "",
        "| Phương pháp | k | seed | ca | Dice (mean ± std) | Sai số % xơ (điểm %) "
        "| Dice không xác định |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['method']} | {r['k']} | {r['seeds']} | {r['cases']} | "
        f"{r['dice_mean']:.3f} ± {r['dice_std']:.3f} | "
        f"{r['percent_error_mean']:.1f} ± {r['percent_error_std']:.1f} | {r['dice_undefined']} |"
        for r in table
    ]
    (out / "tn3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    setup_safe_logging()
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["zeroshot", "fewshot", "report"])
    parser.add_argument("--extractor", choices=list(fewshot.BUILDERS), default="ct_fm")
    parser.add_argument("--k", type=int, choices=K_VALUES, default=5)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--device", default=settings.device)
    parser.add_argument("--preprocessed", type=Path, default=settings.storage_dir / "preprocessed")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "eval" / "results")
    args = parser.parse_args(argv)
    if args.command != "report":
        run_predictions(settings, args)
        return 0
    records = collect(
        settings.storage_dir / "tn3" / "pred",
        fibrosis.labeling_dir(settings.storage_dir),
        args.preprocessed,
        fibrosis.load_split()["test"],
    )
    if not records:
        print("No predictions found.")
        return 1
    write_report(records, summarise(records), args.out)
    print((args.out / "tn3.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
