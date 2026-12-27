"""TN2: CT-CLIP zero-shot screening on CT-RATE validation (design.md 5.7).

Two steps. `score` runs the model on a folder of downloaded volumes and saves one JSON per volume
(with --delete the image is removed right after its scores are saved). `report` needs every volume
of configs/splits/ct_rate_val.json scored: it splits them into two halves, chooses a threshold per
abnormality on one (Youden index) and reports AUC, sensitivity and specificity on the other.

  uv run python data/download_ct_rate.py --no-keep --skip-done ~/lung-vfm-storage/tn2/scores \\
      --run-cmd "uv run python eval/tn2_screening.py score {dir} --delete"
  uv run python eval/tn2_screening.py report

Labels come from a report classifier, not from radiologists reading the images.
"""

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from lungvfm.config import REPO_ROOT, load_settings
from lungvfm.models import ct_clip
from lungvfm.safelog import setup_safe_logging

LISTING = REPO_ROOT / "configs" / "splits" / "ct_rate_val.json"
SPLIT = REPO_ROOT / "configs" / "splits" / "tn2_split.json"
SEED = 0
# This many failures with no success at all means a broken setup, not a few bad volumes
SYSTEMIC_FAILURES = 5
# listing column -> prompt name
TASKS = {"nodule": "lung_nodule", "fibrosis": "pulmonary_fibrosis"}


def score_tag(model_version: str) -> str:
    return f"{model_version}_p{ct_clip.prompts_hash()}_r{ct_clip.PREPROCESS_REVISION}"


def score_folder(encoder, folder: Path, out: Path, delete: bool) -> tuple[int, int]:
    """(scored, failed) volume counts. A failed volume keeps its image and gets an error record."""
    out.mkdir(parents=True, exist_ok=True)
    prompts = ct_clip.load_prompts()
    scored = failed = 0
    for path in sorted(folder.glob("*.nii.gz")):
        name = path.name.removesuffix(".nii.gz")
        try:
            found, seen = ct_clip.screen(encoder, path, prompts)
        except Exception as error:  # noqa: BLE001  one bad volume must not stop the batch
            failed += 1
            record = {"error": type(error).__name__}
        else:
            scored += 1
            record = {
                "tag": score_tag(encoder.info.version),
                "model": encoder.info.model_dump(),
                "probabilities": found.probabilities,
                "peak_vram_mb": found.peak_vram_mb,
                "runtime_s": found.runtime_s,
                **seen,
            }
        temporary = out / f"{name}.json.tmp"
        temporary.write_text(json.dumps(record), encoding="utf-8")
        temporary.replace(out / f"{name}.json")  # never a half-written score file
        print(f"{name}: {record.get('error') or 'ok'}")
        if delete and "probabilities" in record:
            path.unlink()
    return scored, failed


def split_halves(volumes: list[dict], seed: int = SEED) -> dict[str, list[str]]:
    """Patient-level halves (one volume per patient), balanced over the four label cells."""
    rng = np.random.default_rng(seed)
    cells: dict[tuple, list[str]] = {}
    for v in sorted(volumes, key=lambda v: v["volume"]):
        cells.setdefault((v["nodule"], v["fibrosis"]), []).append(v["volume"])
    halves: dict[str, list[str]] = {"calibration": [], "test": []}
    turn = 0
    for key in sorted(cells):
        for i in rng.permutation(len(cells[key])):
            halves["calibration" if turn % 2 == 0 else "test"].append(cells[key][i])
            turn += 1
    return halves


def youden_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold (score >= t is positive) with the highest sensitivity + specificity."""
    best, best_value = 0.5, -1.0
    for t in np.unique(scores):
        positive = scores >= t
        value = positive[labels == 1].mean() + (~positive)[labels == 0].mean()
        if value > best_value:
            best, best_value = float(t), value
    return best


def auc_interval(labels, scores, seed: int = SEED, rounds: int = 2000) -> tuple[float, float]:
    """95% bootstrap over patients."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(rounds):
        index = rng.integers(0, len(labels), len(labels))
        if 0 < labels[index].sum() < len(index):
            values.append(roc_auc_score(labels[index], scores[index]))
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


def evaluate(volumes: list[dict], scores: dict[str, dict], halves: dict) -> list[dict]:
    by_name = {v["volume"]: v for v in volumes}
    rows = []
    for column, abnormality in TASKS.items():
        data = {}
        for half, names in halves.items():
            names = [n for n in names if n in scores]
            data[half] = (
                np.array([by_name[n][column] for n in names]),
                np.array([scores[n][abnormality] for n in names]),
            )
        threshold = youden_threshold(*data["calibration"])
        labels, values = data["test"]
        positive = values >= threshold
        low, high = auc_interval(labels, values)
        rows.append(
            {
                "abnormality": abnormality,
                "n_test": len(labels),
                "n_positive": int(labels.sum()),
                "auc": float(roc_auc_score(labels, values)),
                "auc_low": low,
                "auc_high": high,
                "threshold": threshold,
                "sensitivity": float(positive[labels == 1].mean()),
                "specificity": float((~positive)[labels == 0].mean()),
            }
        )
    return rows


def read_scores(folder: Path, volumes: list[dict]) -> tuple[dict, list[str], set, dict]:
    scores, missing, tags, seen = {}, [], set(), {}
    for v in volumes:
        path = folder / f"{v['volume'].removesuffix('.nii.gz')}.json"
        record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if "probabilities" not in record:
            missing.append(v["volume"])
            continue
        scores[v["volume"]] = record["probabilities"]
        tags.add(record["tag"])
        seen[v["volume"]] = record
    return scores, missing, tags, seen


def write_report(out: Path, rows: list[dict], meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tn2.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*rows[0], "model"])
        writer.writeheader()
        writer.writerows(row | {"model": meta["tag"]} for row in rows)
    lines = [
        "# TN2: sàng lọc zero-shot bằng CT-CLIP trên CT-RATE validation",
        "",
        f"- Mô hình, prompt, tiền xử lý: {meta['tag']}",
        f"- Ngày: {date.today().isoformat()}; seed chia nửa: {SEED}; số ca: {meta['n']} "
        f"(không chấm được: {meta['missing']})",
        f"- Thứ tự trục của ảnh đã đọc: {meta['axcodes']}; VRAM tối đa: {meta['vram']}",
        "- Ngưỡng chọn trên một nửa (chỉ số Youden), mọi chỉ số dưới đây tính trên nửa còn lại.",
        "- Nhãn do bộ phân loại đọc báo cáo sinh ra, không phải bác sĩ đọc ảnh.",
        "- Dữ liệu CT-RATE và mô hình CT-CLIP: Hamamci et al., giấy phép CC BY-NC-SA 4.0.",
        "",
        "| Bất thường | Số ca (dương) | AUC (KTC 95%) | Ngưỡng | Độ nhạy | Độ đặc hiệu |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['abnormality']} | {r['n_test']} ({r['n_positive']}) | {r['auc']:.3f} "
            f"({r['auc_low']:.3f}-{r['auc_high']:.3f}) | {r['threshold']:.3f} | "
            f"{r['sensitivity']:.3f} | {r['specificity']:.3f} |"
        )
    (out / "tn2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(
    scores_dir: Path, out: Path, split_file: Path, listing: Path, allow_missing: bool
) -> int:
    volumes = json.loads(listing.read_text(encoding="utf-8"))["volumes"]
    scores, missing, tags, records = read_scores(scores_dir, volumes)
    if missing and not allow_missing:
        print(f"{len(missing)} volumes are not scored yet: no table written.", file=sys.stderr)
        return 1
    if len(tags) != 1:
        print(f"Scores from different models or prompts: {sorted(tags)}", file=sys.stderr)
        return 1
    if split_file.is_file():
        halves = json.loads(split_file.read_text(encoding="utf-8"))["halves"]
    else:
        halves = split_halves(volumes)
        content = {"seed": SEED, "halves": halves}
        split_file.write_text(json.dumps(content, indent=1), encoding="utf-8")
    vram = [r["peak_vram_mb"] for r in records.values() if r.get("peak_vram_mb")]
    meta = {
        "tag": tags.pop(),
        "n": len(scores),
        "missing": len(missing),
        "axcodes": ", ".join(sorted({r["axcodes"] for r in records.values()})),
        "vram": f"{max(vram):.0f} MB" if vram else "n/a",
    }
    write_report(out, evaluate(volumes, scores, halves), meta)
    print(out / "tn2.md")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("step", choices=("score", "report"))
    parser.add_argument("folder", type=Path, nargs="?", help="score: folder with *.nii.gz")
    parser.add_argument("--delete", action="store_true", help="remove each image once scored")
    parser.add_argument("--allow-missing", action="store_true",
                        help="report with unscored volumes, counted")  # fmt: skip
    args = parser.parse_args(argv)
    setup_safe_logging()
    settings = load_settings()
    scores_dir = settings.storage_dir / "tn2" / "scores"
    if args.step == "report":
        out = REPO_ROOT / "eval" / "results"
        return report(scores_dir, out, SPLIT, LISTING, args.allow_missing)
    if args.folder is None:
        parser.error("score needs the folder of volumes")
    try:
        encoder = ct_clip.CtClipEncoder(settings.data_dir / "models", settings.device)
    except (FileNotFoundError, RuntimeError) as error:
        print(error, file=sys.stderr)  # our own messages, no patient data
        return 1
    scored, failed = score_folder(encoder, args.folder, scores_dir, args.delete)
    torch.cuda.empty_cache()
    print(f"scored {scored}, failed {failed}")
    # A few failed volumes must not stop the remaining batches of the download script
    return 1 if failed >= SYSTEMIC_FAILURES and not scored else 0


if __name__ == "__main__":
    raise SystemExit(main())
