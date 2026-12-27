"""Select and download a subset of the CT-RATE validation set (Hugging Face).

Uses the Hugging Face login already on this machine (huggingface-cli login); no token in .env.
Uses the `valid_fixed` folder (CT-RATE v2: intensity already corrected to HU). Brain scans listed in
no_chest_valid.txt are dropped. Selection is one volume per patient, balanced over the four
nodule x fibrosis label cells, seed fixed. Labels are predicted from reports by a classifier.

Examples:
  uv run python data/download_ct_rate.py --dry-run          # list + estimated GB, writes the list
  uv run python data/download_ct_rate.py                    # download everything (in batches)
  uv run python data/download_ct_rate.py --batch 0 --no-keep --run-cmd "echo {dir}"
CT-RATE is CC BY-NC-SA 4.0: do not redistribute, cite Hamamci et al. in the report.
"""

import argparse
import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from lungvfm.config import load_settings
from lungvfm.datasets.selection import select_ct_rate
from lungvfm.models import ct_clip

REPO = "ibrahimhamamci/CT-RATE"
LABELS = "dataset/multi_abnormality_labels/valid_predicted_labels.csv"
NO_CHEST = "dataset/metadata/no_chest_valid.txt"
LIST_FILE = Path(__file__).resolve().parents[1] / "configs" / "splits" / "ct_rate_val.json"


def remote_path(volume: str) -> str:
    parts = volume.removesuffix(".nii.gz").split("_")  # valid, 1, a, 1
    folder = f"{parts[0]}_{parts[1]}"
    return f"dataset/valid_fixed/{folder}/{folder}_{parts[2]}/{volume}"


def build_list(n: int, seed: int) -> dict:
    api = HfApi()
    fetch = lambda f: hf_hub_download(  # noqa: E731
        REPO, f, repo_type="dataset", revision=ct_clip.HF_REVISION
    )
    labels = pd.read_csv(fetch(LABELS))
    no_chest = {Path(line.strip()).name for line in open(fetch(NO_CHEST)) if line.strip()}
    paths = {remote_path(v): v for v in labels["VolumeName"]}
    sizes: dict[str, int] = {}
    keys = list(paths)
    for start in range(0, len(keys), 500):  # ask the API about existence and size
        for info in api.get_paths_info(REPO, keys[start : start + 500], repo_type="dataset"):
            sizes[paths[info.path]] = info.size
    chosen = select_ct_rate(labels, no_chest, n, seed, available=set(sizes))
    volumes = [
        {
            "volume": row.VolumeName,
            "patient": row.patient,
            "nodule": int(row.nodule),
            "fibrosis": int(row.fibrosis),
            "path": remote_path(row.VolumeName),
            "size_bytes": sizes[row.VolumeName],
        }
        for row in chosen.itertuples()
    ]
    return {
        "source": f"{REPO} (valid_fixed, v2)",
        "label_source": "valid_predicted_labels.csv (report classifier, not radiologist-read)",
        "seed": seed,
        "n_volumes": len(volumes),
        "total_bytes": sum(v["size_bytes"] for v in volumes),
        "volumes": volumes,
    }


def scored(results: Path | None, volume: str) -> bool:
    """True when the evaluation already saved probabilities for this volume."""
    if results is None:
        return False
    path = results / f"{volume.removesuffix('.nii.gz')}.json"
    return path.is_file() and "probabilities" in json.loads(path.read_text(encoding="utf-8"))


def with_retries(call, attempts: int = 4, wait_s: float = 30.0):
    """Network errors and rate limits are temporary: wait longer each time. None if all fail."""
    for attempt in range(attempts):
        try:
            return call()
        except Exception as error:  # noqa: BLE001  one volume must not end an unattended run
            print(f"download failed ({type(error).__name__}), attempt {attempt + 1}/{attempts}")
            if attempt + 1 < attempts:
                time.sleep(wait_s * 2**attempt)
    return None


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="rebuild and overwrite ct_rate_val.json (API calls, no image download)",
    )
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--batch", type=int, default=None, help="only this batch (0-based)")
    parser.add_argument(
        "--keep",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="--no-keep deletes each batch after --run-cmd succeeds",
    )
    parser.add_argument(
        "--run-cmd",
        default=None,
        help="command run on each batch; {dir} is replaced by the batch folder",
    )
    parser.add_argument(
        "--skip-done",
        type=Path,
        default=None,
        help="folder of TN2 scores: volumes already scored there are not downloaded again",
    )
    args = parser.parse_args()
    if not args.keep and not args.run_cmd:
        parser.error("--no-keep needs --run-cmd, otherwise the download would be deleted unused")

    if LIST_FILE.exists() and not args.dry_run:
        listing = json.loads(LIST_FILE.read_text(encoding="utf-8"))
        if (listing["seed"], listing["n_volumes"]) != (args.seed, args.n):
            parser.error(
                f"{LIST_FILE.name} was made with another --n/--seed; run --dry-run to remake it"
            )
    else:
        listing = build_list(args.n, args.seed)
        LIST_FILE.parent.mkdir(parents=True, exist_ok=True)
        LIST_FILE.write_text(json.dumps(listing, indent=1), encoding="utf-8")

    volumes = listing["volumes"]
    cells = pd.DataFrame(volumes).groupby(["nodule", "fibrosis"]).size()
    print(f"{len(volumes)} volumes, {listing['total_bytes'] / 1e9:.1f} GB. List: {LIST_FILE}")
    print(cells.to_string())
    if args.dry_run:
        return

    data_dir = load_settings().data_dir / "ct_rate"
    data_dir.mkdir(parents=True, exist_ok=True)
    size = args.batch_size
    batches = [volumes[i : i + size] for i in range(0, len(volumes), size)]
    for index, batch in enumerate(batches):
        if args.batch is not None and index != args.batch:
            continue
        batch = [v for v in batch if not scored(args.skip_done, v["volume"])]
        if not batch:
            print(f"batch {index}: already scored")
            continue
        need = sum(v["size_bytes"] for v in batch) + 2_000_000_000
        if free_bytes(data_dir) < need:
            raise SystemExit(f"Not enough disk for batch {index}: need {need / 1e9:.0f} GB")
        folder = data_dir / f"batch_{index:02d}"
        for v in batch:
            target = folder / v["volume"]
            if target.exists():
                continue
            cached = with_retries(
                lambda v=v: hf_hub_download(
                    REPO, v["path"], repo_type="dataset", revision=ct_clip.HF_REVISION,
                    local_dir=data_dir / "_hf",
                )
            )  # fmt: skip
            if cached is None:
                print(f"skipped {v['volume']}: run again later to fetch it")
                continue
            folder.mkdir(parents=True, exist_ok=True)
            Path(cached).replace(target)
        if not folder.is_dir():
            print(f"batch {index}: nothing downloaded")
            continue
        print(f"batch {index}: {len(batch)} volumes in {folder}")
        if args.run_cmd:
            cmd = [part.replace("{dir}", str(folder)) for part in shlex.split(args.run_cmd)]
            subprocess.run(cmd, check=True)
        if not args.keep:
            shutil.rmtree(folder)
            print(f"batch {index}: deleted")


if __name__ == "__main__":
    main()
