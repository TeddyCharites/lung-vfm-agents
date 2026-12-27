"""Dump the LIDC outlines of the TN1 series from pylidc's bundled database (no images needed).

Runs in an ISOLATED environment because pylidc breaks with NumPy 2:

  uv run --no-project --python 3.11 --with pylidc --with "numpy<1.24" --with "scipy<1.12" \
     --with "matplotlib<3.8" --with "setuptools<81" \
     python data/lidc_dump_annotations.py --split configs/splits/lidc_tn1.json \
     --out "$HOME/datasets/lidc/annotations"

One JSON per series: nodules (pylidc clusters) -> annotations (one per radiologist) -> texture
rating and contours (z position in mm, inclusion flag, (row, column) points).
"""

import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import pylidc as pl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    uids = [c["series_uid"] for c in json.loads(args.split.read_text())["cases"]]
    for number, uid in enumerate(uids, start=1):
        scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == uid).first()
        nodules = []
        for cluster in scan.cluster_annotations():
            annotations = []
            for annotation in cluster:
                contours = [
                    {
                        "z": float(c.image_z_position),
                        "inclusion": bool(c.inclusion),
                        "points": c.to_matrix(include_k=False).astype(int).tolist(),
                    }
                    for c in annotation.contours
                ]
                annotations.append({"texture": int(annotation.texture), "contours": contours})
            nodules.append({"annotations": annotations})
        (args.out / f"{uid}.json").write_text(json.dumps({"nodules": nodules}))
        print(f"{number}/{len(uids)}: {len(nodules)} nodules", flush=True)


if __name__ == "__main__":
    main()
