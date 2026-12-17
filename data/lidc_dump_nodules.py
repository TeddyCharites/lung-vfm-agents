"""Dump LIDC nodule clusters (annotator count, mean diameter) from pylidc's bundled database.

Runs in an ISOLATED environment because pylidc is old and breaks with the project's NumPy 2
(it uses np.int). Run it exactly like this (no data download needed, ~3 minutes):

  uv run --no-project --python 3.11 --with pylidc --with "numpy<1.24" --with "scipy<1.12" \
     --with "matplotlib<3.8" --with "pandas<2.1" --with "setuptools<81" \
     python data/lidc_dump_nodules.py --out "$DATA_DIR/lidc/nodule_table.csv"

pylidc.Annotation.diameter is the longest in-plane distance of the outline in mm. A cluster is one
nodule outlined by 1-4 radiologists.
"""

import argparse
import csv
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import pylidc as pl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["series_uid", "patient_id", "slice_thickness", "n_annotators", "mean_diameter_mm"]
        )
        scans = pl.query(pl.Scan).all()
        for i, scan in enumerate(scans):
            for cluster in scan.cluster_annotations():
                mean = sum(a.diameter for a in cluster) / len(cluster)
                writer.writerow(
                    [
                        scan.series_instance_uid,
                        scan.patient_id,
                        scan.slice_thickness,
                        len(cluster),
                        f"{mean:.2f}",
                    ]
                )
            if i % 100 == 0:
                print(f"{i}/{len(scans)} scans", flush=True)
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
