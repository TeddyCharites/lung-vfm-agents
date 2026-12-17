"""Choose the LIDC-IDRI cases for TN1: outside LUNA16, with consensus nodules >= 3 mm.

Inputs (all under $DATA_DIR): luna16/candidates_V2.csv (its 888 series are excluded, by patient)
and lidc/nodule_table.csv (from data/lidc_dump_nodules.py). The TCIA series table comes from the
network (tcia_utils). Output: configs/splits/lidc_tn1.json with a patient-level val/test split.

  uv run python data/select_lidc_subset.py [--n-val 30] [--max-cases 130] [--seed 0]
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from tcia_utils import nbia

from lungvfm.config import load_settings
from lungvfm.datasets.selection import select_lidc_cases, split_by_patient

OUT = Path(__file__).resolve().parents[1] / "configs" / "splits" / "lidc_tn1.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-val", type=int, default=30)
    parser.add_argument("--max-cases", type=int, default=130)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = load_settings().data_dir
    luna = set(pd.read_csv(data / "luna16" / "candidates_V2.csv")["seriesuid"])
    if len(luna) != 888:
        raise SystemExit(
            f"candidates_V2.csv lists {len(luna)} series, expected 888. Check the download."
        )
    nodules = pd.read_csv(data / "lidc" / "nodule_table.csv")
    series = nbia.getSeries(collection="LIDC-IDRI", modality="CT", format="df")
    series = series[["SeriesInstanceUID", "PatientID", "FileSize", "ImageCount"]]

    eligible = select_lidc_cases(series, nodules, luna)
    if len(eligible) > args.max_cases:
        eligible = eligible.sample(args.max_cases, random_state=args.seed).sort_values("PatientID")
    split = split_by_patient(eligible["PatientID"], min(args.n_val, len(eligible) - 1), args.seed)
    cases = [
        {
            "series_uid": r.SeriesInstanceUID,
            "patient": r.PatientID,
            "split": split[r.PatientID],
            "n_consensus_nodules": int(r.n_consensus_nodules),
            "size_bytes": int(r.FileSize),
        }
        for r in eligible.itertuples()
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "criteria": (
                    "patient not in LUNA16; >= 1 nodule outlined by >= 3 radiologists, "
                    "mean diameter >= 3 mm"
                ),
                "seed": args.seed,
                "n_cases": len(cases),
                "n_val": sum(c["split"] == "val" for c in cases),
                "n_test": sum(c["split"] == "test" for c in cases),
                "total_bytes": sum(c["size_bytes"] for c in cases),
                "cases": cases,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"{len(cases)} cases ({sum(c['split'] == 'val' for c in cases)} val), "
        f"{sum(c['size_bytes'] for c in cases) / 1e9:.1f} GB -> {OUT}"
    )


if __name__ == "__main__":
    main()
