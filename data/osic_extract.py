"""Extract the CSVs and a seeded sample of OSIC patients straight from the Kaggle zip.

Patients are chosen among those with thin slices and enough slices to cover the lungs
(design.md TN3). The list is written to configs/splits/osic_candidates.json; the final 20 cases
are picked from it by hand later.
"""

import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import pydicom

from lungvfm.datasets.selection import select_osic_patients

CSV_NAMES = ("train.csv", "test.csv", "sample_submission.csv")


def scan_zip(archive: zipfile.ZipFile) -> dict[str, list[str]]:
    patients: dict[str, list[str]] = defaultdict(list)
    for name in archive.namelist():
        parts = name.split("/")
        if len(parts) == 3 and parts[0] == "train" and parts[2].endswith(".dcm"):
            patients[parts[1]].append(name)
    return dict(patients)


def slice_thickness(archive: zipfile.ZipFile, member: str) -> float:
    with archive.open(member) as handle:
        header = pydicom.dcmread(handle, stop_before_pixels=True)
    return float(getattr(header, "SliceThickness", 999.0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-file", type=Path, required=True)
    args = parser.parse_args()

    zip_bytes = args.zip.stat().st_size
    with zipfile.ZipFile(args.zip) as archive:
        files = scan_zip(archive)
        info = {p: (slice_thickness(archive, m[0]), len(m)) for p, m in files.items()}
        chosen = select_osic_patients(info, args.n, args.seed)
        extracted = 0
        for name in CSV_NAMES:
            if name in archive.namelist():
                archive.extract(name, args.out)
                extracted += archive.getinfo(name).file_size
        for patient in chosen:
            for member in files[patient]:
                archive.extract(member, args.out)
                extracted += archive.getinfo(member).file_size

    args.split_file.parent.mkdir(parents=True, exist_ok=True)
    args.split_file.write_text(
        json.dumps(
            {
                "source": "kaggle osic-pulmonary-fibrosis-progression",
                "seed": args.seed,
                "criteria": "slice thickness <= 2.5 mm, >= 100 slices",
                "n_patients_in_zip": len(files),
                "patients": [
                    {"patient": p, "slice_thickness_mm": info[p][0], "n_slices": info[p][1]}
                    for p in chosen
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"{len(files)} patients in zip; extracted {len(chosen)} patients -> {args.out}")
    print(
        f"Extracted size: {extracted / 1e9:.1f} GB. Peak disk (zip + extracted): "
        f"{(zip_bytes + extracted) / 1e9:.1f} GB"
    )


if __name__ == "__main__":
    main()
