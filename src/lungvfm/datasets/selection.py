"""Case selection for TN1 (LIDC), TN2 (CT-RATE) and TN3 (OSIC).

Everything here is deterministic given a seed and works on plain pandas tables, so it can be tested
without downloading anything. Splits are always made by patient (CLAUDE.md rule 5).
"""

import random
import re
from collections.abc import Collection, Mapping

import pandas as pd

NODULE_LABEL = "Lung nodule"
FIBROSIS_LABEL = "Pulmonary fibrotic sequela"


def ct_rate_patient(volume_name: str) -> str:
    """'valid_12_a_1.nii.gz' -> 'valid_12' (one patient can have several reconstructions)."""
    match = re.match(r"^(valid_\d+)_", volume_name)
    if not match:
        raise ValueError(f"Unexpected CT-RATE volume name: {volume_name!r}")
    return match.group(1)


def select_ct_rate(
    labels: pd.DataFrame,
    no_chest: Collection[str],
    n_total: int,
    seed: int,
    available: Collection[str] | None = None,
) -> pd.DataFrame:
    """Pick `n_total` volumes, one per patient, balanced over the four nodule x fibrosis cells.

    Balancing gives enough positives and negatives for both labels. Brain scans (`no_chest`) and
    volumes missing from the repository (`available`) are dropped first. Within a patient the first
    reconstruction in name order is used. Labels in CT-RATE come from a report classifier, not from
    a radiologist reading the image.
    """
    frame = labels[["VolumeName", NODULE_LABEL, FIBROSIS_LABEL]].copy()
    frame = frame[~frame["VolumeName"].isin(set(no_chest))]
    if available is not None:
        frame = frame[frame["VolumeName"].isin(set(available))]
    frame["patient"] = frame["VolumeName"].map(ct_rate_patient)
    frame = frame.sort_values("VolumeName").drop_duplicates("patient")
    frame = frame.rename(columns={NODULE_LABEL: "nodule", FIBROSIS_LABEL: "fibrosis"})

    cells = [(n, f) for n in (1, 0) for f in (1, 0)]
    quota = {cell: n_total // 4 + (i < n_total % 4) for i, cell in enumerate(cells)}
    rng = random.Random(seed)
    parts = []
    for cell in cells:
        pool = frame[(frame["nodule"] == cell[0]) & (frame["fibrosis"] == cell[1])]
        if len(pool) < quota[cell]:
            raise ValueError(
                f"Cell nodule={cell[0]} fibrosis={cell[1]}: {len(pool)} < {quota[cell]}"
            )
        picked = rng.sample(sorted(pool["VolumeName"]), quota[cell])
        parts.append(pool[pool["VolumeName"].isin(picked)])
    return pd.concat(parts).sort_values("VolumeName").reset_index(drop=True)


def split_by_patient(patients: Collection[str], n_val: int, seed: int) -> dict[str, str]:
    """Return {patient: "val" | "test"}. A patient is never in both."""
    unique = sorted(set(patients))
    if not 0 < n_val < len(unique):
        raise ValueError(f"n_val={n_val} must be between 1 and {len(unique) - 1}.")
    val = set(random.Random(seed).sample(unique, n_val))
    return {p: ("val" if p in val else "test") for p in unique}


def select_lidc_cases(
    series: pd.DataFrame,
    nodules: pd.DataFrame,
    luna_series_uids: Collection[str],
    min_diameter_mm: float = 3.0,
    min_annotators: int = 3,
) -> pd.DataFrame:
    """LIDC series usable for TN1: patient not in LUNA16, and at least one consensus nodule.

    `series`: TCIA table (SeriesInstanceUID, PatientID, FileSize). `nodules`: pylidc clusters
    (series_uid, n_annotators, mean_diameter_mm). A nodule counts when `min_annotators` radiologists
    outlined it and its mean diameter is at least `min_diameter_mm`. LUNA16 is excluded by patient,
    not only by series, because RetinaNet saw those patients' scans.
    """
    luna = set(luna_series_uids)
    luna_patients = set(series.loc[series["SeriesInstanceUID"].isin(luna), "PatientID"])
    good = nodules[
        (nodules["n_annotators"] >= min_annotators)
        & (nodules["mean_diameter_mm"] >= min_diameter_mm)
    ]
    counts = good.groupby("series_uid").size().rename("n_consensus_nodules")
    out = series[~series["PatientID"].isin(luna_patients)]
    out = out.join(counts, on="SeriesInstanceUID")
    out = out[out["n_consensus_nodules"].fillna(0) > 0].copy()
    out["n_consensus_nodules"] = out["n_consensus_nodules"].astype(int)
    # A patient with two eligible series keeps only the one with more nodules
    out = out.sort_values(["n_consensus_nodules", "SeriesInstanceUID"], ascending=[False, True])
    out = out.drop_duplicates("PatientID")
    return out.sort_values("PatientID").reset_index(drop=True)


def select_osic_patients(
    info: Mapping[str, tuple[float, int]],
    n: int,
    seed: int,
    max_thickness_mm: float = 2.5,
    min_slices: int = 100,
) -> list[str]:
    """Pick `n` OSIC patients with thin slices and enough slices to cover the lungs.

    `info` maps patient -> (slice thickness in mm, number of slices).
    """
    ok = sorted(p for p, (t, s) in info.items() if t <= max_thickness_mm and s >= min_slices)
    if len(ok) < n:
        raise ValueError(f"Only {len(ok)} OSIC patients satisfy the criteria, need {n}.")
    return sorted(random.Random(seed).sample(ok, n))
