import pandas as pd
import pytest

from lungvfm.datasets.selection import (
    ct_rate_patient,
    select_ct_rate,
    select_lidc_cases,
    select_osic_patients,
    split_by_patient,
)


def fake_labels(n_patients=200):
    rows = []
    for i in range(1, n_patients + 1):
        for recon in ("a_1", "a_2"):
            rows.append(
                {
                    "VolumeName": f"valid_{i}_{recon}.nii.gz",
                    "Lung nodule": i % 2,
                    "Pulmonary fibrotic sequela": (i // 2) % 2,
                }
            )
    return pd.DataFrame(rows)


def test_ct_rate_patient():
    assert ct_rate_patient("valid_12_a_1.nii.gz") == "valid_12"
    with pytest.raises(ValueError):
        ct_rate_patient("train_1_a_1.nii.gz")


def test_ct_rate_selection_balanced_unique_deterministic():
    labels = fake_labels()
    no_chest = ["valid_1_a_1.nii.gz"]
    first = select_ct_rate(labels, no_chest, 40, seed=0)
    again = select_ct_rate(labels, no_chest, 40, seed=0)
    other = select_ct_rate(labels, no_chest, 40, seed=1)
    assert first.equals(again)
    assert not first["VolumeName"].equals(other["VolumeName"])
    assert first["patient"].is_unique
    assert first.groupby(["nodule", "fibrosis"]).size().eq(10).all()
    assert "valid_1_a_1.nii.gz" not in set(first["VolumeName"])


def test_ct_rate_respects_available_and_raises_when_cell_too_small():
    labels = fake_labels(8)
    with pytest.raises(ValueError):
        select_ct_rate(labels, [], 40, seed=0)
    only_a2 = {n for n in labels["VolumeName"] if n.endswith("a_2.nii.gz")}
    picked = select_ct_rate(labels, [], 8, seed=0, available=only_a2)
    assert picked["VolumeName"].str.endswith("a_2.nii.gz").all()


def test_split_by_patient():
    patients = [f"p{i}" for i in range(100)] * 2  # duplicates must not matter
    split = split_by_patient(patients, 30, seed=0)
    assert sum(v == "val" for v in split.values()) == 30
    assert len(split) == 100
    assert split == split_by_patient(patients, 30, seed=0)
    with pytest.raises(ValueError):
        split_by_patient(patients, 100, seed=0)


def test_lidc_excludes_luna_patients_and_weak_nodules():
    series = pd.DataFrame(
        {
            "SeriesInstanceUID": ["s1", "s2", "s3", "s4", "s5", "s6"],
            "PatientID": ["P1", "P1", "P2", "P3", "P4", "P5"],
            "FileSize": [1] * 6,
        }
    )
    nodules = pd.DataFrame(
        {
            "series_uid": ["s1", "s2", "s3", "s4", "s4", "s5", "s6"],
            "n_annotators": [4, 4, 4, 4, 3, 2, 4],
            "mean_diameter_mm": [10, 10, 10, 8, 5, 10, 2.0],
        }
    )
    # s1 is in LUNA16, so P1 is out together with its second series s2
    out = select_lidc_cases(series, nodules, luna_series_uids={"s1"})
    assert list(out["PatientID"]) == ["P2", "P3"]  # P4: only 2 annotators; P5: too small
    assert out.set_index("PatientID").loc["P3", "n_consensus_nodules"] == 2


def test_osic_selection():
    info = {f"ID{i}": (1.25 if i % 2 else 5.0, 200 if i % 3 else 50) for i in range(60)}
    chosen = select_osic_patients(info, 5, seed=0)
    assert chosen == select_osic_patients(info, 5, seed=0)
    assert all(info[p][0] <= 2.5 and info[p][1] >= 100 for p in chosen)
    with pytest.raises(ValueError):
        select_osic_patients(info, 50, seed=0)
