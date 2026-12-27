"""Shared pieces of the fibrosis experiment (TN3): case list, label slices and candidate regions."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from lungvfm.config import REPO_ROOT

SPLIT_FILE = REPO_ROOT / "configs" / "splits" / "osic_tn3.json"
SELECTED_FILE = REPO_ROOT / "configs" / "splits" / "osic_selected.json"
LABEL_BACKGROUND, LABEL_FIBROSIS, LABEL_IGNORE = 0, 1, 2
N_SLICES = 12  # design.md 5.2: 10-15 evenly spaced slices per case
PROGRESS_COLUMNS = ["case_id", "split", "slice", "done", "annotator", "note"]

# Draft suggestions only (the student corrects them by hand): "high attenuation areas" of
# -600 to -250 HU, near the pleura or in the lower third of the lungs. Not tuned on any data.
CANDIDATE_HU = (-600.0, -250.0)
SUBPLEURAL_MM = 20.0
MIN_AREA_MM2 = 100.0


def labeling_dir(storage_dir: Path) -> Path:
    return Path(storage_dir) / "labeling" / "tn3"


def load_split(path: Path = SPLIT_FILE) -> dict[str, list[str]]:
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    train, test = split["train"], split["test"]
    if set(train) & set(test) or len(set(train)) != len(train) or len(set(test)) != len(test):
        raise ValueError("train and test must be disjoint lists of distinct cases")
    return {"train": train, "test": test}


def planned_slices(lung: np.ndarray, count: int = N_SLICES) -> list[int]:
    """Evenly spaced z indices over the part of the volume that holds lung."""
    z = np.flatnonzero(lung.any(axis=(1, 2)))
    if z.size == 0:
        return []
    low, high = np.percentile(z, [5, 95])
    return sorted({int(round(v)) for v in np.linspace(low, high, count)})


def candidate_region(ct: np.ndarray, lung: np.ndarray, spacing_xyz) -> np.ndarray:
    """Voxels (z, y, x) worth a MedSAM2 prompt: dense lung near the pleura or at the bases."""
    spacing = np.array(spacing_xyz[::-1], float)  # z, y, x
    lung = lung > 0
    dense = lung & (ct >= CANDIDATE_HU[0]) & (ct <= CANDIDATE_HU[1])
    # In-plane distance to the lung boundary, slice by slice: cheap and independent of z spacing
    near = np.zeros_like(lung)
    for k in np.flatnonzero(lung.any(axis=(1, 2))):
        distance = ndimage.distance_transform_edt(lung[k], sampling=spacing[1:])
        near[k] = lung[k] & (distance <= SUBPLEURAL_MM)
    z = np.flatnonzero(lung.any(axis=(1, 2)))
    basal = np.zeros_like(lung)
    if z.size:
        # LPS volumes: z grows towards the head, so the bases are the low indices
        limit = z.min() + (z.max() - z.min()) / 3
        basal[: int(limit) + 1] = True
    return dense & (near | basal)


def slice_boxes(mask: np.ndarray, spacing_xyz) -> list[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1), end exclusive, of each large enough component of one slice."""
    pixel = float(spacing_xyz[0]) * float(spacing_xyz[1])
    labels, _ = ndimage.label(mask)
    boxes = []
    for number, found in enumerate(ndimage.find_objects(labels), start=1):
        if (labels[found] == number).sum() * pixel >= MIN_AREA_MM2:
            rows, cols = found
            boxes.append((cols.start, rows.start, cols.stop, rows.stop))
    return boxes


def read_progress(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def done_slices(rows: list[dict], case_id: str) -> list[int]:
    """Slices the student marked as finished. Only these count as labels."""
    return sorted(int(r["slice"]) for r in rows if r["case_id"] == case_id and r["done"] == "1")
