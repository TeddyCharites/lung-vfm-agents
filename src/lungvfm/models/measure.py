"""Measurements computed from masks. Shared by stubs and, later, real segmenters."""

import numpy as np

from lungvfm.schemas import Box3D, Lobe


def mask_to_box(mask: np.ndarray) -> Box3D:
    """Bounding box of a non-empty (z, y, x) mask, returned in (x, y, z) order."""
    z, y, x = np.nonzero(mask)
    return Box3D(
        start=(int(x.min()), int(y.min()), int(z.min())),
        end=(int(x.max()) + 1, int(y.max()) + 1, int(z.max()) + 1),
    )


def axial_diameters(mask: np.ndarray, spacing_xyz) -> tuple[float, float]:
    """(long, short) axis in mm on the axial slice with the longest diameter.

    Distances are between voxel centres, so one mean pixel size is added to reach the edges.
    """
    sx, sy = spacing_xyz[0], spacing_xyz[1]
    pixel = (sx + sy) / 2
    best = (0.0, 0.0)
    for index in np.nonzero(mask.any(axis=(1, 2)))[0]:
        y, x = np.nonzero(mask[index])
        points = np.stack([x * sx, y * sy], axis=1)
        deltas = points[:, None, :] - points[None, :, :]
        distances = np.sqrt((deltas**2).sum(axis=-1))
        i, j = np.unravel_index(distances.argmax(), distances.shape)
        length = distances[i, j]
        axis = deltas[i, j] / length if length > 0 else np.array([1.0, 0.0])
        projection = points @ np.array([-axis[1], axis[0]])
        candidate = (float(length + pixel), float(np.ptp(projection) + pixel))
        if candidate[0] > best[0]:
            best = candidate
    return best


def box_diameter(box: Box3D, spacing_xyz) -> float:
    """Longest in-plane side of a box in mm."""
    return max((box.end[i] - box.start[i]) * spacing_xyz[i] for i in (0, 1))


def outside_box_fraction(mask: np.ndarray, box: Box3D) -> float:
    (x0, y0, z0), (x1, y1, z1) = box.start, box.end
    total = int(mask.sum())
    return 1.0 - int(mask[z0:z1, y0:y1, x0:x1].sum()) / total if total else 1.0


def majority_lobe(mask: np.ndarray, lobe_labels: np.ndarray | None, names: dict) -> Lobe:
    """Lobe covering most of the mask; "unknown" unless it covers more than half."""
    if lobe_labels is None:
        return "unknown"
    inside = lobe_labels[mask]
    for label, name in names.items():
        if np.count_nonzero(inside == label) > inside.size / 2:
            return name
    return "unknown"
