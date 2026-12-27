"""Measurements computed from masks. Shared by stubs and, later, real segmenters."""

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from lungvfm.schemas import Box3D, Lobe


def mask_to_box(mask: np.ndarray) -> Box3D:
    """Bounding box of a non-empty (z, y, x) mask, returned in (x, y, z) order."""
    z, y, x = np.nonzero(mask)
    return Box3D(
        start=(int(x.min()), int(y.min()), int(z.min())),
        end=(int(x.max()) + 1, int(y.max()) + 1, int(z.max()) + 1),
    )


def axial_diameters(mask: np.ndarray, spacing_xyz) -> tuple[float, float]:
    """(long, short) axis in mm on the axial slice with the largest mask area.

    Distances are between voxel centres, so one mean pixel size is added to reach the edges.
    """
    areas = mask.sum(axis=(1, 2))
    if not areas.any():
        return (0.0, 0.0)
    sx, sy = spacing_xyz[0], spacing_xyz[1]
    pixel = (sx + sy) / 2
    y, x = np.nonzero(mask[areas.argmax()])
    points = np.stack([x * sx, y * sy], axis=1)
    # The farthest pair and the widest extent both lie on the convex hull
    try:
        points = points[ConvexHull(points).vertices]
    except (QhullError, ValueError):  # fewer than three points, or all on one line
        points = points[np.lexsort((points[:, 1], points[:, 0]))][[0, -1]]
    deltas = points[:, None, :] - points[None, :, :]
    distances = np.sqrt((deltas**2).sum(axis=-1))
    i, j = np.unravel_index(distances.argmax(), distances.shape)
    length = distances[i, j]
    axis = deltas[i, j] / length if length > 0 else np.array([1.0, 0.0])
    projection = points @ np.array([-axis[1], axis[0]])
    return (float(length + pixel), float(np.ptp(projection) + pixel))


def box_iou(a: Box3D, b: Box3D) -> float:
    """3D intersection over union of two voxel boxes."""
    overlap = np.prod(
        [max(0, min(a.end[i], b.end[i]) - max(a.start[i], b.start[i])) for i in range(3)]
    )
    volumes = [np.prod([box.end[i] - box.start[i] for i in range(3)]) for box in (a, b)]
    union = volumes[0] + volumes[1] - overlap
    return float(overlap / union) if union else 0.0


# Fixed, not tuned: the value chosen on TN1 validation for the threshold baseline (design.md 4.2.3)
HU_RULE_THRESHOLD = -500


def hu_shape_features(ct: np.ndarray, spacing_xyz, box: Box3D) -> dict:
    """Shape of the dense tissue at a detector box, from the CT alone (no mask, no score).

    The component is the 26-connected region above the threshold, searched in the box grown by
    half its size on each side, that has the most voxels inside the box.
    """
    lows, highs = box.start[::-1], box.end[::-1]  # (z, y, x)
    start = [max(0, a - (b - a + 1) // 2) for a, b in zip(lows, highs, strict=True)]
    region = tuple(
        slice(s, min(size, b + (b - a + 1) // 2))
        for s, a, b, size in zip(start, lows, highs, ct.shape, strict=True)
    )
    inner = tuple(slice(a - s, b - s) for a, b, s in zip(lows, highs, start, strict=True))
    labels, _ = ndimage.label(ct[region] > HU_RULE_THRESHOLD, structure=np.ones((3, 3, 3)))
    inside = np.bincount(labels[inner].ravel(), minlength=2)[1:]
    if not inside.any():
        return {"hu_box_fill": 0.0, "hu_elongation": None, "hu_outside_fraction": None}
    component = labels == inside.argmax() + 1
    step = np.array(spacing_xyz[::-1], float)
    points = np.argwhere(component) * step
    centred = points - points.mean(axis=0)
    # step**2 / 12 is the spread inside one voxel: a one-voxel-wide line stays finite
    covariance = centred.T @ centred / len(points) + np.diag(step**2 / 12)
    values = np.linalg.eigvalsh(covariance)  # ascending
    return {
        "hu_box_fill": round(float(inside.max() / ct[region][inner].size), 3),
        "hu_elongation": round(float(np.sqrt(values[2] / values[1])), 3),
        "hu_outside_fraction": round(float(1 - inside.max() / component.sum()), 3),
    }


def nodule_measurements(mask: np.ndarray, ct: np.ndarray, spacing_xyz, box: Box3D) -> dict:
    """Nodule fields computed from a non-empty mask and the detector box that prompted it."""
    long_axis, short_axis = axial_diameters(mask, spacing_xyz)
    return {
        "diameter_mm": round(long_axis, 1),
        "mean_diameter_mm": round((long_axis + short_axis) / 2, 1),
        "volume_mm3": round(float(mask.sum() * np.prod(spacing_xyz)), 1),
        "mean_hu": round(float(ct[mask].mean()), 1),
        "mask_box_iou": round(box_iou(mask_to_box(mask), box), 3),
        "mask_outside_box_fraction": round(outside_box_fraction(mask, box), 3),
        **hu_shape_features(ct, spacing_xyz, box),
    }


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
