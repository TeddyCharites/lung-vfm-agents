"""Draw an axial slice with mask overlays and detector boxes."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw, ImageFont

from lungvfm.io.nifti import read_image

LUNG_WINDOW = (-1350.0, 150.0)  # level -600, width 1500
NODULE_COLOR = np.array([255, 70, 70], dtype=np.float32)
FIBROSIS_COLOR = np.array([255, 190, 0], dtype=np.float32)
LOBE_COLOR = np.array([60, 200, 255], dtype=np.float32)
BOX_COLOR = (60, 255, 90)
LABEL_MARGIN = 18  # pixels from the image edge to the centre of an orientation letter


@lru_cache(maxsize=8)
def _load(path: str) -> np.ndarray:
    return sitk.GetArrayFromImage(read_image(Path(path)))


def _blend(rgb: np.ndarray, mask: np.ndarray, color: np.ndarray, alpha: float) -> None:
    rgb[mask] = (1 - alpha) * rgb[mask] + alpha * color


def _edges(labels: np.ndarray) -> np.ndarray:
    edge = np.zeros(labels.shape, dtype=bool)
    edge[:-1] |= labels[:-1] != labels[1:]
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return edge


def slice_count(image_path: str) -> int:
    return _load(image_path).shape[0]


def _draw_orientation(rgb: np.ndarray) -> np.ndarray:
    """Letters for the radiology view of an LPS volume: patient right is on screen left."""
    height, width = rgb.shape[:2]
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=26)
    for letter, position in (
        ("R", (LABEL_MARGIN, height // 2)),
        ("L", (width - LABEL_MARGIN, height // 2)),
        ("A", (width // 2, LABEL_MARGIN)),
        ("P", (width // 2, height - LABEL_MARGIN)),
    ):
        draw.text(
            position, letter, fill="white", font=font, anchor="mm",
            stroke_width=2, stroke_fill="black",
        )  # fmt: skip
    return np.array(image)


def render_slice(image_path: str, model_outputs: dict, index: int, scale: int = 4) -> np.ndarray:
    """RGB image of one slice; overlays come only from tools that returned a result."""
    low, high = LUNG_WINDOW
    ct = _load(image_path)[index].astype(np.float32)
    gray = np.clip((ct - low) / (high - low), 0, 1) * 255
    rgb = np.repeat(gray[..., None], 3, axis=2)

    lobe_path = model_outputs.get("segment_lobes_vfm", {}).get("mask_path")
    if lobe_path:
        _blend(rgb, _edges(_load(lobe_path)[index]), LOBE_COLOR, 0.6)
    for tool, color in (
        ("segment_fibrosis_vfm", FIBROSIS_COLOR),
        ("segment_nodule_medsam2", NODULE_COLOR),
    ):
        path = model_outputs.get(tool, {}).get("mask_path")
        if path:
            _blend(rgb, _load(path)[index] > 0, color, 0.5)

    rgb = rgb.astype(np.uint8).repeat(scale, axis=0).repeat(scale, axis=1)
    for item in model_outputs.get("detect_nodules", {}).get("boxes", []):
        (x0, y0, z0), (x1, y1, z1) = item["box"]["start"], item["box"]["end"]
        if not z0 <= index < z1:
            continue
        # One voxel of margin keeps the outline off the mask
        left, top = max((x0 - 1) * scale, 0), max((y0 - 1) * scale, 0)
        right = min((x1 + 1) * scale, rgb.shape[1]) - 1
        bottom = min((y1 + 1) * scale, rgb.shape[0]) - 1
        rgb[[top, bottom], left : right + 1] = BOX_COLOR
        rgb[top : bottom + 1, [left, right]] = BOX_COLOR
    return _draw_orientation(rgb)
