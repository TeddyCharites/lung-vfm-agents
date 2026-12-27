"""MedSAM2 (bowang-lab/MedSAM2): 3D nodule masks from detector boxes (design.md 4.4.2).

The `sam2` package of MedSAM2 is not on PyPI and building it from git pulls a second torch, so
`scripts/download_medsam2.py` clones the pinned commit into $DATA_DIR/models/medsam2/src and the
code is imported from there. Code: Apache 2.0. Weights (wanglab/MedSAM2): CC BY-SA 4.0.

For every box: the middle axial slice and the 2D box are the prompt, and the mask is propagated up
and down through the slices around the box (MedSAM2 treats slices as video frames).
"""

import hashlib
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from lungvfm.schemas import Box3D, ModelInfo

MODEL_NAME = "medsam2"
CODE_REPO = "https://github.com/bowang-lab/MedSAM2.git"
CODE_COMMIT = "332f30d420f1d1b08e2a79b3ae6a602458808383"
HF_REPO = "wanglab/MedSAM2"
HF_REVISION = "e4a6f35edd7e091619cbc0750f462f1574e23955"
# The default of the authors' own 3D CT script
CHECKPOINT = "MedSAM2_latest.pt"
CHECKPOINT_SHA256 = "c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060"
MODEL_CONFIG = "configs/sam2.1_hiera_t512.yaml"
COMMIT_FILE = "COMMIT"  # written by the download script after checkout

IMAGE_SIZE = 512
# Standard CT lung window (width 1500, level -600). Not tuned: compare on TN1 validation.
HU_WINDOW = (-1350.0, 150.0)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# Slices kept above and below the box: the box depth, at least this many
MIN_MARGIN_SLICES = 5


class Segmentation(NamedTuple):
    masks: dict[int, np.ndarray]  # box id -> bool mask (z, y, x); boxes with no mask are absent
    peak_vram_mb: float | None
    runtime_s: float


def source_dir(models_dir: Path) -> Path:
    return Path(models_dir) / MODEL_NAME / "src"


def weights_path(models_dir: Path) -> Path:
    return Path(models_dir) / MODEL_NAME / CHECKPOINT


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def model_info(sha256: str | None = None) -> ModelInfo:
    """Code commit and weights really loaded (None: not loaded)."""
    if sha256 is None:
        return ModelInfo(name=MODEL_NAME, version="unavailable")
    release = CHECKPOINT if sha256 == CHECKPOINT_SHA256 else "unknown-weights"
    return ModelInfo(name=MODEL_NAME, version=f"{CODE_COMMIT[:8]}+{release}+sha256-{sha256[:12]}")


def key_slice_prompt(box: Box3D) -> tuple[int, np.ndarray]:
    """(middle slice index, box as x0, y0, x1, y1 with inclusive corners)."""
    (x0, y0, z0), (x1, y1, z1) = box.start, box.end
    return (z0 + z1 - 1) // 2, np.array([x0, y0, x1 - 1, y1 - 1], dtype=np.float32)


def slice_range(box: Box3D, depth: int) -> tuple[int, int]:
    """Slices [first, last) given to the model."""
    z0, z1 = box.start[2], box.end[2]
    margin = max(z1 - z0, MIN_MARGIN_SLICES)
    return max(0, z0 - margin), min(depth, z1 + margin)


def prepare_slices(ct: np.ndarray, window: tuple[float, float] = HU_WINDOW) -> torch.Tensor:
    """(D, H, W) HU -> (D, 3, 512, 512) normalised like the authors' script: window to 0..255,
    bilinear resize, ImageNet mean and std."""
    low, high = window
    scaled = np.clip((ct.astype(np.float32) - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)
    resized = np.stack(
        [
            np.asarray(Image.fromarray(s).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR))
            for s in scaled
        ]
    )
    frames = torch.from_numpy(resized).float().div_(255.0)[:, None].repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN)[None, :, None, None]
    std = torch.tensor(IMAGENET_STD)[None, :, None, None]
    return frames.sub_(mean).div_(std)


def keep_prompted_component(mask: np.ndarray, box: Box3D) -> np.ndarray:
    """The largest connected component that touches the box. Propagation can leak to vessels or
    other structures far from the prompt; if nothing touches the box, the mask is empty."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if count == 0:
        return mask
    (x0, y0, z0), (x1, y1, z1) = box.start, box.end
    touching = np.unique(labels[z0:z1, y0:y1, x0:x1])
    touching = touching[touching > 0]
    if touching.size == 0:
        return np.zeros_like(mask)
    sizes = np.bincount(labels.ravel())
    return labels == touching[np.argmax(sizes[touching])]


def segment_box(
    predictor, ct: np.ndarray, box: Box3D, device: str = "cpu", window=HU_WINDOW
) -> np.ndarray:
    """Bool mask (z, y, x) of the structure in `box`. `predictor` is a MedSAM2 video predictor."""
    first, last = slice_range(box, ct.shape[0])
    key, prompt = key_slice_prompt(box)
    frames = prepare_slices(ct[first:last], window).to(device)
    height, width = ct.shape[1:]
    mask = np.zeros(ct.shape, dtype=bool)
    autocast = (
        torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()
    )
    with torch.inference_mode(), autocast:
        state = predictor.init_state(frames, height, width)
        for reverse in (False, True):
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=key - first, obj_id=1, box=prompt
            )
            for index, _, logits in predictor.propagate_in_video(state, reverse=reverse):
                mask[first + index] |= (logits[0] > 0.0).cpu().numpy()[0]
            predictor.reset_state(state)
    return keep_prompted_component(mask, box)


def check_installed(models_dir: Path) -> None:
    """FileNotFoundError unless the weights and the code at the pinned commit are both there."""
    commit = source_dir(models_dir) / COMMIT_FILE
    if not (commit.is_file() and weights_path(models_dir).is_file()):
        raise FileNotFoundError("MedSAM2 not found: run scripts/download_medsam2.py")
    if commit.read_text(encoding="utf-8").strip() != CODE_COMMIT:
        raise FileNotFoundError("MedSAM2 code is not at the pinned commit: download it again")


def build_predictor(models_dir: Path, device: str):
    """Load the pinned code and weights. FileNotFoundError if either is missing."""
    check_installed(models_dir)
    source, weights = source_dir(models_dir), weights_path(models_dir)
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from sam2.build_sam import build_sam2_video_predictor_npz

    # The same overrides as the authors' defaults except hole filling, which needs a compiled
    # CUDA extension we do not build
    return build_sam2_video_predictor_npz(
        MODEL_CONFIG,
        str(weights),
        device=device,
        apply_postprocessing=False,
        hydra_overrides_extra=[
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
            "++model.binarize_mask_from_pts_for_mem_enc=true",
        ],
    )


class MedSam2Model:
    def __init__(self, models_dir: Path, device: str = "cpu"):
        self.device = device
        self.predictor = build_predictor(models_dir, device)
        self.info = model_info(file_sha256(weights_path(models_dir)))

    def segment(self, ct: np.ndarray, boxes: dict[int, Box3D]) -> Segmentation:
        """One mask per box id. `ct` is (z, y, x) HU."""
        cuda = self.device.startswith("cuda")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        masks = {}
        for box_id, box in boxes.items():
            mask = segment_box(self.predictor, ct, box, self.device)
            if mask.any():
                masks[box_id] = mask
        peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        return Segmentation(masks, peak, time.perf_counter() - start)
