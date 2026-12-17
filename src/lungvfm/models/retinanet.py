"""MONAI bundle `lung_nodule_ct_detection`: RetinaNet 3D trained on LUNA16 (Apache 2.0).

The network is built from MONAI classes with the values of the bundle's configs/inference.json
(version 0.6.11); only the weight file is downloaded, no bundle code is executed. Preprocessing
follows the same config: RAS, 0.703125 x 0.703125 x 1.25 mm, window [-1024, 300] HU -> [0, 1].

The bundle works in RAS while ITK/.mhd/annotations.csv are LPS (x and y have opposite signs), so
every box is returned in LPS mm and in voxel indices of the input image.
"""

import hashlib
import itertools
import logging
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import SimpleITK as sitk
import torch
from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
from monai.apps.detection.networks.retinanet_network import RetinaNet, resnet_fpn_feature_extractor
from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
from monai.data import MetaTensor
from monai.networks.nets import resnet
from monai.transforms import Orientation, ScaleIntensityRange, Spacing

from lungvfm.io.geometry import image_world_to_voxel
from lungvfm.schemas import Box3D, ModelInfo, NoduleBox

log = logging.getLogger(__name__)

BUNDLE_NAME = "lung_nodule_ct_detection"
BUNDLE_VERSION = "0.6.11"
BUNDLE_REVISION = "5d768f488cd8b73d7ed6ccac09d10ee955458b8a"  # Hugging Face commit
WEIGHTS_SHA256 = "b5e79231466adae93a6fe8e8594029e9add142914e223b879aa0343bb2402d01"
WEIGHTS_FILE = "model.pt"
# Bump when the code changes what boxes come out: cached detections are then recomputed
INFERENCE_REVISION = 2
MODEL_NAME = "retinanet3d"

SPACING_MM = (0.703125, 0.703125, 1.25)
HU_WINDOW = (-1024.0, 300.0)
CONFIG_PATCH = (512, 512, 192)  # infer_patch_size of the bundle
# Tried in order when the GPU is out of memory; all divisible by (16, 16, 8)
FALLBACK_PATCHES = ((448, 448, 192), (384, 384, 160), (320, 320, 160), (256, 256, 128))
LPS_RAS = np.diag([-1.0, -1.0, 1.0])  # its own inverse


class RawBox(NamedTuple):
    center_mm: tuple[float, float, float]  # world, LPS
    size_mm: tuple[float, float, float]
    score: float


class Detection(NamedTuple):
    boxes: list[RawBox]  # every box above the bundle's score threshold (0.02), best first
    patch_size: tuple[int, int, int]
    peak_vram_mb: float | None
    runtime_s: float


def weights_path(models_dir: Path) -> Path:
    return Path(models_dir) / BUNDLE_NAME / WEIGHTS_FILE


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def model_info(sha256: str | None = None) -> ModelInfo:
    """Name and version of the weights really loaded (None: no weights)."""
    if sha256 is None:
        version = "unavailable"
    else:
        release = BUNDLE_VERSION if sha256 == WEIGHTS_SHA256 else "unknown"
        version = f"{release}+sha256:{sha256[:12]}"
    return ModelInfo(name=MODEL_NAME, version=version)


def preprocess(image: sitk.Image) -> MetaTensor:
    """ITK image (HU) -> (1, x, y, z) tensor in RAS at the training spacing, affine attached."""
    array = sitk.GetArrayFromImage(image).astype(np.float32).transpose(2, 1, 0)
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    affine = np.eye(4)
    affine[:3, :3] = LPS_RAS @ direction @ np.diag(image.GetSpacing())
    affine[:3, 3] = LPS_RAS @ np.asarray(image.GetOrigin())
    tensor = MetaTensor(torch.from_numpy(array.copy())[None], affine=torch.from_numpy(affine))
    tensor = Orientation(axcodes="RAS", labels=None)(tensor)
    tensor = Spacing(pixdim=SPACING_MM, mode="bilinear")(tensor)
    return ScaleIntensityRange(*HU_WINDOW, b_min=0.0, b_max=1.0, clip=True)(tensor)


def boxes_to_lps(boxes: np.ndarray, affine_ras: np.ndarray) -> list[tuple[tuple, tuple]]:
    """(N, 6) xyzxyz boxes in model voxels -> [(center_mm, size_mm)] in LPS world."""
    result = []
    for box in np.asarray(boxes, dtype=float).reshape(-1, 6):
        corners = np.array(list(itertools.product(*zip(box[:3], box[3:], strict=True))))
        world = corners @ affine_ras[:3, :3].T + affine_ras[:3, 3]
        world = world @ LPS_RAS
        low, high = world.min(axis=0), world.max(axis=0)
        result.append((tuple(((low + high) / 2).tolist()), tuple((high - low).tolist())))
    return result


def to_voxel_box(image: sitk.Image, center_mm, size_mm) -> Box3D | None:
    """World box -> voxel box of `image` (end exclusive), clipped. None if fully outside."""
    center, half = np.asarray(center_mm), np.asarray(size_mm) / 2
    corners = [
        image_world_to_voxel(image, center + half * np.array(sign))
        for sign in itertools.product((-1, 1), repeat=3)
    ]
    size = np.asarray(image.GetSize())
    start = np.floor(np.min(corners, axis=0) + 0.5).astype(int)
    end = np.ceil(np.max(corners, axis=0) + 0.5).astype(int)
    if np.any(start >= size) or np.any(end <= 0):
        return None
    start = np.clip(start, 0, size - 1)
    end = np.clip(end, start + 1, size)
    return Box3D(start=tuple(start.tolist()), end=tuple(end.tolist()))


def nodule_boxes(image: sitk.Image, boxes: list[RawBox], score_threshold: float) -> list[NoduleBox]:
    """Boxes to report: above the threshold, numbered by descending score."""
    result = []
    for box in sorted(boxes, key=lambda b: -b.score):
        voxels = to_voxel_box(image, box.center_mm, box.size_mm)
        if box.score < score_threshold or voxels is None:
            continue
        result.append(
            NoduleBox(
                id=len(result) + 1,
                box=voxels,
                detector_score=box.score,
                center_mm=box.center_mm,
                size_mm=box.size_mm,
            )
        )
    return result


class CornerAnchorGenerator(AnchorGeneratorWithAnchorShape):
    """Anchor centres at `index * stride`, the convention the bundle weights were trained with.

    MONAI 1.6 centres them at `index * stride + stride // 2`, which shifts every decoded box by
    half a stride (about a quarter of the box) towards higher indices. Whatever offset the installed
    MONAI adds is measured on the first grid point and removed.
    """

    def grid_anchors(self, grid_sizes, strides):
        result = []
        levels = zip(super().grid_anchors(grid_sizes, strides), self.cell_anchors, strict=True)
        for anchors, cells in levels:
            offset = anchors[0] - cells[0].to(anchors.device)  # first anchor sits at index 0
            result.append(anchors - offset)
        return result


def build_detector() -> RetinaNetDetector:
    anchors = CornerAnchorGenerator(
        feature_map_scales=[1, 2, 4], base_anchor_shapes=[[6, 8, 4], [8, 6, 5], [10, 10, 6]]
    )
    backbone = resnet.resnet50(
        spatial_dims=3, n_input_channels=1, conv1_t_stride=[2, 2, 1], conv1_t_size=[7, 7, 7]
    )
    extractor = resnet_fpn_feature_extractor(backbone, 3, False, [1, 2], None)
    network = RetinaNet(
        spatial_dims=3,
        num_classes=1,
        num_anchors=3,
        feature_extractor=extractor,
        size_divisible=[16, 16, 8],
        use_list_output=False,
    )
    detector = RetinaNetDetector(network=network, anchor_generator=anchors, spatial_dims=3)
    detector.set_target_keys(box_key="box", label_key="label")
    detector.set_box_selector_parameters(
        score_thresh=0.02, topk_candidates_per_level=1000, nms_thresh=0.22, detections_per_img=300
    )
    return detector


def _is_out_of_memory(error: RuntimeError) -> bool:
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error)


class RetinaNetModel:
    """Loaded weights. Raises FileNotFoundError if there are none: never a random network."""

    def __init__(self, models_dir: Path, device: str):
        path = weights_path(models_dir)
        if not path.is_file():
            raise FileNotFoundError("RetinaNet weights not found")
        self.info = model_info(file_sha256(path))
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.detector = build_detector()
        self.detector.network.load_state_dict(state.get("model", state))
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", 0)  # the memory functions need an index
        self.detector.network.to(self.device)
        self.detector.eval()
        self._fitting_patch: tuple | None = None  # smaller patch that fitted after running out

    def detect(self, image: sitk.Image, patch_size: tuple | None = None) -> Detection:
        """Boxes of one CT. `patch_size` fixes the window; by default the config value is tried
        first and smaller ones only if the GPU runs out of memory."""
        start = time.perf_counter()
        tensor = preprocess(image)
        affine = np.asarray(tensor.affine, dtype=float)
        data = tensor.as_tensor().float().to(self.device)
        patches = [CONFIG_PATCH, *FALLBACK_PATCHES]
        if patch_size:
            patches = [patch_size]
        elif self._fitting_patch:  # do not retry sizes that already failed
            patches = patches[patches.index(self._fitting_patch) :]
        for index, patch in enumerate(patches):
            try:
                output, peak = self._infer(data, patch)
                break
            except RuntimeError as error:
                if not _is_out_of_memory(error) or index == len(patches) - 1:
                    raise
                log.warning("Out of GPU memory with patch %s, trying a smaller one", patch)
                torch.cuda.empty_cache()
        if not patch_size and index:
            self._fitting_patch = patch
        scores = output["label_scores"].float().cpu().numpy()
        lps = boxes_to_lps(output["box"].float().cpu().numpy(), affine)
        boxes = [RawBox(c, s, float(p)) for (c, s), p in zip(lps, scores, strict=True)]
        boxes.sort(key=lambda b: -b.score)
        return Detection(boxes, tuple(patch), peak, time.perf_counter() - start)

    def _infer(self, data: torch.Tensor, patch: tuple) -> tuple[dict, float | None]:
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.empty_cache()
            # On Windows/WSL an over-full GPU silently spills into system RAM and crawls.
            # Capping at the free memory turns that into an out-of-memory error we can handle.
            free, total = torch.cuda.mem_get_info(self.device)
            torch.cuda.set_per_process_memory_fraction(free / total, self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        # sliding_window_inferer pads when the image is smaller than the window
        self.detector.set_sliding_window_inferer(
            roi_size=patch, overlap=0.25, sw_batch_size=1, mode="constant", device="cpu"
        )
        use_inferer = data[0].numel() >= int(np.prod(patch))  # as the bundle's inferer does
        try:
            with torch.inference_mode(), torch.autocast(self.device.type, enabled=cuda):
                output = self.detector([data], use_inferer=use_inferer)[0]
            peak = torch.cuda.max_memory_allocated(self.device) / 2**20 if cuda else None
        finally:
            if cuda:
                torch.cuda.set_per_process_memory_fraction(1.0, self.device)
        return output, peak
