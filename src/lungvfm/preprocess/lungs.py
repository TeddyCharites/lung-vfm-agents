"""Lung and five-lobe masks with lungmask (R231 for lungs, LTRCLobes for lobes).

R231 is used for the lung mask because it was trained on diseased lungs as well; lobes come from
LTRCLobes with R231 as fill model. If lobes cannot be produced they stay "unknown" and nothing is
guessed. lungmask labels: R231 1 = right, 2 = left; LTRCLobes 1 LUL, 2 LLL, 3 RUL, 4 RML, 5 RLL.
"""

import importlib.metadata
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk

from lungvfm.schemas import KnownLobe, ModelInfo, StepStatus

log = logging.getLogger(__name__)

LOBE_LABELS: dict[int, KnownLobe] = {1: "LUL", 2: "LLL", 3: "RUL", 4: "RML", 5: "RLL"}


class ModelLoadError(RuntimeError):
    """Weights could not be loaded (for example no download possible)."""


@dataclass
class LungOutput:
    status: StepStatus
    model: ModelInfo | None = None
    lung_mask: sitk.Image | None = None
    lobe_mask: sitk.Image | None = None
    lung_volume_ml: float | None = None
    lobe_volumes_ml: dict[KnownLobe, float] = field(default_factory=dict)
    device: str | None = None
    runtime_s: float | None = None
    peak_vram_mb: float | None = None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def lobes_status(self) -> str:
        return "ok" if self.lobe_mask is not None else "unknown"


# factory(model_name, fill_model, force_cpu) -> object with .apply(sitk.Image) -> ndarray (z, y, x)
InfererFactory = Callable[[str, str | None, bool], object]


def _lungmask_factory(name: str, fill: str | None, force_cpu: bool):
    from lungmask import LMInferer

    try:
        return LMInferer(modelname=name, fillmodel=fill, force_cpu=force_cpu, tqdm_disable=True)
    except Exception as exc:  # noqa: BLE001  download or checkpoint problems
        raise ModelLoadError(f"lungmask {name}: {exc}") from exc


def lungmask_version() -> str:
    return importlib.metadata.version("lungmask")


def _is_cuda_failure(exc: BaseException) -> bool:
    import torch

    return isinstance(exc, torch.cuda.OutOfMemoryError) or "cuda" in str(exc).lower()


def _apply(factory, name, fill, image, device: str, out: LungOutput) -> np.ndarray:
    """Run one lungmask model; on a CUDA error fall back once to CPU and record it."""
    import torch

    try:
        return factory(name, fill, device == "cpu").apply(image)
    except ModelLoadError:
        raise
    except Exception as exc:  # noqa: BLE001
        if device == "cpu" or not _is_cuda_failure(exc):
            raise
        log.warning(
            "lungmask %s failed on %s (%s); retrying on CPU", name, device, type(exc).__name__
        )
        out.warnings.append(f"lungmask {name}: CUDA error, fell back to CPU")
        out.device = "cpu"
        torch.cuda.empty_cache()
        return factory(name, fill, True).apply(image)


def _to_image(array: np.ndarray, reference: sitk.Image) -> sitk.Image:
    mask = sitk.GetImageFromArray(array.astype(np.uint8))
    mask.CopyInformation(reference)
    return mask


def segment_lungs(
    image: sitk.Image,
    device: str = "cpu",
    *,
    factory: InfererFactory = _lungmask_factory,
) -> LungOutput:
    """Lung mask (0/1) and lobe mask (0..5, see LOBE_LABELS) on the image grid.

    `device` is the already resolved DEVICE ("cpu", "cuda" or "cuda:N"). The device that was
    really used (CPU after a CUDA error) is returned in `LungOutput.device`.
    """
    import torch

    out = LungOutput(status="error", device=device)
    start = time.perf_counter()
    use_cuda = device != "cpu" and torch.cuda.is_available()
    if device != "cpu" and not use_cuda:
        out.device = "cpu"
        out.warnings.append("DEVICE asks for CUDA but none is available; using CPU")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    run_device = out.device
    try:
        lungs = _apply(factory, "R231", None, image, run_device, out)
    except ModelLoadError as exc:
        out.status, out.error = "model_unavailable", str(exc)
        return out
    except Exception as exc:  # noqa: BLE001
        out.error = f"R231: {type(exc).__name__}: {exc}"
        return out
    out.status = "ok"
    out.model = ModelInfo(name="lungmask R231 + LTRCLobes", version=lungmask_version())
    out.lung_mask = _to_image(lungs > 0, image)
    if use_cuda:
        torch.cuda.empty_cache()  # free R231 before the lobe model (8 GB limit)

    try:
        lobes = _apply(factory, "LTRCLobes", "R231", image, out.device, out)
        out.lobe_mask = _to_image(lobes, image)
    except Exception as exc:  # noqa: BLE001  lobes stay "unknown", lungs are kept
        out.warnings.append(f"lobes unknown: {type(exc).__name__}")
        log.warning("LTRCLobes failed: %s", exc)

    voxel_ml = float(np.prod(image.GetSpacing())) / 1000.0
    out.lung_volume_ml = round(_count(out.lung_mask) * voxel_ml, 1)
    if out.lobe_mask is not None:
        labels = sitk.GetArrayViewFromImage(out.lobe_mask)
        for label, lobe in LOBE_LABELS.items():
            volume = round(float((labels == label).sum()) * voxel_ml, 1)
            out.lobe_volumes_ml[lobe] = volume
            if volume == 0:
                out.warnings.append(f"lobe {lobe} is empty")
    out.runtime_s = round(time.perf_counter() - start, 2)
    if use_cuda and out.device != "cpu":
        out.peak_vram_mb = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        torch.cuda.empty_cache()
    return out


def _count(mask: sitk.Image) -> int:
    return int((sitk.GetArrayViewFromImage(mask) > 0).sum())
