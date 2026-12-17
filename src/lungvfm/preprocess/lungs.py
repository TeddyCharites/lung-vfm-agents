"""Lung and five-lobe masks with lungmask (R231 for lungs, LTRCLobes for lobes).

R231 is used for the lung mask because it was trained on diseased lungs as well. Lobes come from
raw LTRCLobes output (no lungmask post-processing, no fusion), which is then clipped to the R231
mask, reduced to the largest component per lobe, and completed by nearest-label fill. If lobes
cannot be produced they stay "unknown" and nothing is guessed.
lungmask labels: R231 1 = right, 2 = left; LTRCLobes 1 LUL, 2 LLL, 3 RUL, 4 RML, 5 RLL.
"""

import importlib.metadata
import json
import logging
import multiprocessing
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from lungvfm.safelog import SafeError, describe_error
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

    lobes_timed_out: bool = False
    lobe_fill: str | None = None  # "nearest" when unlabelled lung voxels were filled
    lobe_filled_percent: float | None = None  # filled voxels as % of the R231 lung mask
    lobes_outside_lung_fraction: float | None = None  # raw lobe labels outside the R231 mask
    lobe_lung_mismatch: bool = False  # lobe mask suspect (see LOBES_OUTSIDE_LUNG_MAX)
    child_peak_vram_mb: float | None = None

    @property
    def lobes_status(self) -> str:
        if self.lobe_mask is not None:
            return "ok"
        return "timeout" if self.lobes_timed_out else "unknown"


# factory(model_name, fill_model, force_cpu) -> object with .apply(sitk.Image) -> ndarray (z, y, x)
InfererFactory = Callable[[str, str | None, bool], object]
# runner(image, device, out) -> lobe label array (z, y, x); may append to out.warnings/out.device
LobeRunner = Callable[[sitk.Image, str, "LungOutput"], np.ndarray]
DEFAULT_LOBE_TIMEOUT_S = 300.0
# More than this share of the lobe-labelled voxels outside the R231 lung mask means the LOBE mask is
# suspect: seen once, where LTRCLobes put "RLL" on the table mattress and lost the real lobe.
LOBES_OUTSIDE_LUNG_MAX = 0.05
# A smaller lung mask means segmentation failed (or the HU scale is wrong), not a small patient.
# Design choice: the smallest real mask on 28 OSIC cases was 1871 mL, the failed one 0.8 mL.
MIN_LUNG_VOLUME_ML = 500.0


def _lungmask_factory(name: str, fill: str | None, force_cpu: bool):
    from lungmask import LMInferer

    try:
        return LMInferer(
            modelname=name,
            fillmodel=fill,
            force_cpu=force_cpu,
            tqdm_disable=True,
            # LTRCLobes stays raw: lungmask keeps one component per label over the whole image
            # and once kept "RLL" on the table mattress. We clean them inside the lung mask.
            volume_postprocessing=name != "LTRCLobes",
        )
    except Exception as exc:  # noqa: BLE001  download or checkpoint problems
        raise ModelLoadError(f"lungmask {name}: {describe_error(exc)}") from exc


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


def lungmask_lobes(
    image: sitk.Image,
    device: str,
    out: "LungOutput",
    factory: InfererFactory = _lungmask_factory,
) -> np.ndarray:
    """Raw LTRCLobes labels: no post-processing and no R231 fusion.

    The fusion step took 8 minutes on a 320-slice fibrotic CT (single-threaded, quadratic in the
    number of small components); `segment_lungs` cleans and fills the raw labels itself.
    """
    return _apply(factory, "LTRCLobes", None, image, device, out)


def keep_largest_in_lung(lobes: np.ndarray, lung: np.ndarray) -> np.ndarray:
    """Clip lobe labels to the lung mask, then keep the largest connected component of each lobe.

    The order matters: clipping first means that a blob outside the lungs (table, mattress, bowel
    gas) can never win the "largest component" contest against the real lobe.
    """
    from scipy import ndimage

    clipped = np.where(lung, lobes, 0).astype(np.uint8)
    kept = np.zeros_like(clipped)
    for label in LOBE_LABELS:
        components, count = ndimage.label(clipped == label)
        if count:
            largest = int(np.argmax(np.bincount(components.ravel())[1:])) + 1
            kept[components == largest] = label
    return kept


def fill_unlabelled_nearest(lobes: np.ndarray, lung: np.ndarray) -> tuple[np.ndarray, int]:
    """Give every lung voxel without a lobe label the label of its nearest labelled voxel.

    Returns (filled lobe array, number of voxels filled). Only lung voxels are ever filled; the
    search runs inside the bounding box of the lung mask.
    """
    from scipy import ndimage

    out = lobes.astype(np.uint8, copy=True)
    if not lung.any():
        return out, 0
    zs, ys, xs = (np.flatnonzero(lung.any(axis=a)) for a in ((1, 2), (0, 2), (0, 1)))
    box = (slice(zs[0], zs[-1] + 1), slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
    sub, sub_lung = out[box], lung[box]
    todo = sub_lung & (sub == 0)
    count = int(todo.sum())
    if count and (sub > 0).any():
        _, (iz, iy, ix) = ndimage.distance_transform_edt(sub == 0, return_indices=True)
        sub[todo] = sub[iz, iy, ix][todo]
        return out, count
    return out, 0


class LobeTimeoutError(TimeoutError):
    """The lobe step did not finish in time and its process was killed."""


def _lobe_worker(runner: LobeRunner, workdir: str, device: str) -> None:
    """Child process: load the image, run `runner`, write lobes.npy and result.json."""
    work = Path(workdir)
    try:
        meta = json.loads((work / "geometry.json").read_text())
        image = sitk.GetImageFromArray(np.load(work / "image.npy"))
        image.SetOrigin(meta["origin"])
        image.SetSpacing(meta["spacing"])
        image.SetDirection(meta["direction"])
        out = LungOutput(status="ok", device=device)
        peak = None
        if device != "cpu":
            import torch

            torch.cuda.reset_peak_memory_stats()
        lobes = runner(image, device, out)
        if device != "cpu" and out.device != "cpu":
            import torch

            peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        np.save(work / "lobes.npy", np.asarray(lobes, dtype=np.uint8))
        result = {"ok": True, "device": out.device, "peak_vram_mb": peak, "warnings": out.warnings}
    except Exception as exc:  # noqa: BLE001  reported to the parent, which keeps the lungs
        result = {"ok": False, "error": describe_error(exc)}
    (work / "result.json").write_text(json.dumps(result))


def run_lobes_isolated(
    runner: LobeRunner, image: sitk.Image, device: str, timeout_s: float, out: "LungOutput"
) -> np.ndarray:
    """Run the lobe step in a child process so a hang can be killed (raises LobeTimeoutError).

    "spawn" (not fork) because the parent already holds a CUDA context. The image goes through
    temporary files; the child's CUDA peak and device are copied back into `out`.
    """
    with tempfile.TemporaryDirectory(prefix="lungvfm-lobes-") as tmp:
        work = Path(tmp)
        np.save(work / "image.npy", sitk.GetArrayFromImage(image))
        geometry = {
            "origin": image.GetOrigin(),
            "spacing": image.GetSpacing(),
            "direction": image.GetDirection(),
        }
        (work / "geometry.json").write_text(json.dumps(geometry))
        process = multiprocessing.get_context("spawn").Process(
            target=_lobe_worker, args=(runner, tmp, device), daemon=True
        )
        process.start()
        process.join(timeout_s)
        if process.is_alive():
            process.terminate()
            process.join(10)
            if process.is_alive():
                process.kill()
                process.join()
            raise LobeTimeoutError(f"lobe step exceeded {timeout_s:g} s")
        if not (work / "result.json").exists():
            raise RuntimeError(f"lobe process died (exit code {process.exitcode})")
        result = json.loads((work / "result.json").read_text())
        if not result["ok"]:
            raise SafeError(result["error"])  # already described in the child
        out.device = result["device"]
        out.warnings.extend(result["warnings"])
        if result["peak_vram_mb"] is not None:
            out.child_peak_vram_mb = result["peak_vram_mb"]
        return np.load(work / "lobes.npy")


def segment_lungs(
    image: sitk.Image,
    device: str = "cpu",
    *,
    factory: InfererFactory = _lungmask_factory,
    lobe_timeout_s: float | None = DEFAULT_LOBE_TIMEOUT_S,
    lobe_runner: LobeRunner = lungmask_lobes,
) -> LungOutput:
    """Lung mask (0/1) and lobe mask (0..5, see LOBE_LABELS) on the image grid.

    `device` is the already resolved DEVICE ("cpu", "cuda" or "cuda:N"). The device that was
    really used (CPU after a CUDA error) is returned in `LungOutput.device`.

    The lobe step runs in a child process and is killed after `lobe_timeout_s` (the fusion step
    once hung for more than 10 minutes on CPU). On timeout the R231 lung mask is kept, the lobes
    are "unknown" and `lobes_status` is "timeout". `lobe_timeout_s=None` runs it in-process (used
    by tests with a fake `factory`); a custom `lobe_runner` must be a module-level function.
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
        out.error = f"R231: {describe_error(exc)}"
        return out
    out.status = "ok"
    out.model = ModelInfo(name="lungmask R231 + LTRCLobes", version=lungmask_version())
    voxel_ml = float(np.prod(image.GetSpacing())) / 1000.0
    lung_ml = float((lungs > 0).sum()) * voxel_ml
    if lung_ml < MIN_LUNG_VOLUME_ML:
        out.status = "error"
        out.error = (
            f"lung mask is {lung_ml:.1f} mL, below the {MIN_LUNG_VOLUME_ML:.0f} mL minimum "
            "(segmentation failed or wrong HU scale)"
        )
        log.warning("%s", out.error)
        out.runtime_s = round(time.perf_counter() - start, 2)
        if use_cuda:
            torch.cuda.empty_cache()
        return out
    out.lung_mask = _to_image(lungs > 0, image)
    if use_cuda:
        torch.cuda.empty_cache()  # free R231 before the lobe model (8 GB limit)

    try:
        if lobe_timeout_s is None:
            runner = lobe_runner
            if runner is lungmask_lobes:
                runner = lambda img, dev, o: lungmask_lobes(img, dev, o, factory)  # noqa: E731
            lobes = runner(image, out.device, out)
        else:
            lobes = run_lobes_isolated(lobe_runner, image, out.device, lobe_timeout_s, out)
        lung_voxels = sitk.GetArrayViewFromImage(out.lung_mask) > 0
        labelled = lobes > 0
        if labelled.any():
            out.lobes_outside_lung_fraction = round(
                float((labelled & ~lung_voxels).sum() / labelled.sum()), 4
            )
            if out.lobes_outside_lung_fraction > LOBES_OUTSIDE_LUNG_MAX:
                out.lobe_lung_mismatch = True
                out.warnings.append(
                    f"lobe_lung_mismatch: {out.lobes_outside_lung_fraction:.0%} of lobe-labelled "
                    "voxels lie outside the R231 lung mask (lobe mask is suspect)"
                )
                log.warning("%s", out.warnings[-1])
        lobes = keep_largest_in_lung(lobes, lung_voxels)
        lobes, filled = fill_unlabelled_nearest(lobes, lung_voxels)
        out.lobe_fill = "nearest"
        out.lobe_filled_percent = round(100.0 * filled / max(int(lung_voxels.sum()), 1), 2)
        out.lobe_mask = _to_image(lobes, image)
    except LobeTimeoutError as exc:
        out.lobes_timed_out = True
        out.warnings.append(f"lobes timeout: {exc}; lung mask kept, lobes unknown")
        log.warning("%s", out.warnings[-1])
    except Exception as exc:  # noqa: BLE001  lobes stay "unknown", lungs are kept
        out.warnings.append(f"lobes unknown: {describe_error(exc)}")
        log.warning("%s", out.warnings[-1])

    out.lung_volume_ml = round(lung_ml, 1)
    if out.lobe_mask is not None:
        labels = sitk.GetArrayViewFromImage(out.lobe_mask)
        counts = {lobe: int((labels == label).sum()) for label, lobe in LOBE_LABELS.items()}
        empty = [lobe for lobe, count in counts.items() if count == 0]
        if empty:  # an incomplete lobe mask is not reported as a result
            out.lobe_mask, out.lobe_fill, out.lobe_filled_percent = None, None, None
            out.warnings.append(f"lobes unknown: empty lobe(s) {', '.join(empty)}")
            log.warning("%s", out.warnings[-1])
        else:
            out.lobe_volumes_ml = {n: round(c * voxel_ml, 1) for n, c in counts.items()}
    out.runtime_s = round(time.perf_counter() - start, 2)
    if use_cuda and out.device != "cpu":
        peaks = [torch.cuda.max_memory_allocated() / 2**20, out.child_peak_vram_mb or 0.0]
        out.peak_vram_mb = round(max(peaks), 1)
        torch.cuda.empty_cache()
    return out
