"""Lung and five-lobe masks with lungmask (R231 for lungs, LTRCLobes for lobes).

R231 is used for the lung mask because it was trained on diseased lungs as well; lobes come from
LTRCLobes with R231 as fill model. If lobes cannot be produced they stay "unknown" and nothing is
guessed. lungmask labels: R231 1 = right, 2 = left; LTRCLobes 1 LUL, 2 LLL, 3 RUL, 4 RML, 5 RLL.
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


def lungmask_lobes(
    image: sitk.Image,
    device: str,
    out: "LungOutput",
    factory: InfererFactory = _lungmask_factory,
) -> np.ndarray:
    """LTRCLobes with R231 as fill model (the slow "fusion" step on CPU)."""
    return _apply(factory, "LTRCLobes", "R231", image, device, out)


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
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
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
            raise RuntimeError(result["error"])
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
        out.error = f"R231: {type(exc).__name__}: {exc}"
        return out
    out.status = "ok"
    out.model = ModelInfo(name="lungmask R231 + LTRCLobes", version=lungmask_version())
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
        out.lobe_mask = _to_image(lobes, image)
    except LobeTimeoutError as exc:
        out.lobes_timed_out = True
        out.warnings.append(f"lobes timeout: {exc}; lung mask kept, lobes unknown")
        log.warning("%s", out.warnings[-1])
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
        peaks = [torch.cuda.max_memory_allocated() / 2**20, out.child_peak_vram_mb or 0.0]
        out.peak_vram_mb = round(max(peaks), 1)
        torch.cuda.empty_cache()
    return out


def _count(mask: sitk.Image) -> int:
    return int((sitk.GetArrayViewFromImage(mask) > 0).sum())
