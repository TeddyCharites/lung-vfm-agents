"""Batch preprocessing: read -> anonymize (DICOM) -> HU image at original spacing -> lung masks.

    python -m lungvfm.preprocess.run --input <dir|file> --output <dir> [--limit N]

Per case the output folder `<output>/<case_id>/` holds image.nii.gz, lung_mask.nii.gz,
lobe_mask.nii.gz (only if lobes worked) and meta.json (a PreprocessResult). Finished cases
(meta.json with status ok) are skipped; failures are logged to `<output>/errors.jsonl` and the
run goes on. Paths, UIDs and third-party error text are never written to the log.
"""

import argparse
import json
import logging
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import SimpleITK as sitk

from lungvfm.config import Settings, load_settings
from lungvfm.io.anonymize import is_dicom
from lungvfm.io.case_id import MissingSaltError, make_case_id
from lungvfm.io.readers import MHD_SUFFIXES, NIFTI_SUFFIXES, identify_case, read_case
from lungvfm.preprocess.lungs import DEFAULT_LOBE_TIMEOUT_S, LungOutput, segment_lungs
from lungvfm.preprocess.qc import check_hu
from lungvfm.safelog import SafeError, describe_error, redact, setup_safe_logging
from lungvfm.schemas import PreprocessResult

log = logging.getLogger("lungvfm.preprocess")
CASE_FILE_SUFFIXES = MHD_SUFFIXES + NIFTI_SUFFIXES


def discover_cases(root: Path) -> Iterator[Path]:
    """Yield case inputs in a stable order: .mhd/.mha/.nii(.gz) files and DICOM folders."""
    root = Path(root)
    if root.is_file():
        if root.name.lower().endswith(CASE_FILE_SUFFIXES):
            yield root
        return
    files = sorted(p for p in root.iterdir() if p.is_file())
    # Any DICOM file makes the folder one case (the first file may be a note or a DICOMDIR)
    others = (p for p in files if not p.name.lower().endswith(CASE_FILE_SUFFIXES + (".raw",)))
    if any(is_dicom(p) for p in others):
        yield root
        return
    for child in sorted(root.iterdir()):
        yield from discover_cases(child)


def is_finished(case_dir: Path) -> bool:
    """Only a case whose image, lungs and lobes all worked is skipped on the next run."""
    try:
        meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
        return all(meta.get(k) == "ok" for k in ("status", "lung_status", "lobes_status"))
    except (OSError, ValueError):
        return False


def process_case(
    source: Path,
    output: Path,
    settings: Settings,
    segment: Callable[..., LungOutput] = segment_lungs,
    lobe_timeout_s: float | None = DEFAULT_LOBE_TIMEOUT_S,
) -> PreprocessResult:
    """Process one case; the folder appears under its case_id only when complete."""
    loaded = read_case(source, settings.case_id_salt)
    final = output / loaded.case_id
    tmp = output / f".{loaded.case_id}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        sitk.WriteImage(loaded.image, str(tmp / "image.nii.gz"), useCompression=True)
        lungs = segment(loaded.image, settings.device, lobe_timeout_s=lobe_timeout_s)
        fields: dict = {}
        if lungs.status == "ok":
            sitk.WriteImage(lungs.lung_mask, str(tmp / "lung_mask.nii.gz"), useCompression=True)
            fields |= {
                "lung_mask_path": str(final / "lung_mask.nii.gz"),
                "lung_volume_ml": lungs.lung_volume_ml,
            }
            fields["lobes_status"] = lungs.lobes_status  # ok, unknown or timeout
            if lungs.lobe_mask is not None:
                sitk.WriteImage(lungs.lobe_mask, str(tmp / "lobe_mask.nii.gz"), useCompression=True)
                fields |= {
                    "lobe_mask_path": str(final / "lobe_mask.nii.gz"),
                    "lobe_volumes_ml": lungs.lobe_volumes_ml,
                    "lobe_fill": lungs.lobe_fill,
                    "lobe_filled_percent": lungs.lobe_filled_percent,
                }
        # recorded even when no lobe mask is kept
        fields |= {
            "lung_model": lungs.model,
            "lobes_outside_lung_fraction": lungs.lobes_outside_lung_fraction,
            "lobe_lung_mismatch": lungs.lobe_lung_mismatch,
        }
        hu = check_hu(loaded.image, lungs.lung_mask, loaded.clamped_fov_fraction)
        for reason in hu.reasons:
            log.warning("%s: %s", loaded.case_id, reason)
        result = PreprocessResult(
            case_id=loaded.case_id,
            status="ok",
            source_format=loaded.source_format,
            anonymized=loaded.anonymized,
            series_note=loaded.series_note,
            spacing_mm=loaded.image.GetSpacing(),
            size_voxels=loaded.image.GetSize(),
            pixel_padding_replaced=loaded.pixel_padding_replaced,
            slice_irregular=loaded.slice_irregular,
            dropped_outlier_slice=loaded.dropped_outlier_slice,
            clamped_voxels=loaded.clamped_voxels,
            clamped_fov_fraction=loaded.clamped_fov_fraction,
            lung_median_hu=hu.lung_median_hu,
            hu_suspect=hu.suspect,
            image_path=str(final / "image.nii.gz"),
            lung_status=lungs.status,
            device=lungs.device,
            runtime_s=lungs.runtime_s,
            peak_vram_mb=lungs.peak_vram_mb,
            warnings=loaded.warnings
            + lungs.warnings
            + ([lungs.error] if lungs.error else [])
            + hu.reasons,
            **fields,
        )
        (tmp / "meta.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        shutil.rmtree(final, ignore_errors=True)
        tmp.rename(final)
        return result
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _load_errors(path: Path) -> dict[str, str]:
    """Current failures, one per case. Old "#n" entries (listing position) are dropped."""
    if not path.exists():
        return {}
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {i["case"]: i["error"] for i in items if not i["case"].startswith("#")}


def _save_errors(path: Path, errors: dict[str, str]) -> None:
    if not errors:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_suffix(".tmp")
    lines = [json.dumps({"case": c, "error": e}) + "\n" for c, e in sorted(errors.items())]
    tmp.write_text("".join(lines), encoding="utf-8")
    tmp.replace(path)


def run(
    input_path: Path,
    output: Path,
    settings: Settings,
    limit: int | None = None,
    segment: Callable[..., LungOutput] = segment_lungs,
    lobe_timeout_s: float | None = DEFAULT_LOBE_TIMEOUT_S,
) -> dict[str, int]:
    """Process every new case. errors.jsonl holds the cases that are failing now, once each."""
    if not Path(input_path).exists():
        raise SafeError("--input does not exist")
    sources = list(discover_cases(input_path))
    if not sources:
        raise SafeError("no DICOM folder, .mhd, .mha, .nii or .nii.gz case found in --input")
    output.mkdir(parents=True, exist_ok=True)
    errors = _load_errors(output / "errors.jsonl")
    counts = {"done": 0, "skipped": 0, "failed": 0}
    for source in sources:
        if limit is not None and counts["done"] + counts["failed"] >= limit:
            break
        case_id = None
        try:
            case_id = identify_case(source, settings.case_id_salt)
            if is_finished(output / case_id):
                counts["skipped"] += 1
                errors.pop(case_id, None)
            else:
                start = time.perf_counter()
                result = process_case(source, output, settings, segment, lobe_timeout_s)
                counts["done"] += 1
                errors.pop(case_id, None)
                log.info(
                    "%s ok in %.1fs (lungs: %s, lobes: %s)", result.case_id,
                    time.perf_counter() - start, result.lung_status, result.lobes_status,
                )  # fmt: skip
            errors.pop(_input_key(source, settings), None)
        except MissingSaltError:
            raise  # nothing can run without a salt; do not log it once per case
        except Exception as exc:  # noqa: BLE001  one bad case must not stop the batch
            counts["failed"] += 1
            key = case_id or _input_key(source, settings)
            errors[key] = describe_error(exc)
            log.error("%s failed: %s", key, errors[key])
        _save_errors(output / "errors.jsonl", errors)
    return counts


def _input_key(source: Path, settings: Settings) -> str:
    """Stable, non-identifying key for an input that fails before it has a case_id."""
    return make_case_id(str(source.resolve()), settings.case_id_salt).replace("case-", "input-")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="process at most N new cases")
    parser.add_argument(
        "--lobe-timeout", type=float, default=DEFAULT_LOBE_TIMEOUT_S, metavar="SECONDS",
        help="kill the lobe step after this long; the lung mask is kept (default 300)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    setup_safe_logging()
    sitk.ProcessObject.SetGlobalWarningDisplay(False)  # ITK writes straight to stderr
    try:
        settings = load_settings()
    except ValueError as exc:  # configuration, not patient data
        print(redact(str(exc)), file=sys.stderr)
        return 2
    try:
        counts = run(
            args.input, args.output, settings, args.limit, lobe_timeout_s=args.lobe_timeout
        )
    except MissingSaltError as exc:
        print(exc, file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001  no traceback: it would quote paths
        print(describe_error(exc), file=sys.stderr)
        return 2
    print(json.dumps(counts))
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
