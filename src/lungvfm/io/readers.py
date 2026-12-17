"""Read DICOM series, .mhd/.raw and NIfTI into one SimpleITK image convention.

Every reader returns an image in LPS orientation, original spacing, HU values that are not
clipped. DICOM input is anonymized before pixels are read (see `anonymize.py`), so no identifying
tag reaches the rest of the pipeline.
"""

import logging
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from pydantic import SecretStr

from lungvfm.io.anonymize import anonymize_files, is_dicom
from lungvfm.io.case_id import make_case_id
from lungvfm.safelog import SafeError
from lungvfm.schemas import SourceFormat

log = logging.getLogger(__name__)

AIR_HU = -1024
REGULAR_TOLERANCE = 0.01  # steps within 1% of the median count as evenly spaced
MAX_GAP_RATIO = 2.0  # re-grid only if the largest gap is at most 2x the median step (+1%)
OUTLIER_GAP_RATIO = (
    5.0  # an end slice farther than 5x the median step from its neighbour is dropped
)
MIN_SLICES = 30  # fewer slices than this is a scout/localizer or a partial series, not a chest CT
MAX_SLICE_MM = 2.5  # thicker slices blur small nodules; warn only
MHD_SUFFIXES = (".mhd", ".mha")
NIFTI_SUFFIXES = (".nii", ".nii.gz")


@dataclass
class LoadedCase:
    image: sitk.Image  # LPS, original spacing, HU
    case_id: str
    source_format: SourceFormat
    anonymized: bool | str  # True only if anonymize_files ran; "not_applicable" for MHD/NIfTI
    series_note: str | None = None
    pixel_padding_replaced: bool = False
    slice_irregular: bool = False  # slices were re-gridded to an even z step
    dropped_outlier_slice: bool = False  # one stray first/last slice was left out
    clamped_voxels: int = 0  # voxels below -1024 HU raised to -1024 (outside-FOV padding)
    clamped_fov_fraction: float = 0.0  # share of clamped voxels inside the inscribed ellipse
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Series:
    files: list[Path]  # sorted by position along the slice normal
    positions: list[float]
    header: pydicom.Dataset  # first slice, without pixels


def read_case(
    path: Path,
    case_id_salt: SecretStr | str | None,
    *,
    min_slices: int = MIN_SLICES,
    max_slice_mm: float = MAX_SLICE_MM,
) -> LoadedCase:
    """Read one case. The salt is checked first so a missing salt fails before any work."""
    path = Path(path)
    make_case_id("", case_id_salt)  # fail on a missing salt before any file is touched
    if path.is_dir():
        case = _read_dicom_dir(path, case_id_salt, min_slices)
    elif path.name.lower().endswith(MHD_SUFFIXES + NIFTI_SUFFIXES):
        fmt: SourceFormat = "mhd" if path.name.lower().endswith(MHD_SUFFIXES) else "nifti"
        case = LoadedCase(
            image=sitk.ReadImage(str(path)),
            case_id=make_case_id(_file_key(path), case_id_salt),
            source_format=fmt,
            anonymized="not_applicable",
        )
    else:
        raise SafeError(
            "Unsupported input: use a DICOM folder or an .mhd, .mha, .nii or .nii.gz file."
        )

    case.image = sitk.DICOMOrient(case.image, "LPS")
    spacing = case.image.GetSpacing()
    if spacing[2] > max_slice_mm:
        case.warnings.append(
            f"slice spacing {spacing[2]:.2f} mm > {max_slice_mm} mm: small nodules may be missed"
        )
    case.image, case.clamped_voxels, case.clamped_fov_fraction = clamp_below_air(case.image)
    for message in case.warnings:
        log.warning("%s: %s", case.case_id, message)
    return case


def _scan_series(root: Path) -> dict[tuple[str, str], list[tuple[Path, pydicom.Dataset]]]:
    groups: dict[tuple[str, str], list[tuple[Path, pydicom.Dataset]]] = defaultdict(list)
    for file in sorted(p for p in root.rglob("*") if p.is_file()):
        if not is_dicom(file):
            continue
        ds = pydicom.dcmread(file, stop_before_pixels=True)
        if "SeriesInstanceUID" in ds and "ImagePositionPatient" in ds:
            groups[(str(ds.StudyInstanceUID), str(ds.SeriesInstanceUID))].append((file, ds))
    return groups


def _order_slices(items: list[tuple[Path, pydicom.Dataset]]) -> _Series:
    iop = np.array(items[0][1].ImageOrientationPatient, dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    keyed = sorted(
        ((float(np.dot(normal, np.array(ds.ImagePositionPatient, dtype=float))), f, ds)
         for f, ds in items),
        key=lambda t: t[0],
    )  # fmt: skip
    return _Series([f for _, f, _ in keyed], [p for p, _, _ in keyed], keyed[0][2])


def _select_series(root: Path, min_slices: int) -> tuple[tuple[str, str], _Series, str]:
    """Pick the chest CT series in a folder. Returns (study UID, series UID), slices, and a note."""
    groups = _scan_series(root)
    if not groups:
        raise SafeError("No DICOM series with slice positions found.")

    candidates: dict[tuple[str, str], _Series] = {}
    rejected: dict[str, int] = defaultdict(int)
    for key, items in groups.items():
        header = items[0][1]
        image_type = [str(v).upper() for v in header.get("ImageType", [])]
        if str(header.get("Modality", "")) != "CT":
            rejected["not CT"] += 1
        elif "LOCALIZER" in image_type:
            rejected["localizer"] += 1
        elif len(items) < min_slices:
            rejected[f"fewer than {min_slices} slices"] += 1
        else:
            candidates[key] = _order_slices(items)
    if not candidates:
        raise SafeError(f"No usable CT series ({len(groups)} found; rejected: {dict(rejected)}).")

    def sort_key(item):  # most slices first; on a tie, the smaller median slice step
        series = item[1]
        return (-len(series.files), float(np.median(np.diff(series.positions))))

    key, series = min(candidates.items(), key=sort_key)
    note = (
        f"{len(groups)} series found; chose the CT series with the most slices "
        f"({len(series.files)}; ties go to the thinner step)."
    )
    if rejected:
        note += " Rejected: " + ", ".join(f"{n} {why}" for why, n in rejected.items()) + "."
    if len(candidates) > 1:
        note += f" {len(candidates) - 1} other usable CT series were not used."

    return key, series, note


def identify_case(path: Path, salt: SecretStr | str | None, min_slices: int = MIN_SLICES) -> str:
    """The case_id `read_case` would give, without reading pixels (used to skip finished cases)."""
    path = Path(path)
    if path.is_dir():
        key, _, _ = _select_series(path, min_slices)
        return make_case_id("|".join(key), salt)
    return make_case_id(_file_key(path), salt)


def _file_key(path: Path) -> str:
    name = path.name
    fmt = "mhd" if name.lower().endswith(MHD_SUFFIXES) else "nifti"
    # Strip only the image suffix: LUNA16 names are UIDs full of dots ("1.3.6.1...mhd")
    suffix = next(s for s in MHD_SUFFIXES + NIFTI_SUFFIXES if name.lower().endswith(s))
    return f"{fmt}|{name[: -len(suffix)]}"


def _check_slice_spacing(series: _Series) -> tuple[_Series, bool]:
    """Validate z spacing. Returns (series, dropped_outlier_slice) or raises ValueError.

    - positions repeated: rejected (two images per position; we cannot tell which one to keep);
    - exactly one end slice farther than 5x the median step from its neighbour: that slice is
      dropped (a stray image sharing the series UID);
    - largest remaining gap above 2x the median step (+1% tolerance): rejected, slices are missing.
    """
    positions = np.asarray(series.positions)
    steps = np.diff(positions)
    if steps.min() <= 0:
        repeated = len(positions) - len(np.unique(positions))
        raise SafeError(
            f"Duplicate slice positions in the series ({repeated} of {len(positions)} slices share "
            "a position with another slice; probably two images per position)."
        )
    dropped = False
    median_step = float(np.median(steps))
    first_far = steps[0] > OUTLIER_GAP_RATIO * median_step
    last_far = steps[-1] > OUTLIER_GAP_RATIO * median_step
    if first_far != last_far:  # exactly one end is an outlier
        keep = slice(1, None) if first_far else slice(None, -1)
        series = _Series(series.files[keep], series.positions[keep], series.header)
        steps = np.diff(series.positions)
        median_step = float(np.median(steps))
        dropped = True
    regular = bool(np.ptp(steps) <= REGULAR_TOLERANCE * median_step)
    limit = MAX_GAP_RATIO * (1 + REGULAR_TOLERANCE) * median_step
    if not regular and steps.max() > limit:
        raise SafeError(
            f"Series has a gap of {steps.max() / median_step:.1f}x the median slice step "
            f"(limit {MAX_GAP_RATIO}x + 1%): slices are missing."
        )
    return series, dropped


def _read_dicom_dir(root: Path, salt: SecretStr | str | None, min_slices: int) -> LoadedCase:
    key, series, note = _select_series(root, min_slices)
    case_id = make_case_id("|".join(key), salt)  # from the ORIGINAL UIDs, before they are replaced
    log.info("%s: %s", case_id, note)

    series, dropped = _check_slice_spacing(series)
    regular = bool(
        np.ptp(np.diff(series.positions))
        <= REGULAR_TOLERANCE * np.median(np.diff(series.positions))
    )
    if dropped:
        note += " One stray end slice was dropped (dropped_outlier_slice)."
    with tempfile.TemporaryDirectory(prefix="lungvfm-anon-") as tmp:
        report = anonymize_files(series.files, Path(tmp))  # only now may anonymized be True
        files = sorted(Path(tmp).glob("*.dcm"))
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames([str(f) for f in files])
        image = reader.Execute()
        header = pydicom.dcmread(files[0], stop_before_pixels=True)
    image, replaced = _replace_pixel_padding(image, header)
    warnings = list(report.warnings)
    if dropped:
        warnings.append("dropped_outlier_slice: one stray end slice left out of the series")
    if not regular:
        image = _regrid_z(image, series.positions)
        warnings.append("slice_irregular: slices re-gridded to an even z step (linear)")
    return LoadedCase(
        image=image,
        case_id=case_id,
        source_format="dicom",
        anonymized=True,
        series_note=note,
        pixel_padding_replaced=replaced,
        slice_irregular=not regular,
        dropped_outlier_slice=dropped,
        warnings=warnings,
    )


def _replace_pixel_padding(image: sitk.Image, header: pydicom.Dataset) -> tuple[sitk.Image, bool]:
    """Set voxels equal to PixelPaddingValue (outside the scanner FOV) to air, -1024 HU."""
    if "PixelPaddingValue" not in header:
        return image, False
    slope = float(header.get("RescaleSlope", 1.0))
    intercept = float(header.get("RescaleIntercept", 0.0))
    low = high = float(header.PixelPaddingValue) * slope + intercept
    if "PixelPaddingRangeLimit" in header:
        other = float(header.PixelPaddingRangeLimit) * slope + intercept
        low, high = min(low, other), max(low, other)
    array = sitk.GetArrayFromImage(image)
    mask = (array >= low - 1e-3) & (array <= high + 1e-3)
    if not mask.any():
        return image, False
    array[mask] = AIR_HU
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out, True


def _regrid_z(image: sitk.Image, positions: list[float]) -> sitk.Image:
    """Linear interpolation along z onto an even grid at the median step.

    Positions are distances along the slice normal (mm), taken from ImagePositionPatient. The
    stored image is built from the slices as read; only the z axis changes, in-plane is untouched.
    """
    pos = np.asarray(positions, dtype=float)
    step = float(np.median(np.diff(pos)))
    count = int(round((pos[-1] - pos[0]) / step)) + 1
    grid = pos[0] + step * np.arange(count)
    array = sitk.GetArrayFromImage(image)
    upper = np.clip(np.searchsorted(pos, grid), 1, len(pos) - 1)
    lower = upper - 1
    weight = np.clip((grid - pos[lower]) / (pos[upper] - pos[lower]), 0.0, 1.0)[:, None, None]
    out = array[lower].astype(np.float32) * (1 - weight) + array[upper].astype(np.float32) * weight
    if np.issubdtype(array.dtype, np.integer):
        out = np.rint(out)
    result = sitk.GetImageFromArray(out.astype(array.dtype))
    result.SetOrigin(image.GetOrigin())
    result.SetDirection(image.GetDirection())
    result.SetSpacing((*image.GetSpacing()[:2], step))
    return result


def clamp_below_air(image: sitk.Image) -> tuple[sitk.Image, int, float]:
    """Raise every value below -1024 HU to -1024. Returns (image, clamped count, FOV fraction).

    Scanners fill the area outside the field of view with -2000, -2048 or -3024. Real tissue and
    air never go below -1024, so those voxels carry no information, but they would distort
    resampling and intensity statistics. The count goes into meta.json so it stays visible.

    The FOV fraction is the share of clamped voxels inside the ellipse inscribed in each axial
    slice. FOV padding sits in the slice corners, so a healthy scan gives ~0 there; a scan whose
    whole HU scale is shifted (calibration error) gives a large value. See `preprocess.qc`.
    """
    array = sitk.GetArrayFromImage(image)
    below = array < AIR_HU
    count = int(below.sum())
    if count == 0:
        return image, 0, 0.0
    _, ny, nx = array.shape
    yy, xx = np.ogrid[:ny, :nx]
    ellipse = (((yy + 0.5) / ny - 0.5) ** 2 + ((xx + 0.5) / nx - 0.5) ** 2) <= 0.25
    inside = int(below[:, ellipse].sum())
    fraction = inside / (array.shape[0] * int(ellipse.sum()))
    array[below] = AIR_HU
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out, count, round(fraction, 4)
