"""DICOM de-identification (basic profile of DICOM PS3.15, Annex E, plus UID replacement).

Only `anonymize_files` / `anonymize_dicom` may lead to `anonymized=True`; nothing else sets it.
This is a research-grade basic profile, not a certified tool: it cannot see text burned into the
pixels (a warning is raised when BurnedInAnnotation says so).
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid

log = logging.getLogger(__name__)

# Identifying elements that are blanked (kept but empty, so Type 1/2 elements stay valid).
BLANKED_KEYWORDS = frozenset((
    "PatientName", "PatientID", "PatientBirthDate", "PatientBirthTime", "PatientSex",
    "PatientAge", "PatientAddress", "PatientTelephoneNumbers", "PatientMotherBirthName",
    "OtherPatientIDs", "OtherPatientNames", "PatientBirthName", "PatientInsurancePlanCodeSequence",
    "InstitutionName", "InstitutionAddress", "InstitutionalDepartmentName",
    "ReferringPhysicianName", "PerformingPhysicianName", "PhysiciansOfRecord",
    "NameOfPhysiciansReadingStudy", "RequestingPhysician", "OperatorsName",
    "AccessionNumber", "StudyID", "StationName", "DeviceSerialNumber",
    "StudyDescription", "SeriesDescription", "ImageComments", "PatientComments",
    "AdditionalPatientHistory", "MedicalRecordLocator", "RequestAttributesSequence",
))  # fmt: skip
# UIDs replaced by new ones, consistently within one call.
UID_KEYWORDS = frozenset((
    "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID",
    "MediaStorageSOPInstanceUID", "ReferencedSOPInstanceUID",
))  # fmt: skip
DATE_TIME_VRS = ("DA", "DT", "TM")


@dataclass
class AnonymizeReport:
    files: int = 0
    blanked_elements: int = 0
    removed_dates: int = 0
    removed_private: int = 0
    uids_replaced: int = 0
    warnings: list[str] = field(default_factory=list)


class _UidMap(dict):
    """old UID -> new UID; the same old UID always gets the same new one."""

    def __missing__(self, old: str) -> str:
        self[old] = generate_uid()
        return self[old]


def _clean(ds: Dataset, uids: _UidMap, report: AnonymizeReport) -> None:
    """Walk the dataset, including nested sequences."""
    for elem in list(ds):
        if elem.tag.is_private:
            del ds[elem.tag]
            report.removed_private += 1
        elif elem.keyword in BLANKED_KEYWORDS:
            if elem.VR == "SQ":
                del ds[elem.tag]
            else:
                elem.value = None
            report.blanked_elements += 1
        elif elem.VR == "SQ":
            for item in elem.value:
                _clean(item, uids, report)
        elif elem.keyword in UID_KEYWORDS and elem.value:
            elem.value = uids[str(elem.value)]
            report.uids_replaced += 1
        elif elem.VR in DATE_TIME_VRS:
            elem.value = None
            report.removed_dates += 1


def anonymize_files(files: Sequence[Path], dst_dir: Path) -> AnonymizeReport:
    """Anonymize DICOM files into `dst_dir` under neutral names (000001.dcm, ...).

    Original file names are not kept: they often contain the patient name or ID. The given order
    is kept (callers pass slices sorted by position). Geometry and pixel tags are untouched.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    uids = _UidMap()
    report = AnonymizeReport()
    burned_in = False
    for number, path in enumerate(files, start=1):
        ds = pydicom.dcmread(path)
        burned_in |= str(ds.get("BurnedInAnnotation", "")).upper() == "YES"
        _clean(ds, uids, report)
        _clean(ds.file_meta, uids, report)  # MediaStorageSOPInstanceUID must match SOPInstanceUID
        ds.PatientIdentityRemoved = "YES"
        ds.DeidentificationMethod = "lungvfm basic profile (DICOM PS3.15 Annex E subset)"
        ds.save_as(dst_dir / f"{number:06d}.dcm")
        report.files += 1
    if burned_in:
        report.warnings.append(
            "BurnedInAnnotation=YES: text may be burned into the pixels; check images by eye."
        )
    log.info("anonymized %d files (%d UIDs replaced)", report.files, report.uids_replaced)
    return report


def anonymize_dicom(src_dir: Path, dst_dir: Path) -> AnonymizeReport:
    """Anonymize every DICOM file under `src_dir` (sorted by path) into `dst_dir`."""
    files = sorted(p for p in src_dir.rglob("*") if p.is_file() and is_dicom(p))
    if not files:
        raise FileNotFoundError("No DICOM files found to anonymize.")
    return anonymize_files(files, dst_dir)


def is_dicom(path: Path) -> bool:
    try:
        pydicom.dcmread(path, stop_before_pixels=True)
    except Exception:  # noqa: BLE001  any parse failure means "not DICOM"
        return False
    return True
