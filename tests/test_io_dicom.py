"""Anonymization, case ids and readers, on small fake DICOM series made with numpy."""

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from lungvfm.io.anonymize import anonymize_dicom
from lungvfm.io.case_id import MissingSaltError, make_case_id
from lungvfm.io.readers import read_case

SALT = "test-salt-not-secret"
CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2"


def write_series(folder, n=32, *, thickness=1.0, padding=None, modality="CT", image_type=None,
                 patient="DOE^JANE", study_uid=None, z=None):  # fmt: skip
    """n slices of 8x8 pixels; slice k has value k - 500. Files carry identifying tags."""
    folder.mkdir(parents=True, exist_ok=True)
    study_uid, series_uid = study_uid or generate_uid(), generate_uid()
    for k in range(n):
        meta = FileMetaDataset()
        sop_uid = generate_uid()
        meta.MediaStorageSOPClassUID = CT_STORAGE
        meta.MediaStorageSOPInstanceUID = sop_uid
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(
            str(folder / f"{patient}_{k}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128
        )
        ds.SOPClassUID, ds.SOPInstanceUID = CT_STORAGE, sop_uid
        ds.StudyInstanceUID, ds.SeriesInstanceUID = study_uid, series_uid
        ds.FrameOfReferenceUID = "1.2.3.4"
        ds.Modality = modality
        ds.ImageType = image_type or ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.PatientName, ds.PatientID, ds.PatientBirthDate = patient, "MRN123", "19700101"
        ds.InstitutionName, ds.AccessionNumber = "Hospital X", "ACC9"
        ds.ReferringPhysicianName = "DR^WHO"
        ds.StudyDate = ds.AcquisitionDate = "20240101"
        ds.StudyTime = "101010"
        ds.add_new(0x00090010, "LO", "PRIVATE")
        ds.add_new(0x00091001, "LO", "secret")
        ds.ImagePositionPatient = [-10.0, -20.0, z[k] if z else k * thickness]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [0.7, 0.8]
        ds.SliceThickness = thickness
        ds.Rows = ds.Columns = 8
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit, ds.PixelRepresentation = 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = 1, 0
        pixels = np.full((8, 8), (z[k] / thickness if z else k) - 500, dtype=np.int16)
        if padding is not None:
            ds.PixelPaddingValue = padding
            pixels[:, :2] = padding
        ds.PixelData = pixels.tobytes()
        ds.save_as(folder / f"{patient}_{k}.dcm")
    return folder


def test_anonymize_removes_identifiers_and_replaces_uids(tmp_path):
    src = write_series(tmp_path / "src", n=3)
    before = [pydicom.dcmread(f) for f in sorted(src.glob("*.dcm"))]
    report = anonymize_dicom(src, tmp_path / "out")
    after = [pydicom.dcmread(f) for f in sorted((tmp_path / "out").glob("*.dcm"))]

    assert report.files == 3 and report.uids_replaced > 0 and report.removed_private == 6
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "000001.dcm",
        "000002.dcm",
        "000003.dcm",
    ]
    for ds in after:
        assert not ds.PatientName and not ds.PatientID and not ds.PatientBirthDate
        assert not ds.InstitutionName and not ds.AccessionNumber and not ds.ReferringPhysicianName
        assert not ds.StudyDate and not ds.AcquisitionDate and not ds.StudyTime
        assert 0x00091001 not in ds and ds.PatientIdentityRemoved == "YES"
        assert ds.file_meta.MediaStorageSOPInstanceUID == ds.SOPInstanceUID
        assert list(ds.PixelSpacing) == [0.7, 0.8]  # geometry kept
    # UIDs changed ...
    for old, new in zip(before, after, strict=True):
        for name in (
            "StudyInstanceUID",
            "SeriesInstanceUID",
            "SOPInstanceUID",
            "FrameOfReferenceUID",
        ):
            assert getattr(new, name) != getattr(old, name)
    # ... and stay consistent inside the series, with one SOP UID per slice
    assert len({ds.StudyInstanceUID for ds in after}) == 1
    assert len({ds.SeriesInstanceUID for ds in after}) == 1
    assert len({ds.SOPInstanceUID for ds in after}) == 3


def test_anonymize_warns_on_burned_in_annotation(tmp_path):
    src = write_series(tmp_path / "src", n=1)
    f = next(src.glob("*.dcm"))
    ds = pydicom.dcmread(f)
    ds.BurnedInAnnotation = "YES"
    ds.save_as(f)
    assert "BurnedInAnnotation" in anonymize_dicom(src, tmp_path / "o").warnings[0]


def test_case_id_needs_salt_with_instructions():
    with pytest.raises(MissingSaltError, match="secrets.token_hex"):
        make_case_id("uid", "")
    with pytest.raises(MissingSaltError):
        make_case_id("uid", None)


def test_case_id_is_stable_and_salted():
    a = make_case_id("uid", SALT)
    assert a == make_case_id("uid", SALT) and a.startswith("case-") and len(a) == 17
    assert a != make_case_id("uid", "another-salt") and a != make_case_id("uid2", SALT)


def test_read_dicom_end_to_end(tmp_path):
    src = write_series(tmp_path / "scan", n=32, thickness=1.5)
    case = read_case(src, SALT)
    assert case.anonymized is True and case.source_format == "dicom"
    assert case.image.GetSize() == (8, 8, 32)
    assert case.image.GetSpacing() == pytest.approx((0.8, 0.7, 1.5))  # x = column spacing
    array = sitk.GetArrayFromImage(case.image)
    assert array[0, 0, 0] == -500 and array[31, 0, 0] == -469  # raw HU, slice order kept
    assert "DOE" not in case.case_id and case.case_id.startswith("case-")
    assert "1 series found" in case.series_note
    assert not case.warnings  # 1.5 mm is under the 2.5 mm limit


def test_read_dicom_requires_salt_before_work(tmp_path):
    src = write_series(tmp_path / "scan", n=32)
    with pytest.raises(MissingSaltError, match="CASE_ID_SALT"):
        read_case(src, "")


def test_series_selection_logs_reasons(tmp_path):
    root = tmp_path / "study"
    write_series(root / "a", n=40, study_uid="1.9.9")
    write_series(root / "b", n=32, study_uid="1.9.9")  # usable but smaller
    write_series(root / "scout", n=3)  # too few slices
    write_series(root / "loc", n=40, image_type=["DERIVED", "LOCALIZER"])
    write_series(root / "mr", n=40, modality="MR")
    case = read_case(root, SALT)
    assert case.image.GetSize()[2] == 40
    for text in (
        "5 series found",
        "1 localizer",
        "1 not CT",
        "fewer than 30 slices",
        "1 other usable",
    ):
        assert text in case.series_note


def test_pixel_padding_becomes_air(tmp_path):
    case = read_case(write_series(tmp_path / "s", n=32, padding=-2000), SALT)
    array = sitk.GetArrayFromImage(case.image)
    assert case.pixel_padding_replaced and (array[:, :, :2] == -1024).all()
    assert (array == -2000).sum() == 0 and (array == -1024).sum() == 32 * 8 * 2
    assert not any("below -1024" in w for w in case.warnings)


def test_thick_slices_warn(tmp_path):
    case = read_case(write_series(tmp_path / "s", n=32, thickness=5.0), SALT)
    assert any("5.00 mm > 2.5" in w for w in case.warnings)


def test_tiny_z_jitter_is_read_as_regular(tmp_path):
    z = [k + 0.002 * (-1) ** k for k in range(32)]  # steps differ by < 1%
    case = read_case(write_series(tmp_path / "s", n=32, z=z), SALT)
    assert not case.slice_irregular and case.image.GetSize()[2] == 32
    assert not any("slice_irregular" in w for w in case.warnings)


def test_one_missing_slice_is_regridded(tmp_path):
    z = [float(k) for k in range(32) if k != 10]  # largest gap = 2x the median step
    case = read_case(write_series(tmp_path / "s", n=31, z=z), SALT)
    assert case.slice_irregular and any("slice_irregular" in w for w in case.warnings)
    assert case.image.GetSize()[2] == 32 and case.image.GetSpacing()[2] == pytest.approx(1.0)
    array = sitk.GetArrayFromImage(case.image)
    assert array[10, 0, 0] == -490  # the missing slice is interpolated: (-491 + -489) / 2
    assert array[9, 0, 0] == -491 and array[11, 0, 0] == -489  # real slices untouched


def test_large_gap_is_rejected(tmp_path):
    z = [float(k) for k in range(32) if k not in (10, 11)]  # gap = 3x the median step
    with pytest.raises(ValueError, match="gap of 3.0x"):
        read_case(write_series(tmp_path / "s", n=30, z=z), SALT)


def test_duplicate_slice_position_is_rejected(tmp_path):
    z = [float(k) for k in range(31)] + [30.0]
    with pytest.raises(ValueError, match="Duplicate"):
        read_case(write_series(tmp_path / "s", n=32, z=z), SALT)


def test_nifti_and_mhd_are_not_applicable(tmp_path):
    image = sitk.GetImageFromArray(np.full((4, 5, 6), -300, dtype=np.int16))
    image.SetSpacing((0.5, 0.6, 3.0))
    for name, fmt in (("a.nii.gz", "nifti"), ("b.mhd", "mhd")):
        sitk.WriteImage(image, str(tmp_path / name))
        case = read_case(tmp_path / name, SALT)
        assert case.anonymized == "not_applicable" and case.source_format == fmt
        assert case.image.GetSize() == (6, 5, 4)
        assert any("3.00 mm" in w for w in case.warnings)


def test_below_air_values_are_warned_not_changed(tmp_path):
    image = sitk.GetImageFromArray(np.full((4, 5, 6), -2000, dtype=np.int16))
    sitk.WriteImage(image, str(tmp_path / "x.nii.gz"))
    case = read_case(tmp_path / "x.nii.gz", SALT)
    assert sitk.GetArrayFromImage(case.image).min() == -2000
    assert any("120 voxels below -1024" in w for w in case.warnings)
