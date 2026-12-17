"""Anonymization, case ids and readers, on small fake DICOM series made with numpy."""

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

from dicom_helpers import write_series
from lungvfm.io.anonymize import anonymize_dicom
from lungvfm.io.case_id import MissingSaltError, make_case_id
from lungvfm.io.readers import identify_case, read_case

SALT = "test-salt-not-secret"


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


def test_below_air_values_are_clamped_and_counted_in_nifti_and_mhd(tmp_path):
    array = np.full((4, 5, 6), -300, dtype=np.int16)
    array[0] = -2000  # LUNA16 style padding: 30 voxels
    array[1, 0, :3] = -3024  # 3 more
    image = sitk.GetImageFromArray(array)
    for name in ("x.nii.gz", "x.mhd"):
        sitk.WriteImage(image, str(tmp_path / name))
        case = read_case(tmp_path / name, SALT)
        out = sitk.GetArrayFromImage(case.image)
        assert case.clamped_voxels == 33 and out.min() == -1024
        assert (out == -300).sum() == 120 - 33  # everything else untouched
        assert not any("below" in w for w in case.warnings)


def test_dicom_below_air_values_are_clamped(tmp_path):
    # OSIC style: no PixelPaddingValue, outside-FOV voxels hold -2048 (slice value = k - 500)
    src = write_series(tmp_path / "s", n=32)
    for f in src.glob("*.dcm"):
        ds = pydicom.dcmread(f)
        pixels = np.frombuffer(ds.PixelData, dtype=np.int16).copy().reshape(8, 8)
        pixels[:2, :2] = -2048
        ds.PixelData = pixels.tobytes()
        ds.save_as(f)
    case = read_case(src, SALT)
    assert not case.pixel_padding_replaced and case.clamped_voxels == 32 * 4
    assert sitk.GetArrayFromImage(case.image).min() == -1024


def test_clean_image_reports_zero_clamped(tmp_path):
    assert read_case(write_series(tmp_path / "s", n=32), SALT).clamped_voxels == 0


def test_padding_replacement_is_not_counted_as_clamped(tmp_path):
    case = read_case(write_series(tmp_path / "s", n=32, padding=-2000), SALT)
    assert case.pixel_padding_replaced and case.clamped_voxels == 0


# ---- HU is converted exactly once (regression: OSIC case with HU 1000 too low) ----------------


def known_stored(k):
    """Unsigned stored values, like most scanners write them (HU = stored * slope + intercept)."""
    row = np.array([24, 174, 1064, 1124, 2000, 1024, 0, 4095])
    return np.tile(row, (8, 1)) + k  # slice k adds k to every voxel


@pytest.mark.parametrize(("slope", "intercept"), [(1, -1024), (2, -1024), (1, 0), (1, -1000)])
def test_dicom_hu_is_rescaled_exactly_once(tmp_path, slope, intercept):
    src = write_series(tmp_path / "s", n=32, stored=known_stored, slope=slope, intercept=intercept)
    case = read_case(src, SALT)
    got = sitk.GetArrayFromImage(case.image)  # (z, y, x)
    for k in range(32):
        expected = np.maximum((known_stored(k).astype(float) * slope + intercept), -1024)
        # the stored values below -1024 HU are clamped by design; everything else is exact
        assert np.array_equal(got[k], expected), f"slice {k}"
    if (slope, intercept) == (1, -1024):
        assert got[0, 0, :4].tolist() == [-1000, -850, 40, 100]  # air-ish, lung, soft tissue, ...


def test_anonymization_does_not_change_rescale_tags_or_values(tmp_path):
    src = write_series(tmp_path / "s", n=3, stored=known_stored, slope=1, intercept=-1024)
    anonymize_dicom(src, tmp_path / "a")
    for f in sorted((tmp_path / "a").glob("*.dcm")):
        ds = pydicom.dcmread(f)
        assert float(ds.RescaleSlope) == 1 and float(ds.RescaleIntercept) == -1024


def test_nifti_and_mhd_values_are_taken_as_hu_unchanged(tmp_path):
    array = np.array([[[-1000, -850, 40, 700]]], dtype=np.int16)
    for name in ("h.nii.gz", "h.mhd"):
        sitk.WriteImage(sitk.GetImageFromArray(array), str(tmp_path / name))
        got = sitk.GetArrayFromImage(read_case(tmp_path / name, SALT).image)
        assert got.tolist() == array.tolist()


# ---- slice spacing rules: tolerance on the 2x gap, stray end slice, duplicate positions -----


def test_gap_just_over_2x_is_accepted_but_5pct_over_is_not(tmp_path):
    ok = [float(k) for k in range(10)] + [k + 1.005 for k in range(10, 31)]  # one gap = 2.005x
    case = read_case(write_series(tmp_path / "a", n=31, z=ok), SALT)
    assert case.slice_irregular and not case.dropped_outlier_slice
    bad = [float(k) for k in range(10)] + [k + 1.05 for k in range(10, 31)]  # one gap = 2.05x
    with pytest.raises(ValueError, match=r"gap of 2\.[01]x"):
        read_case(write_series(tmp_path / "b", n=31, z=bad), SALT)


@pytest.mark.parametrize("where", ["first", "last"])
def test_one_stray_end_slice_is_dropped_and_flagged(tmp_path, where):
    regular = [float(k) for k in range(32)]
    z = [-30.0, *regular] if where == "first" else [*regular, 31.0 + 30.0]
    case = read_case(write_series(tmp_path / "s", n=33, z=z), SALT)
    assert case.dropped_outlier_slice and not case.slice_irregular
    assert case.image.GetSize()[2] == 32  # the stray slice is gone
    assert any("dropped_outlier_slice" in w for w in case.warnings)
    assert "dropped" in case.series_note


def test_stray_slice_plus_uneven_start_is_dropped_then_regridded(tmp_path):
    # shape of the real failing case: stray slice, then a 1.2x step, then regular steps
    z = [-30.0, 0.0, 1.2] + [1.2 + k for k in range(1, 31)]
    case = read_case(write_series(tmp_path / "s", n=len(z), z=z), SALT)
    assert case.dropped_outlier_slice and case.slice_irregular


def test_two_stray_slices_or_both_ends_are_rejected(tmp_path):
    two = [-60.0, -30.0] + [float(k) for k in range(32)]
    with pytest.raises(ValueError, match="gap of 30.0x"):
        read_case(write_series(tmp_path / "a", n=34, z=two), SALT)
    both = [-30.0] + [float(k) for k in range(32)] + [61.0]
    with pytest.raises(ValueError, match="gap of 30.0x"):
        read_case(write_series(tmp_path / "b", n=34, z=both), SALT)


def test_duplicate_positions_message_gives_the_reason(tmp_path):
    z = [float(k) // 2 for k in range(64)]  # every position twice
    with pytest.raises(ValueError, match=r"32 of 64 slices share a position"):
        read_case(write_series(tmp_path / "s", n=64, z=z), SALT)


def test_case_ids_differ_for_dotted_file_names(tmp_path):
    # LUNA16 names are UIDs: cutting at the first dot gave every case the same id
    names = ["1.3.6.1.4.1.111.mhd", "1.3.6.1.4.1.222.mhd", "scan.v1.nii.gz", "scan.v2.nii.gz"]
    assert len({identify_case(tmp_path / n, SALT) for n in names}) == len(names)
    same = identify_case(tmp_path / "1.3.6.MHD", SALT)
    assert same == identify_case(tmp_path / "1.3.6.mhd", SALT)  # suffix case does not matter
