"""Fake DICOM series for tests."""

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2"


def write_series(
    folder, n=32, *, thickness=1.0, padding=None, modality="CT", image_type=None,
    patient="DOE^JANE", study_uid=None, z=None, stored=None, slope=1, intercept=0,
):  # fmt: skip
    """n slices of 8x8 pixels; slice k has value k - 500. Files carry identifying tags.

    `stored(k)` (optional) gives the raw unsigned 8x8 array of slice k; with `slope` and `intercept`
    the HU are stored * slope + intercept, as in real CT files.
    """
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
        ds.HighBit, ds.PixelRepresentation = 15, 0 if stored else 1
        ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
        if stored:
            pixels = np.asarray(stored(k), dtype=np.uint16)
        else:
            pixels = np.full((8, 8), (z[k] / thickness if z else k) - 500, dtype=np.int16)
        if padding is not None:
            ds.PixelPaddingValue = padding
            pixels[:, :2] = padding
        ds.PixelData = pixels.tobytes()
        ds.save_as(folder / f"{patient}_{k}.dcm")
    return folder
