"""Synthetic chest CT with known ground truth, for the end-to-end demo and tests."""

import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from lungvfm.io.nifti import array_to_image, read_image, write_image

SIZE_XYZ = (128, 128, 96)
SPACING_XYZ = (2.5, 2.5, 3.0)
AIR_HU, TISSUE_HU, LUNG_HU, NODULE_HU = -1000, 40, -850, 30
# Label values follow lungmask's lobe model
LOBE_NAMES = {1: "LUL", 2: "LLL", 3: "RUL", 4: "RML", 5: "RLL"}
# (diameter in mm, lobe, centre offset in mm from the body centre). Patient right is -x.
NODULES = [
    (6.0, "RUL", (-65.0, -10.0, 60.0)),
    (10.0, "RLL", (-70.0, 20.0, -60.0)),
    (14.0, "LUL", (65.0, 0.0, 35.0)),
]
TRUTH_FILE = "truth.json"
# Written into the NIfTI header ("descrip"), so it stays with the file wherever it is copied
SYNTHETIC_MARK = "lungvfm:synthetic=true"


def mark_synthetic(image: sitk.Image) -> None:
    image.SetMetaData("ITK_FileNotes", SYNTHETIC_MARK)


def is_synthetic_file(path: Path) -> bool:
    """True only if the file header carries the mark. Nothing is inferred from the voxels."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    keys = ("ITK_FileNotes", "descrip")
    return any(
        reader.HasMetaDataKey(k) and reader.GetMetaData(k).strip() == SYNTHETIC_MARK for k in keys
    )


def image_digest(image: sitk.Image) -> str:
    """Fingerprint of voxels and spacing, used to recognise a synthetic case."""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(sitk.GetArrayViewFromImage(image), np.int16).tobytes())
    digest.update(np.asarray(image.GetSpacing(), np.float32).round(4).tobytes())
    return digest.hexdigest()


def make_synthetic_ct(out_dir: Path, seed: int = 0) -> Path:
    """Write ct, lung, lobe and nodule NIfTI files plus truth.json. Returns the CT path."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = SIZE_XYZ
    sx, sy, sz = SPACING_XYZ
    # mm coordinates relative to the volume centre, arrays are (z, y, x)
    z = (np.arange(nz) - (nz - 1) / 2) * sz
    y = (np.arange(ny) - (ny - 1) / 2) * sy
    x = (np.arange(nx) - (nx - 1) / 2) * sx
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")

    ct = np.full(zz.shape, AIR_HU, dtype=np.float32)
    body = (xx / 140) ** 2 + (yy / 110) ** 2 <= 1
    ct[body] = TISSUE_HU

    lungs = np.zeros(zz.shape, dtype=np.uint8)
    lobes = np.zeros(zz.shape, dtype=np.uint8)
    for side, centre_x in (("right", -65.0), ("left", 65.0)):
        lung = ((xx - centre_x) / 48) ** 2 + (yy / 70) ** 2 + (zz / 115) ** 2 <= 1
        lungs[lung] = 1 if side == "right" else 2
        if side == "right":
            lobes[lung & (zz < -30)] = 5
            lobes[lung & (zz >= -30) & (zz < 25)] = 4
            lobes[lung & (zz >= 25)] = 3
        else:
            lobes[lung & (zz < 0)] = 2
            lobes[lung & (zz >= 0)] = 1
    ct[lungs > 0] = LUNG_HU

    nodules = np.zeros(zz.shape, dtype=np.uint8)
    nodule_truth = []
    for index, (diameter, lobe, offset) in enumerate(NODULES, start=1):
        cx, cy, cz = np.asarray(offset) + rng.uniform(-4, 4, size=3)
        sphere = (xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2 <= (diameter / 2) ** 2
        nodules[sphere] = index
        ct[sphere] = NODULE_HU
        nodule_truth.append(
            {"id": index, "offset_mm": [cx, cy, cz], "diameter_mm": diameter, "lobe": lobe}
        )

    ct += np.where(body, rng.normal(0, 10, ct.shape), 0)
    ct_image = sitk.GetImageFromArray(np.rint(ct).astype(np.int16))
    ct_image.SetSpacing(SPACING_XYZ)
    origin = (float(x[0]), float(y[0]), float(z[0]))
    ct_image.SetOrigin(origin)
    mark_synthetic(ct_image)

    out_dir.mkdir(parents=True, exist_ok=True)
    ct_path = out_dir / "ct.nii.gz"
    write_image(ct_image, ct_path)
    for name, array in (("lungs", lungs), ("lobes", lobes), ("nodules", nodules)):
        write_image(array_to_image(array, ct_image), out_dir / f"{name}.nii.gz")

    for nodule in nodule_truth:
        # The volume is centred on the world origin, so offsets are world coordinates
        nodule["center_world_mm"] = [round(float(v), 3) for v in nodule.pop("offset_mm")]
    truth = {
        "synthetic": True,
        "seed": seed,
        "ct_sha256": image_digest(read_image(ct_path)),
        "nodules": nodule_truth,
        "has_fibrosis": False,
    }
    (out_dir / TRUTH_FILE).write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return ct_path


def find_truth(image: sitk.Image, search_dir: Path) -> Path | None:
    """Return the synthetic case directory whose CT matches the image, else None."""
    digest = image_digest(image)
    for truth_path in sorted(search_dir.glob(f"**/{TRUTH_FILE}")):
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        if truth.get("synthetic") and truth.get("ct_sha256") == digest:
            return truth_path.parent
    return None
