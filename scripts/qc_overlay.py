"""Quality-control images: 3 slices per case through each nodule, with a circle at the annotation.

Default input is LUNA16 (annotations.csv: seriesuid, coordX, coordY, coordZ, diameter_mm in world
mm). If a lobe mask `<seriesuid>_lobes.nii.gz` exists in --lobes, it is drawn as a faint overlay
(the masks arrive with step W1-2; without them only the circles are drawn).

  uv run python scripts/qc_overlay.py --limit 5
  uv run python scripts/qc_overlay.py --series-dir ~/datasets/luna16/subset0 --out ~/datasets/qc
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from lungvfm.config import load_settings  # noqa: E402
from lungvfm.io.geometry import image_world_to_voxel, voxel_to_array_index  # noqa: E402
from lungvfm.io.nifti import read_image  # noqa: E402

LUNG_WINDOW = (-1350.0, 150.0)  # display only; the saved HU image is never clipped


def draw_case(image: sitk.Image, nodule: pd.Series, lobes: np.ndarray | None, out: Path) -> bool:
    """Save one PNG (axial, coronal, sagittal). Returns False if the nodule is outside the image."""
    index = image_world_to_voxel(image, (nodule.coordX, nodule.coordY, nodule.coordZ))
    z, y, x = voxel_to_array_index(index)
    array = sitk.GetArrayFromImage(image)
    if not (0 <= z < array.shape[0] and 0 <= y < array.shape[1] and 0 <= x < array.shape[2]):
        return False
    if lobes is not None and lobes.shape != array.shape:
        raise ValueError(f"Lobe mask shape {lobes.shape} differs from image {array.shape}.")
    sx, sy, sz = image.GetSpacing()
    radius = nodule.diameter_mm / 2
    # slice, horizontal axis spacing, vertical axis spacing, circle centre (h, v), aspect
    views = [
        ("axial", array[z], lobes[z] if lobes is not None else None, (x, y), (sx, sy)),
        ("coronal", array[:, y], lobes[:, y] if lobes is not None else None, (x, z), (sx, sz)),
        (
            "sagittal",
            array[:, :, x],
            lobes[:, :, x] if lobes is not None else None,
            (y, z),
            (sy, sz),
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, (name, plane, lobe, (h, v), (sh, sv)) in zip(axes, views, strict=True):
        ax.imshow(
            plane,
            cmap="gray",
            vmin=LUNG_WINDOW[0],
            vmax=LUNG_WINDOW[1],
            aspect=sv / sh,
            origin="upper" if name == "axial" else "lower",
        )
        if lobe is not None:
            ax.imshow(
                np.ma.masked_equal(lobe, 0),
                cmap="tab10",
                alpha=0.25,
                aspect=sv / sh,
                origin="upper" if name == "axial" else "lower",
            )
        # an ellipse in voxel units is a true circle in mm once the aspect ratio is applied
        ax.add_patch(
            Ellipse(
                (h, v), 2 * radius / sh, 2 * radius / sv, fill=False, color="yellow", linewidth=1.5
            )
        )
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(
        f"{nodule.seriesuid[-12:]}  d={nodule.diameter_mm:.1f} mm  voxel(x,y,z)=({x},{y},{z})"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> None:
    data = load_settings().data_dir
    parser = argparse.ArgumentParser()
    parser.add_argument("--series-dir", type=Path, default=data / "luna16" / "subset0")
    parser.add_argument("--annotations", type=Path, default=data / "luna16" / "annotations.csv")
    parser.add_argument("--lobes", type=Path, default=None, help="folder with <uid>_lobes.nii.gz")
    parser.add_argument("--out", type=Path, default=data / "qc")
    parser.add_argument("--limit", type=int, default=0, help="0 = all cases")
    args = parser.parse_args()

    annotations = pd.read_csv(args.annotations)
    done = skipped = 0
    for uid, nodules in annotations.groupby("seriesuid"):
        path = args.series_dir / f"{uid}.mhd"
        if not path.exists():
            continue  # annotations cover all 10 subsets; only subset0 is downloaded
        if args.limit and done >= args.limit:
            break
        image = read_image(path)
        lobes = None
        if args.lobes and (args.lobes / f"{uid}_lobes.nii.gz").exists():
            lobes = sitk.GetArrayFromImage(read_image(args.lobes / f"{uid}_lobes.nii.gz"))
        for i, nodule in enumerate(nodules.itertuples()):
            ok = draw_case(
                image, pd.Series(nodule._asdict()), lobes, args.out / f"{uid[-12:]}_n{i}.png"
            )
            skipped += not ok
        done += 1
    print(f"{done} cases drawn, {skipped} nodules outside the image -> {args.out}")


if __name__ == "__main__":
    main()
