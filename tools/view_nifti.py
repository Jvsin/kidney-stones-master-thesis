"""Interactive viewer for a NIfTI volume and selected mask label."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.widgets import RadioButtons, Slider


ROOT = Path(__file__).resolve().parents[1]


def resolve_pair(image: Path, mask: Path | None) -> tuple[Path, Path]:
    if image.name.endswith("_mask.nii.gz"):
        inferred_mask = image
        image_stem = image.name[: -len("_mask.nii.gz")]
        image = next(
            (
                candidate
                for candidate in (
                    image.with_name(f"{image_stem}_image.nii.gz"),
                    image.with_name(f"{image_stem}_img.nii.gz"),
                )
                if candidate.exists()
            ),
            image.with_name(f"{image_stem}_image.nii.gz"),
        )
    elif image.name.endswith("_image.nii.gz"):
        inferred_mask = image.with_name(image.name.replace("_image.nii.gz", "_mask.nii.gz"))
    elif image.name.endswith("_img.nii.gz"):
        inferred_mask = image.with_name(image.name.replace("_img.nii.gz", "_mask.nii.gz"))
    elif mask is not None:
        inferred_mask = mask
    else:
        raise ValueError("Cannot infer the paired image/mask from filenames; provide --mask")

    selected_mask = mask or inferred_mask
    if not image.is_file():
        raise ValueError(f"Image file does not exist: {image}")
    if not selected_mask.is_file():
        raise ValueError(f"Mask file does not exist: {selected_mask}")
    return image, selected_mask


def load_volumes(
    image_path: Path, mask_path: Path
) -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray, tuple[str | None, ...]]:
    image_nifti = nib.load(str(image_path))
    mask_nifti = nib.load(str(mask_path))
    image = np.asarray(image_nifti.dataobj, dtype=np.float32)
    mask = np.asarray(mask_nifti.dataobj)
    if image.shape != mask.shape:
        raise ValueError(f"Image and mask shapes differ: {image.shape} != {mask.shape}")
    if not np.allclose(image_nifti.affine, mask_nifti.affine):
        raise ValueError("Image and mask affine matrices differ")

    # An empty mask is allowed (e.g. a manual ICZMP ROI without kidney mask):
    # the viewer then shows the image only.
    labels = [int(value) for value in np.unique(mask) if value != 0]
    return (
        image,
        mask,
        labels,
        np.asarray(image_nifti.header.get_zooms()[:3], dtype=float),
        nib.aff2axcodes(image_nifti.affine),
    )


def initial_window(image: np.ndarray) -> tuple[float, float]:
    finite = image[np.isfinite(image)]
    if not finite.size:
        raise ValueError("Image contains no finite voxels")
    low, high = np.percentile(finite, (1, 99))
    if low == high:
        high = low + 1
    return float((low + high) / 2), float(high - low)


def extract_views(
    image: np.ndarray, mask: np.ndarray, indices: tuple[int, int, int], label: int | None
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Slices through ``indices``; ``label=None`` gives empty overlays."""
    x, y, z = indices
    images = [image[x, :, :].T, image[:, y, :].T, image[:, :, z].T]
    if label is None:
        return images, [np.zeros(view.shape, dtype=bool) for view in images]
    masks = [mask[x, :, :].T == label, mask[:, y, :].T == label, mask[:, :, z].T == label]
    return images, masks


def show_viewer(
    image_path: Path, mask_path: Path, selected_label: int | None = None
) -> None:
    image, mask, labels, spacing, orientation = load_volumes(image_path, mask_path)
    if selected_label is None:
        selected_label = (1 if 1 in labels else labels[0]) if labels else None
    elif selected_label not in labels:
        raise ValueError(f"Mask label {selected_label} is not present; available labels: {labels}")

    indices = [image.shape[0] // 2, image.shape[1] // 2, image.shape[2] // 2]
    level, window = initial_window(image)
    figure, axes = plt.subplots(1, 3, figsize=(16, 7))
    figure.subplots_adjust(left=0.05, right=0.97, top=0.88, bottom=0.23, wspace=0.08)
    titles = ("Sagittal X", "Coronal Y", "Axial Z")
    image_artists = []
    mask_artists = []
    current_label = selected_label

    def limits() -> tuple[float, float]:
        return level_slider.val - window_slider.val / 2, level_slider.val + window_slider.val / 2

    images, masks = extract_views(image, mask, tuple(indices), current_label)
    extents = [
        (0, image.shape[1] * spacing[1], 0, image.shape[2] * spacing[2]),
        (0, image.shape[0] * spacing[0], 0, image.shape[2] * spacing[2]),
        (0, image.shape[0] * spacing[0], 0, image.shape[1] * spacing[1]),
    ]
    for axis_index, (axis, title, image_slice, mask_slice) in enumerate(
        zip(axes, titles, images, masks)
    ):
        image_artist = axis.imshow(
            image_slice,
            cmap="gray",
            origin="lower",
            extent=extents[axis_index],
            aspect="equal",
        )
        mask_artist = axis.imshow(
            np.ma.masked_where(~mask_slice, np.ones_like(image_slice)),
            cmap="Reds" if current_label == 1 else "Blues",
            vmin=0,
            vmax=1,
            alpha=0.55,
            origin="lower",
            extent=extents[axis_index],
            aspect="equal",
        )
        axis.set_title(f"{title}: {indices[axis_index]}")
        axis.axis("off")
        image_artists.append(image_artist)
        mask_artists.append(mask_artist)

    slider_axes = [
        figure.add_axes([0.08, 0.14, 0.72, 0.025]),
        figure.add_axes([0.08, 0.095, 0.72, 0.025]),
        figure.add_axes([0.08, 0.05, 0.72, 0.025]),
    ]
    sliders = [
        Slider(slider_axes[0], "X", 0, image.shape[0] - 1, valinit=indices[0], valstep=1),
        Slider(slider_axes[1], "Y", 0, image.shape[1] - 1, valinit=indices[1], valstep=1),
        Slider(slider_axes[2], "Z", 0, image.shape[2] - 1, valinit=indices[2], valstep=1),
    ]
    low, high = float(np.nanmin(image)), float(np.nanmax(image))
    value_range = max(high - low, 1.0)
    level_axis = figure.add_axes([0.86, 0.14, 0.1, 0.025])
    window_axis = figure.add_axes([0.86, 0.095, 0.1, 0.025])
    level_slider = Slider(level_axis, "Level", low, high, valinit=level)
    window_slider = Slider(window_axis, "Window", value_range / 100, value_range, valinit=window)

    def refresh(_event=None) -> None:
        images, masks = extract_views(image, mask, tuple(int(slider.val) for slider in sliders), current_label)
        vmin, vmax = limits()
        for axis_index, (axis, image_artist, mask_artist, image_slice, mask_slice) in enumerate(
            zip(axes, image_artists, mask_artists, images, masks)
        ):
            image_artist.set_data(image_slice)
            image_artist.set_clim(vmin, vmax)
            mask_artist.set_data(np.ma.masked_where(~mask_slice, np.ones_like(image_slice)))
            mask_artist.set_cmap("Reds" if current_label == 1 else "Blues")
            axis.set_title(f"{titles[axis_index]}: {int(sliders[axis_index].val)}")
        figure.canvas.draw_idle()

    for slider in sliders + [level_slider, window_slider]:
        slider.on_changed(refresh)
    refresh()

    radio_axis = figure.add_axes([0.86, 0.35, 0.1, 0.18])
    label_names = [f"{label} - {'stone' if label == 1 else 'kidney' if label == 2 else 'other'}" for label in labels]
    radio = RadioButtons(
        radio_axis,
        label_names or ["none (empty mask)"],
        active=labels.index(current_label) if labels else 0,
    )
    radio_axis.set_title("Mask")

    def select_label(label_text: str) -> None:
        nonlocal current_label
        current_label = int(label_text.split()[0]) if labels else None
        refresh()

    radio.on_clicked(select_label)

    def on_scroll(event) -> None:
        axis_index = next(
            (index for index, axis in enumerate(axes) if event.inaxes == axis), None
        )
        if axis_index is None:
            return
        step = 1 if event.button == "up" else -1
        sliders[axis_index].set_val(
            np.clip(sliders[axis_index].val + step, 0, image.shape[axis_index] - 1)
        )

    figure.canvas.mpl_connect("scroll_event", on_scroll)
    figure.suptitle(
        f"{image_path.name} | {mask_path.name}\n"
        f"Orientation: {''.join(code or '?' for code in orientation)} | spacing: "
        f"{spacing[0]:.2f} x {spacing[1]:.2f} x {spacing[2]:.2f} mm\n"
        "Mouse wheel: adjacent slice | Mask: 1 stone / 2 kidney"
    )
    plt.show()


def resolve_debug_pair(
    directory: Path, patient: str | None, side: str | None
) -> tuple[Path, Path]:
    images = sorted(directory.glob("*_img.nii.gz"))
    if patient:
        images = [image for image in images if image.name.startswith(f"{patient}_")]
    if side:
        images = [image for image in images if image.name.endswith(f"_{side}_img.nii.gz")]
    if len(images) != 1:
        available = ", ".join(image.name for image in images[:10]) or "none"
        raise ValueError(
            f"Select one debug ROI with --patient and/or --side; matching images: {available}"
        )
    return resolve_pair(images[0], None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        default=ROOT / "datasets" / "chinese" / "preprocessed_roi" / "debug_nifti",
        help="NIfTI file or debug_nifti directory; the paired image/mask is inferred.",
    )
    parser.add_argument("--mask", type=Path, help="Explicit mask path")
    parser.add_argument("--label", type=int, help="Mask label to show initially")
    parser.add_argument("--patient", help="Patient ID when opening a debug ROI directory")
    parser.add_argument("--side", choices=("L", "R", "single"), help="ROI side")
    args = parser.parse_args()

    try:
        if args.image.is_dir():
            image, mask = resolve_debug_pair(args.image, args.patient, args.side)
        else:
            image, mask = resolve_pair(args.image, args.mask)
        show_viewer(image, mask, args.label)
    except ValueError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
