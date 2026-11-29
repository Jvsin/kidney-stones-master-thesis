"""Z-axis-only NIfTI viewer with mask selection and image-only mode."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.widgets import RadioButtons, Slider

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.view_nifti import initial_window, resolve_debug_pair, resolve_pair  # noqa: E402


def load_z_volume(
    image_path: Path, mask_path: Path | None
) -> tuple[np.ndarray, np.ndarray | None, list[int], np.ndarray, tuple[str | None, ...]]:
    image_nifti = nib.load(str(image_path))
    if len(image_nifti.shape) != 3:
        raise ValueError(f"Expected a 3D image, got shape {image_nifti.shape}")
    image = np.asarray(image_nifti.dataobj, dtype=np.float32)
    mask = None
    labels: list[int] = []
    if mask_path is not None:
        mask_nifti = nib.load(str(mask_path))
        mask = np.asarray(mask_nifti.dataobj)
        if mask.shape != image.shape:
            raise ValueError(f"Image and mask shapes differ: {image.shape} != {mask.shape}")
        if not np.allclose(mask_nifti.affine, image_nifti.affine):
            raise ValueError("Image and mask affine matrices differ")
        labels = [int(value) for value in np.unique(mask) if value != 0]
    return (
        image,
        mask,
        labels,
        np.asarray(image_nifti.header.get_zooms()[:3], dtype=float),
        nib.aff2axcodes(image_nifti.affine),
    )


def show_z_viewer(
    image_path: Path,
    mask_path: Path | None,
    selected_label: int | None = None,
) -> None:
    image, mask, labels, spacing, orientation = load_z_volume(image_path, mask_path)
    image_only = mask is None
    if selected_label is None:
        current_label = 1 if 1 in labels else labels[0] if labels else None
    elif selected_label not in labels:
        raise ValueError(f"Mask label {selected_label} is not present; available labels: {labels}")
    else:
        current_label = selected_label

    z_index = image.shape[2] // 2
    level, window = initial_window(image)
    extent = (0, image.shape[0] * spacing[0], 0, image.shape[1] * spacing[1])
    figure, axis = plt.subplots(figsize=(11, 8))
    figure.subplots_adjust(left=0.06, right=0.82, top=0.86, bottom=0.23)

    image_artist = axis.imshow(
        image[:, :, z_index].T,
        cmap="gray",
        origin="lower",
        extent=extent,
        aspect="equal",
    )
    mask_artist = None
    if not image_only and current_label is not None:
        selected_mask = mask[:, :, z_index].T == current_label
        mask_artist = axis.imshow(
            np.ma.masked_where(~selected_mask, np.ones_like(selected_mask)),
            cmap="Reds" if current_label == 1 else "Blues",
            vmin=0,
            vmax=1,
            alpha=0.55,
            origin="lower",
            extent=extent,
            aspect="equal",
        )
    axis.set_title(f"Axial Z: {z_index}/{image.shape[2] - 1}")
    axis.set_xlabel("X [mm]")
    axis.set_ylabel("Y [mm]")

    z_axis = figure.add_axes([0.10, 0.12, 0.56, 0.025])
    level_axis = figure.add_axes([0.69, 0.12, 0.13, 0.025])
    window_axis = figure.add_axes([0.69, 0.07, 0.13, 0.025])
    z_slider = Slider(z_axis, "Z", 0, image.shape[2] - 1, valinit=z_index, valstep=1)
    finite_min = float(np.nanmin(image))
    finite_max = float(np.nanmax(image))
    value_range = max(finite_max - finite_min, 1.0)
    level_slider = Slider(level_axis, "Level", finite_min, finite_max, valinit=level)
    window_slider = Slider(
        window_axis, "Window", value_range / 100, value_range, valinit=window
    )

    def refresh(_event=None) -> None:
        index = int(z_slider.val)
        image_artist.set_data(image[:, :, index].T)
        image_artist.set_clim(
            level_slider.val - window_slider.val / 2,
            level_slider.val + window_slider.val / 2,
        )
        if mask_artist is not None and current_label is not None:
            selected_mask = mask[:, :, index].T == current_label
            mask_artist.set_data(
                np.ma.masked_where(~selected_mask, np.ones_like(selected_mask))
            )
            mask_artist.set_cmap("Reds" if current_label == 1 else "Blues")
        axis.set_title(f"Axial Z: {index}/{image.shape[2] - 1}")
        figure.canvas.draw_idle()

    for slider in (z_slider, level_slider, window_slider):
        slider.on_changed(refresh)
    refresh()

    options = ["Image only"]
    if labels:
        options.extend(
            f"{label} - {'stone' if label == 1 else 'kidney' if label == 2 else 'other'}"
            for label in labels
        )
    radio_axis = figure.add_axes([0.85, 0.55, 0.12, 0.18])
    active = 0 if image_only else options.index(
        next(option for option in options if option.startswith(str(current_label)))
    )
    radio = RadioButtons(radio_axis, options, active=active)
    radio_axis.set_title("Display", loc="left")

    def select_display(label_text: str) -> None:
        nonlocal current_label, mask_artist, image_only
        if label_text == "Image only":
            image_only = True
            if mask_artist is not None:
                mask_artist.set_visible(False)
        else:
            image_only = False
            current_label = int(label_text.split()[0])
            if mask_artist is None:
                mask_artist = axis.imshow(
                    np.ma.masked_where(
                        mask[:, :, int(z_slider.val)].T != current_label,
                        np.ones((image.shape[1], image.shape[0])),
                    ),
                    cmap="Reds" if current_label == 1 else "Blues",
                    vmin=0,
                    vmax=1,
                    alpha=0.55,
                    origin="lower",
                    extent=extent,
                    aspect="equal",
                )
            else:
                mask_artist.set_visible(True)
        refresh()

    radio.on_clicked(select_display)

    def on_scroll(event) -> None:
        if event.inaxes != axis:
            return
        step = 1 if event.button == "up" else -1
        z_slider.set_val(np.clip(z_slider.val + step, 0, image.shape[2] - 1))

    figure.canvas.mpl_connect("scroll_event", on_scroll)
    figure.suptitle(
        f"{image_path.name}\nOrientation: "
        f"{''.join(code or '?' for code in orientation)} | spacing: "
        f"{spacing[0]:.2f} x {spacing[1]:.2f} x {spacing[2]:.2f} mm",
        x=0.43,
    )
    plt.show()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        default=ROOT / "datasets" / "chinese" / "preprocessed_roi" / "debug_nifti",
        help="NIfTI file or debug_nifti directory",
    )
    parser.add_argument("--mask", type=Path, help="Explicit mask path")
    parser.add_argument("--no-mask", action="store_true", help="Show CT image without mask")
    parser.add_argument("--label", type=int, help="Mask label to show initially")
    parser.add_argument("--patient", help="Patient ID when opening a debug ROI directory")
    parser.add_argument("--side", choices=("L", "R", "single"), help="ROI side")
    args = parser.parse_args()

    try:
        if args.image.is_dir():
            image_path, inferred_mask = resolve_debug_pair(
                args.image, args.patient, args.side
            )
        else:
            image_path = args.image
            inferred_mask = None
            if not args.no_mask and (args.mask or image_path.name.endswith(("_img.nii.gz", "_image.nii.gz"))):
                image_path, inferred_mask = resolve_pair(image_path, args.mask)
        if args.no_mask and image_path.name.endswith("_mask.nii.gz"):
            raise ValueError("--no-mask requires an image file, not a mask file")
        show_z_viewer(
            image_path,
            None if args.no_mask else args.mask or inferred_mask,
            args.label,
        )
    except ValueError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
