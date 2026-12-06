"""Interaktywny podglad losowego lub wybranego ROI z plikow .npy."""

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider


WINDOWS = [
    ("Kamienie [-200, 1000] HU", -200, 1000),
    ("Tkanki miekkie [-135, 215] HU", -135, 215),
    ("Pelny zakres", None, None),
]


def select_roi(manifest: dict, args: argparse.Namespace) -> dict:
    rois = manifest["rois"]
    if args.patient:
        matches = [r for r in rois if r["patient_id"] == args.patient]
        if args.side:
            matches = [r for r in matches if r["side"].lower() == args.side.lower()]
        if not matches:
            raise ValueError(f"Nie znaleziono ROI dla patient={args.patient}, side={args.side}")
        return matches[0]

    candidates = rois
    if args.split:
        candidates = [r for r in candidates if r["split"] == args.split]
    if args.only_stone:
        candidates = [r for r in candidates if r["has_stone"]]
    if not candidates:
        raise ValueError("Brak ROI spelniajacych filtry.")
    return random.choice(candidates)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/chinese/preprocessed_roi_sdt/manifest.json"),
    )
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--only-stone", action="store_true", help="Losuj tylko ROI z kamieniem")
    parser.add_argument("--patient", type=str, help="Konkretny patient_id, np. wd0002_ps")
    parser.add_argument("--side", type=str, help="Strona: L, R lub single")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    roi = select_roi(manifest, args)
    root = args.manifest.parent

    img = np.load(root / roi["image_npy"].replace("\\", "/"))
    mask = np.load(root / roi["mask_npy"].replace("\\", "/"))
    spacing = manifest["target_spacing_mm"]

    # Domyslna warstwa Z: ta z najwieksza liczba pikseli kamienia (lub srodek)
    stone_per_z = (mask == 1).sum(axis=(0, 1))
    z_init = int(np.argmax(stone_per_z)) if stone_per_z.max() > 0 else img.shape[2] // 2

    state = {"z": z_init, "win_idx": 0, "show_kidney": True, "show_stone": True}

    fig, ax = plt.subplots(figsize=(7, 7))
    plt.subplots_adjust(bottom=0.16)

    extent = [0, img.shape[0] * spacing[0], 0, img.shape[1] * spacing[1]]
    ct_im = ax.imshow(img[:, :, z_init].T, cmap="gray", origin="lower", extent=extent)

    kidney_rgba = np.zeros((*img.shape[:2][::-1], 4), dtype=np.float32)
    stone_rgba = np.zeros((*img.shape[:2][::-1], 4), dtype=np.float32)
    kidney_im = ax.imshow(kidney_rgba, origin="lower", extent=extent)
    stone_im = ax.imshow(stone_rgba, origin="lower", extent=extent)

    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")

    def update(z: int) -> None:
        z = int(np.clip(z, 0, img.shape[2] - 1))
        state["z"] = z
        sl_img = img[:, :, z].T
        sl_mask = mask[:, :, z].T

        win_name, vmin, vmax = WINDOWS[state["win_idx"]]
        ct_im.set_data(sl_img)
        if vmin is None:
            ct_im.set_clim(float(sl_img.min()), float(sl_img.max()))
        else:
            ct_im.set_clim(vmin, vmax)

        k_ov = np.zeros((*sl_mask.shape, 4), dtype=np.float32)
        if state["show_kidney"]:
            k_ov[sl_mask == 2] = [0.0, 0.7, 1.0, 0.22]  # niebieski: nerka
        kidney_im.set_data(k_ov)

        s_ov = np.zeros((*sl_mask.shape, 4), dtype=np.float32)
        if state["show_stone"]:
            s_ov[sl_mask == 1] = [1.0, 0.15, 0.15, 0.65]  # czerwony: kamien
        stone_im.set_data(s_ov)

        stone_px = int((sl_mask == 1).sum())
        hu_info = f"max {int(sl_img[sl_mask == 1].max())} HU" if stone_px > 0 else "brak"
        ax.set_title(
            f"{roi['patient_id']} ({roi['side']}, {roi['split']}) | Z: {z}/{img.shape[2]-1}\n"
            f"Kamien na warstwie: {stone_px} px ({hu_info}) | {win_name}\n"
            f"[scroll/strzalki: Z | w: okno HU | k: nerka | m: kamien]"
        )
        fig.canvas.draw_idle()

    ax_slider = plt.axes([0.15, 0.05, 0.7, 0.035])
    slider = Slider(ax_slider, "Z", 0, img.shape[2] - 1, valinit=z_init, valstep=1)
    slider.on_changed(lambda val: update(int(val)))

    def on_scroll(event) -> None:
        step = 1 if event.button == "up" else -1
        slider.set_val(int(np.clip(state["z"] + step, 0, img.shape[2] - 1)))

    def on_key(event) -> None:
        if event.key in ("right", "up"):
            slider.set_val(min(state["z"] + 1, img.shape[2] - 1))
        elif event.key in ("left", "down"):
            slider.set_val(max(state["z"] - 1, 0))
        elif event.key == "w":
            state["win_idx"] = (state["win_idx"] + 1) % len(WINDOWS)
            update(state["z"])
        elif event.key == "k":
            state["show_kidney"] = not state["show_kidney"]
            update(state["z"])
        elif event.key == "m":
            state["show_stone"] = not state["show_stone"]
            update(state["z"])

    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)

    update(z_init)
    plt.show()


if __name__ == "__main__":
    main()