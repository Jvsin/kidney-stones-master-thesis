"""Example visualisation of one ROI before and after normalisation.

Rows:
  1. axial slice through the stone: raw HU | minmax [0,1] | zscore_global | minmax + stone contour (zoom)
  2. voxel-intensity histograms for the same three representations
  3. 2.5D input slab [z-1, z, z+1] after minmax and symmetric padding to 192x192

Usage:
  python scripts/visualize_normalization.py                      # train ROI, largest stone
  python scripts/visualize_normalization.py --roi wd0002_ps_L --out figures/x.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessing import (  # noqa: E402
    DEFAULT_ROOT,
    HU_MAX,
    HU_MIN,
    SPACING_ZYX_MM,
    binarize_stone_mask,
    get_split_records,
    load_manifest,
    load_or_compute_global_stats,
    load_roi_zyx,
    preprocess_roi,
    roi_id,
)

STONE_COLOR = "#E8590C"
INK = "#333333"
MUTED = "#8A8A8A"
BAR = "#4C6EF5"


def pick_record(manifest, split: str, roi: str | None):
    records = get_split_records(manifest, split)
    if roi:
        matches = [r for r in records if roi_id(r) == roi]
        if not matches:
            raise SystemExit(f"ROI {roi!r} not found in split {split!r}")
        return matches[0]
    return max(records, key=lambda r: r["stone_voxels_in_roi"])


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax.set_axisbelow(True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--roi", default=None, help="e.g. wd0002_ps_L (default: largest stone in split)")
    parser.add_argument("--out", default="figures/normalization_example.png")
    args = parser.parse_args()

    manifest = load_manifest()
    record = pick_record(manifest, args.split, args.roi)
    stats = load_or_compute_global_stats(manifest)

    raw_hu, raw_mask = load_roi_zyx(record, DEFAULT_ROOT)
    raw_hu = np.asarray(raw_hu, dtype=np.float32)
    mask = binarize_stone_mask(raw_mask)
    mm = preprocess_roi(record, norm_mode="minmax")
    zs = preprocess_roi(record, norm_mode="zscore_global", stats=stats)
    slab = preprocess_roi(record, norm_mode="minmax", min_shape=(3, 192, 192))

    z = int(np.argmax(mask.sum(axis=(1, 2)))) if mask.any() else raw_hu.shape[0] // 2
    yy, xx = np.nonzero(mask[z]) if mask.any() else ([], [])
    aspect = SPACING_ZYX_MM[1] / SPACING_ZYX_MM[2]  # Y/X spacing (both 0.75) -> 1.0

    fig = plt.figure(figsize=(15, 11), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 0.7, 1.0])
    fig.suptitle(
        f"{roi_id(record)} ({args.split}) · axial slice z={z} · okno HU [{HU_MIN:.0f}, {HU_MAX:.0f}] · "
        f"z-score train: mean={stats.mean:.1f} HU, std={stats.std:.1f} HU",
        fontsize=12, color=INK,
    )

    panels = [
        (raw_hu[z], "Surowe HU (bez okna)", None, None, "HU"),
        (mm.image[z], "minmax: (clip+200)/1200", 0.0, 1.0, "[0, 1]"),
        (zs.image[z], "zscore_global (statystyki train)",
         (HU_MIN - stats.mean) / stats.std, (HU_MAX - stats.mean) / stats.std, "z"),
    ]
    for col, (img, title, vmin, vmax, unit) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, aspect=aspect)
        ax.set_title(title, fontsize=10, color=INK)
        ax.axis("off")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(unit, fontsize=8)
        cb.ax.tick_params(labelsize=7)

    ax = fig.add_subplot(gs[0, 3])
    if len(yy):
        pad = 20
        y0, y1 = max(min(yy) - pad, 0), min(max(yy) + pad, mm.image.shape[1])
        x0, x1 = max(min(xx) - pad, 0), min(max(xx) + pad, mm.image.shape[2])
    else:
        y0, y1, x0, x1 = 0, mm.image.shape[1], 0, mm.image.shape[2]
    ax.imshow(mm.image[z, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1, aspect=aspect)
    if mask[z].any():
        ax.contour(mask[z, y0:y1, x0:x1], levels=[0.5], colors=[STONE_COLOR], linewidths=1.5)
    ax.set_title(f"minmax + kontur kamienia (zoom)\n{int(mask[z].sum())} vox na warstwie", fontsize=10, color=INK)
    ax.axis("off")

    hist_data = [
        (raw_hu.ravel(), "Surowe HU", "HU", (HU_MIN, HU_MAX)),
        (mm.image.ravel(), "Po minmax", "wartość [0, 1]", (0.0, 1.0)),
        (zs.image.ravel(), "Po zscore_global", "z", ((HU_MIN - stats.mean) / stats.std, (HU_MAX - stats.mean) / stats.std)),
    ]
    for col, (vals, title, xlabel, (lo, hi)) in enumerate(hist_data):
        ax = fig.add_subplot(gs[1, col])
        ax.hist(vals, bins=120, color=BAR, log=True, edgecolor="none")
        for v in (lo, hi):
            ax.axvline(v, color=INK, linestyle="--", linewidth=1)
        ax.set_title(f"{title} - histogram wokseli ROI (log)", fontsize=10, color=INK)
        ax.set_xlabel(xlabel, fontsize=9, color=INK)
        style_axis(ax)
    ax = fig.add_subplot(gs[1, 3])
    stone_hu = raw_hu[mask == 1]
    if stone_hu.size:
        ax.hist(stone_hu, bins=60, color=STONE_COLOR, edgecolor="none")
        ax.axvline(HU_MAX, color=INK, linestyle="--", linewidth=1)
        clipped = float((stone_hu > HU_MAX).mean() * 100)
        ax.set_title(f"HU wokseli kamienia (n={stone_hu.size})\n{clipped:.1f}% > {HU_MAX:.0f} HU (obcięte)", fontsize=10, color=INK)
    ax.set_xlabel("HU", fontsize=9, color=INK)
    style_axis(ax)

    zs_pad = z + slab.pad_info.pad_width[0][0]
    for col, dz in enumerate((-1, 0, 1)):
        ax = fig.add_subplot(gs[2, col])
        k = int(np.clip(zs_pad + dz, 0, slab.image.shape[0] - 1))
        ax.imshow(slab.image[k], cmap="gray", vmin=0, vmax=1, aspect=aspect)
        if slab.mask[k].any():
            ax.contour(slab.mask[k], levels=[0.5], colors=[STONE_COLOR], linewidths=1.0)
        ax.set_title(f"Kanał 2.5D: z{dz:+d} (wycinek {slab.image.shape[1]}x{slab.image.shape[2]})" if dz else
                     f"Kanał 2.5D: z (centralny, etykieta)", fontsize=10, color=INK)
        ax.axis("off")
    ax = fig.add_subplot(gs[2, 3])
    ax.axis("off")
    pw = slab.pad_info.pad_width
    ax.text(
        0.0, 0.95,
        "Padding symetryczny (−1024 HU → po oknie = 0):\n"
        f"  oryginał ZYX: {slab.pad_info.original_shape}\n"
        f"  po paddingu:  {slab.pad_info.padded_shape}\n"
        f"  Z: {pw[0]}  Y: {pw[1]}  X: {pw[2]}\n\n"
        "Maska: 1 = kamień, 0 = tło/nerka\n"
        f"Spacing ZYX: {SPACING_ZYX_MM} mm",
        va="top", ha="left", fontsize=10, family="monospace", color=INK,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"Saved {out.resolve()}")


if __name__ == "__main__":
    main()
