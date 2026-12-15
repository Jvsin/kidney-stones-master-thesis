"""Visualise what both models actually receive from the datasets (train split).

Creates three PNGs in ``figures/``:

* ``dataset_3d_examples.png``  - 3D Res U-Net patches 96^3: stone-centred, random with
  stone, random without stone (healthy kidney), padded small ROI; context slice of the
  whole ROI with the patch box + axial/coronal/sagittal views of the patch;
* ``dataset_25d_examples.png`` - 2.5D U-Net3+ inputs 3x192x192: positive slice, negative
  slice (healthy kidney), edge slice (replication), large ROI (crop);
* ``dataset_sampling_overview.png`` - epoch composition of both datasets, stone size
  distribution (Art. 3 thresholds) and padding share of 2.5D inputs.

The patches are built with the same functions the datasets use (``_sample_window``,
``_crop_start``, ``extract_region``, ``normalize``), so they show exactly what the network sees.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.common import extract_region  # noqa: E402
from src.data.dataset_25d import KidneyStone25DTrainDataset, slab_indices  # noqa: E402
from src.data.dataset_3d import KidneyStone3DTrainDataset  # noqa: E402
from src.data.preprocessing import (  # noqa: E402
    DEFAULT_MANIFEST,
    PAD_VALUE_HU,
    PAD_VALUE_MASK,
    STONE_LABEL,
    normalize,
)
from src.training.metrics import LARGE_MIN_MM3, SMALL_MAX_MM3, VOXEL_VOLUME_MM3  # noqa: E402

STONE = "#E8590C"
BLUE = "#4C6EF5"
REST = "#D0D0D0"
INK = "#333333"
MUTED = "#8A8A8A"
BOX = "#FFD43B"
ASPECT_Z = 1.25 / 0.75  # voxel height / width in coronal & sagittal views


def _style(ax, title: str) -> None:
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _show(ax, img, mask, title, aspect=1.0):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, aspect=aspect, interpolation="nearest")
    if mask is not None and mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=STONE, linewidths=1.0)
    _style(ax, title)


# --------------------------------------------------------------------------- 3D


def _patch_3d(ds: KidneyStone3DTrainDataset, index: int, start: np.ndarray):
    image_hu, raw_mask = ds.store.get(index)
    img = normalize(extract_region(image_hu, start, ds.patch_size, PAD_VALUE_HU, np.float32), ds.norm_mode, ds.stats)
    msk = extract_region(raw_mask, start, ds.patch_size, PAD_VALUE_MASK, np.uint8) == STONE_LABEL
    shape = np.array(ds.store.shape(index))
    lo, hi = np.maximum(start, 0), np.minimum(start + np.array(ds.patch_size), shape)
    inside = np.prod(np.clip(hi - lo, 0, None))
    pad_frac = 1.0 - inside / np.prod(ds.patch_size)
    return img, msk, pad_frac


def _find_3d_examples(ds: KidneyStone3DTrainDataset, rng: np.random.Generator):
    wanted = {"fg": None, "rand_stone": None, "rand_healthy": None, "padded": None}
    small_z = {i for i in range(len(ds.records)) if ds.store.shape(i)[0] < ds.patch_size[0]}
    for _ in range(5000):
        index, start, fg = ds._sample_window(rng)
        img, msk, pad = _patch_3d(ds, index, start)
        has = bool(msk.any())
        key = None
        if index in small_z and has and wanted["padded"] is None:
            key = "padded"
        elif fg and wanted["fg"] is None and index not in small_z:
            key = "fg"
        elif (not fg and has and wanted["rand_stone"] is None and index not in small_z
              and (wanted["fg"] is None or wanted["fg"][0] != index)):
            key = "rand_stone"
        elif not fg and not ds.records[index]["has_stone"] and wanted["rand_healthy"] is None:
            key = "rand_healthy"
        if key:
            wanted[key] = (index, start, img, msk, pad, fg)
        if all(v is not None for v in wanted.values()):
            break
    return wanted


def figure_3d(ds: KidneyStone3DTrainDataset, out: Path, rng: np.random.Generator) -> None:
    ex = _find_3d_examples(ds, rng)
    titles = {
        "fg": "A. Patch wokół kamienia (fg_prob)",
        "rand_stone": "B. Losowy patch, kamień trafiony przypadkiem",
        "rand_healthy": "C. Losowy patch ze zdrowej nerki",
        "padded": "D. Małe ROI (Z < 96) z paddingiem",
    }
    fig, axes = plt.subplots(4, 4, figsize=(13, 13.5))
    for row, key in enumerate(titles):
        if ex[key] is None:
            for ax in axes[row]:
                ax.axis("off")
            continue
        index, start, img, msk, pad, fg = ex[key]
        rec = ds.records[index]
        if msk.any():
            cz, cy, cx = (int(round(v)) for v in ndimage.center_of_mass(msk))
        else:
            cz, cy, cx = (s // 2 for s in ds.patch_size)
        # context: full ROI axial slice + patch box
        image_hu, raw_mask = ds.store.get(index)
        zc = int(np.clip(start[0] + cz, 0, image_hu.shape[0] - 1))
        roi_slice = normalize(np.asarray(image_hu[zc], dtype=np.float32), ds.norm_mode, ds.stats)
        ax = axes[row, 0]
        _show(ax, roi_slice, np.asarray(raw_mask[zc]) == STONE_LABEL,
              f"{titles[key]}\nROI {rec['patient_id']}_{rec['side']} {tuple(ds.store.shape(index))} (Z,Y,X), z={zc}")
        ax.add_patch(Rectangle((start[2] - 0.5, start[1] - 0.5), ds.patch_size[2], ds.patch_size[1],
                               fill=False, ec=BOX, lw=1.5, ls="--"))
        Y, X = roi_slice.shape
        ax.set_xlim(min(-0.5, start[2] - 1), max(X - 0.5, start[2] + ds.patch_size[2]))
        ax.set_ylim(max(Y - 0.5, start[1] + ds.patch_size[1]), min(-0.5, start[1] - 1))
        info = f"stone voxels: {int(msk.sum())} ({msk.mean() * 100:.2f}%) | padding {pad * 100:.0f}%"
        _show(axes[row, 1], img[cz], msk[cz], f"patch: axial z={cz}\n{info}")
        _show(axes[row, 2], img[:, cy, :], msk[:, cy, :], f"patch: coronal y={cy}", aspect=ASPECT_Z)
        _show(axes[row, 3], img[:, :, cx], msk[:, :, cx], f"patch: sagittal x={cx}", aspect=ASPECT_Z)
    fig.suptitle(
        "3D Res U-Net: wejście (1, 96, 96, 96) i maska (96, 96, 96)\n"
        "żółta ramka = położenie patcha w ROI, pomarańczowy kontur = kamień (etykieta 1); "
        "padding -1024 HU = 0 po normalizacji",
        fontsize=11, color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- 2.5D


def _slab_25d(ds: KidneyStone25DTrainDataset, index: int, z: int, positive: bool, rng):
    image_hu, raw_mask = ds.store.get(index)
    zs = slab_indices(z, image_hu.shape[0])
    center = np.asarray(raw_mask[z])
    sy, sx = ds._crop_start(index, center, positive, rng)
    cy, cx = ds.crop_size
    img = normalize(extract_region(np.asarray(image_hu[zs]), (0, sy, sx), (3, cy, cx), PAD_VALUE_HU, np.float32),
                    ds.norm_mode, ds.stats)
    msk = extract_region(center, (sy, sx), (cy, cx), PAD_VALUE_MASK, np.uint8) == STONE_LABEL
    Y, X = center.shape
    pad = 1.0 - (min(Y, sy + cy) - max(0, sy)) * (min(X, sx + cx) - max(0, sx)) / (cy * cx)
    return img, msk, (sy, sx), zs, pad


def figure_25d(ds: KidneyStone25DTrainDataset, out: Path, rng: np.random.Generator) -> None:
    shapes = [ds.store.shape(i) for i in range(len(ds.records))]
    big = [i for i, s in enumerate(shapes) if max(s[1], s[2]) > ds.crop_size[0]]
    pos = ds.positive_slices
    # A: positive slice with the largest stone area in a typical-size ROI
    best, best_area = None, -1
    for i, z in pos[::7]:
        if i in big:
            continue
        area = int((np.asarray(ds.store.get(i)[1][z]) == STONE_LABEL).sum())
        if 40 < area < 400 and area > best_area:
            best, best_area = (i, z), area
    best = best or pos[0]
    healthy = [i for i, r in enumerate(ds.records) if not r["has_stone"]]
    hi = healthy[len(healthy) // 2]
    edge_pos = [i for i, z in pos if z == 0]
    edge_roi, edge_is_pos = (edge_pos[0], True) if edge_pos else (hi, False)
    big_pos = next(((i, z) for i, z in pos if i in big), pos[0])
    examples = [
        ("A. Warstwa z kamieniem (pozytywna)", best[0], best[1], True),
        ("B. Warstwa bez kamienia (zdrowa nerka)", hi, shapes[hi][0] // 2, False),
        ("C. Pierwsza warstwa z=0: replikacja [0, 0, 1]", edge_roi, 0, edge_is_pos),
        ("D. Duże ROI (X > 192): wycinek wokół kamienia", big_pos[0], big_pos[1], True),
    ]
    fig, axes = plt.subplots(4, 5, figsize=(15.5, 13))
    for row, (title, index, z, positive) in enumerate(examples):
        img, msk, (sy, sx), zs, pad = _slab_25d(ds, index, z, positive, rng)
        rec = ds.records[index]
        image_hu, raw_mask = ds.store.get(index)
        full = normalize(np.asarray(image_hu[z], dtype=np.float32), ds.norm_mode, ds.stats)
        ax = axes[row, 0]
        _show(ax, full, np.asarray(raw_mask[z]) == STONE_LABEL,
              f"{title}\nROI {rec['patient_id']}_{rec['side']} {tuple(shapes[index])} (Z,Y,X), z={z}")
        ax.add_patch(Rectangle((sx - 0.5, sy - 0.5), ds.crop_size[1], ds.crop_size[0], fill=False, ec=BOX, lw=1.5,
                               ls="--"))
        Y, X = full.shape
        ax.set_xlim(min(-0.5, sx - 1), max(X - 0.5, sx + ds.crop_size[1]))
        ax.set_ylim(max(Y - 0.5, sy + ds.crop_size[0]), min(-0.5, sy - 1))
        for c, name in enumerate(("kanał 0: z-1", "kanał 1: z (środek)", "kanał 2: z+1")):
            _show(axes[row, c + 1], img[c], None, f"{name} -> warstwa {zs[c]}")
        _show(axes[row, 4], img[1], msk,
              f"etykieta = maska warstwy z\nkamień: {int(msk.sum())} px | padding {pad * 100:.0f}%")
    fig.suptitle(
        "2.5D U-Net3+: wejście (3, 192, 192) = warstwy [z-1, z, z+1], etykieta (192, 192) = maska warstwy z\n"
        "żółta ramka = wycinek 192x192 względem ROI (ramka większa od ROI = padding -1024 HU -> 0)",
        fontsize=11, color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- overview


def _hbar(ax, rows, colors, labels, title, ncol=3):
    for y, (name, values) in enumerate(rows):
        left = 0
        for v, c in zip(values, colors):
            ax.barh(y, v, left=left, color=c, edgecolor="white", linewidth=2, height=0.55)
            if v / sum(values) > 0.06:
                ax.text(left + v / 2, y, f"{v:,}".replace(",", " "), ha="center", va="center", fontsize=9,
                        color="white" if c != REST else INK)
            left += v
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(handles, labels, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=ncol)
    ax.set_ylim(len(rows) - 0.4, -0.6)


def figure_overview(ds3: KidneyStone3DTrainDataset, ds25: KidneyStone25DTrainDataset, out: Path, rng) -> None:
    n_samples = 2000
    counts = {"fg": 0, "rand_stone": 0, "rand_none": 0}
    for _ in range(n_samples):
        index, start, fg = ds3._sample_window(rng)
        if fg:
            counts["fg"] += 1
            continue
        has = extract_region(ds3.store.get(index)[1], start, ds3.patch_size, 0, np.uint8) == STONE_LABEL
        counts["rand_stone" if has.any() else "rand_none"] += 1

    sizes = []
    for i, rec in enumerate(ds3.records):
        if rec["has_stone"]:
            lab, n = ndimage.label(np.asarray(ds3.store.get(i)[1]) == STONE_LABEL,
                                   ndimage.generate_binary_structure(3, 1))
            sizes += (np.bincount(lab.ravel())[1:] * VOXEL_VOLUME_MM3).tolist()
    sizes = np.array(sizes)

    pad_25d = []
    cy, cx = ds25.crop_size
    for i in range(len(ds25.records)):
        _, Y, X = ds25.store.shape(i)
        pad_25d.append(1.0 - min(Y, cy) * min(X, cx) / (cy * cx))
    pad_25d = np.array(pad_25d) * 100

    n_pos, n_neg = len(ds25.positive_slices), len(ds25.negative_slices)
    n_neg_epoch = len(ds25) - n_pos
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    _hbar(axes[0, 0], [("pula train", (n_pos, n_neg_epoch, n_neg - n_neg_epoch)), ("jedna epoka", (n_pos, n_neg_epoch, 0))],
          (STONE, BLUE, REST), ("z kamieniem (wszystkie)", "bez kamienia (losowane co epokę)", "bez kamienia (pominięte w tej epoce)"),
          f"2.5D: warstwy osiowe w train (epoka = {len(ds25):,} = {n_pos:,} + 1,5 x {n_pos:,})".replace(",", " ").replace("1 5 x", "1,5 x"))
    _hbar(axes[0, 1], [(f"{n_samples} patchy", (counts["fg"], counts["rand_stone"], counts["rand_none"]))],
          (STONE, BLUE, REST), ("wokół kamienia", "losowy z kamieniem", "losowy bez kamienia"),
          f"3D: skąd pochodzą patche (próba {n_samples}, fg_prob = {ds3.fg_prob})", ncol=2)

    ax = axes[1, 0]
    bins = np.logspace(np.log10(VOXEL_VOLUME_MM3 * 0.8), np.log10(sizes.max() * 1.2), 40)
    ax.hist(sizes, bins=bins, color=BLUE, edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    for thr, name in ((SMALL_MAX_MM3, "28 mm³"), (LARGE_MIN_MM3, "315 mm³")):
        ax.axvline(thr, color=INK, lw=1, ls="--")
        ax.text(thr * 1.08, ax.get_ylim()[1] * 0.92, name, fontsize=8, color=INK)
    n1 = int((sizes <= VOXEL_VOLUME_MM3 + 1e-9).sum())
    small, medium = int((sizes <= SMALL_MAX_MM3).sum()), int(((sizes > SMALL_MAX_MM3) & (sizes <= LARGE_MIN_MM3)).sum())
    large = int((sizes > LARGE_MIN_MM3).sum())
    ax.set_title(f"Objętość kamieni w train (6-spójność, n={len(sizes)}): small {small} | medium {medium} | large {large}\n"
                 f"w tym {n1} pojedynczych wokseli (0,70 mm³)", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("objętość składowej [mm³], skala log", fontsize=9, color=INK)
    ax.set_ylabel("liczba kamieni", fontsize=9, color=INK)

    ax = axes[1, 1]
    ax.hist(pad_25d, bins=np.arange(0, 80, 4), color=BLUE, edgecolor="white", linewidth=1)
    ax.axvline(pad_25d.mean(), color=INK, lw=1, ls="--")
    ax.text(pad_25d.mean() + 1, ax.get_ylim()[1] * 0.92, f"średnio {pad_25d.mean():.0f}%", fontsize=8, color=INK)
    ax.set_title("2.5D: jaka część wejścia 192x192 to padding (na ROI)", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("padding [% pikseli wejścia]", fontsize=9, color=INK)
    ax.set_ylabel("liczba ROI", fontsize=9, color=INK)
    for a in (axes[1, 0], axes[1, 1]):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=MUTED, labelsize=8)
    fig.tight_layout(h_pad=3)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--out-dir", default="figures")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds3 = KidneyStone3DTrainDataset(a.manifest)
    ds25 = KidneyStone25DTrainDataset(a.manifest)
    figure_3d(ds3, out / "dataset_3d_examples.png", np.random.default_rng(a.seed))
    figure_25d(ds25, out / "dataset_25d_examples.png", np.random.default_rng(a.seed))
    figure_overview(ds3, ds25, out / "dataset_sampling_overview.png", np.random.default_rng(a.seed))
    print(f"Saved 3 figures to {out}")


if __name__ == "__main__":
    main()
