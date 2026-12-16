"""Figures of the model inputs and of augmentation variants B, C, D (real Chinese train data).

Uses exactly the code of training (``src/training/augmentations.py``) on one 3D patch
(96^3) and one 2.5D slab (3 x 192 x 192) containing a stone. Output (``figures/``):

* ``aug_model_inputs.png`` - what enters each model (Variant A, no augmentation);
* ``aug_variant_B.png``    - every classical transformation separately + random B samples;
* ``aug_variant_C.png``    - GIN outputs g1, g2, IPA map b, views T1, T2 + random T1 samples
  (``aug_variant_C_stara_wersja_art15_jadra_1_3.png`` = earlier version with kernels {1, 3});
* ``aug_gin_jadro_1_vs_3.png`` - GIN alone with kernel 1 vs kernel 3 on a small stone + intensity profile;
* ``aug_variant_D.png``    - every BucketAugment operation (max. magnitude) + 3 example buckets.

Example::

    python scripts/visualize_augmentations.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_25d import KidneyStone25DTrainDataset  # noqa: E402
from src.data.dataset_3d import KidneyStone3DTrainDataset  # noqa: E402
from src.data.preprocessing import DEFAULT_MANIFEST, HU_MAX, HU_MIN  # noqa: E402
from src.training.augmentations import (  # noqa: E402
    BUCKET_OP_RANGES,
    BUCKET_OPS,
    BucketAugmenter,
    ClassicAugConfig,
    ClassicAugmenter,
    GIN,
    GinIpaAugmenter,
    GinIpaConfig,
    apply_bucket_ops,
)

ROOT = Path(__file__).resolve().parents[1]
OFF = dict(p_flip=0, p_affine=0, p_elastic=0, p_brightness=0, p_contrast=0, p_gamma=0, p_noise=0, p_blur=0,
           p_lowres=0)
SINGLE_B = [
    ("odbicie L-P", dict(p_flip=1)),
    ("obrót ±10° + skala", dict(p_affine=1)),
    ("elastyczna", dict(p_elastic=1, elastic_magnitude_3d=(200, 200), elastic_magnitude_2d=(60, 60))),
    ("jasność ×", dict(p_brightness=1, brightness=(1.1, 1.1))),
    ("kontrast", dict(p_contrast=1, contrast=(1.25, 1.25))),
    ("gamma", dict(p_gamma=1, gamma=(1.5, 1.5))),
    ("szum σ=0,03", dict(p_noise=1, noise_std=(0.03, 0.03))),
    ("rozmycie σ=1", dict(p_blur=1, blur_sigma=(1.0, 1.0))),
    ("gruba warstwa ×2*", dict(p_lowres=1, lowres_factor=(2.0, 2.0))),
]


def pick_samples(manifest: Path, seed: int):
    ds3 = KidneyStone3DTrainDataset(manifest, "train", fg_prob=1.0, jitter=8, samples_per_epoch=1)
    ds25 = KidneyStone25DTrainDataset(manifest, "train", jitter=8)
    torch.manual_seed(seed)
    for _ in range(200):  # a clearly visible, not huge stone
        s3 = ds3[0]
        if 150 <= int(s3["mask"].sum()) <= 3000:
            break
    rng = np.random.default_rng(seed)
    positives = [i for i, (_, _, pos) in enumerate(ds25.samples) if pos]
    for _ in range(500):
        s25 = ds25[int(positives[rng.integers(len(positives))])]
        if 30 <= int(s25["mask"].sum()) <= 600:
            break
    return s3, s25


def axial(images: torch.Tensor, masks: torch.Tensor, i: int = 0, z: int | None = None):
    """(image 2D, mask 2D) for display: 3D -> axial slice through the stone, 2.5D -> channel z."""
    img, msk = images[i].float().cpu(), masks[i].cpu()
    if img.ndim == 4:  # (1, D, H, W)
        if z is None:
            zs = torch.nonzero(msk.flatten(1).any(1)).flatten()
            z = int(zs[len(zs) // 2]) if len(zs) else msk.shape[0] // 2
        return img[0, z].numpy(), msk[z].numpy()
    return img[min(1, img.shape[0] - 1)].numpy(), msk.numpy()  # channel z (IPA map: 1 channel)


def show(ax, image, mask, title, fixed=True, contour=True):
    if fixed:
        ax.imshow(image, cmap="gray", vmin=0, vmax=1, origin="lower")
    else:
        lo, hi = np.percentile(image, [0.5, 99.5])
        ax.imshow(image, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1e-6, origin="lower")
    if contour and mask is not None and mask.any():
        ax.contour(mask, levels=[0.5], colors="red", linewidths=0.7)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def fig_inputs(s3, s25, out: Path) -> None:
    img, msk = s3["image"][0].numpy(), s3["mask"].numpy()
    zc, yc, xc = [int(np.median(a)) for a in np.nonzero(msk)]
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.4), layout='constrained')
    show(axes[0, 0], img[zc], msk[zc], f"3D: osiowy z={zc}")
    show(axes[0, 1], img[:, yc, :], msk[:, yc, :], f"3D: czołowy y={yc}")
    show(axes[0, 2], img[:, :, xc], msk[:, :, xc], f"3D: strzałkowy x={xc}")
    axes[0, 3].imshow(msk.max(0), cmap="Reds", origin="lower")
    axes[0, 3].set_title("3D: maska kamienia (MIP po z)", fontsize=8)
    axes[0, 3].set_xticks([]), axes[0, 3].set_yticks([])
    im2, m2 = s25["image"].numpy(), s25["mask"].numpy()
    for c, name in enumerate(("z-1", "z", "z+1")):
        show(axes[1, c], im2[c], m2 if c == 1 else None, f"2.5D: kanał {c} = warstwa {name}", contour=c == 1)
    axes[1, 3].imshow(m2, cmap="Reds", origin="lower")
    axes[1, 3].set_title("2.5D: etykieta = maska warstwy z", fontsize=8)
    axes[1, 3].set_xticks([]), axes[1, 3].set_yticks([])
    fig.suptitle(
        f"Wejście modeli (Wariant A). 3D Res U-Net: tensor (1, 96, 96, 96), maska (96, 96, 96) | "
        f"2.5D U-Net3+: tensor (3, 192, 192), maska (192, 192)\n"
        f"Okno HU [{HU_MIN:.0f}, {HU_MAX:.0f}] → [0, 1] (szarość 0 = {HU_MIN:.0f} HU, 1 = {HU_MAX:.0f} HU); "
        f"czerwony kontur = kamień; pacjenci: {s3['patient_id']} {s3['side']} (3D), {s25['patient_id']} {s25['side']} z={s25['z']} (2.5D)",
        fontsize=9)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_b(batches, dev, out: Path, seed: int) -> None:
    n_random = 3
    cols = 1 + len(SINGLE_B) + n_random
    fig, axes = plt.subplots(2, cols, figsize=(1.75 * cols, 4.8), layout='constrained')
    for row, (name, (x, m)) in enumerate(batches.items()):
        show(axes[row, 0], *axial(x, m), f"{name}: oryginał")
        for col, (title, params) in enumerate(SINGLE_B, start=1):
            g = torch.Generator(device=dev).manual_seed(seed + col)
            xa, ma = ClassicAugmenter(ClassicAugConfig(**{**OFF, **params}))(x, m, g)
            show(axes[row, col], *axial(xa, ma), title)
        for k in range(n_random):
            g = torch.Generator(device=dev).manual_seed(seed + 100 + k)
            xa, ma = ClassicAugmenter()(x, m, g)
            show(axes[row, 1 + len(SINGLE_B) + k], *axial(xa, ma), f"losowe B #{k + 1}")
    fig.suptitle("Wariant B – każda transformacja osobno (wymuszone p = 1) i trzy losowe próbki z domyślnymi "
                 "prawdopodobieństwami. Skala szarości stała [0, 1]. *gruba warstwa: dodatek własny, domyślnie wyłączony",
                 fontsize=9)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_c(batches, dev, out: Path, seed: int) -> None:
    aug = GinIpaAugmenter()
    n_extra = 6
    cols = 6 + n_extra
    fig, axes = plt.subplots(2, cols, figsize=(1.85 * cols, 5.0), layout='constrained')
    for row, (name, (x, m)) in enumerate(batches.items()):
        g = torch.Generator(device=dev).manual_seed(seed)
        v = aug.views(x, g)
        show(axes[row, 0], *axial(x, m), f"{name}: x (oryginał)")
        show(axes[row, 1], *axial(v["g1"], m), "GIN g1(x)", fixed=False)
        show(axes[row, 2], *axial(v["g2"], m), "GIN g2(x)", fixed=False)
        bmap = v["b"]
        b_img = axial(bmap, m)[0]
        axes[row, 3].imshow(b_img, cmap="viridis", vmin=0, vmax=1, origin="lower")
        axes[row, 3].set_title("IPA: mapa b ∈ [0, 1]", fontsize=8)
        axes[row, 3].set_xticks([]), axes[row, 3].set_yticks([])
        show(axes[row, 4], *axial(v["t1"], m), "T1 = g1·b + g2·(1−b)", fixed=False)
        show(axes[row, 5], *axial(v["t2"], m), "T2 = g1·(1−b) + g2·b", fixed=False)
        for k in range(n_extra):
            g = torch.Generator(device=dev).manual_seed(seed + 10 + k)
            show(axes[row, 6 + k], *axial(aug.views(x, g)["t1"], m), f"inne losowanie T1 #{k + 1}", fixed=False)
    fig.suptitle(f"Wariant C – GIN + IPA (Art. 15), jądra GIN: {set(aug.cfg.kernel_sizes)}. Oba widoki T1, T2 trafiają do sieci w jednym batchu; "
                 "strata = Lseg(T1) + Lseg(T2) + 10·KL.\nOkno wyświetlania: percentyle 0,5–99,5 każdego obrazu "
                 "(GIN zmienia zakres intensywności). Tu bez Wariantu B, żeby było widać sam GIN/IPA.", fontsize=9)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_d(batches, dev, out: Path, seed: int) -> None:
    ops = list(BUCKET_OPS)
    aug = BucketAugmenter(10, 5, seed=seed)
    n_buckets = 3
    cols = len(ops) + n_buckets
    fig, axes = plt.subplots(2, cols, figsize=(1.75 * cols, 5.6), layout='constrained')
    for row, (name, (x, m)) in enumerate(batches.items()):
        for col, op in enumerate(ops):
            rng = BUCKET_OP_RANGES[op]
            mag = 0.0 if rng is None else rng[1]
            g = torch.Generator(device=dev).manual_seed(seed + col)
            xa, ma = apply_bucket_ops(x, m, [(op, mag)], g)
            title = f"{name}: {op}" if col == 0 else (op if rng is None else f"{op} {mag:g}")
            show(axes[row, col], *axial(xa, ma), title)
        for k in range(n_buckets):
            g = torch.Generator(device=dev).manual_seed(seed + 50 + k)
            xa, ma = apply_bucket_ops(x, m, aug.buckets[k], g)
            show(axes[row, len(ops) + k], *axial(xa, ma), f"koszyk {k}")
    lines = [f"koszyk {k}: " + ", ".join(f"{n} {v:g}" for n, v in aug.buckets[k]) for k in range(n_buckets)]
    fig.suptitle(f"Wariant D – BucketAugment (Art. 8), profil zakresów: {aug.ranges} (szum i wygładzanie złagodzone; reszta jak Tab. I): "
                 "każda operacja osobno przy maksymalnej sile i trzy przykładowe koszyki (5 operacji, p = 1). Skala szarości stała [0, 1].\n" + "\n".join(lines),
                 fontsize=8)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_kernels(manifest: Path, dev, out: Path, seed: int) -> None:
    """GIN only (no IPA): kernel 1 vs kernel 3 on a small stone, with an intensity profile."""
    ds3 = KidneyStone3DTrainDataset(manifest, "train", fg_prob=1.0, jitter=4, samples_per_epoch=1)
    torch.manual_seed(seed + 5)
    for _ in range(300):
        s = ds3[0]
        if 25 <= int(s["mask"].sum()) <= 120:
            break
    img, msk = s["image"][None].to(dev), s["mask"][None].to(dev)
    zc, yc, xc = [int(v) for v in torch.nonzero(msk[0]).float().median(0).values]
    half = 14
    xs = slice(max(0, xc - half), xc + half)
    n = 4
    rows = [("oryginał", [img])]
    for k in (1, 3):
        gin = GIN(GinIpaConfig(kernel_sizes=(k,)))
        g = torch.Generator(device=dev).manual_seed(seed)
        rows.append((f"jądro {k}", [gin(img, g) for _ in range(n)]))
    fig, axes = plt.subplots(2, 1 + 2 * n, figsize=(2.0 * (1 + 2 * n), 4.6), layout="constrained")
    col = 0
    stone_x = msk[0, zc, yc, xs].cpu().numpy().astype(bool)
    for name, vols in rows:
        for i, v in enumerate(vols):
            sl = v[0, 0, zc].float().cpu().numpy()
            lo, hi = np.percentile(v[0, 0].float().cpu().numpy(), [0.5, 99.5])
            ax = axes[0, col]
            ax.imshow(sl[yc - half: yc + half, xs], cmap="gray", vmin=lo, vmax=hi, origin="lower")
            ax.contour(msk[0, zc, yc - half: yc + half, xs].cpu().numpy(), [0.5], colors="red", linewidths=0.8)
            ax.axhline(half, color="yellow", lw=0.6, ls="--")
            ax.set_title(name if i == 0 else f"{name} #{i + 1}", fontsize=8)
            ax.set_xticks([]), ax.set_yticks([])
            prof = sl[yc, xs]
            pz = (prof - prof.mean()) / (prof.std() + 1e-8)
            axp = axes[1, col]
            axp.plot(pz, color="black", lw=1)
            for j in np.nonzero(stone_x)[0]:
                axp.axvspan(j - 0.5, j + 0.5, color="red", alpha=0.15, lw=0)
            axp.set_ylim(-3, 4.5)
            axp.set_xticks([]), axp.set_yticks([])
            axp.set_title("profil (żółta linia)", fontsize=7)
            col += 1
    fig.suptitle(f"Sam GIN (bez IPA): ten sam mały kamień ({int(msk.sum())} wokseli), te same ziarna losowania. "
                 "Jądro 1 zmienia tylko krzywą jasności – kamień zostaje plamką (jasną albo ciemną); "
                 "jądro 3 miesza sąsiednie woksele – kamień zmienia się w pierścień / rozmycie.\n"
                 "Dolny rząd: profil jasności wzdłuż żółtej linii (wartości ustandaryzowane), czerwone pole = woksele kamienia",
                 fontsize=9)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--out-dir", default=str(ROOT / "figures"))
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s3, s25 = pick_samples(Path(a.manifest), a.seed)
    fig_inputs(s3, s25, out / "aug_model_inputs.png")
    batches = {
        "3D": (s3["image"][None].to(dev), s3["mask"][None].to(dev)),
        "2.5D": (s25["image"][None].to(dev), s25["mask"][None].to(dev)),
    }
    fig_b(batches, dev, out / "aug_variant_B.png", a.seed)
    fig_c(batches, dev, out / "aug_variant_C.png", a.seed)
    fig_d(batches, dev, out / "aug_variant_D.png", a.seed)
    fig_kernels(Path(a.manifest), dev, out / "aug_gin_jadro_1_vs_3.png", a.seed)
    print(f"Saved 5 figures to {out}")


if __name__ == "__main__":
    main()
