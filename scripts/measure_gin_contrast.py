"""How much stone contrast survives GIN + IPA (Variant C) for different GIN kernel sizes.

For random stone-containing training samples (Chinese train split) every sample is passed
``--draws`` times through GIN + IPA and the stone contrast of view T1 is compared with the
original:

    contrast = |mean(stone) - mean(2-voxel ring around the stone)| / std(image)

(on the central slice z for 2.5D). Reported: median ratio T1 / original, share of draws
keeping < 25% and < 10% of the contrast (stone practically invisible) and share of draws in
which the stone is darker than its surroundings (contrast inversion - intended by GIN), and
the share of draws in which GIN really changes the appearance, i.e. g1(x) is not just +-x
(|Pearson r| between g1(x) and x below 0.99).

Example (results in docs/augmentacje.md 6.5)::

    python scripts/measure_gin_contrast.py --kernels 1 3 --kernels 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_25d import KidneyStone25DTrainDataset  # noqa: E402
from src.data.dataset_3d import KidneyStone3DTrainDataset  # noqa: E402
from src.data.preprocessing import DEFAULT_MANIFEST  # noqa: E402
from src.training.augmentations import GinIpaAugmenter, GinIpaConfig  # noqa: E402


def stone_contrast(image: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
    m = mask[0].cpu().numpy().astype(bool)
    x = image[0].float().cpu().numpy()
    x = x[0] if x.shape[0] == 1 else x[1]
    ring = ndimage.binary_dilation(m, iterations=2) & ~m
    diff = float(x[m].mean() - x[ring].mean())
    return abs(diff) / (float(x.std()) + 1e-8), float(np.sign(diff))


def abs_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().float() - a.float().mean()
    b = b.flatten().float() - b.float().mean()
    return float((a * b).sum().abs() / (a.norm() * b.norm() + 1e-8))


def collect(manifest: Path, n: int, seed: int):
    torch.manual_seed(seed)
    ds3 = KidneyStone3DTrainDataset(manifest, "train", fg_prob=1.0, jitter=8, samples_per_epoch=1)
    data3 = []
    while len(data3) < n:
        s = ds3[0]
        if int(s["mask"].sum()) >= 4:
            data3.append((s["image"][None], s["mask"][None]))
    ds25 = KidneyStone25DTrainDataset(manifest, "train", jitter=8)
    rng = np.random.default_rng(seed)
    pos = [i for i, (_, _, p) in enumerate(ds25.samples) if p]
    data25 = []
    for _ in range(n):
        s = ds25[int(pos[rng.integers(len(pos))])]
        data25.append((s["image"][None], s["mask"][None]))
    return {"3D": data3, "2.5D": data25}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--kernels", type=int, nargs="+", action="append", help="kernel-size set; repeat to compare")
    p.add_argument("--samples", type=int, default=40)
    p.add_argument("--draws", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    kernel_sets = a.kernels or [[1, 3], [1]]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = collect(Path(a.manifest), a.samples, a.seed)

    print("| Model | Jądra GIN | Mediana zachowanego kontrastu | < 25% | < 10% | Kamień ciemniejszy od otoczenia "
          "| GIN zmienia wygląd (|r| < 0,99) |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for name, samples in data.items():
        for ks in kernel_sets:
            aug = GinIpaAugmenter(GinIpaConfig(kernel_sizes=tuple(ks)))
            gen = torch.Generator(device=dev).manual_seed(a.seed + 1)
            ratios, inverted, changed = [], 0, 0
            for image, mask in samples:
                c0, _ = stone_contrast(image, mask)
                image = image.to(dev)
                for _ in range(a.draws):
                    views = aug.views(image, gen)
                    c1, sign = stone_contrast(views["t1"], mask)
                    ratios.append(c1 / c0)
                    inverted += sign < 0
                    changed += abs_corr(views["g1"], image) < 0.99
            r = np.array(ratios)
            print(f"| {name} | {{{', '.join(map(str, ks))}}} | {np.median(r):.2f} | {np.mean(r < 0.25):.1%} | "
                  f"{np.mean(r < 0.10):.1%} | {inverted / len(r):.1%} | {changed / len(r):.1%} |", flush=True)


if __name__ == "__main__":
    main()
