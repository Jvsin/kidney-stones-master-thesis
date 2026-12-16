"""Training-time augmentation for variants B, C and D (run on the GPU, per batch).

All augmenters work on a batch that is already on the device and normalised:

* 3D Res U-Net: ``images (B, 1, D, H, W)``, ``masks (B, D, H, W)``;
* 2.5D U-Net3+: ``images (B, 3, H, W)`` (slices z-1, z, z+1), ``masks (B, H, W)`` (slice z).

The spatial dimensionality is ``masks.ndim - 1``. Spatial transforms act on all image
channels and on the mask together (masks: nearest neighbour); intensity transforms act
on the image only. Augmentation is applied to the training batch only - validation and
test data never pass through this module (Art. 7, Sec. 2.4).

Variants (details and sources in ``docs/augmentacje.md``):

* ``ClassicAugmenter`` - Variant B, classical random 3D/2D augmentation. Transformation
  types: Art. 15 Sec. IV-A (affine, elastic, brightness, contrast, gamma, Gaussian noise),
  Art. 3 Sec. 3.1.5 (rotation +-10 deg, horizontal flip), Art. 4 / Art. 2 (flip, rotation),
  Art. 8 Tab. I (smoothing). Probabilities and ranges not given in the articles are our own.
* ``GinIpaAugmenter`` - Variant C, causality-inspired augmentation of Art. 15:
  GIN (Sec. III-B, Eq. 4) + IPA (Sec. III-C, Eq. 6), returns two views T1(x), T2(x)
  for the loss of Eq. 3. The article is 2D; the 3D version (Conv3d, 3D B-spline field)
  is our extension.
* ``BucketAugmenter`` - Variant D, BucketAugment of Art. 8 (Sec. II-B, Alg. 1, Tab. I).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.data.preprocessing import SPACING_ZYX_MM

Tensor = torch.Tensor


# =========================================================================== helpers


def _spatial_ndim(masks: Tensor) -> int:
    nd = masks.ndim - 1
    if nd not in (2, 3):
        raise ValueError(f"masks must be (B, H, W) or (B, D, H, W), got {tuple(masks.shape)}")
    return nd


def _spacing_xyz(nd: int) -> tuple[float, ...]:
    """Physical voxel size in (x, y, z) order of ``affine_grid`` (mm)."""
    z, y, x = SPACING_ZYX_MM
    return (x, y, z) if nd == 3 else (x, y)


def _uniform(n: int, lo: float, hi: float, gen: torch.Generator, device: torch.device) -> Tensor:
    return lo + (hi - lo) * torch.rand(n, generator=gen, device=device)


def _bernoulli(n: int, p: float, gen: torch.Generator, device: torch.device) -> Tensor:
    if p <= 0:
        return torch.zeros(n, dtype=torch.bool, device=device)
    return torch.rand(n, generator=gen, device=device) < p


def _bc(values: Tensor, like: Tensor) -> Tensor:
    """Broadcast a per-sample vector ``(B,)`` against ``like (B, ...)``."""
    return values.view(-1, *([1] * (like.ndim - 1))).to(like.dtype)


def _select(flags: Tensor, new: Tensor, old: Tensor) -> Tensor:
    return torch.where(_bc(flags, new).bool(), new, old)


def _sample_dims(x: Tensor) -> tuple[int, ...]:
    return tuple(range(1, x.ndim))


# =========================================================================== filters


def _gauss_kernel(sigma: float, device: torch.device) -> Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    kernel = torch.exp(-(coords**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


def gaussian_blur(x: Tensor, sigma: float | Sequence[float]) -> Tensor:
    """Separable Gaussian filter of ``x (N, C, *S)`` (sigma in voxels, per spatial axis or one
    value for all); borders are replicated."""
    nd = x.ndim - 2
    sigmas = [float(sigma)] * nd if isinstance(sigma, (int, float)) else [float(s) for s in sigma]
    channels = x.shape[1]
    conv = F.conv3d if nd == 3 else F.conv2d
    out = x
    for axis, s in enumerate(sigmas):
        if s <= 0:
            continue
        k = _gauss_kernel(s, x.device)
        r = (k.numel() - 1) // 2
        shape = [1] * nd
        shape[axis] = k.numel()
        weight = k.view(1, 1, *shape).repeat(channels, 1, *([1] * nd))
        pad = [0, 0] * nd
        pad_index = 2 * (nd - 1 - axis)  # F.pad lists the last axis first
        pad[pad_index] = pad[pad_index + 1] = r
        out = conv(F.pad(out, pad, mode="replicate"), weight, groups=channels)
    return out


# =========================================================================== spatial


def _rotation_matrices(angles: Tensor) -> Tensor:
    """``angles (B, 3)`` around x, y, z (rad) -> ``(B, 3, 3)``; ``(B, 1)`` -> ``(B, 2, 2)``."""
    if angles.shape[1] == 1:
        c, s = torch.cos(angles[:, 0]), torch.sin(angles[:, 0])
        return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], 1)
    cx, sx = torch.cos(angles[:, 0]), torch.sin(angles[:, 0])
    cy, sy = torch.cos(angles[:, 1]), torch.sin(angles[:, 1])
    cz, sz = torch.cos(angles[:, 2]), torch.sin(angles[:, 2])
    one, zero = torch.ones_like(cx), torch.zeros_like(cx)
    rx = torch.stack([torch.stack([one, zero, zero], -1), torch.stack([zero, cx, -sx], -1),
                      torch.stack([zero, sx, cx], -1)], 1)
    ry = torch.stack([torch.stack([cy, zero, sy], -1), torch.stack([zero, one, zero], -1),
                      torch.stack([-sy, zero, cy], -1)], 1)
    rz = torch.stack([torch.stack([cz, -sz, zero], -1), torch.stack([sz, cz, zero], -1),
                      torch.stack([zero, zero, one], -1)], 1)
    return rz @ ry @ rx


def elastic_displacement(batch: int, size: Sequence[int], sigma: float, magnitude: Tensor,
                         gen: torch.Generator, device: torch.device) -> Tensor:
    """Random smooth displacement field in voxels, ``(B, nd, *S)`` with channels in (x, y, z) order.

    Same construction as MONAI ``Rand2DElastic`` / ``Rand3DElastic``: uniform noise in
    [-1, 1] smoothed with a Gaussian of ``sigma`` voxels and multiplied by ``magnitude``.
    """
    nd = len(size)
    noise = torch.rand((batch, nd, *size), generator=gen, device=device) * 2.0 - 1.0
    smooth = gaussian_blur(noise, sigma)
    return smooth * magnitude.view(-1, 1, *([1] * nd))


def spatial_transform(
    images: Tensor,
    masks: Tensor,
    apply: Tensor,
    angles: Tensor | None = None,
    scale: Tensor | None = None,
    shift_vox: Tensor | None = None,
    elastic: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """One resampling for rotation + isotropic zoom + translation + elastic displacement.

    * rotation and zoom are done in physical space (mm), so the anisotropic voxel
      (0.75 x 0.75 x 1.25 mm) is not distorted;
    * ``scale > 1`` enlarges the content (zoom in), ``shift_vox`` (B, nd) in (x, y, z) voxels;
    * ``elastic`` (B, nd, *S) displacement in voxels (``elastic_displacement``);
    * image: linear interpolation, outside of the patch filled with the patch minimum
      (= air / padding); mask: nearest neighbour;
    * samples with ``apply == False`` are returned unchanged (bit-exact).
    """
    nd = _spatial_ndim(masks)
    b = images.shape[0]
    device = images.device
    if not bool(apply.any()):
        return images, masks
    size = tuple(masks.shape[1:])  # (D, H, W) or (H, W)
    size_xyz = torch.tensor(size[::-1], dtype=torch.float32, device=device)
    half = size_xyz * torch.tensor(_spacing_xyz(nd), device=device) / 2.0

    linear = torch.eye(nd, device=device).expand(b, nd, nd).clone()
    if angles is not None:
        linear = _rotation_matrices(angles)
    if scale is not None:
        linear = linear / scale.view(-1, 1, 1)
    theta_lin = (1.0 / half).view(1, nd, 1) * linear * half.view(1, 1, nd)
    shift = torch.zeros(b, nd, device=device) if shift_vox is None else shift_vox * 2.0 / size_xyz
    theta = torch.cat([theta_lin, shift.unsqueeze(-1)], dim=2)
    grid = F.affine_grid(theta, (b, 1, *size), align_corners=False)
    if elastic is not None:
        disp = elastic * (2.0 / size_xyz).view(1, nd, *([1] * nd))
        grid = grid + disp.movedim(1, -1)

    low = images.amin(dim=_sample_dims(images), keepdim=True)
    warped = F.grid_sample(images - low, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + low
    warped_mask = F.grid_sample(masks.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros",
                                align_corners=False)[:, 0].round().to(masks.dtype)
    return _select(apply, warped, images), _select(apply, warped_mask, masks)


def keep_stones(old_images: Tensor, old_masks: Tensor, new_images: Tensor, new_masks: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Undo the spatial transform for samples whose stone disappeared (e.g. a 4-voxel stone
    moved out of the patch or lost by nearest-neighbour resampling). Returns the reverted flags."""
    had = old_masks.flatten(1).any(1)
    lost = had & ~new_masks.flatten(1).any(1)
    if bool(lost.any()):
        new_images = _select(lost, old_images, new_images)
        new_masks = _select(lost, old_masks, new_masks)
    return new_images, new_masks, lost


def flip_last_axis(images: Tensor, masks: Tensor, apply: Tensor) -> tuple[Tensor, Tensor]:
    """Left-right flip (x axis = last axis in both layouts); exact, no interpolation."""
    if not bool(apply.any()):
        return images, masks
    return _select(apply, images.flip(-1), images), _select(apply, masks.flip(-1), masks)


# =========================================================================== intensity


def adjust_brightness(x: Tensor, factor: Tensor) -> Tensor:
    return x * _bc(factor, x)


def adjust_contrast(x: Tensor, factor: Tensor) -> Tensor:
    mean = x.mean(dim=_sample_dims(x), keepdim=True)
    return (x - mean) * _bc(factor, x) + mean


def adjust_gamma(x: Tensor, gamma: Tensor) -> Tensor:
    """``((x - min) / range) ** gamma * range + min`` per sample (MONAI ``AdjustContrast``)."""
    low = x.amin(dim=_sample_dims(x), keepdim=True)
    rng = (x.amax(dim=_sample_dims(x), keepdim=True) - low).clamp_min(1e-6)
    return ((x - low) / rng).clamp(0, 1) ** _bc(gamma, x) * rng + low


def add_noise(x: Tensor, std: Tensor, gen: torch.Generator) -> Tensor:
    return x + torch.randn(x.shape, generator=gen, device=x.device) * _bc(std, x)


def shift_intensity(x: Tensor, offset: Tensor) -> Tensor:
    return x + _bc(offset, x)


def per_sample_blur(x: Tensor, sigma: Tensor, apply: Tensor) -> Tensor:
    """Gaussian smoothing with a per-sample sigma (voxels, all spatial axes)."""
    out = x.clone()
    for i in torch.nonzero(apply).flatten().tolist():
        out[i : i + 1] = gaussian_blur(x[i : i + 1], float(sigma[i]))
    return out


def per_sample_sharpen(x: Tensor, alpha: Tensor, apply: Tensor, sigma1: float | Sequence[float] | Tensor,
                       sigma2: float) -> Tensor:
    """MONAI ``GaussianSharpen`` formula: ``b1 = G(x, s1); b2 = G(b1, s2); out = b1 + alpha * (b1 - b2)``.

    ``sigma1``: one value, one value per spatial axis, or a per-sample tensor ``(B, n_axes)``.
    """
    out = x.clone()
    for i in torch.nonzero(apply).flatten().tolist():
        s1 = sigma1[i].tolist() if isinstance(sigma1, Tensor) else sigma1
        b1 = gaussian_blur(x[i : i + 1], s1)
        b2 = gaussian_blur(b1, sigma2)
        out[i : i + 1] = b1 + float(alpha[i]) * (b1 - b2)
    return out


def simulate_thick_slices(x: Tensor, factor: Tensor, apply: Tensor) -> Tensor:
    """Partial-volume / thicker-slice simulation along z (own addition, not from the articles).

    * 3D ``(B, 1, D, H, W)``: average-pool z to ``D / factor`` slices and interpolate back
      (a slice ``factor`` times thicker);
    * 2.5D ``(B, 3, H, W)``: a box filter of width ``factor`` slices across the 3 channels
      (z-1, z, z+1): weight ``1/f`` for the slice itself and ``(f-1)/(2f)`` for each
      neighbour (edge channels replicate themselves).
    """
    out = x.clone()
    idx = torch.nonzero(apply).flatten().tolist()
    if not idx:
        return out
    if x.ndim == 5:
        depth = x.shape[2]
        for i in idx:
            low = max(1, int(round(depth / float(factor[i]))))
            pooled = F.interpolate(x[i : i + 1], size=(low, *x.shape[3:]), mode="area")
            out[i : i + 1] = F.interpolate(pooled, size=x.shape[2:], mode="trilinear", align_corners=False)
        return out
    prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
    nxt = torch.cat([x[:, 1:], x[:, -1:]], dim=1)
    centre = 1.0 / _bc(factor, x)
    side = (1.0 - centre) / 2.0
    mixed = centre * x + side * (prev + nxt)
    return _select(apply, mixed, x)


# =========================================================================== Variant B


@dataclass
class ClassicAugConfig:
    """Variant B. ``p_*`` = probability per sample; ranges are sampled uniformly.

    Types of transformations: Art. 15 Sec. IV-A, Art. 3 Sec. 3.1.5, Art. 4, Art. 2, Art. 8.
    Probabilities and ranges marked "own" are not given in the articles.
    """

    p_flip: float = 0.5  # Art. 3 / Art. 2 / Art. 4: horizontal flip; p own
    p_affine: float = 0.5  # own
    rotation_deg: float = 10.0  # Art. 3 Sec. 3.1.5 and Art. 7: +-10 deg
    scale: tuple[float, float] = (0.9, 1.1)  # own
    p_elastic: float = 0.2  # type: Art. 15; p own
    elastic_sigma: float = 7.0  # voxels, own
    elastic_magnitude_3d: tuple[float, float] = (100.0, 200.0)  # own (~0.5-1 voxel displacement)
    elastic_magnitude_2d: tuple[float, float] = (30.0, 60.0)  # own (~0.7-1.4 pixel displacement)
    p_brightness: float = 0.15  # type: Art. 15; p, range own
    brightness: tuple[float, float] = (0.9, 1.1)
    p_contrast: float = 0.15  # type: Art. 15; p, range own
    contrast: tuple[float, float] = (0.75, 1.25)
    p_gamma: float = 0.15  # type: Art. 15; p, range own
    gamma: tuple[float, float] = (0.7, 1.5)
    p_noise: float = 0.15  # type: Art. 15; p, range own (0.03 = 36 HU in the [-200, 1000] window)
    noise_std: tuple[float, float] = (0.0, 0.03)
    p_blur: float = 0.1  # type: Art. 8 (smoothing); p, range own
    blur_sigma: tuple[float, float] = (0.5, 1.0)
    p_lowres: float = 0.0  # own addition (thick slices), off by default - decision D5
    lowres_factor: tuple[float, float] = (1.0, 2.0)


class ClassicAugmenter:
    """Variant B: spatial (flip, rotation + zoom, elastic; one resampling) then intensity."""

    dual_view = False

    def __init__(self, cfg: ClassicAugConfig | None = None) -> None:
        self.cfg = cfg or ClassicAugConfig()

    def __call__(self, images: Tensor, masks: Tensor, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        c = self.cfg
        nd = _spatial_ndim(masks)
        b, dev = images.shape[0], images.device
        size = tuple(masks.shape[1:])

        images, masks = flip_last_axis(images, masks, _bernoulli(b, c.p_flip, gen, dev))

        do_affine = _bernoulli(b, c.p_affine, gen, dev)
        do_elastic = _bernoulli(b, c.p_elastic, gen, dev)
        apply = do_affine | do_elastic
        if bool(apply.any()):
            n_rot = 3 if nd == 3 else 1
            limit = math.radians(c.rotation_deg)
            angles = (torch.rand(b, n_rot, generator=gen, device=dev) * 2 - 1) * limit * do_affine.float().unsqueeze(1)
            scale = torch.where(do_affine, _uniform(b, *c.scale, gen, dev), torch.ones(b, device=dev))
            mag_range = c.elastic_magnitude_3d if nd == 3 else c.elastic_magnitude_2d
            magnitude = _uniform(b, *mag_range, gen, dev) * do_elastic.float()
            elastic = elastic_displacement(b, size, c.elastic_sigma, magnitude, gen, dev) if bool(do_elastic.any()) else None
            new_images, new_masks = spatial_transform(images, masks, apply, angles, scale, None, elastic)
            images, masks, _ = keep_stones(images, masks, new_images, new_masks)

        images = _intensity_classic(images, c, gen)
        return images, masks


def _intensity_classic(x: Tensor, c: ClassicAugConfig, gen: torch.Generator) -> Tensor:
    b, dev = x.shape[0], x.device
    flags = _bernoulli(b, c.p_brightness, gen, dev)
    x = _select(flags, adjust_brightness(x, _uniform(b, *c.brightness, gen, dev)), x)
    flags = _bernoulli(b, c.p_contrast, gen, dev)
    x = _select(flags, adjust_contrast(x, _uniform(b, *c.contrast, gen, dev)), x)
    flags = _bernoulli(b, c.p_gamma, gen, dev)
    x = _select(flags, adjust_gamma(x, _uniform(b, *c.gamma, gen, dev)), x)
    flags = _bernoulli(b, c.p_noise, gen, dev)
    x = _select(flags, add_noise(x, _uniform(b, *c.noise_std, gen, dev), gen), x)
    flags = _bernoulli(b, c.p_blur, gen, dev)
    x = per_sample_blur(x, _uniform(b, *c.blur_sigma, gen, dev), flags)
    flags = _bernoulli(b, c.p_lowres, gen, dev)
    x = simulate_thick_slices(x, _uniform(b, *c.lowres_factor, gen, dev), flags)
    return x


# =========================================================================== Variant C


@dataclass
class GinIpaConfig:
    """Art. 15: GIN default 4 layers, 2 hidden channels (Tab. III); IPA control-point
    spacing 1/4 of the image length (Sec. III-C-5)."""

    n_layers: int = 4
    hidden_channels: int = 2
    # Art. 15 Sec. III-B only says "small receptive fields". Default 1 (pixel-wise random
    # non-linear intensity mapping) - own decision 2026-12-15: with {1, 3} the random 3x3x3
    # filters smear or turn small stones into rings (3D: 28.8% of draws keep < 25% of the stone
    # contrast vs 6.3% with {1}; scripts/measure_gin_contrast.py, docs/augmentacje.md 6.5).
    kernel_sizes: tuple[int, ...] = (1,)
    negative_slope: float = 0.2  # Leaky ReLU slope not given in the article - own
    ipa_spacing: float = 0.25  # Sec. III-C-5
    use_ipa: bool = True  # False -> GIN only (two independent GIN views)


class GIN:
    """Global Intensity Non-linear augmentation (Art. 15 Sec. III-B, Eq. 4).

    A shallow random network ``g_Net``: ``n_layers`` convolutions with kernels drawn from
    N(0, 1) anew for every image and every call, Leaky ReLU between layers, no
    down-sampling. Output: ``alpha * g_Net(x) + (1 - alpha) * x`` with ``alpha ~ U(0, 1)``,
    rescaled to the Frobenius norm of ``x``.

    All channels of one sample get the SAME random network applied channel-wise: the
    3 channels of a 2.5D input are neighbouring slices of one acquisition (in Art. 15 the
    3 channels were copies of one slice, so this is equivalent there). 3D input uses
    Conv3d (own extension of the 2D method).
    """

    def __init__(self, cfg: GinIpaConfig | None = None) -> None:
        self.cfg = cfg or GinIpaConfig()

    def network(self, x: Tensor, gen: torch.Generator) -> Tensor:
        c = self.cfg
        b, ch = x.shape[:2]
        nd = x.ndim - 2
        conv = F.conv3d if nd == 3 else F.conv2d
        # samples -> channel groups, image channels (slices) -> batch: one network per sample
        h = x.transpose(0, 1)  # (C, B, *S)
        in_ch = 1
        for layer in range(c.n_layers):
            out_ch = 1 if layer == c.n_layers - 1 else c.hidden_channels
            pick = int(torch.randint(len(c.kernel_sizes), (1,), generator=gen, device=gen.device).item())
            k = c.kernel_sizes[pick]
            weight = torch.randn((b * out_ch, in_ch, *([k] * nd)), generator=gen, device=x.device)
            h = conv(h, weight, padding=k // 2, groups=b)
            if layer < c.n_layers - 1:
                h = F.leaky_relu(h, c.negative_slope)
            in_ch = out_ch
        return h.transpose(0, 1)  # (B, C, *S)

    def __call__(self, x: Tensor, gen: torch.Generator) -> Tensor:
        """Eq. 4 on the per-sample standardised image, then back to the input scale.

        Art. 15 (Sec. IV-A) feeds GIN with scans normalised to zero mean and unit variance.
        This matters: ``g_Net`` has no bias, so it is positively homogeneous; on non-negative
        input (our ``minmax`` [0, 1]) every such network reduces to ``k * x`` and, after the
        Frobenius renormalisation, GIN would only return +-x. Centring puts the kinks of the
        piecewise-linear mapping inside the intensity range. Mapping back to the input mean/std
        (own detail) keeps the output in the same range as variants A/B/D.
        """
        b = x.shape[0]
        dims = _sample_dims(x)
        mean = x.mean(dim=dims, keepdim=True)
        std = x.std(dim=dims, keepdim=True).clamp_min(1e-6)
        z = (x - mean) / std
        net = self.network(z, gen)
        alpha = _bc(torch.rand(b, generator=gen, device=x.device), z)
        mixed = alpha * net + (1.0 - alpha) * z
        norm_z = z.pow(2).sum(dim=dims, keepdim=True).sqrt()
        norm_m = mixed.pow(2).sum(dim=dims, keepdim=True).sqrt().clamp_min(1e-8)
        return mixed / norm_m * norm_z * std + mean


def _bspline_weights(n_out: int, spacing: float, device: torch.device) -> Tensor:
    """``(n_out, n_ctrl)`` cubic B-spline interpolation matrix for control points every ``spacing``."""
    t = torch.arange(n_out, device=device, dtype=torch.float32) / spacing
    base = torch.floor(t)
    u = t - base
    n_ctrl = int(base.max().item()) + 4
    w = torch.stack([
        (1 - u) ** 3 / 6,
        (3 * u**3 - 6 * u**2 + 4) / 6,
        (-3 * u**3 + 3 * u**2 + 3 * u + 1) / 6,
        u**3 / 6,
    ], dim=1)
    mat = torch.zeros(n_out, n_ctrl, device=device)
    for k in range(4):
        mat.scatter_add_(1, (base.long() + k).unsqueeze(1), w[:, k : k + 1])
    return mat


def pseudo_correlation_map(batch: int, size: Sequence[int], spacing_frac: float, gen: torch.Generator,
                           device: torch.device) -> Tensor:
    """IPA blending map ``b`` in [0, 1], ``(B, 1, *S)`` (Art. 15 Sec. III-C-5, Fig. 5-B).

    Random values U(0, 1) on a lattice of control points (spacing = ``spacing_frac`` of the
    image length per axis), interpolated with cubic B-splines -> a smooth, low-frequency field.
    A B-spline is a convex combination of the control values, so the field stays in [0, 1].
    """
    mats = [_bspline_weights(n, max(1.0, spacing_frac * n), device) for n in size]
    ctrl = torch.rand((batch, *[m.shape[1] for m in mats]), generator=gen, device=device)
    if len(size) == 2:
        field = torch.einsum("bij,yi,xj->byx", ctrl, mats[0], mats[1])
    else:
        field = torch.einsum("bijk,zi,yj,xk->bzyx", ctrl, mats[0], mats[1], mats[2])
    return field.unsqueeze(1).clamp(0.0, 1.0)


class GinIpaAugmenter:
    """Variant C: (optional Variant B) -> GIN + IPA -> two views (Art. 15 Eq. 6, Alg. 1).

    ``T1 = g1(x) * b + g2(x) * (1 - b)``, ``T2 = g1(x) * (1 - b) + g2(x) * b``, with ``g1, g2``
    two independent GIN transformations and ``b`` a pseudo-correlation map. Geometry is
    shared by both views (classical spatial augmentation is applied before GIN), so the
    predictions are voxel-aligned for the KL term of Eq. 3.
    """

    dual_view = True

    def __init__(self, cfg: GinIpaConfig | None = None, classic: ClassicAugmenter | None = None) -> None:
        self.cfg = cfg or GinIpaConfig()
        self.gin = GIN(self.cfg)
        self.classic = classic

    def views(self, images: Tensor, gen: torch.Generator) -> dict[str, Tensor]:
        """All intermediate images (used by the visualisation script)."""
        g1 = self.gin(images, gen)
        g2 = self.gin(images, gen)
        if not self.cfg.use_ipa:
            return {"g1": g1, "g2": g2, "t1": g1, "t2": g2}
        size = tuple(images.shape[2:])
        b = pseudo_correlation_map(images.shape[0], size, self.cfg.ipa_spacing, gen, images.device)
        return {"g1": g1, "g2": g2, "b": b, "t1": g1 * b + g2 * (1 - b), "t2": g1 * (1 - b) + g2 * b}

    def __call__(self, images: Tensor, masks: Tensor, gen: torch.Generator) -> tuple[tuple[Tensor, Tensor], Tensor]:
        if self.classic is not None:
            images, masks = self.classic(images, masks, gen)
        v = self.views(images, gen)
        return (v["t1"], v["t2"]), masks


# =========================================================================== Variant D


# Art. 8 Tab. I: (minimum, maximum) magnitude; each range split into 15 bins (Sec. II-B-1).
BUCKET_OP_RANGES_ART8: dict[str, tuple[float, float] | None] = {
    "identity": None,
    "translation": (0.0, 10.0),  # voxels, shift ~ U(-m, m) per axis
    "elastic": (50.0, 150.0),  # MONAI-style magnitude (see elastic_displacement)
    "zoom": (1.0, 2.0),  # zoom factor ~ U(1, m)
    "rotation": (0.0, 0.52),  # rad, ~ U(-m, m) per axis
    "intensity": (0.1, 1.0),  # additive offset ~ U(-m, m)
    "contrast": (1.0, 5.0),  # gamma ~ U(1, m)
    "sharpening": (10.0, 30.0),  # alpha of RandGaussianSharpen (its default range)
    "smoothing": (0.1, 2.0),  # Gaussian sigma (voxels)
    "gaussian_noise": (0.1, 0.3),  # noise std
}
# Softened for small objects (decision 2026-12-15, docs/augmentacje.md 7.4): only the operations that
# measurably erase stones are changed - noise (Tab. I max 0.3 = 360 HU: 82% of 3D draws lose > 75% of
# the stone contrast -> 0.05 = 60 HU: 1%) and smoothing (sigma 2: 20% -> sigma 1: 0%). Real noise in the
# kidney is ~18 HU (0.015). The other ranges keep Tab. I (measured: no stone loss).
BUCKET_OP_RANGES_SMALL: dict[str, tuple[float, float] | None] = {
    **BUCKET_OP_RANGES_ART8,
    "smoothing": (0.1, 1.0),
    "gaussian_noise": (0.01, 0.05),
}
BUCKET_RANGE_PROFILES: dict[str, dict[str, tuple[float, float] | None]] = {
    "small_objects": BUCKET_OP_RANGES_SMALL,  # default
    "art8": BUCKET_OP_RANGES_ART8,  # literal Tab. I (ablation)
}
BUCKET_OP_RANGES = BUCKET_OP_RANGES_SMALL  # default profile
BUCKET_OPS: tuple[str, ...] = tuple(BUCKET_OP_RANGES_ART8)
SPATIAL_OPS = {"translation", "elastic", "zoom", "rotation"}
N_BINS = 15
# "sharpening" = MONAI RandGaussianSharpen (decision D14, 2026-12-15): its default alpha range (10, 30) is
# exactly Art. 8 Tab. I; defaults sigma1 ~ U(0.5, 1.0) per axis, sigma2 = 0.5. The deterministic
# GaussianSharpen (sigma1 = 3, sigma2 = 1) used before first blurred ~5-voxel stones away (17% of 3D draws
# lost > 75% of the stone contrast vs 0%; docs/augmentacje.md 7.4). Alpha = the bucket's fixed magnitude.
SHARPEN_SIGMA1_RANGE = (0.5, 1.0)
SHARPEN_SIGMA2 = 0.5
BUCKET_ELASTIC_SIGMA = 7.0  # not given in Art. 8 - own


def apply_bucket_ops(images: Tensor, masks: Tensor, ops: Sequence[tuple[str, float]], gen: torch.Generator,
                     intensity_scale: float = 1.0) -> tuple[Tensor, Tensor]:
    """Apply a list of ``(operation, magnitude)`` with probability 1 (Art. 8 Sec. II-B-1).

    Spatial operations are composed into ONE resampling (fewer interpolations; own
    implementation choice), then intensity operations run in the bucket order.
    Parameters are drawn per sample from the range defined by the magnitude.
    ``intensity_scale`` multiplies the additive intensity magnitudes (offset, noise std).
    """
    nd = _spatial_ndim(masks)
    b, dev = images.shape[0], images.device
    size = tuple(masks.shape[1:])
    names = [name for name, _ in ops]
    unknown = set(names) - set(BUCKET_OPS)
    if unknown:
        raise ValueError(f"Unknown bucket operations: {sorted(unknown)}")

    spatial = {name: mag for name, mag in ops if name in SPATIAL_OPS}
    if spatial:
        ones = torch.ones(b, dtype=torch.bool, device=dev)
        n_rot = 3 if nd == 3 else 1
        angles = scale = shift = elastic = None
        if "rotation" in spatial:
            angles = (torch.rand(b, n_rot, generator=gen, device=dev) * 2 - 1) * spatial["rotation"]
        if "zoom" in spatial:
            scale = _uniform(b, 1.0, spatial["zoom"], gen, dev)
        if "translation" in spatial:
            shift = (torch.rand(b, nd, generator=gen, device=dev) * 2 - 1) * spatial["translation"]
        if "elastic" in spatial:
            magnitude = torch.full((b,), spatial["elastic"], device=dev)
            elastic = elastic_displacement(b, size, BUCKET_ELASTIC_SIGMA, magnitude, gen, dev)
        new_images, new_masks = spatial_transform(images, masks, ones, angles, scale, shift, elastic)
        images, masks, _ = keep_stones(images, masks, new_images, new_masks)

    all_samples = torch.ones(b, dtype=torch.bool, device=dev)
    for name, mag in ops:
        if name == "intensity":
            images = shift_intensity(images, (torch.rand(b, generator=gen, device=dev) * 2 - 1) * mag * intensity_scale)
        elif name == "contrast":
            images = adjust_gamma(images, _uniform(b, 1.0, mag, gen, dev))
        elif name == "sharpening":
            sigma1 = _uniform(b * nd, *SHARPEN_SIGMA1_RANGE, gen, dev).view(b, nd)
            images = per_sample_sharpen(images, torch.full((b,), mag, device=dev), all_samples, sigma1, SHARPEN_SIGMA2)
        elif name == "smoothing":
            images = per_sample_blur(images, torch.full((b,), mag, device=dev), all_samples)
        elif name == "gaussian_noise":
            images = add_noise(images, torch.full((b,), mag * intensity_scale, device=dev), gen)
    return images, masks


class BucketAugmenter:
    """Variant D: BucketAugment (Art. 8, Alg. 1).

    * ``n_buckets`` buckets of ``n_ops`` operations drawn at start (without repetition inside
      a bucket - own choice); every operation gets a fixed magnitude drawn from 15 bins of its
      range; application probability 1. Default ``n_buckets=10, n_ops=5`` (Sec. III).
      ``ranges``: ``"small_objects"`` (default, noise and smoothing softened) or ``"art8"`` (Tab. I).
    * After every validation (every K epochs): if ``L_new > L_prev`` -> ``Q[c] -= 1`` and switch to
      the next bucket in order; otherwise ``Q[c] += 1`` (Alg. 1 lines 9-13); ``L_prev = L_new``.
    """

    dual_view = False

    def __init__(self, n_buckets: int = 10, n_ops: int = 5, seed: int = 0, intensity_scale: float = 1.0,
                 ranges: str = "small_objects") -> None:
        if n_buckets < 1 or not 1 <= n_ops <= len(BUCKET_OPS):
            raise ValueError("n_buckets must be >= 1 and 1 <= n_ops <= 10")
        if ranges not in BUCKET_RANGE_PROFILES:
            raise ValueError(f"ranges must be one of {sorted(BUCKET_RANGE_PROFILES)}, got {ranges!r}")
        rng = np.random.default_rng(seed)
        self.ranges = ranges
        op_ranges = BUCKET_RANGE_PROFILES[ranges]
        self.intensity_scale = float(intensity_scale)
        self.buckets: list[list[tuple[str, float]]] = []
        for _ in range(n_buckets):
            chosen = rng.choice(len(BUCKET_OPS), size=n_ops, replace=False)
            bucket = []
            for idx in chosen:
                name = BUCKET_OPS[int(idx)]
                rng_range = op_ranges[name]
                mag = 0.0 if rng_range is None else float(np.linspace(*rng_range, N_BINS)[rng.integers(N_BINS)])
                bucket.append((name, round(mag, 6)))
            self.buckets.append(bucket)
        self.q = [0] * n_buckets
        self.current = int(rng.integers(n_buckets))  # Alg. 1 line 6: random initial bucket
        self.l_prev = 1000.0  # Alg. 1 line 4
        self.history: list[dict[str, Any]] = []

    def __call__(self, images: Tensor, masks: Tensor, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        return apply_bucket_ops(images, masks, self.buckets[self.current], gen, self.intensity_scale)

    def update(self, val_loss: float, epoch: int | None = None) -> dict[str, Any]:
        """Reward step after a validation round (Alg. 1 lines 8-14)."""
        bucket = self.current
        if val_loss > self.l_prev:
            reward = -1
            self.q[bucket] -= 1
            self.current = (bucket + 1) % len(self.buckets)
        else:
            reward = 1 if val_loss < self.l_prev else 0
            self.q[bucket] += 1
        entry = {"epoch": epoch, "bucket": bucket, "val_loss": float(val_loss), "prev_loss": float(self.l_prev),
                 "reward": reward, "next_bucket": self.current}
        self.l_prev = float(val_loss)
        self.history.append(entry)
        return entry

    def state_dict(self) -> dict[str, Any]:
        return {"buckets": [[list(op) for op in b] for b in self.buckets], "q": list(self.q), "current": self.current,
                "l_prev": self.l_prev, "history": list(self.history), "intensity_scale": self.intensity_scale,
                "ranges": self.ranges}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.buckets = [[(str(n), float(m)) for n, m in b] for b in state["buckets"]]
        self.q = [int(v) for v in state["q"]]
        self.current = int(state["current"])
        self.l_prev = float(state["l_prev"])
        self.history = list(state.get("history", []))
        self.intensity_scale = float(state.get("intensity_scale", self.intensity_scale))
        self.ranges = str(state.get("ranges", self.ranges))


def describe(obj: Any) -> dict[str, Any]:
    """Configuration of an augmenter for ``config.json``."""
    if isinstance(obj, ClassicAugmenter):
        return {"type": "classic", **asdict(obj.cfg)}
    if isinstance(obj, GinIpaAugmenter):
        return {"type": "gin_ipa", **asdict(obj.cfg), "classic": describe(obj.classic) if obj.classic else None}
    if isinstance(obj, BucketAugmenter):
        return {"type": "bucket", "ranges": obj.ranges, "op_ranges": BUCKET_RANGE_PROFILES[obj.ranges],
                "buckets": obj.buckets, "intensity_scale": obj.intensity_scale}
    return {"type": None}
