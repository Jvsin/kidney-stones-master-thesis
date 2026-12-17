"""Preview what a trained checkpoint marks on full ROIs: one PNG per ROI + an HTML index.

For every ROI of the chosen split the model is run on the whole volume (the same sliding-window
inference as ``scripts/evaluate.py``). The prediction is compared with the ground truth object by
object (26-connectivity, as in ``src/training/metrics.py``):

* overview: axial and coronal maximum-intensity projections of the CT with GT and prediction MIPs,
* one tile pair per object (CT alone | CT + overlay) on the axial slice where the object is largest:
  missed GT stones first, then false-positive objects (largest first), then detected stones.

Overlay colours: yellow = TP voxels, red = FP voxels, cyan = FN voxels (missed part of a stone).
Objects: ``K1..`` stones from the mask (detected / missed, with the share of voxels covered),
``F1..`` false objects of the model (not touching any stone). Each ROI gets a plain-language
description (stones in the mask vs detected, by size class) in the PNG header and in ``index.html``.

Outputs go to ``<run>/eval/<dataset>_<split>_<checkpoint>/preview/`` (``index.html`` sorted from the
worst ROI). Probabilities are cached in ``preview/cache/`` so re-rendering does not rerun the model.
Run dirs are git-ignored; the Barlicki previews contain patient data - keep them local.

Quickest: ``.\\scripts\\podglad.ps1`` (all three test sets, opens the browser; ``-Prog 0.7``, ``-Zbior barlicki``).

Example::

    python scripts/visualize_predictions.py --checkpoint runs/laptop_test/chinese_resunet3d_varB/checkpoints/best_dicef1.pt --split test
    python scripts/visualize_predictions.py --checkpoint ... --split test \
        --manifest datasets/barlicki/06_zbior_koncowy/main/manifest.json
"""

from __future__ import annotations

import argparse
import html
import math
import sys
import webbrowser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessing import SPACING_ZYX_MM, binarize_stone_mask, load_roi_zyx  # noqa: E402
from src.models import build_model  # noqa: E402
from src.training.inference import predict_sample  # noqa: E402
from src.training.metrics import (  # noqa: E402
    CONNECTIVITY_26,
    VOXEL_VOLUME_MM3,
    compute_roi_metrics,
    size_category,
)
from src.training.trainer import TrainConfig, build_eval_dataset, model_kwargs  # noqa: E402
from src.training.trainer import dataset_name as dataset_tag  # noqa: E402
from scripts.evaluate import default_out_dir  # noqa: E402

WINDOW_HU = (-200.0, 1000.0)  # same clip as training
TILE_HALF = 24  # voxels -> 48x48 crop = 36 mm
COLORS = {"tp": (1.0, 0.85, 0.0), "fp": (1.0, 0.1, 0.1), "fn": (0.0, 0.9, 1.0)}


def ct_gray(img: np.ndarray) -> np.ndarray:
    lo, hi = WINDOW_HU
    return np.clip((img.astype(np.float32) - lo) / (hi - lo), 0, 1)


def overlay(gray: np.ndarray, pred: np.ndarray, gt: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    for key, m in (("tp", pred & gt), ("fp", pred & ~gt), ("fn", gt & ~pred)):
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(COLORS[key])
    return rgb


def crop2d(a: np.ndarray, cy: int, cx: int, half: int) -> np.ndarray:
    pad = [(half, half), (half, half)] + [(0, 0)] * (a.ndim - 2)
    a = np.pad(a, pad, mode="constant")
    return a[cy : cy + 2 * half, cx : cx + 2 * half]


SIZE_PL = {"small": "mały", "medium": "średni", "large": "duży"}
KIND_PL = {"TP": "wykryty", "FN": "POMINIĘTY", "FP": "fałszywy alarm"}


def objects(pred: np.ndarray, gt: np.ndarray, prob: np.ndarray) -> list[dict]:
    """GT stones (``TP`` detected / ``FN`` missed, ids K1.. by size) and false prediction objects
    (``FP``, ids F1.. by size), each with the axial slice where it is largest.
    Sorted for display: missed stones, false objects, detected stones."""
    gt_lab, n_gt = ndimage.label(gt, structure=CONNECTIVITY_26)
    pr_lab, n_pr = ndimage.label(pred, structure=CONNECTIVITY_26)

    def where(mask: np.ndarray) -> tuple[int, int, int]:
        z = int(mask.sum(axis=(1, 2)).argmax())
        ys, xs = np.nonzero(mask[z])
        return z, int(round(ys.mean())), int(round(xs.mean()))

    stones, false = [], []
    for sl, i in zip(ndimage.find_objects(gt_lab), range(1, n_gt + 1)):
        m = np.zeros_like(gt)
        m[sl] = gt_lab[sl] == i
        n_vox = int(m.sum())
        hit = int((m & pred).sum())
        vol = n_vox * VOXEL_VOLUME_MM3
        stones.append({"kind": "TP" if hit else "FN", "vol": vol, "size": size_category(vol),
                       "cov": hit / n_vox, "pmax": float(prob[m].max()), "pos": where(m)})
    for sl, i in zip(ndimage.find_objects(pr_lab), range(1, n_pr + 1)):
        m = np.zeros_like(pred)
        m[sl] = pr_lab[sl] == i
        if (m & gt).any():
            continue
        vol = int(m.sum()) * VOXEL_VOLUME_MM3
        false.append({"kind": "FP", "vol": vol, "size": size_category(vol), "cov": None,
                      "pmax": float(prob[m].max()), "pos": where(m)})
    for prefix, group in (("K", stones), ("F", false)):
        group.sort(key=lambda o: -o["vol"])
        for k, o in enumerate(group, 1):
            o["id"] = f"{prefix}{k}"
    order = {"FN": 0, "FP": 1, "TP": 2}
    return sorted(stones + false, key=lambda o: (order[o["kind"]], -o["vol"]))


def roi_summary(m: dict, objs: list[dict]) -> dict:
    stones = [o for o in objs if o["kind"] != "FP"]
    s = {
        "n_gt": len(stones),
        "tp": sum(o["kind"] == "TP" for o in objs),
        "fn": sum(o["kind"] == "FN" for o in objs),
        "fp": sum(o["kind"] == "FP" for o in objs),
        "fp_mm3": sum(o["vol"] for o in objs if o["kind"] == "FP"),
        "fp_pmax": max((o["pmax"] for o in objs if o["kind"] == "FP"), default=float("nan")),
        "n_pred": m["n_pred_objects"],
        "n_tp_pred": m["n_tp_pred_objects"],
        "dice": m["dice"],
        "gt_mm3": m["gt_volume_mm3"],
        "pred_mm3": m["pred_volume_mm3"],
    }
    for cat in SIZE_PL:
        s[f"gt_{cat}"] = sum(o["size"] == cat for o in stones)
        s[f"det_{cat}"] = sum(o["size"] == cat and o["kind"] == "TP" for o in stones)
    if s["n_gt"] == 0:
        s["verdict"] = ("ok", "Zdrowa nerka, model nic nie zaznaczył") if s["fp"] == 0 else \
            ("warn", f"Zdrowa nerka, ale model zaznaczył {s['fp']} {plural(s['fp'], 'obiekt', 'obiekty', 'obiektów')}")
    else:
        parts = ["wszystkie kamienie wykryte" if s["fn"] == 0 else
                 f"pominięte {s['fn']} z {s['n_gt']} {plural(s['n_gt'], 'kamienia', 'kamieni', 'kamieni')}"]
        parts.append("brak fałszywych alarmów" if s["fp"] == 0 else
                     f"{s['fp']} {plural(s['fp'], 'fałszywy alarm', 'fałszywe alarmy', 'fałszywych alarmów')}")
        level = "bad" if s["fn"] else ("warn" if s["fp"] else "ok")
        s["verdict"] = (level, ", ".join(parts).capitalize())
    return s


def plural(n: int, one: str, few: str, many: str) -> str:
    if n == 1:
        return one
    return few if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else many


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}%" if b else "—"


def describe(s: dict) -> list[str]:
    """Plain-language lines for one ROI (used in the PNG header and in the HTML)."""
    if s["n_gt"]:
        sizes = ", ".join(f"{SIZE_PL[c]} {s[f'det_{c}']}/{s[f'gt_{c}']}" for c in SIZE_PL if s[f"gt_{c}"])
        stones = (f"Kamienie wg maski (GT): {s['n_gt']}  →  wykryte {s['tp']} ({pct(s['tp'], s['n_gt'])}), "
                  f"pominięte {s['fn']}   [wykryte/wszystkie: {sizes}]")
    else:
        stones = "Kamienie wg maski (GT): 0 (zdrowa nerka)"
    model = (f"Model zaznaczył {s['n_pred']} {plural(s['n_pred'], 'obiekt', 'obiekty', 'obiektów')}: "
             f"{s['n_tp_pred']} na kamieniach, {s['fp']} fałszywych")
    if s["fp"]:
        model += f" (razem {s['fp_mm3']:.1f} mm³, najpewniejszy p = {s['fp_pmax']:.2f})"
    dice = "—" if math.isnan(s["dice"]) else f"{s['dice']:.3f}"
    vol = f"Dice {dice}   ·   objętość kamieni: w masce {s['gt_mm3']:.0f} mm³, zaznaczona {s['pred_mm3']:.0f} mm³"
    return [stones, model, vol, f"Ocena: {s['verdict'][1]}"]


VERDICT_COLORS = {"ok": "#1a7f37", "warn": "#b35900", "bad": "#c62828"}


def render_roi(path: Path, heading: str, lines: list[str], level: str, hu: np.ndarray, pred: np.ndarray,
               gt: np.ndarray, objs: list[dict], max_tiles: int) -> None:
    shown = objs[:max_tiles]
    n_tile_rows = math.ceil(len(shown) / 2)
    header_in = 1.75
    height = header_in + 3.6 + 3.1 * n_tile_rows
    fig = plt.figure(figsize=(12, height), dpi=90)
    gs = fig.add_gridspec(1 + n_tile_rows, 4, height_ratios=[1.35] + [1] * n_tile_rows, hspace=0.3)
    top = 1 - 0.12 / height
    fig.text(0.01, top, heading, fontsize=13, fontweight="bold", va="top")
    for k, line in enumerate(lines):
        last = k == len(lines) - 1
        fig.text(0.01, top - (0.32 + 0.24 * k) / height, line, fontsize=10, va="top",
                 color=VERDICT_COLORS[level] if last else "black", fontweight="bold" if last else "normal")

    sz, sy, _ = SPACING_ZYX_MM
    mip_ax = overlay(ct_gray(hu.max(axis=0)), pred.any(axis=0), gt.any(axis=0))
    mip_cor = overlay(ct_gray(hu.max(axis=1)), pred.any(axis=1), gt.any(axis=1))
    ax = fig.add_subplot(gs[0, 0:2])
    ax.imshow(mip_ax, interpolation="nearest")
    ax.set_title("cała nerka – rzut MIP osiowy", fontsize=9)
    for o in objs:
        _, y, x = o["pos"]
        ax.annotate(o["id"], (x, y), xytext=(x + 5, y - 5), color=COLORS[o["kind"].lower()], fontsize=7,
                    fontweight="bold")
    ax.axis("off")
    ax = fig.add_subplot(gs[0, 2:4])
    ax.imshow(mip_cor[::-1], interpolation="nearest", aspect=sz / sy)
    ax.set_title("cała nerka – rzut MIP czołowy", fontsize=9)
    ax.axis("off")

    for k, o in enumerate(shown):
        z, y, x = o["pos"]
        r, c = 1 + k // 2, (k % 2) * 2
        color = COLORS[o["kind"].lower()] if o["kind"] != "TP" else "black"
        a1 = fig.add_subplot(gs[r, c])
        a1.imshow(crop2d(ct_gray(hu[z]), y, x, TILE_HALF), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        a1.set_title(f"{o['id']}: {KIND_PL[o['kind']]}  (warstwa {z})", fontsize=8.5, color=color,
                     fontweight="bold")
        a1.axis("off")
        a2 = fig.add_subplot(gs[r, c + 1])
        a2.imshow(crop2d(overlay(ct_gray(hu[z]), pred[z], gt[z]), y, x, TILE_HALF), interpolation="nearest")
        info = f"{o['vol']:.1f} mm³ ({SIZE_PL[o['size']]})"
        info += f", pokrycie {o['cov']:.0%}" if o["cov"] is not None else ""
        a2.set_title(f"{info}, p = {o['pmax']:.2f}", fontsize=8)
        a2.axis("off")
    if len(objs) > max_tiles:
        fig.text(0.99, 0.005, f"+{len(objs) - max_tiles} obiektów niepokazanych (lista w index.html)",
                 ha="right", fontsize=8)
    fig.text(0.01, 0.005, "K = kamień z maski, F = fałszywy obiekt modelu  ·  żółty = trafienie, "
             "czerwony = fałszywy alarm, cyjan = część kamienia pominięta  ·  wycinki 36×36 mm", fontsize=8)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=1 - header_in / height, wspace=0.08)
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["val", "test", "all"], default="val")
    p.add_argument("--manifest", default=None, help="override the manifest from the config")
    p.add_argument("--out-dir", default=None, help="default: <run>/eval/<dataset>_<split>_<ckpt>/preview[_t<threshold>]")
    p.add_argument("--threshold", type=float, default=None,
                   help="default: from the config (0.5); another value -> folder preview_t<threshold>")
    p.add_argument("--max-rois", type=int, default=None)
    p.add_argument("--max-tiles", type=int, default=8, help="object tiles per ROI")
    p.add_argument("--open", action="store_true", help="open index.html in the browser when done")
    a = p.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    ckpt_path = Path(a.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = TrainConfig.from_dict(ckpt["config"])
    if a.manifest:
        cfg.manifest = a.manifest
    tag = dataset_tag(cfg.manifest)
    threshold = a.threshold if a.threshold is not None else cfg.threshold
    base = default_out_dir(ckpt_path, tag, a.split)
    suffix = "" if a.threshold is None or a.threshold == cfg.threshold else f"_t{threshold:.2f}"
    out_dir = Path(a.out_dir) if a.out_dir else base / f"preview{suffix}"
    cache = base / "preview" / "cache"  # shared by all thresholds: the model runs once
    cache.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_eval_dataset(cfg, a.split)
    n = len(dataset) if a.max_rois is None else min(a.max_rois, len(dataset))
    heading = f"{tag} / {a.split} / {ckpt_path.parent.parent.name} / {ckpt_path.stem} / próg {threshold:.2f}"
    print(f"{heading}  ({n} ROI)")
    tty = sys.stdout.isatty()
    model = None
    rows = []
    for idx in range(n):
        record = dataset.records[idx]
        rid = f"{record['patient_id']}_{record['side']}"
        cache_file = cache / f"{rid}.npz"
        status = "z cache" if cache_file.exists() else "inferencja"
        if tty:
            print(f"\r  {idx + 1}/{n}  {rid:<28} {status:<10}", end="", flush=True)
        elif idx + 1 in {round(n * q) for q in (0.25, 0.5, 0.75)}:
            print(f"  {idx + 1}/{n} ROI", flush=True)
        if cache_file.exists():
            prob = np.load(cache_file)["prob"].astype(np.float32)
        else:
            if model is None:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = build_model(cfg.model, **model_kwargs(cfg))
                model.load_state_dict(ckpt["model"])
                model.to(device).eval()
            prob = predict_sample(model, dataset[idx], cfg.model, tuple(cfg.patch_size), cfg.sw_overlap)
            np.savez_compressed(cache_file, prob=prob.astype(np.float16))
        hu_raw, mask_raw = load_roi_zyx(record, dataset.root)
        hu = np.asarray(hu_raw, dtype=np.float32)
        gt = binarize_stone_mask(np.asarray(mask_raw)).astype(bool)
        if gt.shape != prob.shape:
            raise ValueError(f"{rid}: GT {gt.shape} vs prob {prob.shape}")
        pred = prob >= threshold
        objs = objects(pred, gt, prob)
        s = roi_summary(compute_roi_metrics(pred, gt), objs)
        lines = describe(s)
        png = out_dir / f"{rid}.png"
        render_roi(png, f"{rid}   ·   {tag} / {a.split}   ·   próg {threshold:.2f}", lines, s["verdict"][0],
                   hu, pred, gt, objs, a.max_tiles)
        rows.append({"rid": rid, "png": png.name, "lines": lines, "objs": objs, **s})
    if tty:
        print("\r" + " " * 60 + "\r", end="")

    # worst first: missed stones, then many FP, then low Dice
    rows.sort(key=lambda r: (-r["fn"], -r["fp"], r["dice"] if not math.isnan(r["dice"]) else 2.0))
    write_index(out_dir / "index.html", heading, rows)

    n_gt, tp, fp = (sum(r[k] for r in rows) for k in ("n_gt", "tp", "fp"))
    healthy = [r for r in rows if r["n_gt"] == 0]
    dices = [r["dice"] for r in rows if r["n_gt"]]
    print(f"  kamienie:  wykryte {tp} z {n_gt} ({pct(tp, n_gt)}), pominięte {n_gt - tp}")
    print(f"  fałszywe:  {fp} obiektów; zdrowe nerki bez fałszywych alarmów "
          f"{sum(r['fp'] == 0 for r in healthy)}/{len(healthy)}")
    if dices:
        print(f"  Dice śr.:  {np.mean(dices):.3f}")
    print(f"  podgląd:   {(out_dir / 'index.html').resolve()}")
    if a.open:
        webbrowser.open((out_dir / "index.html").resolve().as_uri())


def cov_txt(o: dict) -> str:
    return "" if o["cov"] is None else f"{o['cov']:.0%}"


def write_index(path: Path, heading: str, rows: list[dict]) -> None:
    tot = {k: sum(r[k] for r in rows) for k in
           ("n_gt", "tp", "fn", "fp", *(f"{p}_{c}" for p in ("gt", "det") for c in SIZE_PL))}
    healthy = [r for r in rows if r["n_gt"] == 0]
    e = html.escape
    lines = [
        "<!DOCTYPE html><html lang='pl'><head><meta charset='utf-8'>",
        f"<title>{e(heading)}</title><style>",
        "body{font-family:system-ui,sans-serif;margin:16px 24px;background:#fafafa;color:#222}",
        "table{border-collapse:collapse;margin:8px 0 20px;font-size:13px}",
        "td,th{border:1px solid #ccc;padding:3px 8px;text-align:right}th{background:#eee;text-align:center}",
        "td.l{text-align:left}tr.bad td{background:#fde4e4}tr.warn td{background:#fff1d6}",
        ".ok{color:#1a7f37}.warn{color:#b35900}.bad{color:#c62828}",
        ".sum{display:flex;gap:16px;margin:10px 0}.box{background:#fff;border:1px solid #ddd;padding:8px 14px}",
        ".box b{display:block;font-size:22px}section{background:#fff;border:1px solid #ddd;padding:12px;margin:18px 0}",
        "section p{margin:2px 0}img{max-width:100%;margin-top:8px}h2{font-size:16px;margin:0 0 6px}",
        "</style></head><body>",
        f"<h1>{e(heading)}</h1>",
        "<div class='sum'>",
        f"<div class='box'>Kamienie wg maski<b>{tot['n_gt']}</b></div>",
        f"<div class='box'>Wykryte przez model<b>{tot['tp']} ({pct(tot['tp'], tot['n_gt'])})</b></div>",
        f"<div class='box'>Pominięte<b>{tot['fn']}</b></div>",
        f"<div class='box'>Fałszywe obiekty<b>{tot['fp']}</b></div>",
        f"<div class='box'>Zdrowe nerki bez fałszywych<b>{sum(r['fp'] == 0 for r in healthy)}/{len(healthy)}</b></div>",
        "</div>",
        "<p>Wykryte / wszystkie wg wielkości: "
        + ", ".join(f"{SIZE_PL[c]} {tot[f'det_{c}']}/{tot[f'gt_{c}']}" for c in SIZE_PL)
        + " (mały &lt; 28 mm³, średni 28–315 mm³, duży &gt; 315 mm³). Kamień jest wykryty, gdy model zaznaczył choć "
        "jeden jego woksel; obiekt fałszywy nie dotyka żadnego kamienia z maski. Kolejność: od najgorszych.</p>",
        "<table><tr><th rowspan=2>ROI</th><th rowspan=2>Ocena</th><th colspan=3>Kamienie</th>"
        "<th colspan=3>wykryte / wg maski</th><th rowspan=2>Fałszywe<br>obiekty</th><th rowspan=2>Dice</th>"
        "<th colspan=2>Objętość mm³</th></tr>",
        "<tr><th>wg maski</th><th>wykryte</th><th>pominięte</th><th>małe</th><th>średnie</th><th>duże</th>"
        "<th>maska</th><th>model</th></tr>",
    ]
    for r in rows:
        level, verdict = r["verdict"]
        d = "—" if math.isnan(r["dice"]) else f"{r['dice']:.3f}"
        sizes = "".join(f"<td>{r[f'det_{c}']}/{r[f'gt_{c}']}</td>" if r[f"gt_{c}"] else "<td></td>" for c in SIZE_PL)
        lines.append(
            f"<tr class='{level}'><td class='l'><a href='#{r['rid']}'>{r['rid']}</a></td>"
            f"<td class='l {level}'>{e(verdict)}</td><td>{r['n_gt']}</td><td>{r['tp']}</td><td>{r['fn']}</td>{sizes}"
            f"<td>{r['fp']}</td><td>{d}</td><td>{r['gt_mm3']:.0f}</td><td>{r['pred_mm3']:.0f}</td></tr>")
    lines.append("</table>")
    for r in rows:
        level = r["verdict"][0]
        body = "".join(f"<p class='{level}'><b>{e(t)}</b></p>" if t.startswith("Ocena") else f"<p>{e(t)}</p>"
                       for t in r["lines"])
        objs = sorted(r["objs"], key=lambda o: (o["id"][0] != "K", int(o["id"][1:])))
        table = ""
        if objs:
            table = ("<table><tr><th>obiekt</th><th>status</th><th>objętość mm³</th><th>wielkość</th>"
                     "<th>pokrycie przez model</th><th>max p</th><th>warstwa z</th></tr>" + "".join(
                         f"<tr><td class='l'>{o['id']}</td>"
                         f"<td class='l {'bad' if o['kind'] == 'FN' else 'warn' if o['kind'] == 'FP' else 'ok'}'>"
                         f"{KIND_PL[o['kind']]}</td><td>{o['vol']:.1f}</td><td>{SIZE_PL[o['size']]}</td>"
                         f"<td>{cov_txt(o)}</td>"
                         f"<td>{o['pmax']:.2f}</td><td>{o['pos'][0]}</td></tr>" for o in objs) + "</table>")
        lines.append(f"<section id='{r['rid']}'><h2>{r['rid']}</h2>{body}{table}"
                     f"<img loading='lazy' src='{r['png']}'></section>")
    lines.append("</body></html>")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
