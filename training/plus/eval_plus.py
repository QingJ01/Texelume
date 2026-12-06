"""Evaluate Texelume Plus candidates on val or test sets (PSNR, SSIM, held-out LPIPS, HF/Laplacian energy, clips)."""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw

import sys
ROOT = Path(os.environ.get("TEXELUME_WORKSPACE", Path(__file__).resolve().parents[3]))
os.environ.setdefault("TORCH_HOME", str(ROOT / "work/domain-audit/perceptual"))
sys.path.insert(0, str(ROOT / "Texelume/code"))
from model import load_checkpoint

R1_DATA = ROOT / "work/texelume-4x/data"
R2_DATA = ROOT / "work/texelume-4x-r2/data"
R3_DATA = ROOT / "work/texelume-general-r3/data"
LPIPS_SQUEEZE = ROOT / "work/domain-audit/perceptual/squeeze_linear.pth"


def load_im(p: Path) -> torch.Tensor:
    with Image.open(p) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def y_channel(t: torch.Tensor) -> torch.Tensor:
    return 0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2]


def psnr_y(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = (y_channel(a) - y_channel(b)).square().mean().item()
    return -10.0 * np.log10(max(mse, 1e-12))


def ssim_y(a: torch.Tensor, b: torch.Tensor) -> float:
    ya = y_channel(a)[None, None]
    yb = y_channel(b)[None, None]
    # 11x11 Gaussian window (sigma=1.5)
    coords = torch.arange(11, dtype=torch.float32) - 5.0
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    win = (g[:, None] * g[None, :])[None, None]
    ma = F.conv2d(ya, win)
    mb = F.conv2d(yb, win)
    va = (F.conv2d(ya * ya, win) - ma.square()).clamp_min(0)
    vb = (F.conv2d(yb * yb, win) - mb.square()).clamp_min(0)
    cov = F.conv2d(ya * yb, win) - ma * mb
    val = ((2 * ma * mb + 1e-4) * (2 * cov + 9e-4)) / ((ma.square() + mb.square() + 1e-4) * (va + vb + 9e-4))
    return float(val.mean().item())


def freq_metrics(t: torch.Tensor):
    y = y_channel(t)
    y0 = y - y.mean()
    fft = torch.fft.fftshift(torch.fft.fft2(y0))
    psd = fft.abs().square()
    H, W = y.shape
    yy, xx = torch.meshgrid(torch.arange(H) - H / 2.0, torch.arange(W) - W / 2.0, indexing="ij")
    r = torch.sqrt((yy / (H / 2.0)) ** 2 + (xx / (W / 2.0)) ** 2)
    hf = psd[(r >= 0.50) & (r <= 1.0)].mean().item()
    lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    lap = F.conv2d(y[None, None], lap_k).abs().mean().item()
    return hf, lap


@torch.inference_mode()
def infer_tiled(net, lq: torch.Tensor, device: str, tile: int = 192) -> torch.Tensor:
    _, H, W = lq.shape
    if H <= tile and W <= tile:
        return net(lq.unsqueeze(0).to(device))[0].clamp(0, 1).cpu()
    overlap = (len(net.body) + 1) // 2
    out = torch.zeros(3, H * 4, W * 4, dtype=torch.float32)
    for y in range(0, H, tile):
        for x in range(0, W, tile):
            r, b = min(x + tile, W), min(y + tile, H)
            l, t = max(0, x - overlap), max(0, y - overlap)
            crop = lq[:, t : min(H, b + overlap), l : min(W, r + overlap)].unsqueeze(0).to(device)
            hi = net(crop)[0].clamp(0, 1).cpu()
            out[:, y * 4 : b * 4, x * 4 : r * 4] = hi[:, (y - t) * 4 : (b - t) * 4, (x - l) * 4 : (r - l) * 4]
    return out


def get_pairs(split: str):
    pairs = {}
    if split == "val":
        r1 = json.loads((R1_DATA / "manifest.json").read_text())
        pairs["val_regular"] = [(R1_DATA / r["lq"], R1_DATA / r["gt"]) for r in r1 if r["split"] == "val" and r["domain"] == "regular"]
        pairs["val_animation"] = [(R1_DATA / r["lq"], R1_DATA / r["gt"]) for r in r1 if r["split"] == "val" and r["domain"] == "animation"]
        cam = [r for r in json.loads((R2_DATA / "camera.json").read_text()) if r["split"] == "val"]
        pairs["val_camera"] = [(R2_DATA / r["lq"], R2_DATA / r["gt"]) for r in cam]
    elif split == "test":
        r3f = json.loads((R3_DATA / "fresh.json").read_text())
        pairs["r3_regular"] = [(R3_DATA / r["lq"], R3_DATA / r["gt"]) for r in r3f if r["domain"] == "regular"]
        pairs["r3_animation"] = [(R3_DATA / r["lq"], R3_DATA / r["gt"]) for r in r3f if r["domain"] == "animation"]
        r3c = json.loads((R3_DATA / "camera.json").read_text())
        pairs["r3_camera"] = [(R3_DATA / r["lq"], R3_DATA / r["gt"]) for r in r3c]
        r2f = json.loads((R2_DATA / "fresh.json").read_text())
        pairs["r2_regular"] = [(R2_DATA / r["lq"], R2_DATA / r["gt"]) for r in r2f if r["domain"] == "regular"]
        pairs["r2_animation"] = [(R2_DATA / r["lq"], R2_DATA / r["gt"]) for r in r2f if r["domain"] == "animation"]
        r2c = [r for r in json.loads((R2_DATA / "camera.json").read_text()) if r["split"] == "test"]
        pairs["r2_camera"] = [(R2_DATA / r["lq"], R2_DATA / r["gt"]) for r in r2c]
    else:
        raise ValueError(split)
    return pairs


def center_crop_if_large(lq: torch.Tensor, gt: torch.Tensor, max_lq: int = 96):
    _, h, w = lq.shape
    if h <= max_lq and w <= max_lq:
        return lq, gt
    ch, cw = h // 2, w // 2
    half = max_lq // 2
    y0, x0 = max(0, ch - half), max(0, cw - half)
    y1, x1 = min(h, y0 + max_lq), min(w, x0 + max_lq)
    return lq[:, y0:y1, x0:x1], gt[:, y0 * 4 : y1 * 4, x0 * 4 : x1 * 4]


@torch.inference_mode()
def evaluate_models(model_specs: list, split: str, device: str, max_per_group: int = 0, save_grid: Path | None = None):
    import lpips
    perceptual = lpips.LPIPS(net="squeeze", version="0.1", model_path=str(LPIPS_SQUEEZE), verbose=False).to(device).eval()

    pairs_by_group = get_pairs(split)
    if max_per_group > 0:
        for k in list(pairs_by_group):
            # strided sample across kinds
            lst = pairs_by_group[k]
            step = max(1, len(lst) // max_per_group)
            pairs_by_group[k] = lst[::step][:max_per_group]

    # Preload tensors once
    loaded = {}
    for gname, plist in pairs_by_group.items():
        items = []
        for p_lq, p_gt in plist:
            lq, gt = load_im(p_lq), load_im(p_gt)
            if "camera" in gname:
                lq, gt = center_crop_if_large(lq, gt, max_lq=96)
            gt_c = gt[:, 4:-4, 4:-4]
            gt_hf, gt_lap = freq_metrics(gt_c)
            items.append((lq, gt, gt_c, gt_hf, gt_lap, p_lq.name))
        loaded[gname] = items

    results = {}
    grid_samples = defaultdict(dict)  # sample_idx -> {model_name: Image}

    # Choose up to 6 visual grid samples across groups
    grid_keys = []
    for gname in pairs_by_group:
        if len(loaded[gname]) >= 2:
            grid_keys.append((gname, 0))
            grid_keys.append((gname, min(5, len(loaded[gname]) - 1)))
        elif loaded[gname]:
            grid_keys.append((gname, 0))
    grid_keys = grid_keys[:6]

    for label, path, depth in model_specs:
        net = load_checkpoint(path, depth).to(device).eval()
        res = {}
        for gname, items in loaded.items():
            psnrs, ssims, lpipss, hfs, laps = [], [], [], [], []
            for idx, (lq, gt, gt_c, gt_hf, gt_lap, fname) in enumerate(items):
                out = infer_tiled(net, lq, device)
                # 8-bit quantization for fair real-world score
                out_q = (out * 255.0).round() / 255.0
                oc = out_q[:, 4:-4, 4:-4]
                psnrs.append(psnr_y(oc, gt_c))
                ssims.append(ssim_y(oc, gt_c))
                lp = perceptual(2 * oc.unsqueeze(0).to(device) - 1, 2 * gt_c.unsqueeze(0).to(device) - 1).item()
                lpipss.append(lp)
                hf, lap = freq_metrics(oc)
                hfs.append(hf / (gt_hf + 1e-12))
                laps.append(lap / (gt_lap + 1e-12))
                if save_grid is not None and (gname, idx) in grid_keys:
                    grid_samples[(gname, idx)][label] = Image.fromarray((oc.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
                    if "GT" not in grid_samples[(gname, idx)]:
                        grid_samples[(gname, idx)]["GT"] = Image.fromarray((gt_c.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
                        lq_up = F.interpolate(lq.unsqueeze(0), size=gt.shape[-2:], mode="bicubic", align_corners=False)[0].clamp(0, 1)[:, 4:-4, 4:-4]
                        grid_samples[(gname, idx)]["LR"] = Image.fromarray((lq_up.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
            res[gname] = dict(
                n=len(items),
                psnr=round(float(np.mean(psnrs)), 3),
                ssim=round(float(np.mean(ssims)), 5),
                lpips=round(float(np.mean(lpipss)), 5),
                hf_ratio=round(float(np.mean(hfs)), 3),
                lap_ratio=round(float(np.mean(laps)), 3),
            )
        results[label] = res
        del net
        if device == "mps":
            torch.mps.empty_cache()

    if save_grid is not None and grid_keys:
        cols = ["LR"] + [s[0] for s in model_specs] + ["GT"]
        cell = 224
        pad = 8
        head_h = 28
        W = pad + len(cols) * (cell + pad)
        H = head_h + pad + len(grid_keys) * (cell + pad)
        canvas = Image.new("RGB", (W, H), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        for ci, cname in enumerate(cols):
            draw.text((pad + ci * (cell + pad) + 4, 6), cname, fill=(20, 20, 20))
        for ri, gk in enumerate(grid_keys):
            y = head_h + pad + ri * (cell + pad)
            for ci, cname in enumerate(cols):
                x = pad + ci * (cell + pad)
                im = grid_samples[gk][cname]
                # center crop to 224x224 so fine detail is 1:1 pixels (no blurry resize!)
                iw, ih = im.size
                if iw >= cell and ih >= cell:
                    cx, cy = (iw - cell) // 2, (ih - cell) // 2
                    im = im.crop((cx, cy, cx + cell, cy + cell))
                else:
                    im = im.resize((cell, cell), Image.Resampling.NEAREST)
                canvas.paste(im, (x, y))
        save_grid.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(save_grid)

    return results


def print_table(results: dict):
    groups = list(next(iter(results.values())).keys())
    for g in groups:
        print(f"\n=== {g} (n={next(iter(results.values()))[g]['n']}) ===")
        print(f"{'Model':22s} {'PSNR':>7s} {'SSIM':>8s} {'LPIPS':>8s} {'HF/GT':>7s} {'Lap/GT':>7s}")
        for m, res in results.items():
            r = res[g]
            print(f"{m:22s} {r['psnr']:7.3f} {r['ssim']:8.5f} {r['lpips']:8.5f} {r['hf_ratio']:7.3f} {r['lap_ratio']:7.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--max-per-group", type=int, default=0)
    ap.add_argument("--grid", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--models", nargs="+", required=True, help="label:path:depth")
    args = ap.parse_args()
    specs = []
    for item in args.models:
        label, path, depth = item.rsplit(":", 2)
        specs.append((label, Path(path), int(depth)))
    res = evaluate_models(specs, args.split, args.device, args.max_per_group, args.grid)
    print_table(res)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2))
