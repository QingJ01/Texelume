import os
"""Targeted 250-step typography brightness/contrast/sharpness polish on Photo-b50 without hurting photos."""
import copy
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

import sys
ROOT = Path(os.environ.get("TEXELUME_WORKSPACE", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT / "Texelume/code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import load_checkpoint
from runtime import save_atomic, sha256
from data_plus import crop_camera_pair, crop_hr, degrade_plus, load_train_pools, render_text_patch
from losses_plus import (
    ModelEMA,
    MultiScalePerceptual,
    charbonnier,
    flat_tv_loss,
    halo_loss,
    low_freq_l1,
    subpixel_phase_reg,
)

MOBILENET_PATH = ROOT / "work/texelume-4x-r2/data/mobilenet_v2.pth"
PHOTO_B50 = ROOT / "work/texelume-plus/checkpoints/blends/photo-b50.pth"


def to_tensor(imgs, device):
    arr = np.stack([np.asarray(im, dtype=np.float32) for im in imgs]) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)


def wash_text_lr(im: Image.Image, rng: random.Random) -> Image.Image:
    """Simulate real scanned/screenshot low-contrast washed text input (matching zh-test p05~0.45, bg~0.92)."""
    ar = np.asarray(im, dtype=np.float32) / 255.0
    mean_v = ar.mean()
    if mean_v > 0.55:
        # Light paper background: slightly dim white (0.96 -> ~0.91-0.94) and lift black ink (0.15 -> ~0.35-0.48)
        contrast = rng.uniform(0.62, 0.86)
        bg_target = rng.uniform(0.90, 0.945)
        ar = bg_target - (bg_target - ar) * contrast
        # Slight lift on darkest strokes
        ar = np.clip(ar + rng.uniform(0.0, 0.04) * (1.0 - ar), 0.0, 1.0)
    else:
        # Dark sign background: mild contrast compression
        contrast = rng.uniform(0.70, 0.90)
        ar = 0.5 + (ar - 0.5) * contrast
    return Image.fromarray(np.clip(np.rint(ar * 255.0), 0, 255).astype(np.uint8))


def stroke_grad_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_g = gt[:, :, :, 1:] - gt[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_g = gt[:, :, 1:, :] - gt[:, :, :-1, :]
    return 0.5 * ((dx_p - dx_g).abs().mean() + (dy_p - dy_g).abs().mean())


def main():
    dev = "mps"
    steps = 250
    lr = 3.5e-5
    lq_size = 48
    hr_size = lq_size * 4
    seed = 20261208

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)

    net = load_checkpoint(PHOTO_B50, 32).to(dev).train()
    for p in net.parameters():
        p.requires_grad_(True)
    anchor = copy.deepcopy(net).eval().requires_grad_(False)
    ema = ModelEMA(net, decay=0.985)
    perc = MultiScalePerceptual(MOBILENET_PATH).to(dev).eval()
    pools = load_train_pools()

    # Balanced layered LR: let mid/late layers learn crisp gentle text contrast cleanly
    groups = {0.40: [], 0.70: [], 1.00: [], 0.75: []}
    n_mod = len(net.body)
    for i, m in enumerate(net.body):
        mult = 0.75 if i == n_mod - 1 else (0.40 if i < n_mod * 0.35 else (0.70 if i < n_mod * 0.70 else 1.00))
        for p in m.parameters():
            groups[mult].append(p)
    opt = torch.optim.AdamW(
        [{"params": ps, "lr": lr * mult, "base_lr": lr * mult, "weight_decay": 1e-4} for mult, ps in groups.items() if ps],
        betas=(0.9, 0.99),
    )

    out_dir = ROOT / "work/texelume-plus/checkpoints/photo-v2-polish"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        # Warmup 25 steps + cosine decay
        if step <= 25:
            fac = step / 25.0
        else:
            t = (step - 25) / float(steps - 25)
            fac = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * t))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * fac

        # Batch of 6: 4 natural replay (2 camera pairs + 1 camera HR syn + 1 BSDS heavy comp) + 2 text contrast pairs
        lows, highs = [], []
        for _ in range(2):
            lq, hr = crop_camera_pair(rng.choice(pools["camera_pairs"]), lq_size, rng)
            lows.append(lq); highs.append(hr)
        hr_c = crop_hr(rng.choice(pools["camera_hr"]), hr_size, rng, allow_downscale=True)
        lows.append(degrade_plus(hr_c, "regular", rng)); highs.append(hr_c)
        hr_b = crop_hr(rng.choice(pools["bsds"]), hr_size, rng, allow_downscale=False)
        lows.append(degrade_plus(hr_b, "regular", rng, force_kind="compression")); highs.append(hr_b)
        for _ in range(2):
            hr_t = render_text_patch(hr_size, rng, pools)
            lq_t = wash_text_lr(degrade_plus(hr_t, "text", rng), rng)
            lows.append(lq_t); highs.append(hr_t)

        x = to_tensor(lows, dev)
        gt = to_tensor(highs, dev)[:, :, 8:-8, 8:-8]
        with torch.no_grad():
            ref_nat = anchor(x[:4])[:, :, 8:-8, 8:-8].clamp(0.0, 1.0)

        raw = net(x)[:, :, 8:-8, 8:-8]
        out = raw.clamp(0.0, 1.0)

        # Natural photo replay loss (preserves Photo-b50 crisp texture & zero speckles!)
        out_n, gt_n = out[:4], gt[:4]
        loss_nat = (
            0.35 * charbonnier(out_n, gt_n)
            + 0.35 * low_freq_l1(out_n, gt_n)
            + 0.28 * perc(out_n, gt_n, gram_weight=0.25)
            + 0.30 * (out_n - ref_nat).abs().mean()
            + 0.15 * flat_tv_loss(out_n, gt_n)
            + 0.15 * halo_loss(out_n, gt_n)
        )

        # Text typography contrast + sharpness + spotless paper + anti-halo loss
        out_t, gt_t = out[4:], gt[4:]
        loss_txt = (
            0.60 * charbonnier(out_t, gt_t)
            + 0.45 * low_freq_l1(out_t, gt_t)
            + 0.55 * stroke_grad_loss(out_t, gt_t)
            + 0.22 * perc(out_t, gt_t, gram_weight=0.0)
            + 0.35 * halo_loss(out_t, gt_t)
            + 0.30 * flat_tv_loss(out_t, gt_t)
        )

        loss = 0.62 * loss_nat + 0.38 * loss_txt + 0.02 * subpixel_phase_reg(net) + 0.05 * (raw - out).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        ema.update(net)

        if step % 50 == 0 or step in (120, 200, 250):
            print(f"[polish] step={step:3d}/{steps} t={time.perf_counter()-t0:5.1f}s nat={loss_nat.item():.4f} txt={loss_txt.item():.4f}", flush=True)
        if step in (120, 200, 250):
            save_atomic(
                dict(params_ema={k: v.detach().cpu() for k, v in ema.ema.state_dict().items()}, scale=4, depth=32, step=step),
                out_dir / f"photo-v2-polish-step{step}.pth",
            )
    print(f"Finished polish in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
