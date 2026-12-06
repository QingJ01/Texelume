import os
"""Train Texelume Plus v2 (Photo & Anime) with balanced layered LR, anti-speckle/halo/TV/coherence losses, and typography support."""
import argparse
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

import sys
ROOT = Path(os.environ.get("TEXELUME_WORKSPACE", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT / "Texelume/code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import load_checkpoint
from runtime import save_atomic, sha256
from data_plus import crop_camera_pair, crop_hr, degrade_plus, load_train_pools, render_text_patch
from losses_plus import (
    FrequencyLoss,
    ModelEMA,
    MultiScalePerceptual,
    UNetDiscriminatorSN,
    charbonnier,
    edge_coherence_loss,
    flat_tv_loss,
    halo_loss,
    ldl_artifact_loss,
    low_freq_l1,
    ssim_loss,
    subpixel_phase_reg,
)

UPSTREAM = {
    "wdn": (ROOT / "work/photo-round2/weights/realesr-general-wdn-x4v3.pth", 32),
    "general": (ROOT / "work/photo-round2/weights/realesr-general-x4v3.pth", 32),
    "anime": (ROOT / "work/photo-round2/weights/realesr-animevideov3.pth", 16),
}
MOBILENET_PATH = ROOT / "work/texelume-4x-r2/data/mobilenet_v2.pth"


def to_tensor(imgs, device):
    arr = np.stack([np.asarray(im, dtype=np.float32) for im in imgs]) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)


def build_layered_param_groups(net, base_lr: float, mults: tuple[float, float, float, float], wd: float = 1e-4):
    """Balanced layered LR: empower early/mid deblocking while restraining final PixelShuffle conv."""
    m0, m1, m2, m3 = mults
    groups = {m0: [], m1: [], m2: [], m3: []}
    total_mods = len(net.body)
    for idx, mod in enumerate(net.body):
        if idx == total_mods - 1:
            mult = m3  # Final PixelShuffle conv explicitly controlled!
        else:
            frac = idx / max(1, total_mods - 2)
            if frac < 0.35:
                mult = m0
            elif frac < 0.70:
                mult = m1
            else:
                mult = m2
        for p in mod.parameters():
            p.requires_grad_(True)
            groups[mult].append(p)
    return [
        {"params": ps, "lr": base_lr * mult, "base_lr": base_lr * mult, "weight_decay": wd}
        for mult, ps in groups.items()
        if ps
    ]


def sample_batch(mode: str, pools: dict, lq_size: int, batch_size: int, rng: random.Random, step: int, text_count: int = 1):
    hr_size = lq_size * 4
    lows, highs = [], []
    if mode == "photo":
        n_txt = min(text_count, max(0, batch_size - 3))
        rem = batch_size - n_txt
        n_cam = max(1, rem // 3)
        n_cam_syn = max(1, rem // 3)
        n_bsds = max(0, rem - n_cam - n_cam_syn)
        for _ in range(n_cam):
            lq, hr = crop_camera_pair(rng.choice(pools["camera_pairs"]), lq_size, rng)
            lows.append(lq); highs.append(hr)
        for _ in range(n_cam_syn):
            hr = crop_hr(rng.choice(pools["camera_hr"]), hr_size, rng, allow_downscale=True)
            lows.append(degrade_plus(hr, "regular", rng)); highs.append(hr)
        for i in range(n_bsds):
            hr = crop_hr(rng.choice(pools["bsds"]), hr_size, rng, allow_downscale=False)
            force = "compression" if i == 0 else None  # Guarantee heavy JPEG compression every step!
            lows.append(degrade_plus(hr, "regular", rng, force_kind=force)); highs.append(hr)
        for _ in range(n_txt):
            hr = render_text_patch(hr_size, rng, pools)
            lows.append(degrade_plus(hr, "text", rng)); highs.append(hr)
    elif mode == "anime":
        # 100% pure animation batch (zero photo micro-grain contamination!)
        for i in range(batch_size):
            hr = crop_hr(rng.choice(pools["animation"]), hr_size, rng, allow_downscale=True)
            if i == 0:
                force = "compression"  # Always include heavy JPEG/mosquito-noise line art!
            elif i == 1:
                force = "noise"        # Always include noisy line art!
            else:
                force = None
            lows.append(degrade_plus(hr, "animation", rng, force_kind=force))
            highs.append(hr)
    else:
        raise ValueError(mode)
    return lows, highs


def set_cosine_lr(opt, step: int, total_steps: int, warmup: int = 60, min_ratio: float = 0.12):
    if step <= warmup:
        factor = step / float(max(1, warmup))
    else:
        t = (step - warmup) / float(max(1, total_steps - warmup))
        factor = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * t))
    for pg in opt.param_groups:
        pg["lr"] = pg["base_lr"] * factor


def train(args):
    torch.set_num_threads(3)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    dev = args.device
    init_path, depth = UPSTREAM[args.init]
    init_sha = sha256(init_path)
    net = load_checkpoint(init_path, depth).to(dev).train()

    param_groups = build_layered_param_groups(net, args.lr, tuple(args.lr_mults), wd=1e-4)
    opt_g = torch.optim.AdamW(param_groups, betas=(0.9, 0.99))
    ema = ModelEMA(net, decay=args.ema_decay)

    perc = MultiScalePerceptual(MOBILENET_PATH).to(dev).eval()
    freq = FrequencyLoss().to(dev).eval()

    use_gan = args.gan_weight > 0.0
    if use_gan:
        disc = UNetDiscriminatorSN(in_ch=3, nf=args.d_nf).to(dev).train()
        opt_d = torch.optim.AdamW(disc.parameters(), lr=args.d_lr, betas=(0.9, 0.99), weight_decay=1e-4)
        for pg in opt_d.param_groups:
            pg["base_lr"] = args.d_lr

    pools = load_train_pools()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_steps = set(args.save_steps)
    save_steps.add(args.steps)

    t0 = time.perf_counter()
    print(f"Start training [{args.name}] mode={args.mode} init={args.init}(depth={depth}) "
          f"steps={args.steps} bsz={args.batch_size} lq={args.lq_size} lr={args.lr} mults={args.lr_mults} "
          f"w_pix={args.w_pix} w_lf={args.w_lf} w_freq={args.w_freq} w_perc={args.w_perc} "
          f"gram={args.gram_weight} gan={args.gan_weight} ldl={args.ldl_weight} "
          f"halo={args.w_halo} tv={args.w_flat_tv} coh={args.w_coherence} subpix={args.w_subpix} dev={dev}", flush=True)

    if use_gan and args.d_warmup > 0:
        for wstep in range(1, args.d_warmup + 1):
            lows, highs = sample_batch(args.mode, pools, args.lq_size, args.batch_size, rng, wstep, args.text_count)
            x = to_tensor(lows, dev)
            gt = to_tensor(highs, dev)[:, :, 8:-8, 8:-8]
            with torch.no_grad():
                fake = net(x)[:, :, 8:-8, 8:-8].clamp(0.0, 1.0)
            d_real = disc(gt)
            d_fake = disc(fake)
            loss_d = 0.5 * (F.softplus(-d_real).mean() + F.softplus(d_fake).mean())
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0, error_if_nonfinite=True)
            opt_d.step()
        print(f"[{args.name}] D-warmup {args.d_warmup} steps done in {time.perf_counter()-t0:.1f}s (d_loss={loss_d.item():.3f})", flush=True)

    log_rows = []
    for step in range(1, args.steps + 1):
        set_cosine_lr(opt_g, step, args.steps, warmup=min(60, args.steps // 10))
        if use_gan:
            set_cosine_lr(opt_d, step, args.steps, warmup=20)

        lows, highs = sample_batch(args.mode, pools, args.lq_size, args.batch_size, rng, step + 2000, args.text_count)
        x = to_tensor(lows, dev)
        gt = to_tensor(highs, dev)[:, :, 8:-8, 8:-8]

        raw = net(x)[:, :, 8:-8, 8:-8]
        out = raw.clamp(0.0, 1.0)
        range_pen = (raw - out).abs().mean()

        l_pix = charbonnier(out, gt)
        l_lf = low_freq_l1(out, gt)
        l_freq = freq(out, gt) if args.w_freq > 0.0 else out.new_tensor(0.0)
        l_perc = perc(out, gt, gram_weight=args.gram_weight)
        l_ssim = ssim_loss(out, gt) if args.w_ssim > 0.0 else out.new_tensor(0.0)
        l_halo = halo_loss(out, gt) if args.w_halo > 0.0 else out.new_tensor(0.0)
        l_tv = flat_tv_loss(out, gt) if args.w_flat_tv > 0.0 else out.new_tensor(0.0)
        l_coh = edge_coherence_loss(out, gt) if args.w_coherence > 0.0 else out.new_tensor(0.0)
        l_sub = subpixel_phase_reg(net) if args.w_subpix > 0.0 else out.new_tensor(0.0)

        loss_g = (
            args.w_pix * l_pix
            + args.w_lf * l_lf
            + args.w_freq * l_freq
            + args.w_perc * l_perc
            + args.w_ssim * l_ssim
            + args.w_halo * l_halo
            + args.w_flat_tv * l_tv
            + args.w_coherence * l_coh
            + args.w_subpix * l_sub
            + 0.05 * range_pen
        )

        l_gan_val, l_ldl_val, l_d_val = 0.0, 0.0, 0.0
        if use_gan:
            for p in disc.parameters():
                p.requires_grad_(False)
            d_fake_for_g = disc(out)
            l_gan = F.softplus(-d_fake_for_g).mean()
            with torch.no_grad():
                ema_out = ema.ema(x)[:, :, 8:-8, 8:-8].clamp(0.0, 1.0)
            l_ldl = ldl_artifact_loss(out, ema_out, gt)
            loss_g = loss_g + args.gan_weight * l_gan + args.ldl_weight * l_ldl
            l_gan_val = float(l_gan.detach())
            l_ldl_val = float(l_ldl.detach())

        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt_g.step()
        ema.update(net)

        if use_gan:
            for p in disc.parameters():
                p.requires_grad_(True)
            d_real = disc(gt)
            d_fake = disc(out.detach())
            loss_d = 0.5 * (F.softplus(-d_real).mean() + F.softplus(d_fake).mean())
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0, error_if_nonfinite=True)
            opt_d.step()
            l_d_val = float(loss_d.detach())

        if step % 100 == 0 or step in save_steps:
            elapsed = time.perf_counter() - t0
            row = dict(
                step=step,
                elapsed=round(elapsed, 1),
                pix=round(float(l_pix.detach()), 5),
                lf=round(float(l_lf.detach()), 5),
                freq=round(float(l_freq.detach()), 5),
                perc=round(float(l_perc.detach()), 5),
                halo=round(float(l_halo.detach()), 5),
                tv=round(float(l_tv.detach()), 5),
                coh=round(float(l_coh.detach()), 5),
                gan=round(l_gan_val, 4),
                ldl=round(l_ldl_val, 5),
                d_loss=round(l_d_val, 4),
            )
            log_rows.append(row)
            print(
                f"[{args.name}] step={step:4d}/{args.steps} t={elapsed:6.1f}s "
                f"pix={row['pix']:.4f} freq={row['freq']:.3f} perc={row['perc']:.3f} "
                f"halo={row['halo']:.4f} tv={row['tv']:.4f} coh={row['coh']:.4f} "
                f"gan={row['gan']:.3f} ldl={row['ldl']:.4f} d={row['d_loss']:.3f}",
                flush=True,
            )

        if step in save_steps:
            ckpt = dict(
                params={k: v.detach().cpu() for k, v in net.state_dict().items()},
                params_ema={k: v.detach().cpu() for k, v in ema.ema.state_dict().items()},
                scale=4,
                series="Texelume-Plus-v2",
                mode=args.mode,
                name=args.name,
                depth=depth,
                step=step,
                init=args.init,
                upstream_sha256=init_sha,
                seed=args.seed,
                config=vars(args),
            )
            save_atomic(ckpt, out_dir / f"{args.name}-step{step}.pth")

    (out_dir / f"{args.name}-log.json").write_text(json.dumps(log_rows, indent=2))
    print(f"Finished [{args.name}] in {time.perf_counter() - t0:.1f}s", flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["photo", "anime"], required=True)
    ap.add_argument("--init", choices=["wdn", "general", "anime"], required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--lq-size", type=int, default=48)
    ap.add_argument("--text-count", type=int, default=1)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--lr-mults", type=float, nargs=4, default=[0.55, 0.75, 0.90, 0.75])
    ap.add_argument("--d-lr", type=float, default=1.0e-4)
    ap.add_argument("--d-nf", type=int, default=36)
    ap.add_argument("--d-warmup", type=int, default=50)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--w-pix", type=float, default=0.22)
    ap.add_argument("--w-lf", type=float, default=0.55)
    ap.add_argument("--w-freq", type=float, default=0.12)
    ap.add_argument("--w-perc", type=float, default=0.38)
    ap.add_argument("--gram-weight", type=float, default=0.40)
    ap.add_argument("--w-ssim", type=float, default=0.0)
    ap.add_argument("--w-halo", type=float, default=0.25)
    ap.add_argument("--w-flat-tv", type=float, default=0.18)
    ap.add_argument("--w-coherence", type=float, default=0.0)
    ap.add_argument("--w-subpix", type=float, default=0.02)
    ap.add_argument("--gan-weight", type=float, default=0.055)
    ap.add_argument("--ldl-weight", type=float, default=0.45)
    ap.add_argument("--save-steps", type=int, nargs="+", default=[400, 700, 1000])
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args()


if __name__ == "__main__":
    train(parse_args())
