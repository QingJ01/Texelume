"""Isolated zero-regression fine-tuner for Texelume Mini 1x v2 (NAFNetMini).

Warm-starts BOTH net and EMA from verified Texelume-Mini-1x.pth (v1), uses:
  - 70/30 structured degradation mixture (degradations_mini_v2.py) + domain-aware multi-scale crops
  - 65% real SIDD smartphone camera pair preservation
  - Gentle cosine LR (3e-5 -> 3e-6) + high EMA decay (0.9995) + TTUR adaptive D throttling (d >= 0.35)
  - Low-frequency 16x16 color anchor (w_color=0.25) + flat-region gradient smoothness (w_flat=0.20)
  - Exports 3 candidate EMA checkpoints (5k, 10k, 15k) for strict 16-gate Pareto selection without overwriting v1!
"""
import argparse
import contextlib
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageOps

from archs import build_arch, load_weights_any, safe_torch_load
from degradations_mini_v2 import degrade_1x_v2_single
from losses_pro import (
    UNetDiscriminatorSN64,
    VGG19PerceptualDISTS,
    ldl_artifact_loss,
    morphological_thin_line_loss,
)


def _worker_init_fn(worker_id: int):
    torch.set_num_threads(1)
    seed = (torch.initial_seed() + worker_id) % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def flat_region_smoothness_loss(pred: torch.Tensor, gt: torch.Tensor, tau: float = 0.02) -> torch.Tensor:
    """Suppress generator-injected HF grain strictly in smooth/flat GT areas (skies, shadows, UI bg)."""
    gx_t = (gt[:, :, :, 1:] - gt[:, :, :, :-1]).abs()
    gy_t = (gt[:, :, 1:, :] - gt[:, :, :-1, :]).abs()
    gx_p = (pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs()
    gy_p = (pred[:, :, 1:, :] - pred[:, :, :-1, :]).abs()
    wx = torch.exp(-gx_t.mean(1, keepdim=True) / tau).detach()
    wy = torch.exp(-gy_t.mean(1, keepdim=True) / tau).detach()
    return (wx * (gx_p - gx_t).abs()).mean() + (wy * (gy_p - gy_t).abs()).mean()


class MiniV2Dataset(Dataset):
    def __init__(self, data_root: Path, hr_size: int = 256):
        self.root = Path(data_root)
        self.hr_size = hr_size
        rows = [json.loads(line) for line in (self.root / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.rows = rows
        by_dom: dict[str, list[dict]] = {}
        for r in rows:
            by_dom.setdefault(r["domain"], []).append(r)
        self.by_dom = by_dom
        self.dom_names = list(by_dom.keys())
        raw_w = [float(by_dom[d][0].get("sampling_weight", 1.0)) for d in self.dom_names]
        s = sum(raw_w)
        self.dom_probs = [w / s for w in raw_w]

    def __len__(self):
        return max(len(self.rows), 10000)

    def __getitem__(self, idx):
        lq_im = None
        dom = "photo"
        for _ in range(5):
            dom = random.choices(self.dom_names, weights=self.dom_probs, k=1)[0]
            rec = random.choice(self.by_dom[dom])
            try:
                with Image.open(self.root / rec["file"]) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                if rec.get("lq_file") and random.random() < 0.65:
                    lq_p = self.root / rec["lq_file"]
                    if lq_p.exists():
                        with Image.open(lq_p) as lim:
                            lim = ImageOps.exif_transpose(lim).convert("RGB")
                        if lim.size == im.size:
                            lq_im = lim
                break
            except Exception:
                lq_im = None
                continue
        else:
            im = Image.new("RGB", (self.hr_size, self.hr_size), (128, 128, 128))

        # Domain-aware multi-scale GT construction (ONLY when not using real paired SIDD!)
        # Gives anime & text authentic 1-2px thin-line low-res crops (like Black Cat 0014.jpg & small UI!)
        # while keeping photo/face at 0.78x..1.0x so skin pores & twigs are never conflated with cartoons!
        if lq_im is None and random.random() < 0.30:
            w0, h0 = im.size
            if dom in ("anime", "text"):
                sf = random.uniform(0.40, 0.78)
            else:
                sf = random.uniform(0.78, 0.98)
            nw, nh = max(self.hr_size, int(round(w0 * sf))), max(self.hr_size, int(round(h0 * sf)))
            if nw < w0 and nh < h0:
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)

        w, h = im.size
        s = self.hr_size
        if min(w, h) < s:
            im = ImageOps.pad(im, (max(s, w), max(s, h)), method=Image.Resampling.BICUBIC)
            if lq_im is not None:
                lq_im = ImageOps.pad(lq_im, (max(s, w), max(s, h)), method=Image.Resampling.BICUBIC)
            w, h = im.size
        x = random.randrange(w - s + 1)
        y = random.randrange(h - s + 1)
        crop = im.crop((x, y, x + s, y + s))
        crop_lq = lq_im.crop((x, y, x + s, y + s)) if lq_im is not None else None
        if random.random() < 0.5:
            crop = ImageOps.mirror(crop)
            if crop_lq is not None:
                crop_lq = ImageOps.mirror(crop_lq)
        if random.random() < 0.5:
            crop = ImageOps.flip(crop)
            if crop_lq is not None:
                crop_lq = ImageOps.flip(crop_lq)
        if dom != "text" and random.random() < 0.5:
            crop = crop.transpose(Image.Transpose.ROTATE_90)
            if crop_lq is not None:
                crop_lq = crop_lq.transpose(Image.Transpose.ROTATE_90)

        gt = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255.0).permute(2, 0, 1)
        if crop_lq is not None:
            lq = torch.from_numpy(np.asarray(crop_lq, dtype=np.float32) / 255.0).permute(2, 0, 1)
            return lq, gt

        lq_b, gt_b = degrade_1x_v2_single(gt.unsqueeze(0), domain=dom)
        return lq_b[0], gt_b[0]


def export_ema(ema_net, dst: Path, step: int):
    dst.parent.mkdir(parents=True, exist_ok=True)
    clean = {
        "params": {k: v.detach().cpu() for k, v in ema_net.state_dict().items()},
        "arch": "nafnet_mini",
        "scale": 1,
        "stage": 2,
        "step": step,
        "version": "mini_v2",
    }
    torch.save(clean, dst)
    h = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"[EXPORT MINI-V2] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB) sha256={h[:16]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-weights", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--hr-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--d-lr", type=float, default=1.5e-5)
    ap.add_argument("--w-pix", type=float, default=1.0)
    ap.add_argument("--w-thin", type=float, default=0.35)
    ap.add_argument("--w-color", type=float, default=0.25)
    ap.add_argument("--w-flat", type=float, default=0.20)
    ap.add_argument("--w-perc", type=float, default=0.60)
    ap.add_argument("--w-dists", type=float, default=0.50)
    ap.add_argument("--w-gan", type=float, default=0.025)
    ap.add_argument("--w-ldl", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.9995)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    net = build_arch("nafnet_mini").to(device).train()
    load_weights_any(net, args.init_weights, strict=True)
    ema = copy.deepcopy(net).eval().requires_grad_(False)

    perc = VGG19PerceptualDISTS(pretrained=True).to(device).eval()
    disc = UNetDiscriminatorSN64(in_ch=3, nf=64).to(device).train()
    opt_g = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.d_lr, betas=(0.9, 0.99), weight_decay=1e-4)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    latest = args.out_dir / "latest.pth"
    start_step = 0
    if args.resume and latest.exists():
        ck = safe_torch_load(latest)
        net.load_state_dict(ck["params"])
        ema.load_state_dict(ck["params_ema"])
        opt_g.load_state_dict(ck["opt_g"])
        disc.load_state_dict(ck["disc"])
        opt_d.load_state_dict(ck["opt_d"])
        start_step = int(ck.get("step", 0))
        print(f"Resumed Mini v2 from {latest} at step={start_step}", flush=True)

    ds = MiniV2Dataset(args.data_dir, hr_size=args.hr_size)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
        worker_init_fn=_worker_init_fn if args.workers > 0 else None,
        persistent_workers=(args.workers > 0),
        prefetch_factor=3 if args.workers > 0 else None,
    )
    it = iter(dl)
    t0 = time.perf_counter()
    print(f"Start Mini 1x v2 Zero-Regression Fine-Tune: steps={start_step}->{args.steps} lr={args.lr} "
          f"d_lr={args.d_lr} w_gan={args.w_gan} w_color={args.w_color} w_flat={args.w_flat} rows={len(ds.rows):,}", flush=True)

    for step in range(start_step + 1, args.steps + 1):
        try:
            lq, gt = next(it)
        except StopIteration:
            it = iter(dl)
            lq, gt = next(it)
        lq, gt = lq.to(device, non_blocking=True), gt.to(device, non_blocking=True)

        warmup = min(500, max(10, args.steps // 20))
        fac = step / warmup if step <= warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))))
        for pg in opt_g.param_groups:
            pg["lr"] = args.lr * fac
        for pg in opt_d.param_groups:
            pg["lr"] = args.d_lr * fac

        ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
        with ctx:
            out = net(lq).clamp(0.0, 1.0)
            l_pix = ((out - gt).square() + 1e-6).sqrt().mean()
            l_thin = morphological_thin_line_loss(out, gt)
            l_color = (F.avg_pool2d(out, 16, 16) - F.avg_pool2d(gt, 16, 16)).abs().mean()
            l_flat = flat_region_smoothness_loss(out, gt)

            for p in disc.parameters():
                p.requires_grad_(False)
            l_perc, l_dists = perc(out, gt, dists_weight=args.w_dists)
            l_gan = F.softplus(-disc(out)).mean().clamp(max=4.0)
            with torch.no_grad():
                ema_out = ema(lq).clamp(0.0, 1.0)
            l_ldl = ldl_artifact_loss(out, ema_out, gt)

            loss_g = (
                args.w_pix * l_pix
                + args.w_thin * l_thin
                + args.w_color * l_color
                + args.w_flat * l_flat
                + args.w_perc * l_perc
                + l_dists
                + args.w_gan * l_gan
                + args.w_ldl * l_ldl
            )

        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt_g.step()

        # High EMA decay keeps v1 strengths rock-solid
        d_ema = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.mul_(d_ema).add_(p.detach(), alpha=1.0 - d_ema)

        # Discriminator update with soft real target + adaptive throttle (d >= 0.35)
        for p in disc.parameters():
            p.requires_grad_(True)
        with ctx:
            d_real = disc(gt)
            d_fake = disc(out.detach())
            loss_d = 0.5 * (
                F.binary_cross_entropy_with_logits(d_real, torch.full_like(d_real, 0.95))
                + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake))
            )
        l_d_v = float(loss_d.detach())
        if l_d_v >= 0.35:
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()

        if step % args.log_every == 0 or step == args.steps:
            el = time.perf_counter() - t0
            sps = (step - start_step) / max(el, 1e-6)
            print(
                f"[mini_v2] step={step:5d}/{args.steps} t={el:6.1f}s ({sps:.2f} it/s) "
                f"pix={float(l_pix.detach()):.4f} thin={float(l_thin.detach()):.4f} "
                f"col={float(l_color.detach()):.4f} flat={float(l_flat.detach()):.4f} "
                f"dists={float(l_dists.detach()):.3f} gan={float(l_gan.detach()):.3f} d={l_d_v:.3f}",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            tag = f"{step // 1000}k"
            export_ema(ema, args.export_dir / f"Texelume-Mini-1x-v2-{tag}.pth", step)
            torch.save(
                {
                    "params": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    "params_ema": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                    "opt_g": opt_g.state_dict(),
                    "disc": {k: v.detach().cpu() for k, v in disc.state_dict().items()},
                    "opt_d": opt_d.state_dict(),
                    "step": step,
                },
                latest,
            )

    if latest.exists():
        latest.unlink()
    print("=== MINI_V2_TRAINING_DONE ===", flush=True)


if __name__ == "__main__":
    main()
