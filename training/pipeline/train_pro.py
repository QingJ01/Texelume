"""Production two-stage trainer for Texelume Mini (1x NAFNet), Plus (4x SPAN), and Pro (4x RRDBNet-23 & 6B).

Designed for large-scale (~48K HQ images) training on NVIDIA CUDA & Hygon DCU (DTK/ROCm) with:
  - Parallel CPU DataLoader degradation (eliminates GPU<->CPU PIL JPEG stalls -> 95%+ accelerator utilization)
  - AMP (bf16/fp16) + EMA + automatic checkpoint resume (--resume)
  - PyTorch 2.0-2.6 & DTK/HIP safe GradScaler / autocast compatibility
"""
import argparse
import contextlib
import copy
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
from degradations_gpu import degrade_1x_batch, degrade_second_order_batch
from degradations_anime_v2 import degrade_anime_4x_pair
from losses_pro import (
    UNetDiscriminatorSN64,
    VGG19PerceptualDISTS,
    ldl_artifact_loss,
    morphological_thin_line_loss,
    weak_edge_preservation_loss,
)


def _worker_init_fn(worker_id: int):
    torch.set_num_threads(1)
    seed = (torch.initial_seed() + worker_id) % (2**32)
    random.seed(seed)
    np.random.seed(seed)


class TexelumeManifestDataset(Dataset):
    """Domain-weighted random-crop dataset with on-worker CPU degradation for max GPU throughput."""
    def __init__(self, data_root: Path, hr_size: int = 256, domains: list[str] | None = None, task: str = "sr4x", anime_v2: bool = False, photo_v2: bool = False):
        self.root = Path(data_root)
        self.hr_size = hr_size
        self.task = task
        self.anime_v2 = anime_v2
        self.photo_v2 = photo_v2
        rows = [json.loads(line) for line in (self.root / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if domains:
            rows = [r for r in rows if r["domain"] in domains]
        if not rows:
            raise ValueError(f"No rows found in {self.root / 'manifest.jsonl'} for domains={domains}")
        self.rows = rows
        by_dom: dict[str, list[dict]] = {}
        for r in rows:
            by_dom.setdefault(r["domain"], []).append(r)
        self.by_dom = by_dom
        self.dom_names = list(by_dom.keys())
        raw_w = []
        for d in self.dom_names:
            w = float(by_dom[d][0].get("sampling_weight", 1.0))
            if self.photo_v2 and d == "camera_pair":
                w *= 3.0
            raw_w.append(w)
        s = sum(raw_w)
        self.dom_probs = [w / s for w in raw_w]

    def __len__(self):
        return max(len(self.rows), 10000)

    def __getitem__(self, idx):
        lq_im = None
        for _ in range(5):
            dom = random.choices(self.dom_names, weights=self.dom_probs, k=1)[0]
            rec = random.choice(self.by_dom[dom])
            try:
                with Image.open(self.root / rec["file"]) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                if self.task == "mini1x" and rec.get("lq_file") and random.random() < 0.65:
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
        if random.random() < 0.5:
            crop = crop.transpose(Image.Transpose.ROTATE_90)
            if crop_lq is not None:
                crop_lq = crop_lq.transpose(Image.Transpose.ROTATE_90)
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        gt = torch.from_numpy(arr).permute(2, 0, 1)
        if crop_lq is not None:
            lq = torch.from_numpy(np.asarray(crop_lq, dtype=np.float32) / 255.0).permute(2, 0, 1)
        else:
            gt_b = gt.unsqueeze(0)
            if self.task == "mini1x":
                lq = degrade_1x_batch(gt_b)[0]
            elif self.anime_v2:
                lq_b, gt_b_aug = degrade_anime_4x_pair(gt_b, scale=4)
                lq, gt = lq_b[0], gt_b_aug[0]
            elif self.photo_v2:
                from degradations_gpu import _apply_kernel_2d, _jpeg_tensor, _add_poisson_gaussian_noise, random_bivariate_kernel
                u = random.random()
                th, tw = self.hr_size // 4, self.hr_size // 4
                if u < 0.20:
                    # DSLR optical defocus & low-light branch (fixes soft optical-defocus hard edges)
                    x = gt_b
                    if random.random() < 0.40:
                        gain = random.uniform(0.45, 0.85)
                        x = (x * gain).clamp(0.0, 1.0)
                        gt = x[0]
                    k = random.choice((11, 13, 15, 17))
                    out = _apply_kernel_2d(x, random_bivariate_kernel(k, (1.2, 3.8))).clamp(0.0, 1.0)
                    m = random.choice(("area", "bilinear", "bicubic"))
                    out = F.interpolate(out, size=(th, tw), mode=m, align_corners=False if m != "area" else None).clamp(0.0, 1.0)
                    if random.random() < 0.60:
                        out = _add_poisson_gaussian_noise(out, sigma_range=(1.0, 14.0), poisson_range=(0.05, 1.2))
                    if random.random() < 0.55:
                        out = _jpeg_tensor(out, random.randint(45, 92), subsampling=2)
                    lq = out[0]
                elif u < 0.35:
                    # Extreme double-JPEG Q15-Q26 repost branch (eliminates Q18 background grain)
                    m = random.choice(("area", "bilinear", "bicubic"))
                    out = F.interpolate(gt_b, size=(th, tw), mode=m, align_corners=False if m != "area" else None).clamp(0.0, 1.0)
                    out = _jpeg_tensor(out, random.randint(15, 26), subsampling=2)
                    if random.random() < 0.70:
                        out = _jpeg_tensor(out, random.randint(35, 72), subsampling=2)
                    lq = out[0]
                else:
                    lq = degrade_second_order_batch(gt_b, scale=4)[0]
            else:
                lq = degrade_second_order_batch(gt_b, scale=4)[0]
        return lq, gt


def update_ema(ema_net, net, step, decay=0.999):
    d = min(decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for pe, p in zip(ema_net.parameters(), net.parameters()):
            pe.mul_(d).add_(p.detach(), alpha=1.0 - d)


def _make_autocast(device: str, amp_dtype, enabled: bool):
    if not enabled or device != "cuda":
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
    return torch.cuda.amp.autocast(dtype=amp_dtype, enabled=True)


def _make_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _resolve_amp_dtype(device: str, amp_flag: bool, amp_dtype_str: str):
    if not amp_flag or device != "cuda" or amp_dtype_str == "fp32":
        return False, torch.float32
    if amp_dtype_str == "bf16":
        return True, torch.bfloat16
    if amp_dtype_str == "fp16":
        return True, torch.float16
    # auto: prefer bf16 if supported cleanly on CUDA / ROCm-DTK
    try:
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
    except Exception:
        pass
    return True, torch.float16


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_amp, amp_dtype = _resolve_amp_dtype(device, args.amp, args.amp_dtype)

    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    net = build_arch(args.arch).to(device).train()
    if args.init_weights:
        load_weights_any(net, Path(args.init_weights), strict=True)
        print(f"Loaded init weights: {args.init_weights}", flush=True)
    ema = copy.deepcopy(net).eval().requires_grad_(False)

    opt_g = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    scaler = _make_scaler(enabled=(use_amp and amp_dtype == torch.float16))

    is_stage2 = args.stage == 2
    disc = None
    opt_d = None
    perc = None
    if is_stage2:
        perc = VGG19PerceptualDISTS(pretrained=not args.no_pretrained_vgg).to(device).eval()
        disc = UNetDiscriminatorSN64(in_ch=3, nf=args.d_nf).to(device).train()
        eff_d_lr = args.d_lr if args.d_lr > 0 else (args.lr * 0.5)
        opt_d = torch.optim.AdamW(disc.parameters(), lr=eff_d_lr, betas=(0.9, 0.99), weight_decay=1e-4)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "latest.pth"
    start_step = 0
    if args.resume and latest_path.exists():
        ck = safe_torch_load(latest_path)
        net.load_state_dict(ck["params"])
        ema.load_state_dict(ck["params_ema"])
        if "opt_g" in ck:
            opt_g.load_state_dict(ck["opt_g"])
        if is_stage2 and "disc" in ck and disc is not None:
            disc.load_state_dict(ck["disc"])
        if is_stage2 and "opt_d" in ck and opt_d is not None:
            opt_d.load_state_dict(ck["opt_d"])
        start_step = int(ck.get("step", 0))
        print(f"Resumed from {latest_path} at step={start_step}", flush=True)

    final_ckpt = out_dir / f"texelume-{args.task}-{args.arch}-stage{args.stage}-step{args.steps}.pth"
    if start_step >= args.steps and final_ckpt.exists():
        print(f"Already completed step {args.steps}: {final_ckpt}", flush=True)
        return

    ds = TexelumeManifestDataset(Path(args.data_dir), hr_size=args.hr_size, domains=args.domains, task=args.task, anime_v2=args.anime_v2, photo_v2=args.photo_v2)
    dl_kwargs = dict(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
        worker_init_fn=_worker_init_fn if args.workers > 0 else None,
    )
    if args.workers > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 3
    dl = DataLoader(ds, **dl_kwargs)
    it = iter(dl)

    t0 = time.perf_counter()
    dev_name = torch.cuda.get_device_name(0) if device == "cuda" else device
    print(f"Start Texelume Training: task={args.task} arch={args.arch} stage={args.stage} "
          f"steps={start_step}->{args.steps} bsz={args.batch_size} hr={args.hr_size} lr={args.lr} "
          f"dev={dev_name} amp={use_amp}({amp_dtype}) rows={len(ds.rows):,}", flush=True)

    for step in range(start_step + 1, args.steps + 1):
        try:
            lq, gt = next(it)
        except StopIteration:
            it = iter(dl)
            lq, gt = next(it)
        lq = lq.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)

        # Cosine LR with warmup (matched on both G and D to prevent early D dominance!)
        warmup = min(500, max(10, args.steps // 20))
        fac = step / warmup if step <= warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))))
        for pg in opt_g.param_groups:
            pg["lr"] = args.lr * fac
        if is_stage2 and opt_d is not None:
            eff_d_lr = args.d_lr if args.d_lr > 0 else (args.lr * 0.5)
            for pg in opt_d.param_groups:
                pg["lr"] = eff_d_lr * fac

        with _make_autocast(device, amp_dtype, use_amp):
            out = net(lq).clamp(0.0, 1.0)
            l_pix = ((out - gt).square() + 1e-6).sqrt().mean()
            l_thin = morphological_thin_line_loss(out, gt) if args.w_thin > 0 else out.new_tensor(0.0)
            l_weak = weak_edge_preservation_loss(out, gt) if args.w_weak_edge > 0 else out.new_tensor(0.0)
            # Low-frequency 16x16 color anchor prevents GAN color drift without touching HF sharpness
            l_color = (F.avg_pool2d(out, 16, 16) - F.avg_pool2d(gt, 16, 16)).abs().mean()

            if not is_stage2:
                loss_g = l_pix + args.w_thin * l_thin + args.w_weak_edge * l_weak + 0.15 * l_color
                l_perc_v, l_dists_v, l_gan_v, l_d_v = 0.0, 0.0, 0.0, 0.0
            else:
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
                    + args.w_weak_edge * l_weak
                    + 0.20 * l_color
                    + args.w_perc * l_perc
                    + l_dists
                    + args.w_gan * l_gan
                    + args.w_ldl * l_ldl
                )
                l_perc_v, l_dists_v, l_gan_v = float(l_perc.detach()), float(l_dists.detach()), float(l_gan.detach())

        opt_g.zero_grad(set_to_none=True)
        scaler.scale(loss_g).backward()
        scaler.unscale_(opt_g)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt_g)
        scaler.update()
        update_ema(ema, net, step, decay=args.ema_decay)

        if is_stage2:
            for p in disc.parameters():
                p.requires_grad_(True)
            with _make_autocast(device, amp_dtype, use_amp):
                d_real = disc(gt)
                d_fake = disc(out.detach())
                # One-sided soft real label (0.95) + adaptive D throttling prevents D collapse (d->0.01)!
                loss_d_real = F.binary_cross_entropy_with_logits(d_real, torch.full_like(d_real, 0.95))
                loss_d_fake = F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake))
                loss_d = 0.5 * (loss_d_real + loss_d_fake)
            l_d_v = float(loss_d.detach())
            if l_d_v >= 0.30:
                opt_d.zero_grad(set_to_none=True)
                scaler.scale(loss_d).backward()
                scaler.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                scaler.step(opt_d)
                scaler.update()

        if step % args.log_every == 0 or step == args.steps:
            elapsed = time.perf_counter() - t0
            sps = (step - start_step) / max(elapsed, 1e-6)
            print(f"[stage{args.stage}|{args.arch}] step={step:6d}/{args.steps} t={elapsed:6.1f}s ({sps:.2f} it/s) "
                  f"pix={float(l_pix.detach()):.4f} thin={float(l_thin.detach()):.4f} weak={float(l_weak.detach()):.3f} "
                  f"perc={l_perc_v:.3f} dists={l_dists_v:.3f} gan={l_gan_v:.3f} d={l_d_v:.3f}", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            weights_ckpt = {
                "params": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "params_ema": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                "arch": args.arch,
                "task": args.task,
                "stage": args.stage,
                "step": step,
                "scale": 1 if args.task == "mini1x" else 4,
            }
            torch.save(weights_ckpt, out_dir / f"texelume-{args.task}-{args.arch}-stage{args.stage}-step{step}.pth")
            resume_ckpt = dict(weights_ckpt)
            resume_ckpt["opt_g"] = opt_g.state_dict()
            if is_stage2 and disc is not None and opt_d is not None:
                resume_ckpt["disc"] = {k: v.detach().cpu() for k, v in disc.state_dict().items()}
                resume_ckpt["opt_d"] = opt_d.state_dict()
            torch.save(resume_ckpt, latest_path)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["mini1x", "sr4x"], default="sr4x")
    ap.add_argument("--arch", choices=["nafnet_mini", "nafnet_mini_l", "srvgg32", "srvgg16", "span48", "span64", "rrdb23", "rrdb6"], default="rrdb23")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=2)
    ap.add_argument("--init-weights", type=str, default=None)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--hr-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--d-lr", type=float, default=0.0, help="0 => auto 0.5*lr (TTUR stability)")
    ap.add_argument("--d-nf", type=int, default=64)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--w-pix", type=float, default=1.0)
    ap.add_argument("--w-thin", type=float, default=0.30)
    ap.add_argument("--w-weak-edge", type=float, default=0.0, help="Band-pass normalized Sobel weak-line preservation loss (0.015 < g_gt < 0.15)")
    ap.add_argument("--w-perc", type=float, default=1.0)
    ap.add_argument("--w-dists", type=float, default=0.60)
    ap.add_argument("--w-gan", type=float, default=0.08)
    ap.add_argument("--w-ldl", type=float, default=0.50)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--anime-v2", action="store_true", help="Use smooth 3-branch anime degradation (preserves faint pencil lines + cleans heavy Q14-30 cartoon blocks)")
    ap.add_argument("--photo-v2", action="store_true", help="3x camera_pair oversampling + 20% DSLR optical defocus/low-light + 15% Q15-26 double-JPEG repost")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-pretrained-vgg", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


if __name__ == "__main__":
    train(parse_args())
