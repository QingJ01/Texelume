"""Real-ESRGAN style GPU/PyTorch 2nd-order random degradation pipeline.

Generates realistic anisotropic Gaussian / generalized Gaussian / plateau blur kernels,
sinc ringing kernels, 2-stage random resize, Poisson-Gaussian gray/color noise, and JPEG compression.
"""
import io
import math
import random
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image


def _mesh_grid(ksize: int):
    ax = np.arange(-ksize // 2 + 1.0, ksize // 2 + 1.0)
    xx, yy = np.meshgrid(ax, ax)
    return xx, yy


def random_bivariate_kernel(ksize: int, sigma_range=(0.2, 3.0), rng=None) -> np.ndarray:
    rng = rng or random
    xx, yy = _mesh_grid(ksize)
    u = rng.random()
    sigma_x = rng.uniform(*sigma_range)
    if u < 0.45:
        # Isotropic Gaussian
        d = (xx ** 2 + yy ** 2) / (2.0 * sigma_x ** 2)
        k = np.exp(-d)
    elif u < 0.80:
        # Anisotropic Gaussian
        sigma_y = rng.uniform(*sigma_range)
        theta = rng.uniform(-math.pi, math.pi)
        c, s = math.cos(theta), math.sin(theta)
        rx = c * xx + s * yy
        ry = -s * xx + c * yy
        k = np.exp(-0.5 * ((rx / sigma_x) ** 2 + (ry / sigma_y) ** 2))
    else:
        # Generalized Gaussian / Plateau blur (realistic lens defocus)
        sigma_y = rng.uniform(*sigma_range)
        theta = rng.uniform(-math.pi, math.pi)
        beta = rng.uniform(0.5, 4.0)
        c, s = math.cos(theta), math.sin(theta)
        rx = c * xx + s * yy
        ry = -s * xx + c * yy
        d = ((rx / sigma_x) ** 2 + (ry / sigma_y) ** 2) ** beta
        k = np.exp(-0.5 * d) if rng.random() < 0.5 else 1.0 / (1.0 + d)
    return (k / (k.sum() + 1e-12)).astype(np.float32)


def random_sinc_kernel(ksize: int, omega_range=(math.pi / 3.0, math.pi), rng=None) -> np.ndarray:
    rng = rng or random
    omega = rng.uniform(*omega_range)
    xx, yy = _mesh_grid(ksize)
    r = np.sqrt(xx ** 2 + yy ** 2)
    # 2D circular sinc approximation via jinc-like radial sinc
    k = np.where(r == 0, omega / math.pi, np.sin(omega * r) / (math.pi * r + 1e-12))
    # Hann window to prevent truncation explosion
    win = np.outer(np.hanning(ksize), np.hanning(ksize))
    k = k * win
    s = k.sum()
    return (k / (s if abs(s) > 1e-6 else 1.0)).astype(np.float32)


def _apply_kernel_2d(img: torch.Tensor, kernel: np.ndarray) -> torch.Tensor:
    """img: (1, 3, H, W), kernel: (K, K)."""
    k = torch.from_numpy(kernel).to(img.device, img.dtype)
    ksize = k.shape[0]
    pad = ksize // 2
    weight = k.view(1, 1, ksize, ksize).repeat(3, 1, 1, 1)
    return F.conv2d(F.pad(img, (pad, pad, pad, pad), mode="reflect"), weight, groups=3)


def _jpeg_tensor(img: torch.Tensor, quality: int, subsampling: int = 2) -> torch.Tensor:
    """Fast exact PIL JPEG compression round-trip on single (1, 3, H, W) tensor."""
    arr = (img[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=max(10, int(quality)), subsampling=subsampling)
    buf.seek(0)
    out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(out).permute(2, 0, 1).unsqueeze(0).to(img.device, img.dtype)


def _add_poisson_gaussian_noise(img: torch.Tensor, sigma_range=(1.0, 24.0), poisson_range=(0.05, 2.2), gray_prob=0.4, rng=None) -> torch.Tensor:
    rng = rng or random
    if rng.random() < 0.5:
        sigma = rng.uniform(*sigma_range) / 255.0
        if rng.random() < gray_prob:
            n = torch.randn((1, 1, img.shape[-2], img.shape[-1]), device=img.device, dtype=img.dtype) * sigma
        else:
            n = torch.randn_like(img) * sigma
        return (img + n).clamp(0.0, 1.0)
    else:
        scale = rng.uniform(*poisson_range)
        vals = 2.0 ** np.ceil(np.log2(256.0))
        # Gaussian approximation to Poisson shot noise (MPS/CUDA safe!)
        std = torch.sqrt(img.clamp_min(1e-4) / vals) * (scale ** 0.5)
        if rng.random() < gray_prob:
            n = torch.randn((1, 1, img.shape[-2], img.shape[-1]), device=img.device, dtype=img.dtype) * std.mean(1, keepdim=True)
        else:
            n = torch.randn_like(img) * std
        return (img + n).clamp(0.0, 1.0)


@torch.no_grad()
def degrade_1x_batch(gt_batch: torch.Tensor, rng: random.Random | None = None) -> torch.Tensor:
    """Realistic 1x native-resolution degradation for Texelume Mini (denoising, deblocking, deblurring, clean pass)."""
    rng = rng or random.Random()
    B, _, H, W = gt_batch.shape
    lqs = []
    for i in range(B):
        x = gt_batch[i : i + 1]
        u = rng.random()
        # 12% clean / near-clean identity pass so Texelume Mini never harms already-clean photos!
        if u < 0.12:
            lqs.append(x)
            continue
        out = x
        # Optional defocus / motion blur (40%)
        if rng.random() < 0.40:
            k = rng.choice((5, 7, 9, 11))
            out = _apply_kernel_2d(out, random_bivariate_kernel(k, (0.3, 2.2), rng=rng)).clamp(0, 1)
        # Optional down-up soft resize blur (25%)
        if rng.random() < 0.25:
            sf = rng.uniform(0.45, 0.85)
            out = F.interpolate(out, size=(max(32, int(round(H * sf))), max(32, int(round(W * sf)))), mode="bilinear", align_corners=False)
            out = F.interpolate(out, size=(H, W), mode=rng.choice(("bilinear", "bicubic")), align_corners=False).clamp(0, 1)
        # Realistic camera sensor noise (55% — covers light to heavy dark-scene ISO!)
        if rng.random() < 0.55:
            out = _add_poisson_gaussian_noise(out, sigma_range=(2.0, 32.0), poisson_range=(0.1, 2.5), gray_prob=0.35, rng=rng)
        # Realistic JPEG recompression (70% — covers q=15..85 social media / messaging compression!)
        if rng.random() < 0.70:
            out = _jpeg_tensor(out, rng.randint(18, 86), subsampling=2)
            if rng.random() < 0.25:
                out = _jpeg_tensor(out, rng.randint(35, 88), subsampling=2)
        lqs.append(out.clamp(0.0, 1.0))
    return torch.cat(lqs, dim=0)


@torch.no_grad()
def degrade_second_order_batch(gt_batch: torch.Tensor, scale: int = 4, rng: random.Random | None = None) -> torch.Tensor:
    """Real-ESRGAN two-stage random degradation producing (B, 3, H//scale, W//scale) LR tensors."""
    rng = rng or random.Random()
    B, _, H, W = gt_batch.shape
    th, tw = H // scale, W // scale
    modes = ("area", "bilinear", "bicubic")
    lqs = []

    for i in range(B):
        x = gt_batch[i : i + 1]
        # 12% clean crisp downscale (ensures clean high-contrast images like fine twigs/UI stay razor sharp!)
        if rng.random() < 0.12:
            m = rng.choice(("area", "bicubic"))
            lq = F.interpolate(x, size=(th, tw), mode=m, align_corners=False if m != "area" else None).clamp(0, 1)
            lqs.append(lq)
            continue

        # --- First-order degradation ---
        k1 = rng.choice((7, 9, 11, 13, 15))
        ker1 = random_sinc_kernel(k1, rng=rng) if rng.random() < 0.12 else random_bivariate_kernel(k1, (0.2, 2.8), rng=rng)
        out = _apply_kernel_2d(x, ker1)

        # Random up/down resize
        u = rng.random()
        if u < 0.20:
            sf = rng.uniform(1.0, 1.35)
        elif u < 0.85:
            sf = rng.uniform(0.25, 1.0)
        else:
            sf = 1.0
        m1 = rng.choice(modes)
        out = F.interpolate(
            out,
            size=(max(th, int(round(H * sf))), max(tw, int(round(W * sf)))),
            mode=m1,
            align_corners=False if m1 != "area" else None,
        ).clamp(0, 1)

        if rng.random() < 0.70:
            out = _add_poisson_gaussian_noise(out, sigma_range=(1.0, 22.0), poisson_range=(0.05, 1.8), rng=rng)
        if rng.random() < 0.75:
            out = _jpeg_tensor(out, rng.randint(25, 95), subsampling=rng.choice((0, 2)))

        # --- Second-order degradation (80% probability) ---
        if rng.random() < 0.80:
            if rng.random() < 0.75:
                k2 = rng.choice((7, 9, 11))
                ker2 = random_sinc_kernel(k2, rng=rng) if rng.random() < 0.15 else random_bivariate_kernel(k2, (0.2, 1.6), rng=rng)
                out = _apply_kernel_2d(out, ker2)
            m2 = rng.choice(modes)
            out = F.interpolate(out, size=(th, tw), mode=m2, align_corners=False if m2 != "area" else None).clamp(0, 1)
            if rng.random() < 0.55:
                out = _add_poisson_gaussian_noise(out, sigma_range=(1.0, 16.0), poisson_range=(0.05, 1.2), rng=rng)
            if rng.random() < 0.55:
                out = _jpeg_tensor(out, rng.randint(20, 92), subsampling=2)
            if rng.random() < 0.50:
                # Final sinc ringing filter (common in web images & anime!)
                out = _apply_kernel_2d(out, random_sinc_kernel(rng.choice((7, 9)), rng=rng)).clamp(0, 1)
        else:
            m2 = rng.choice(modes)
            out = F.interpolate(out, size=(th, tw), mode=m2, align_corners=False if m2 != "area" else None).clamp(0, 1)

        lqs.append(out.clamp(0.0, 1.0))

    return torch.cat(lqs, dim=0)
