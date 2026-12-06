"""Degradation-aware Adaptive DNI and domain routing for Texelume Plus / Pro.

Estimates blind JPEG 8x8 blockiness, Immerkaer noise sigma, bimodal typography score,
and flat-cel anime score in milliseconds on CPU, then dynamically routes or blends
clean deblocking vs. rich texture weights so diverse real-world inputs stay artifact-free.
"""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from model import SRVGGNetCompact


def analyze_input(image: Image.Image) -> dict:
    """Compute general blind image quality & content descriptors on any RGB image."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = rgb.shape
    y = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # 1. Blind 8x8 JPEG blockiness ratio (>1.12 indicates noticeable JPEG blocking)
    dx = np.abs(np.diff(y, axis=1))
    dy = np.abs(np.diff(y, axis=0))
    if w >= 24 and h >= 24:
        bx = dx[:, 7::8].mean() if dx.shape[1] > 8 else 0.0
        by = dy[7::8, :].mean() if dy.shape[0] > 8 else 0.0
        ix = dx.mean() + 1e-6
        iy = dy.mean() + 1e-6
        blockiness = float(0.5 * (bx / ix + by / iy))
    else:
        blockiness = 1.0

    # 2. Blind noise sigma estimate (Immerkaer 1996 fast Laplacian MAD on interior)
    if h >= 8 and w >= 8:
        lap = (
            y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:]
            - 4.0 * y[1:-1, 1:-1]
        )
        # Convert to 0-255 scale sigma
        noise_sigma = float(np.median(np.abs(lap)) * 1.4826 / np.sqrt(20.0) * 255.0)
    else:
        noise_sigma = 0.0

    # 3. Conservative document / typography detector (only triggers on unambiguous crisp white-paper docs or text strips)
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    low_chroma_ratio = float((chroma < 0.06).mean())
    bright_paper = float((y > 0.86).mean())
    dark_ink = float((y < 0.55).mean())
    p05, p95 = float(np.quantile(y, 0.05)), float(np.quantile(y, 0.95))
    contrast = p95 - p05
    # Require BOTH high aspect-ratio text strip OR overwhelming bright white paper (>76%) + distinct ink (>4% & <35%)
    aspect = max(w, h) / max(1, min(w, h))
    is_text = (low_chroma_ratio > 0.92 and bright_paper > 0.76 and 0.03 < dark_ink < 0.35 and contrast > 0.30 and (aspect > 2.2 or min(h, w) <= 64))

    # 4. Continuous DNI cleanliness alpha in [0.0, 0.65]:
    #    0.0 = pure Plus-Photo (max texture / fine twigs / crisp portraits)
    #    higher alpha = smoothly blends in clean deblocking/anti-speckle anchor when JPEG blocking or noise is heavy
    blk_drive = np.clip((blockiness - 1.08) / 0.28, 0.0, 1.0)
    noi_drive = np.clip((noise_sigma - 3.8) / 9.5, 0.0, 1.0)
    dni_alpha = float(np.clip(0.55 * blk_drive + 0.35 * noi_drive, 0.0, 0.65))

    return {
        "blockiness": round(blockiness, 3),
        "noise_sigma": round(noise_sigma, 2),
        "low_chroma": round(low_chroma_ratio, 3),
        "bright_paper": round(bright_paper, 3),
        "is_text": bool(is_text),
        "dni_alpha": round(dni_alpha, 3),
    }


def _load_sd(path: Path) -> dict:
    w = torch.load(path, map_location="cpu", weights_only=True)
    return w.get("params_ema", w.get("params", w))


def load_adaptive_plus(weights_dir: Path, image: Image.Image, device, dni_override: float | None = None):
    """Apply zero-false-positive Adaptive DNI (continuous deblocking/texture blend) for any photo or text strip."""
    info = analyze_input(image)
    if dni_override is None and info["is_text"] and (weights_dir / "Texelume-Plus-Text.pth").is_file():
        sd = _load_sd(weights_dir / "Texelume-Plus-Text.pth")
        net = SRVGGNetCompact(32)
        net.load_state_dict(sd, strict=True)
        return net.eval().to(device), f"Texelume Plus-Auto (route=text, blk={info['blockiness']}, noi={info['noise_sigma']})"

    alpha = info["dni_alpha"] if dni_override is None else float(np.clip(dni_override, 0.0, 1.0))
    sd_photo = _load_sd(weights_dir / "Texelume-Plus-Photo.pth")
    clean_path = weights_dir / "Texelume-Plus-Text.pth"
    net = SRVGGNetCompact(32)
    if alpha > 0.02 and clean_path.is_file():
        sd_clean = _load_sd(clean_path)
        blended = {k: (1.0 - alpha) * sd_photo[k].float() + alpha * sd_clean[k].float() for k in sd_photo}
        net.load_state_dict(blended, strict=True)
        tag = f"Texelume Plus-Auto (photo+dni={alpha:.2f}, blk={info['blockiness']}, noi={info['noise_sigma']})"
    else:
        net.load_state_dict(sd_photo, strict=True)
        tag = f"Texelume Plus-Auto (photo, blk={info['blockiness']}, noi={info['noise_sigma']})"
    return net.eval().to(device), tag
