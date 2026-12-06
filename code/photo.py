"""Restore a chosen photograph at its display dimensions using the photo checkpoint."""
import io
import math
from functools import lru_cache

from PIL import Image, ImageCms, ImageOps

DEFAULT_RATIO = 2.0
STRENGTH = 0.5
SUFFIX = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


def read_photo(data):
    with Image.open(io.BytesIO(data)) as src:
        fmt = src.format
        if fmt not in SUFFIX:
            raise ValueError("Input must be JPEG, PNG or WebP.")
        if getattr(src, "is_animated", False):
            return fmt, None, "animation"
        if src.mode not in ("RGB", "L", "RGBA", "LA", "P"):
            return fmt, None, "unsupported color mode"
        displayed = ImageOps.exif_transpose(src)
        if "A" in displayed.getbands() or "transparency" in displayed.info:
            if displayed.convert("RGBA").getchannel("A").getextrema() != (255, 255):
                return fmt, None, "contains transparency"
        if max(displayed.size) > 16383:
            return fmt, None, "dimensions exceed WebP limits"
        profile = src.info.get("icc_profile")
        if profile:
            try:
                embedded = ImageCms.ImageCmsProfile(io.BytesIO(profile))
                image = displayed.convert("L" if displayed.mode in ("L", "LA") else "RGB")
                rgb = ImageCms.profileToProfile(image, embedded, ImageCms.createProfile("sRGB"), outputMode="RGB")
            except (ImageCms.PyCMSError, OSError, ValueError):
                return fmt, None, "unrecognized color profile"
        else:
            rgb = displayed.convert("RGB")
        return fmt, rgb, None


def encoder(image):
    @lru_cache(maxsize=20)
    def encode(quality):
        buffer = io.BytesIO()
        if quality == "lossless":
            image.save(buffer, "WEBP", lossless=True, method=4)
        else:
            image.save(buffer, "WEBP", quality=quality, method=4)
        return buffer.getvalue()
    return encode


def within_budget(encode, budget, prefer_lossless=True):
    if prefer_lossless:
        exact = encode("lossless")
        if len(exact) <= budget:
            return exact, "lossless"
    high = encode(95)
    if len(high) <= budget:
        return high, 95
    best = None
    left, right = 1, 94
    while left <= right:
        q = (left + right) // 2
        blob = encode(q)
        if len(blob) <= budget:
            best = (blob, q)
            left = q + 1
        else:
            right = q - 1
    if best is None:
        for q in range(94, 0, -1):
            blob = encode(q)
            if len(blob) <= budget:
                return blob, q
        raise ValueError("WebP cannot fit this input byte budget.")
    return best


def within_rd_budget(encode, restored, budget, target_psnr=41.0, min_q=72):
    """Rate-Distortion minimal-size encoder for Texelume Mini.

    Finds the LOWEST WebP quality achieving perceptual lossless fidelity (PSNR >= 41 dB
    relative to restored pixels) instead of blindly consuming the entire byte budget.
    """
    import numpy as np
    ref = np.asarray(restored.convert("RGB"), dtype=np.float32) / 255.0
    ref_y = 0.299 * ref[:, :, 0] + 0.587 * ref[:, :, 1] + 0.114 * ref[:, :, 2]

    def meets_quality(blob):
        with Image.open(io.BytesIO(blob)) as dec:
            arr = np.asarray(dec.convert("RGB"), dtype=np.float32) / 255.0
        y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        mse = float(np.mean((y - ref_y) ** 2))
        psnr = 99.0 if mse < 1e-10 else -10.0 * math.log10(mse)
        return psnr >= target_psnr

    # Binary search lowest q in [min_q, 95] that meets target_psnr AND fits budget
    lo, hi = min_q, 95
    best_rd = None
    while lo <= hi:
        q = (lo + hi) // 2
        blob = encode(q)
        if len(blob) <= budget and meets_quality(blob):
            best_rd = (blob, q)
            hi = q - 1  # Try even smaller file size!
        elif len(blob) > budget:
            hi = q - 1
        else:
            lo = q + 1
    if best_rd is not None:
        return best_rd
    return within_budget(encode, budget, prefer_lossless=False)


def enhance(data, get_model, ratio=DEFAULT_RATIO, strength=STRENGTH, minimal_size=False):
    if not math.isfinite(ratio) or ratio < 1:
        raise ValueError("The maximum size ratio must be finite and at least 1.")
    fmt, rgb, reason = read_photo(data)
    if rgb is None:
        return data, fmt, "copy: " + reason
    from restore import restore
    restored = Image.blend(rgb, restore(get_model(), rgb), strength)
    budget = math.floor(len(data) * ratio)
    try:
        if minimal_size:
            blob, quality = within_rd_budget(encoder(restored), restored, budget)
        else:
            blob, quality = within_budget(encoder(restored), budget)
    except ValueError:
        return data, fmt, "copy: budget below minimum encoding"
    with Image.open(io.BytesIO(blob)) as out:
        if out.format != "WEBP" or out.size != rgb.size or len(blob) > budget:
            raise RuntimeError("Export verification failed.")
    return blob, "WEBP", ("WebP-RD " if minimal_size else "WebP ") + str(quality)
