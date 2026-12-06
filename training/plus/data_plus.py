import os
"""Texelume Plus v2 data loading, heavy compression/second-order degradation, and train-only typography generator.

Strictly uses train-split assets only (zero overlap with val/test sets).
"""
import io
import json
import math
import random
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = Path(os.environ.get("TEXELUME_WORKSPACE", Path(__file__).resolve().parents[3]))
R1_DATA = ROOT / "work/texelume-4x/data"
R2_DATA = ROOT / "work/texelume-4x-r2/data"
PROT_SRC = ROOT / "work/protected-quality/source"
TEXT_TRAIN_DIR = ROOT / "work/texelume-plus/data_text_train"

ZH_FONTS = [
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
]
LATIN_FONTS = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
]


@lru_cache(maxsize=256)
def load_rgb(path_str: str) -> Image.Image:
    with Image.open(path_str) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


@lru_cache(maxsize=128)
def load_font(path_str: str, size: int):
    try:
        return ImageFont.truetype(path_str, size)
    except Exception:
        return ImageFont.load_default()


def _jpeg(im: Image.Image, q: int, subsampling: int = 2) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=max(8, int(q)), subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")


def _add_noise(im: Image.Image, rng: random.Random, scale: float = 1.0) -> Image.Image:
    ar = np.asarray(im, dtype=np.float32)
    np_rng = np.random.default_rng(rng.getrandbits(32))
    sigma_read = rng.uniform(4.0, 22.0) * scale
    sigma_shot = rng.uniform(0.06, 0.30) * scale
    std = np.sqrt(np.maximum(sigma_read + sigma_shot * ar, 1e-4))
    if rng.random() < 0.35:
        n_luma = np_rng.normal(0.0, 1.0, ar.shape[:2] + (1,))
        n_col = np_rng.normal(0.0, 0.45, ar.shape)
        noise = 0.78 * n_luma + 0.62 * n_col
    else:
        noise = np_rng.normal(0.0, 1.0, ar.shape)
    out = np.clip(np.rint(ar + noise * std), 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _blur(im: Image.Image, rng: random.Random, max_r: float = 2.8) -> Image.Image:
    r = rng.uniform(0.5, max_r)
    if rng.random() < 0.35:
        return im.filter(ImageFilter.BoxBlur(r * 0.7))
    return im.filter(ImageFilter.GaussianBlur(r))


def degrade_plus(hr: Image.Image, domain: str, rng: random.Random, force_kind: str | None = None) -> Image.Image:
    """Realistic 1st + 2nd order degradation with strong JPEG block/mosquito-noise coverage."""
    w, h = hr.size
    lr_size = (w // 4, h // 4)
    res_pool = [
        Image.Resampling.LANCZOS,
        Image.Resampling.BICUBIC,
        Image.Resampling.BILINEAR,
        Image.Resampling.BOX,
    ]
    kind = force_kind
    if kind is None:
        u = rng.random()
        if domain == "animation":
            if u < 0.16:
                kind = "clean"
            elif u < 0.56:
                kind = "compression"  # heavier weight on old-anime JPEG mosquito noise!
            elif u < 0.76:
                kind = "blur"
            else:
                kind = "noise"
        elif domain == "text":
            if u < 0.25:
                kind = "clean"
            elif u < 0.60:
                kind = "compression"
            elif u < 0.85:
                kind = "blur"
            else:
                kind = "noise"
        else:
            if u < 0.16:
                kind = "clean"
            elif u < 0.48:
                kind = "compression"
            elif u < 0.74:
                kind = "blur"
            else:
                kind = "noise"

    im = hr
    # Optional slight ringing/unsharp prior to resize (skip on text to keep true stroke geometry)
    if kind != "clean" and domain != "text" and rng.random() < 0.15:
        im = im.filter(ImageFilter.UnsharpMask(radius=rng.uniform(0.8, 1.5), percent=rng.randint(50, 120), threshold=2))

    # Stage 1 degradation
    if kind == "blur":
        max_r = 1.8 if domain == "text" else (2.4 if domain == "animation" else 3.0)
        im = _blur(im, rng, max_r=max_r)
    elif kind == "compression" and rng.random() < 0.30:
        im = _blur(im, rng, max_r=1.2)

    # First resize (sometimes 2-stage resize for realistic 2nd-order degradation)
    if kind != "clean" and rng.random() < 0.38:
        mid_scale = rng.uniform(1.5, 2.8)
        mid_w = max(lr_size[0] + 4, int(round(lr_size[0] * mid_scale)))
        mid_h = max(lr_size[1] + 4, int(round(lr_size[1] * mid_scale)))
        s = im.resize((mid_w, mid_h), rng.choice(res_pool))
        if kind == "compression":
            s = _jpeg(s, rng.randint(30, 80), subsampling=2)
        elif kind == "noise":
            s = _add_noise(s, rng, scale=0.60)
        elif kind == "blur" and rng.random() < 0.5:
            s = _blur(s, rng, max_r=0.9)
        s = s.resize(lr_size, rng.choice(res_pool))
    else:
        s = im.resize(lr_size, rng.choice(res_pool[:3] if kind == "clean" else res_pool))

    # Stage 2 degradation at LR resolution (explicit heavy JPEG tier q=14..38!)
    if kind == "compression":
        if rng.random() < 0.45:
            q1 = rng.randint(14, 38)  # Heavy block + mosquito noise (matches Firefighter / Black Cat!)
        else:
            q1 = rng.randint(39, 76)
        s = _jpeg(s, q1, subsampling=2 if q1 < 55 else rng.choice([0, 2]))
        if rng.random() < 0.30:
            s = _jpeg(s, rng.randint(35, 82), subsampling=2)
    elif kind == "noise":
        n_scale = 0.55 if domain == "text" else (0.85 if domain == "animation" else 1.0)
        s = _add_noise(s, rng, scale=n_scale)
        if rng.random() < 0.45:
            s = _jpeg(s, rng.randint(55, 92), subsampling=rng.choice([0, 2]))
    elif kind == "blur":
        if rng.random() < 0.55:
            s = _jpeg(s, rng.randint(42, 88), subsampling=rng.choice([0, 2]))
        if rng.random() < 0.20:
            s = _add_noise(s, rng, scale=0.40)

    return s


def render_text_patch(hr_size: int, rng: random.Random, pools: dict) -> Image.Image:
    """Render a crisp anti-aliased high-res Chinese/English typography HR patch from train-only vocabulary."""
    is_zh = rng.random() < 0.65
    dark_mode = rng.random() < 0.18
    if dark_mode:
        bg_v = rng.randint(18, 52)
        bg = (bg_v + rng.randint(-5, 5), bg_v + rng.randint(-5, 5), bg_v + rng.randint(-5, 5))
        fg_v = rng.randint(218, 250)
        fg = (fg_v, fg_v, fg_v)
    else:
        bg_v = rng.randint(232, 252)
        bg = (
            min(255, bg_v + rng.randint(-4, 3)),
            min(255, bg_v + rng.randint(-4, 3)),
            min(255, bg_v + rng.randint(-6, 3)),
        )
        fg_v = rng.randint(14, 58)
        fg = (fg_v, fg_v, fg_v)

    im = Image.new("RGB", (hr_size, hr_size), bg)
    draw = ImageDraw.Draw(im)

    font_path = rng.choice(ZH_FONTS if is_zh else LATIN_FONTS)
    font_size = rng.randint(28, 52) if is_zh else rng.randint(26, 56)
    font = load_font(font_path, font_size)

    vocab = pools["zh_lines"] if is_zh else pools["latin_lines"]
    y = rng.randint(6, 20)
    line_gap = int(font_size * rng.uniform(1.18, 1.45))
    while y + font_size < hr_size - 4:
        if is_zh:
            # Concatenate 1-2 train snippets to fill the row cleanly
            text = rng.choice(vocab) + rng.choice(vocab)
        else:
            text = " ".join(rng.choice(vocab) for _ in range(3))
        x = rng.randint(4, 18)
        draw.text((x, y), text, fill=fg, font=font)
        y += line_gap

    # Mild realistic paper grain on ~25% of light patches
    if not dark_mode and rng.random() < 0.25:
        ar = np.asarray(im, dtype=np.float32)
        n = np.random.default_rng(rng.getrandbits(32)).normal(0.0, rng.uniform(0.8, 2.2), ar.shape)
        im = Image.fromarray(np.clip(np.rint(ar + n), 0, 255).astype(np.uint8))
    return im


def random_augment(im: Image.Image, rng: random.Random) -> Image.Image:
    if rng.random() < 0.5:
        im = ImageOps.mirror(im)
    if rng.random() < 0.5:
        im = ImageOps.flip(im)
    if rng.random() < 0.5:
        im = im.transpose(Image.Transpose.ROTATE_90)
    return im


def random_pair_augment(lq: Image.Image, hr: Image.Image, rng: random.Random):
    if rng.random() < 0.5:
        lq, hr = ImageOps.mirror(lq), ImageOps.mirror(hr)
    if rng.random() < 0.5:
        lq, hr = ImageOps.flip(lq), ImageOps.flip(hr)
    if rng.random() < 0.5:
        lq = lq.transpose(Image.Transpose.ROTATE_90)
        hr = hr.transpose(Image.Transpose.ROTATE_90)
    return lq, hr


def crop_hr(path: Path, hr_size: int, rng: random.Random, allow_downscale: bool = False) -> Image.Image:
    im = load_rgb(str(path))
    w, h = im.size
    if allow_downscale and min(w, h) > hr_size * 2.2:
        max_factor = min(1.0, (hr_size * 4.0) / min(w, h))
        min_factor = max(hr_size / min(w, h), 0.25)
        if max_factor > min_factor and rng.random() < 0.75:
            f = rng.uniform(min_factor, min(1.0, max_factor * 1.5))
            cw = min(w, int(math.ceil(hr_size / f)) + 8)
            ch = min(h, int(math.ceil(hr_size / f)) + 8)
            x = rng.randrange(max(1, w - cw + 1))
            y = rng.randrange(max(1, h - ch + 1))
            im = im.crop((x, y, x + cw, y + ch))
            im = im.resize((max(hr_size, int(round(cw * f))), max(hr_size, int(round(ch * f)))), Image.Resampling.LANCZOS)
            w, h = im.size
    if min(w, h) < hr_size:
        im = ImageOps.pad(im, (max(hr_size, w), max(hr_size, h)), method=Image.Resampling.BICUBIC)
        w, h = im.size
    best = None
    best_var = -1.0
    tries = 2 if rng.random() < 0.7 else 1
    for _ in range(tries):
        x = rng.randrange(w - hr_size + 1)
        y = rng.randrange(h - hr_size + 1)
        cand = im.crop((x, y, x + hr_size, y + hr_size))
        if tries == 1:
            best = cand
            break
        v = float(np.asarray(cand, dtype=np.float32).std())
        if v > best_var:
            best_var = v
            best = cand
    return random_augment(best, rng)


def crop_camera_pair(row: dict, lq_size: int, rng: random.Random):
    lq = load_rgb(str(R2_DATA / row["lq"]))
    hr = load_rgb(str(R2_DATA / row["gt"]))
    assert hr.size == (4 * lq.width, 4 * lq.height)
    best = None
    best_var = -1.0
    tries = 2 if rng.random() < 0.7 else 1
    for _ in range(tries):
        x = rng.randrange(lq.width - lq_size + 1)
        y = rng.randrange(lq.height - lq_size + 1)
        lc = lq.crop((x, y, x + lq_size, y + lq_size))
        hc = hr.crop((x * 4, y * 4, (x + lq_size) * 4, (y + lq_size) * 4))
        if tries == 1:
            best = (lc, hc)
            break
        v = float(np.asarray(lc, dtype=np.float32).std())
        if v > best_var:
            best_var = v
            best = (lc, hc)
    return random_pair_augment(best[0], best[1], rng)


def load_train_pools():
    """Return strictly train-split pools verified against val/test manifests."""
    r1_manifest = json.loads((R1_DATA / "manifest.json").read_text())
    bsds_train = [R1_DATA / r["file"] for r in r1_manifest if r["split"] == "train" and r["domain"] == "regular"]

    cam_rows = [r for r in json.loads((R2_DATA / "camera.json").read_text()) if r["split"] == "train"]
    cam_hr_paths = [R2_DATA / r["gt"] for r in cam_rows]

    prot_assets = json.loads((PROT_SRC / "assets.json").read_text())
    ani_train = [
        PROT_SRC / "media" / r["local"]
        for r in prot_assets
        if r["kind"] == "image" and r["split"] == "train"
    ]
    zh_lines = json.loads((TEXT_TRAIN_DIR / "zh_train_lines.json").read_text())
    latin_lines = json.loads((TEXT_TRAIN_DIR / "latin_train_lines.json").read_text())
    assert len(bsds_train) == 160
    assert len(cam_rows) == 28
    assert len(ani_train) == 37
    return {
        "bsds": bsds_train,
        "camera_pairs": cam_rows,
        "camera_hr": cam_hr_paths,
        "animation": ani_train,
        "zh_lines": zh_lines,
        "latin_lines": latin_lines,
    }
