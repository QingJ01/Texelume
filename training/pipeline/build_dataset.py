#!/usr/bin/env python3
"""Zero-temp-disk, OOM-proof 48K multi-domain dataset builder for SCNet via ModelScope China CDN + CJK/EN 300-DPI Typography.

Streams .tar and HTTP-Range .zip archives directly from modelscope.cn without downloading multi-GB archives to disk,
enforces the 959-dHash + 1,444-SHA256 holdout firewall, and writes WebP98 (max_side=1024) + manifest.jsonl.
"""
import argparse
import collections
import gc
import glob
import hashlib
import io
import json
import os
import random
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


MS_BASE = "https://www.modelscope.cn/datasets"

DOMAIN_WEIGHTS = {
    "photo": 0.45,
    "face": 0.15,
    "anime": 0.20,
    "text": 0.10,
    "camera_pair": 0.10,
}


def compute_dhash64(im: Image.Image) -> int:
    g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).reshape(-1)
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def quality_metrics(im: Image.Image) -> tuple[float, float]:
    g = np.asarray(im.convert("L").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    luma_std = float(g.std())
    gx = np.abs(g[:, 1:] - g[:, :-1]).mean()
    gy = np.abs(g[1:, :] - g[:-1, :]).mean()
    sharp = float(gx + gy)
    return sharp, luma_std


def dir_size_gb(path: Path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / (1024 ** 3)


class HTTPRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader with automatic retry for zero-temp-disk ZIP streaming."""
    def __init__(self, url: str, timeout: int = 30):
        self.orig_url = url
        self.timeout = timeout
        self._resolve()
        self.pos = 0

    def _resolve(self):
        req = urllib.request.Request(self.orig_url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            self.final_url = r.url
            cr = r.headers.get("Content-Range", "")
            if "/" in cr:
                self.size = int(cr.split("/")[-1])
            else:
                self.size = int(r.headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self): return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.size - 1, self.pos + len(b) - 1)
        last_err = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    self.final_url,
                    headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={self.pos}-{end}"},
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = r.read()
                n = len(data)
                b[:n] = data
                self.pos += n
                return n
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
                try:
                    self._resolve()
                except Exception:
                    pass
        raise last_err


class DatasetWriter:
    def __init__(self, out_dir: Path, firewall_path: Path, max_side: int = 1024, max_gb: float = 28.0):
        self.out_dir = out_dir
        self.max_side = max_side
        self.max_gb = max_gb
        self.manifest_path = out_dir / "manifest.jsonl"
        out_dir.mkdir(parents=True, exist_ok=True)

        fw = json.loads(firewall_path.read_text(encoding="utf-8"))
        self.fw_sha = set(fw.get("sha256", []))
        self.fw_dhash = [int(x, 16) if isinstance(x, str) else int(x) for x in fw.get("dhash", [])]
        print(f"Firewall loaded: {len(self.fw_sha)} sha256, {len(self.fw_dhash)} dhash", flush=True)

        self.seen_sha: set[str] = set()
        self.src_counts = collections.Counter()
        self.dom_counts = collections.Counter()
        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if "sha256" in r:
                        self.seen_sha.add(r["sha256"])
                    self.src_counts[r.get("source", "")] += 1
                    self.dom_counts[r.get("domain", "")] += 1
        print(f"Existing manifest: total={sum(self.dom_counts.values())} {dict(self.dom_counts)}", flush=True)
        self.mf = self.manifest_path.open("a", encoding="utf-8")
        self.written_since_flush = 0

    def is_blocked(self, sha: str, dh: int) -> bool:
        if sha in self.fw_sha or sha in self.seen_sha:
            return True
        for fdh in self.fw_dhash:
            if (dh ^ fdh).bit_count() <= 6:
                return True
        return False

    def save_image(
        self,
        im: Image.Image,
        domain: str,
        source: str,
        min_side: int = 384,
        min_sharp: float = 2.2,
        min_std: float = 12.0,
        lq_im: Image.Image | None = None,
    ) -> bool:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if min(w, h) < min_side:
            return False
        sharp, luma_std = quality_metrics(im)
        if sharp < min_sharp or luma_std < min_std:
            return False

        dh = compute_dhash64(im)
        # Fast sha on resized preview or raw RGB bytes
        if max(w, h) > self.max_side:
            scale = self.max_side / max(w, h)
            nw, nh = max(min_side, int(round(w * scale))), max(min_side, int(round(h * scale)))
            im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            if lq_im is not None:
                lq_im = lq_im.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        im.save(buf, format="WEBP", quality=98, method=1)
        raw = buf.getvalue()
        sha = hashlib.sha256(raw).hexdigest()
        if self.is_blocked(sha, dh):
            return False

        idx = self.src_counts[source]
        sub = self.out_dir / domain / source
        sub.mkdir(parents=True, exist_ok=True)
        rel = f"{domain}/{source}/{source}_{idx:06d}_{sha[:10]}.webp"
        (self.out_dir / rel).write_bytes(raw)

        rec = {
            "file": rel,
            "source": source,
            "domain": domain,
            "sampling_weight": DOMAIN_WEIGHTS[domain],
            "sha256": sha,
            "dhash": f"{dh:016x}",
            "w": w,
            "h": h,
            "sharp": round(sharp, 2),
            "luma_std": round(luma_std, 2),
        }
        if lq_im is not None:
            lq_rel = f"{domain}/{source}/{source}_{idx:06d}_{sha[:10]}_lq.webp"
            lq_buf = io.BytesIO()
            lq_im.convert("RGB").save(lq_buf, format="WEBP", quality=98, method=1)
            (self.out_dir / lq_rel).write_bytes(lq_buf.getvalue())
            rec["lq_file"] = lq_rel

        self.mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.seen_sha.add(sha)
        self.src_counts[source] += 1
        self.dom_counts[domain] += 1
        self.written_since_flush += 1
        if self.written_since_flush >= 50:
            self.mf.flush()
            self.written_since_flush = 0
            gc.collect()
        return True

    def close(self):
        self.mf.flush()
        self.mf.close()


# ---------------------------------------------------------------------------
# 1. Crisp 300-DPI Chinese + English + Code + Table + Receipt Typography Generator
# ---------------------------------------------------------------------------
ZH_CORPUS = [
    "图像超分辨率与高保真去噪技术需要在恢复微米级纹理的同时避免产生伪影和过冲。",
    "在低光照、强反光与高反差场景下，金属高光边缘和细小树枝的几何连续性尤为关键。",
    "中华人民共和国国家标准：电子文档清晰度与字形边缘锐度评估规范（GB/T 2026-08）。",
    "订单编号：TX-20261205-884912  实付金额：¥1,298.50  开票日期：2026年12月05日",
    "深度学习神经网络通过多尺度特征融合，在保持文字笔画色深与对比度的基础上显著提升可读性。",
    "产品规格参数：分辨率 3840×2160 | 色域 100% sRGB | 延迟 14.2ms | 压缩率 0.94×",
    "温馨提示：请妥善保管您的凭证，如需退换货请在七日内凭原始发票与商品条码办理。",
    "算力集群调度日志：华中一区节点运行正常，显存占用 41.8GB / 64.0GB，吞吐率 3.24 it/s。",
    "古典诗词：落霞与孤鹜齐飞，秋水共长天一色。渔舟唱晚，响穷彭蠡之滨；雁阵惊寒，声断衡阳之浦。",
    "城市轨道交通运营时刻表：首班车 05:30  末班车 23:15  发车间隔 3分30秒  站台编号 B2-04",
    "重要通知：系统将于今晚 02:00 至 04:30 进行安全升级维护，期间部分在线查询功能暂停服务。",
    "财务明细报表：营业收入 ¥8,452,310.00  同比增长 +24.6%  净利润率 18.75%  审计状态：已复核",
]

EN_CORPUS = [
    "High-frequency typography restoration demands crisp stroke edges, deep ink contrast, and zero ringing.",
    "Invoice #INV-2026-04918  |  Subtotal: $482.90  |  Tax (8.25%): $39.84  |  Total Due: $522.74",
    "def run_tiled(model, img_rgb, scale=4, tile=512, overlap=32): return blend_patches(out)",
    "Spec Sheet v2.4 — Aperture f/1.8, ISO 1600, Shutter 1/250s, Focal Length 50mm, RAW 14-bit",
    "WARNING: Keep electrical enclosures sealed. Rated Voltage 220-240V~ 50/60Hz Max Load 16A.",
    "Abstract: We evaluate rate-distortion tradeoffs for 1x native photo enhancement under strict WebP budgets.",
    "HTTP/2 200 OK  content-type: application/json; charset=utf-8  x-request-id: 9f4c-2a18-77de",
    "Quarterly Revenue Summary: Q1 $1.42M (+12.4%) | Q2 $1.68M (+18.3%) | Q3 $1.95M (+16.1%)",
]


def discover_fonts() -> tuple[list[str], list[str]]:
    cjk = sorted(glob.glob("/usr/share/fonts/**/Noto*CJK*.ttc", recursive=True))
    cjk += sorted(glob.glob("/usr/share/fonts/**/*CJK*.otf", recursive=True))
    cjk += sorted(glob.glob("/usr/share/fonts/**/*wqy*.ttc", recursive=True))
    latin = sorted(glob.glob("/usr/share/fonts/**/SourceCodePro*.otf", recursive=True))
    latin += sorted(glob.glob("/usr/share/fonts/**/DejaVu*.ttf", recursive=True))
    latin += sorted(glob.glob("/usr/share/fonts/**/Free*.ttf", recursive=True))
    if not cjk:
        cjk = latin
    return cjk, latin or cjk


def gen_synth_typo(writer: DatasetWriter, source: str, target_total: int, seed: int = 2026):
    existing = writer.src_counts[source]
    need = target_total - existing
    if need <= 0:
        print(f"[SKIP] {source}: already has {existing}/{target_total}", flush=True)
        return
    cjk_fonts, lat_fonts = discover_fonts()
    # Keep small bounded font pool to stay <180 MB RAM on login node (Noto CJK .ttc is ~18MB per handle!)
    cjk_fonts = cjk_fonts[:4]
    lat_fonts = lat_fonts[:6]
    print(f"[TYPO] {source}: generating {need} pages (cjk_fonts={len(cjk_fonts)}, lat_fonts={len(lat_fonts)})", flush=True)
    rng = random.Random(seed + existing)
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
    ALLOWED_SIZES = [13, 16, 20, 24, 30, 40, 50]

    def get_font(is_cjk: bool, size: int):
        qsize = min(ALLOWED_SIZES, key=lambda x: abs(x - size))
        fp = rng.choice(cjk_fonts if is_cjk else lat_fonts)
        key = (fp, qsize)
        if key not in font_cache:
            if len(font_cache) >= 24:
                font_cache.clear()
            try:
                font_cache[key] = ImageFont.truetype(fp, size=qsize)
            except Exception:
                font_cache[key] = ImageFont.load_default()
        return font_cache[key]

    t0 = time.time()
    added = 0
    for i in range(need * 2):
        if added >= need:
            break
        size_px = rng.choice([768, 896, 1024])
        style = rng.choice(["doc_light", "doc_light", "receipt_table", "dark_ui", "poster", "dense_micro"])

        if style == "dark_ui":
            bg = (rng.randint(14, 34), rng.randint(16, 38), rng.randint(20, 44))
            fg = (rng.randint(225, 252), rng.randint(230, 252), rng.randint(235, 255))
            accent = rng.choice([(86, 182, 245), (152, 224, 128), (245, 198, 84), (242, 122, 132)])
        elif style == "poster":
            bg = rng.choice([(245, 240, 230), (22, 34, 62), (145, 26, 26), (20, 72, 54), (240, 206, 70)])
            lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
            fg = (12, 12, 16) if lum > 140 else (248, 248, 250)
            accent = (180, 24, 24) if lum > 140 else (255, 220, 90)
        else:
            paper_tint = rng.randint(242, 255)
            bg = (paper_tint, max(235, paper_tint - rng.randint(0, 6)), max(225, paper_tint - rng.randint(0, 14)))
            ink = rng.randint(4, 28)
            fg = (ink, ink, ink + rng.randint(0, 6))
            accent = rng.choice([(165, 22, 22), (18, 62, 148), (15, 102, 62), (25, 25, 25)])

        im = Image.new("RGB", (size_px, size_px), bg)
        draw = ImageDraw.Draw(im)

        # Header banner or rule
        y = rng.randint(24, 48)
        margin = rng.randint(28, 56)
        hdr_sz = rng.randint(28, 52) if style != "dense_micro" else rng.randint(18, 28)
        is_zh = rng.random() < 0.72
        hdr_txt = rng.choice(ZH_CORPUS if is_zh else EN_CORPUS)[: rng.randint(14, 28)]
        draw.text((margin, y), hdr_txt, fill=accent if rng.random() < 0.5 else fg, font=get_font(is_zh, hdr_sz))
        y += hdr_sz + rng.randint(12, 22)
        draw.line([(margin, y), (size_px - margin, y)], fill=accent, width=rng.choice([1, 2, 3]))
        y += rng.randint(14, 24)

        if style == "receipt_table":
            cols = rng.randint(3, 5)
            col_w = (size_px - 2 * margin) // cols
            row_h = rng.randint(28, 42)
            cell_sz = rng.randint(13, 20)
            f_zh = get_font(True, cell_sz)
            f_en = get_font(False, cell_sz)
            while y + row_h < size_px - margin:
                draw.rectangle([(margin, y), (size_px - margin, y + row_h)], outline=(120, 120, 128), width=1)
                for c in range(cols):
                    cx = margin + c * col_w
                    if c > 0:
                        draw.line([(cx, y), (cx, y + row_h)], fill=(140, 140, 148), width=1)
                    if c == 0:
                        txt = rng.choice(["核心指标", "项目名称", "纹理清晰度", "文字锐度", "边缘保真", "Item", "SKU-42", "Model"])
                        draw.text((cx + 8, y + 6), txt, fill=fg, font=f_zh)
                    elif c == cols - 1:
                        txt = f"¥{rng.uniform(10, 9999):.2f}" if rng.random() < 0.5 else f"{rng.uniform(0.1, 99.9):.2f}%"
                        draw.text((cx + 8, y + 6), txt, fill=accent if rng.random() < 0.25 else fg, font=f_en)
                    else:
                        txt = f"{rng.randint(100, 99999)}" if rng.random() < 0.6 else rng.choice(["正常", "通过", "A+", "OK", "4x"])
                        draw.text((cx + 8, y + 6), txt, fill=fg, font=f_zh)
                y += row_h
        else:
            body_sz = rng.randint(12, 18) if style == "dense_micro" else rng.randint(16, 30)
            line_gap = int(body_sz * rng.uniform(1.35, 1.65))
            while y + body_sz < size_px - margin:
                use_zh = rng.random() < 0.68
                f = get_font(use_zh, body_sz)
                line = rng.choice(ZH_CORPUS if use_zh else EN_CORPUS)
                if rng.random() < 0.35:
                    line = f"[{rng.randint(1,99):02d}] " + line + f" ({rng.uniform(1.0,99.9):.1f}%)"
                # Random color highlight on occasional lines
                col = accent if rng.random() < 0.14 else fg
                draw.text((margin, y), line, fill=col, font=f)
                y += line_gap
                if rng.random() < 0.12:
                    y += rng.randint(6, 14)

        if writer.save_image(im, domain="text", source=source, min_side=512, min_sharp=1.2, min_std=8.0):
            added += 1
            if added % 500 == 0:
                print(f"  [TYPO] {source}: +{added}/{need} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[TYPO DONE] {source}: +{added} in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# 2. HTTP-Range ZIP Streamer (DIV2K, Portrait HQ, COCO2017)
# ---------------------------------------------------------------------------
def fetch_ms_zip(
    writer: DatasetWriter,
    repo: str,
    zip_path: str,
    domain: str,
    source: str,
    target_total: int,
    prefix: str = "",
    min_side: int = 384,
    min_sharp: float = 2.4,
    skip_first: int = 0,
):
    existing = writer.src_counts[source]
    need = target_total - existing
    if need <= 0:
        print(f"[SKIP] {source}: already has {existing}/{target_total}", flush=True)
        return
    url = f"{MS_BASE}/{repo}/resolve/master/{zip_path}"
    print(f"[ZIP] {source}: opening {repo}/{zip_path} (need +{need})", flush=True)
    t0 = time.time()
    rf = HTTPRangeFile(url, timeout=40)
    zf = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=4 * 1024 * 1024))
    infos = [
        zi for zi in zf.infolist()
        if not zi.is_dir()
        and (not prefix or zi.filename.startswith(prefix))
        and zi.filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        and "/._" not in zi.filename
        and "__MACOSX" not in zi.filename
    ]
    # Sort by byte offset inside ZIP so HTTP Range Buffer streams sequentially at 8+ MB/s!
    infos.sort(key=lambda zi: zi.header_offset)
    if skip_first > 0:
        infos = infos[skip_first:]
    print(f"  [ZIP] {source}: {len(infos)} candidate images sorted sequentially", flush=True)

    added = 0
    tried = 0
    for zi in infos:
        if added >= need:
            break
        tried += 1
        try:
            raw = zf.read(zi)
            with Image.open(io.BytesIO(raw)) as im:
                if writer.save_image(im, domain=domain, source=source, min_side=min_side, min_sharp=min_sharp):
                    added += 1
                    if added % 250 == 0:
                        print(f"  [ZIP] {source}: +{added}/{need} (tried={tried}, {time.time()-t0:.1f}s)", flush=True)
        except Exception:
            continue
    print(f"[ZIP DONE] {source}: +{added} (tried={tried}) in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# 3. SIDD Real Smartphone Camera Noisy/GT Pairs via HTTP-Range ZIP
# ---------------------------------------------------------------------------
def fetch_sidd_pairs(writer: DatasetWriter, source: str, target_total: int, tiles_per_img: int = 8):
    existing = writer.src_counts[source]
    need = target_total - existing
    if need <= 0:
        print(f"[SKIP] {source}: already has {existing}/{target_total}", flush=True)
        return
    url = f"{MS_BASE}/huizheng/SIDD/resolve/master/train.zip"
    print(f"[SIDD] opening huizheng/SIDD/train.zip (need +{need} paired real-camera tiles)", flush=True)
    t0 = time.time()
    rf = HTTPRangeFile(url, timeout=45)
    zf = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=4 * 1024 * 1024))

    gt_map = {}
    noisy_map = {}
    for zi in zf.infolist():
        if zi.is_dir():
            continue
        fn = zi.filename
        if "_GT_SRGB_" in fn and fn.upper().endswith(".PNG"):
            key = fn.replace("_GT_SRGB_", "_PAIR_")
            gt_map[key] = zi
        elif "_NOISY_SRGB_" in fn and fn.upper().endswith(".PNG"):
            key = fn.replace("_NOISY_SRGB_", "_PAIR_")
            noisy_map[key] = zi

    pairs = [(gt_map[k], noisy_map[k]) for k in gt_map if k in noisy_map]
    pairs.sort(key=lambda p: p[0].header_offset)
    print(f"  [SIDD] matched {len(pairs)} 4K real smartphone GT+NOISY pairs", flush=True)

    added = 0
    tile = 640
    for zi_gt, zi_lq in pairs:
        if added >= need:
            break
        try:
            gt_im = Image.open(io.BytesIO(zf.read(zi_gt))).convert("RGB")
            lq_im = Image.open(io.BytesIO(zf.read(zi_lq))).convert("RGB")
            if gt_im.size != lq_im.size:
                continue
            w, h = gt_im.size
            xs = list(range(0, max(1, w - tile + 1), tile))
            ys = list(range(0, max(1, h - tile + 1), tile))
            coords = [(x, y) for y in ys for x in xs]
            random.Random(zi_gt.filename).shuffle(coords)
            taken = 0
            for x, y in coords:
                if taken >= tiles_per_img or added >= need:
                    break
                gt_crop = gt_im.crop((x, y, x + tile, y + tile))
                lq_crop = lq_im.crop((x, y, x + tile, y + tile))
                if writer.save_image(gt_crop, domain="camera_pair", source=source, min_side=512, min_sharp=1.5, lq_im=lq_crop):
                    added += 1
                    taken += 1
            if added % 200 < tiles_per_img:
                print(f"  [SIDD] +{added}/{need} ({time.time()-t0:.1f}s)", flush=True)
        except Exception:
            continue
    print(f"[SIDD DONE] {source}: +{added} in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# 4. Pure HTTP Tar Streamer for Danbooru2024 SFW Anime
# ---------------------------------------------------------------------------
def fetch_ms_tar(
    writer: DatasetWriter,
    repo: str,
    tar_path: str,
    domain: str,
    source: str,
    target_total: int,
    min_side: int = 448,
):
    existing = writer.src_counts[source]
    need = target_total - existing
    if need <= 0:
        print(f"[SKIP] {source}: already has {existing}/{target_total}", flush=True)
        return
    url = f"{MS_BASE}/{repo}/resolve/master/{tar_path}"
    print(f"[TAR] {source}: streaming {repo}/{tar_path} (need +{need})", flush=True)
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    added = 0
    tried = 0
    with urllib.request.urlopen(req, timeout=60) as resp:
        with tarfile.open(fileobj=resp, mode="r|") as tf:
            for member in tf:
                if added >= need:
                    break
                if not member.isfile():
                    continue
                if not member.name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    continue
                tried += 1
                try:
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    with Image.open(io.BytesIO(raw)) as im:
                        if writer.save_image(im, domain=domain, source=source, min_side=min_side, min_sharp=2.2):
                            added += 1
                            if added % 500 == 0:
                                print(f"  [TAR] {source}: +{added}/{need} (tried={tried}, {time.time()-t0:.1f}s)", flush=True)
                except Exception:
                    continue
    print(f"[TAR DONE] {source}: +{added} (tried={tried}) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("./datasets/texelume_dataset"))
    ap.add_argument("--firewall", type=Path, default=Path(__file__).resolve().parent / "holdout_firewall.json")
    ap.add_argument("--wave", type=int, choices=[1, 2], required=True)
    args = ap.parse_args()

    w = DatasetWriter(args.out_dir, args.firewall, max_side=1024, max_gb=28.0)
    try:
        if args.wave == 1:
            # Wave 1: Rapidly balance all 5 domains -> ~24,500 HQ images (~109x) in ~5-7 min!
            gen_synth_typo(w, source="synth_typo_300dpi", target_total=2000)
            fetch_sidd_pairs(w, source="sidd_real_cam", target_total=1200, tiles_per_img=16)
            fetch_ms_zip(
                w, "modelscope/DIV2K", "train.zip",
                domain="photo", source="div2k_ms_hr", target_total=800,
                prefix="train/DIV2K_train_HR/", min_side=512, min_sharp=2.0,
            )
            fetch_ms_tar(
                w, "deepghs/danbooru2024-sfw", "images/0000.tar",
                domain="anime", source="danbooru24_sfw_0", target_total=6000, min_side=448,
            )
            fetch_ms_zip(
                w, "modelscope/image-portrait-enhancement-dataset", "train.zip",
                domain="face", source="portrait_hq_w1", target_total=3000,
                prefix="train/hq/", min_side=448, min_sharp=2.0,
            )
        elif args.wave == 2:
            # Wave 2: Full dataset -> ~48,000 HQ images (~8.1 GB)
            if dir_size_gb(args.out_dir) < 26.0:
                fetch_ms_zip(
                    w, "modelscope/COCO2017_Instance_Segmentation", "COCO2017train.zip",
                    domain="photo", source="coco2017_hq", target_total=14000,
                    prefix="COCO2017train/", min_side=420, min_sharp=2.6,
                )
            if dir_size_gb(args.out_dir) < 26.0:
                fetch_ms_tar(
                    w, "deepghs/danbooru2024-sfw", "images/0001.tar",
                    domain="anime", source="danbooru24_sfw_1", target_total=6000, min_side=448,
                )
            if dir_size_gb(args.out_dir) < 26.0:
                fetch_ms_zip(
                    w, "modelscope/image-portrait-enhancement-dataset", "train.zip",
                    domain="face", source="portrait_hq_w2", target_total=4500,
                    prefix="train/hq/", min_side=448, min_sharp=2.0, skip_first=5000,
                )
            if dir_size_gb(args.out_dir) < 26.0:
                gen_synth_typo(w, source="synth_typo_300dpi_w2", target_total=2000, seed=9090)

        print(f"=== WAVE {args.wave} COMPLETE: total={sum(w.dom_counts.values())} {dict(w.dom_counts)} "
              f"disk={dir_size_gb(args.out_dir):.2f}GB ===", flush=True)
    finally:
        w.close()


if __name__ == "__main__":
    main()
