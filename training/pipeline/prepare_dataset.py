"""Streaming 200x (~48,000 HQ images) Hugging Face dataset fetcher, quality cleaner, and leakage firewall.

Supports:
  --profile full-200x    Fetch & clean all 48,000 HQ images (~110-140 GB recommended on cloud GPU disk)
  --profile medium-50x   Fetch & clean 12,000 HQ images (~30 GB)
  --profile local-smoke  Fetch & clean 120 images (~40 MB) for Mac M1 pipeline verification
"""
import argparse
import hashlib
import io
import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

CATALOG_PATH = Path(__file__).resolve().with_name("datasets_catalog.json")
FIREWALL_PATH = Path(__file__).resolve().with_name("holdout_firewall.json")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def dhash64(im: Image.Image) -> str:
    """64-bit perceptual difference hash to prevent near-duplicate test leakage."""
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bit)
    return f"{val:016x}"


def jpeg_blockiness(gray: np.ndarray) -> float:
    """Measure 8x8 JPEG block boundary discontinuity ratio (>1.35 indicates heavy prior JPEG artifacts)."""
    h, w = gray.shape
    if h < 32 or w < 32:
        return 1.0
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    bx = dx[:, 7::8].mean() if dx.shape[1] > 8 else 0.0
    ix = dx.mean() + 1e-6
    by = dy[7::8, :].mean() if dy.shape[0] > 8 else 0.0
    iy = dy.mean() + 1e-6
    return float(0.5 * (bx / ix + by / iy))


def laplacian_sharpness(gray: np.ndarray) -> float:
    """Estimate image crispness using 3x3 Laplacian standard deviation."""
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(lap.std())


def quality_check(im: Image.Image, gates: dict, domain: str) -> tuple[bool, dict]:
    w, h = im.size
    min_side = 224 if domain in ("text", "face") else gates["min_side_px"]
    if min(w, h) < min_side:
        return False, {"reason": "too_small", "size": [w, h]}
    # Check aspect ratio sanity
    if max(w, h) / max(1, min(w, h)) > 5.0 and domain != "text":
        return False, {"reason": "extreme_aspect", "size": [w, h]}
    # Compute quality stats on center crop (max 512px) for fast streaming throughput
    cx, cy = w // 2, h // 2
    cw, ch = min(w, 512), min(h, 512)
    crop = im.crop((cx - cw // 2, cy - ch // 2, cx + cw // 2, cy + ch // 2))
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    luma_std = float(gray.std())
    if luma_std < gates["min_luma_std"]:
        return False, {"reason": "flat_blank", "luma_std": round(luma_std, 2)}
    blk = jpeg_blockiness(gray)
    if blk > gates["max_jpeg_blockiness"]:
        return False, {"reason": "jpeg_blocky", "blockiness": round(blk, 3)}
    sharp = laplacian_sharpness(gray)
    min_sharp = 4.0 if domain == "anime" else gates["min_laplacian_std"]
    if sharp < min_sharp:
        return False, {"reason": "blurry", "sharp": round(sharp, 2)}
    return True, {"w": w, "h": h, "blockiness": round(blk, 3), "sharp": round(sharp, 2), "luma_std": round(luma_std, 2)}


def collect_holdout_hashes(workspace: Path) -> tuple[set[str], set[str]]:
    """Build SHA-256 and perceptual dHash firewall from bundled JSON + ALL local val & test sets."""
    shas, dhashes = set(), set()
    if FIREWALL_PATH.exists():
        try:
            fw = json.loads(FIREWALL_PATH.read_text(encoding="utf-8"))
            shas.update(fw.get("sha256", []))
            dhashes.update(fw.get("dhash", []))
        except Exception:
            pass
    scan_dirs = [
        workspace / "work/texelume-4x/data/val",
        workspace / "work/texelume-4x/data/test",
        workspace / "work/texelume-4x/data/real",
        workspace / "work/texelume-4x-r2/data/fresh",
        workspace / "work/texelume-general-r3/data/synthetic",
        workspace / "work/texelume-general-r3/data/camera",
        workspace / "work/texelume-plus/eval_text_face/data",
    ]
    for d in scan_dirs:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                try:
                    raw = p.read_bytes()
                    shas.add(sha256_bytes(raw))
                    with Image.open(io.BytesIO(raw)) as im:
                        dhashes.add(dhash64(im))
                except Exception:
                    pass
    return shas, dhashes


def extract_pil_image(row: dict) -> Image.Image | None:
    for key in ("GT", "gt", "clean", "target", "hr", "HQ", "hq", "image", "img", "png", "jpg", "webp"):
        val = row.get(key)
        if val is None:
            continue
        try:
            if isinstance(val, Image.Image):
                return ImageOps.exif_transpose(val).convert("RGB")
            if isinstance(val, dict) and val.get("bytes"):
                return ImageOps.exif_transpose(Image.open(io.BytesIO(val["bytes"]))).convert("RGB")
        except Exception:
            continue
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True, help="Target root for cleaned 200x dataset")
    ap.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--profile", choices=["local-smoke", "medium-50x", "full-200x"], default="full-200x")
    ap.add_argument("--sources", nargs="*", help="Optional subset of source IDs from datasets_catalog.json")
    ap.add_argument("--max-side", type=int, default=1024, help="Downscale ultra-huge >max-side images cleanly to cap disk")
    ap.add_argument("--format", choices=["png", "webp", "webp98"], default="webp98", help="webp98 (~200KB, >48dB), webp (lossless), or png")
    ap.add_argument("--max-dir-gb", type=float, default=42.0, help="Stop safely if out_dir size exceeds quota cap")
    ap.add_argument("--manifest-name", type=str, default="manifest.jsonl", help="Manifest filename (enables parallel source workers)")
    ap.add_argument("--min-free-gb", type=float, default=2.0, help="Abort safely if disk free space drops below threshold")
    ap.add_argument("--dry-run", action="store_true", help="Print plan and firewall stats without downloading")
    ap.add_argument("--export-firewall", action="store_true", help="Export local holdout hashes to holdout_firewall.json")
    args = ap.parse_args()

    catalog = json.loads(CATALOG_PATH.read_text())
    gates = catalog["quality_gates"]
    scale = {"local-smoke": 0.0025, "medium-50x": 0.25, "full-200x": 1.0}[args.profile]

    selected = [s for s in catalog["sources"] if not args.sources or s["id"] in args.sources]
    plan = []
    for s in selected:
        n = max(10, int(round(s["target_count"] * scale))) if args.profile != "full-200x" else s["target_count"]
        plan.append((s, n))

    total_target = sum(n for _, n in plan)
    free_gb = shutil.disk_usage(args.out_dir.parent if args.out_dir.parent.exists() else Path.cwd()).free / (1024 ** 3)
    print(f"=== Texelume 200x Dataset Pipeline (profile={args.profile}) ===")
    print(f"Target images: {total_target:,} across {len(plan)} sources | Free disk: {free_gb:.1f} GB")
    for s, n in plan:
        print(f"  - {s['id']:22s} [{s['domain']:11s}] {s['repo']:38s} target={n:6,d} (weight={s['sampling_weight']:.2f})")

    holdout_shas, holdout_dhashes = collect_holdout_hashes(args.workspace)
    print(f"Leakage firewall loaded: {len(holdout_shas):,} SHA-256 hashes, {len(holdout_dhashes):,} perceptual dHashes.")
    if args.export_firewall:
        FIREWALL_PATH.write_text(
            json.dumps({"sha256": sorted(holdout_shas), "dhash": sorted(holdout_dhashes)}, indent=2),
            encoding="utf-8",
        )
        print(f"Exported firewall to {FIREWALL_PATH}")
    if args.dry_run:
        return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Missing Hugging Face `datasets` library. Install with:\n"
            "  pip install datasets huggingface_hub pillow numpy"
        ) from exc

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / args.manifest_name
    seen_dhashes = set(holdout_dhashes)
    existing_counts: dict[str, int] = {}
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                if (args.out_dir / r["file"]).exists():
                    existing_counts[r["source"]] = existing_counts.get(r["source"], 0) + 1
                    if r.get("dhash"):
                        seen_dhashes.add(r["dhash"])
            except Exception:
                continue
        if existing_counts:
            print(f"Resuming existing manifest: {sum(existing_counts.values()):,} images already cached.", flush=True)
    saved_total = sum(existing_counts.values())
    written_bytes = 0

    with manifest_path.open("a", encoding="utf-8") as mf:
        for s, target_n in plan:
            sid, domain, repo = s["id"], s["domain"], s["repo"]
            kept = existing_counts.get(sid, 0)
            if kept >= target_n:
                print(f"\n[Skip] {sid}: already have {kept:,}/{target_n:,} images.", flush=True)
                continue
            dom_dir = args.out_dir / domain / sid
            dom_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n[Fetching] {sid} ({repo}) -> target {target_n:,} (have {kept:,})...", flush=True)
            ds = None
            cand_specs = []
            if s.get("data_files"):
                cand_specs.append((repo, s["data_files"]))
            if s.get("fallback_data_files"):
                cand_specs.append((repo, s["fallback_data_files"]))
            if not s.get("data_files"):
                cand_specs.append((repo, None))
            for fr in s.get("fallback_repos", []):
                cand_specs.append((fr, None))
            for cand_repo, df_pat in cand_specs:
                try:
                    kw = dict(split=s.get("split", "train"), streaming=True)
                    if df_pat:
                        kw["data_files"] = df_pat
                    ds = load_dataset(cand_repo, **kw)
                    print(f"  Connected streaming repo: {cand_repo} (data_files={df_pat})", flush=True)
                    break
                except Exception as e:
                    print(f"  Warning: could not open {cand_repo} ({df_pat}): {e}", flush=True)
            if ds is None:
                continue

            scanned = 0
            try:
                for row in ds:
                    if kept >= target_n:
                        break
                    scanned += 1
                    if scanned % 500 == 0:
                        free_now = shutil.disk_usage(args.out_dir).free / (1024 ** 3)
                        if free_now < args.min_free_gb:
                            print(f"STOPPING SAFELY: free disk {free_now:.2f} GB < {args.min_free_gb} GB", flush=True)
                            return
                    im = extract_pil_image(row)
                    if im is None:
                        continue
                    ok, info = quality_check(im, gates, domain)
                    if not ok:
                        continue
                    dh = dhash64(im)
                    if dh in seen_dhashes:
                        continue
                    if max(im.size) > args.max_side:
                        im.thumbnail((args.max_side, args.max_side), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    if args.format == "webp98":
                        im.save(buf, format="WEBP", quality=98, method=4)
                        ext = ".webp"
                    elif args.format == "webp":
                        im.save(buf, format="WEBP", lossless=True, method=4)
                        ext = ".webp"
                    else:
                        im.save(buf, format="PNG", compress_level=4)
                        ext = ".png"
                    raw = buf.getvalue()
                    h = sha256_bytes(raw)
                    if h in holdout_shas:
                        continue
                    seen_dhashes.add(dh)
                    out_file = dom_dir / f"{sid}_{kept:06d}_{h[:10]}{ext}"
                    out_file.write_bytes(raw)
                    written_bytes += len(raw)
                    if written_bytes > args.max_dir_gb * (1024 ** 3):
                        print(f"STOPPING SAFELY: written {written_bytes/(1024**3):.1f} GB > cap {args.max_dir_gb} GB", flush=True)
                        return
                    rec = {
                        "file": str(out_file.relative_to(args.out_dir)),
                        "source": sid,
                        "domain": domain,
                        "sampling_weight": s["sampling_weight"],
                        "sha256": h,
                        "dhash": dh,
                        **info,
                    }
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    mf.flush()
                    kept += 1
                    saved_total += 1
                    if kept % 250 == 0 or kept == target_n:
                        print(f"  [{sid}] kept {kept:,}/{target_n:,} (scanned {scanned:,})", flush=True)
            except Exception as e:
                print(f"  Warning: stream interrupted for {sid} after keeping {kept:,}: {e}", flush=True)

    print(f"\nDone! Total cleaned images available: {saved_total:,} -> {manifest_path}")


if __name__ == "__main__":
    main()
