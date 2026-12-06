## <div align="center"><b><a href="model_zoo.md">English</a> | <a href="model_zoo_CN.md">简体中文</a></b></div>

# 🏰 Texelume Model Zoo

This page lists all Texelume models across the three product lines (**Mini `1×`**, **Plus `4×`**, and **Pro `4×`**), including their exact training origin (**from-scratch** vs **post-trained from upstream checkpoints**), latency, CLI usage, and verification status.

---

## 1. Model Summary

| Model Name | File | Scale | Arch / Params | Size | Training Origin | M1 MPS Latency | CLI `--mode` | Status |
| :--- | :--- | :---: | :--- | :---: | :--- | :---: | :--- | :---: |
| **Texelume Mini (`1×`)** | `Texelume-Mini-1x.pth` | `1×` | `NAFNetMini` (3.9M) | 15 MB | **From scratch** (48,384-img multi-domain dataset) | `327 ms` (512²) | `--mode mini` | ✅ Verified (v2 fine-tune in progress) |
| **Texelume Mini S1** | `Texelume-Mini-1x-S1.pth` | `1×` | `NAFNetMini` (3.9M) | 15 MB | **From scratch** (Stage-1 fidelity anchor) | `327 ms` (512²) | `--mode mini --dni 0.0` | ✅ Verified |
| **Texelume Plus-Photo** | `Texelume-Plus-Photo.pth` | `4×` | `SRVGG32` (1.21M) | 4.88 MB | Post-trained from `realesr-general-x4v3.pth` (`0.55 S2 + 0.45 v3`) | `144 ms` (256→1024) | `--mode plus` | ✅ Verified |
| **Texelume Plus-Photo S1** | `Texelume-Plus-Photo-S1.pth` | `4×` | `SRVGG32` (1.21M) | 4.88 MB | Post-trained from `realesr-general-x4v3.pth` (Stage-1 anchor) | `144 ms` (256→1024) | `--mode plus --dni 0.0` | ✅ Verified |
| **Texelume Plus-Anime** | `Texelume-Plus-Anime.pth` | `4×` | `SRVGG16` (0.62M) | 2.50 MB | Post-trained from `realesr-animevideov3.pth` (`0.50 S2 + 0.50 av3`) | `83 ms` (256→1024) | `--mode plus-anime` | ✅ Verified |
| **Texelume Plus-Anime S1** | `Texelume-Plus-Anime-S1.pth` | `4×` | `SRVGG16` (0.62M) | 2.50 MB | Post-trained from `realesr-animevideov3.pth` (Stage-1 anchor) | `83 ms` (256→1024) | `--mode plus-anime --dni 0.0` | ✅ Verified |
| **Texelume Pro-Photo** | `Texelume-Pro-Photo.pth` | `4×` | `RRDBNet-23` (16.7M) | 63.91 MB | Post-trained from `RealESRGAN_x4plus.pth` (`0.55 S2 + 0.45 x4plus`) | `1.61 s` (256→1024) | `--mode pro` | ✅ Verified |
| **Texelume Pro-Photo S1** | `Texelume-Pro-Photo-S1.pth` | `4×` | `RRDBNet-23` (16.7M) | 63.91 MB | Post-trained from `RealESRGAN_x4plus.pth` (Stage-1 anchor) | `1.61 s` (256→1024) | `--mode pro --dni 0.0` | ✅ Verified |
| **Texelume Pro-Anime** | `Texelume-Pro-Anime.pth` | `4×` | `RRDBNet-6B` (4.5M) | 17.10 MB | Post-trained from `RealESRGAN_x4plus_anime_6B.pth` (3-layer v2, `0.75 S2 + 0.25 6B`) | `629 ms` (256→1024) | `--mode pro-anime` | ✅ Verified |
| **Texelume Pro-Anime S1** | `Texelume-Pro-Anime-S1.pth` | `4×` | `RRDBNet-6B` (4.5M) | 17.10 MB | Post-trained from `RealESRGAN_x4plus_anime_6B.pth` (Stage-1 anchor) | `629 ms` (256→1024) | `--mode pro-anime --dni 0.0` | ✅ Verified |

---

## 2. How to Choose a Model

- **Want to clean up a photo without upscaling (and keep file size <= original)?**
  Use **`Texelume-Mini-1x`** (`--mode mini --max-ratio 1.08`). Clean inputs pass through at `47+ dB` without harm, while noisy, blurred, or JPEG-compressed photos are cleanly restored.
- **Want fast 4× upscaling on a laptop / Apple Silicon / video frames?**
  Use **`Texelume-Plus-Photo`** (`--mode plus`) for real photos, portraits, wildlife, and DSLR captures, or **`Texelume-Plus-Anime`** (`--mode plus-anime`) for 2D/3D animation and comics.
- **Want maximum 4× restoration quality regardless of latency (low-light bricks, fine foliage, heavily compressed vintage cartoons, or faint pencil sketches)?**
  Use **`Texelume-Pro-Photo`** (`--mode pro`) or **`Texelume-Pro-Anime`** (`--mode pro-anime`).

---

## 3. Verified Benchmark Highlights

### Texelume Mini (`1×`, from scratch)
- **Clean No-Harm Identity**: `47.26 dB` (vs legacy 1× `30.78 dB`)
- **2-Pass Idempotency**: `51.77 dB`
- **WebP-RD Output/Input Size Ratio**: `0.75× – 1.07×`
- Full design & stress audit: [docs/designs/texelume-mini.md](designs/texelume-mini.md)

### Texelume Plus (`4×`, post-trained + linear blend)
- **`Plus-Photo` (`4.88 MB`, `144 ms`)**:
  - 5-bucket mean LPIPS↓: **`0.2215`** vs `realesr-general-x4v3` **`0.2721`** (-18.6%)
  - 15-case real photo & DSLR visual audit: **10/11** photo/camera wins over `realesr-general-x4v3` (including 2 wins over 16× slower 64 MB `RealESRGAN_x4plus`)
- **`Plus-Anime` (`2.50 MB`, `83 ms`)**:
  - 4-bucket mean PSNR / SSIM / LPIPS↓: **`27.67 dB` / `0.8095` / `0.2079`** vs `realesr-animevideov3` **`27.48 dB` / `0.8003` / `0.2807`** (-26.0% LPIPS, free of double-edge ghosting on heavily compressed vintage animation)
- Full design & 30-case audit: [docs/designs/texelume-plus.md](designs/texelume-plus.md)

### Texelume Pro (`4×`, flagship post-trained)
- Full training recipe, 3-layer weak-edge preservation design, and acceptance gates: [docs/designs/texelume-pro.md](designs/texelume-pro.md)
