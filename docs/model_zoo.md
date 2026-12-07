## <div align="center"><b><a href="model_zoo.md">English</a> | <a href="model_zoo_CN.md">简体中文</a></b></div>

# 🏰 Texelume Model Zoo

This page lists all Texelume models across the three product lines (**Mini `1×`**, **Plus `4×`**, and **Pro `4×`**), including their training origin (**from-scratch** vs **post-trained from upstream checkpoints**), latency, and CLI usage.

- **Download Weights**: [**GitHub Releases (`v1.0.0`)**](https://github.com/QingJ01/Texelume/releases/tag/v1.0.0) · [**🤗 Hugging Face (`QingJ01/Texelume`)**](https://huggingface.co/QingJ01/Texelume)

---

## 1. Model Summary

| Model Name | File | Scale | Arch / Params | Size | Training Origin | M1 MPS Latency | CLI `--mode` | Status |
| :--- | :--- | :---: | :--- | :---: | :--- | :---: | :--- | :---: |
| **Texelume Mini (`1×`)** | `Texelume-Mini-1x.pth` | `1×` | `NAFNetMini` (3.9M) | 15 MB | **From scratch** (48K multi-domain dataset) | `321 ms` (512²) | `--mode mini` | ✅ Ready |
| **Texelume Mini S1** | `Texelume-Mini-1x-S1.pth` | `1×` | `NAFNetMini` (3.9M) | 15 MB | **From scratch** (Stage-1 fidelity anchor) | `321 ms` (512²) | `--mode mini --dni 0.0` | ✅ Ready |
| **Texelume Plus-Photo** | `Texelume-Plus-Photo.pth` | `4×` | `SRVGG32` (1.21M) | 4.88 MB | Post-trained from `realesr-general-x4v3.pth` + DNI | `114 ms` (256→1024) | `--mode plus` | ✅ Ready |
| **Texelume Plus-Photo S1** | `Texelume-Plus-Photo-S1.pth` | `4×` | `SRVGG32` (1.21M) | 4.88 MB | Post-trained from `realesr-general-x4v3.pth` (Stage-1 anchor) | `114 ms` (256→1024) | `--mode plus --dni 0.0` | ✅ Ready |
| **Texelume Plus-Anime** | `Texelume-Plus-Anime.pth` | `4×` | `SRVGG16` (0.62M) | 2.50 MB | Post-trained from `realesr-animevideov3.pth` + DNI | `63 ms` (256→1024) | `--mode plus-anime` | ✅ Ready |
| **Texelume Plus-Anime S1** | `Texelume-Plus-Anime-S1.pth` | `4×` | `SRVGG16` (0.62M) | 2.50 MB | Post-trained from `realesr-animevideov3.pth` (Stage-1 anchor) | `63 ms` (256→1024) | `--mode plus-anime --dni 0.0` | ✅ Ready |
| **Texelume Pro-Photo** | `Texelume-Pro-Photo.pth` | `4×` | `RRDBNet-23` (16.7M) | 63.91 MB | Post-trained from `RealESRGAN_x4plus.pth` + DNI | `1.61 s` (256→1024) | `--mode pro` | ✅ Ready |
| **Texelume Pro-Photo S1** | `Texelume-Pro-Photo-S1.pth` | `4×` | `RRDBNet-23` (16.7M) | 63.91 MB | Post-trained from `RealESRGAN_x4plus.pth` (Stage-1 anchor) | `1.61 s` (256→1024) | `--mode pro --dni 0.0` | ✅ Ready |
| **Texelume Pro-Anime** | `Texelume-Pro-Anime.pth` | `4×` | `RRDBNet-6B` (4.5M) | 17.10 MB | Post-trained from `RealESRGAN_x4plus_anime_6B.pth` + DNI | `562 ms` (256→1024) | `--mode pro-anime` | ✅ Ready |
| **Texelume Pro-Anime S1** | `Texelume-Pro-Anime-S1.pth` | `4×` | `RRDBNet-6B` (4.5M) | 17.10 MB | Post-trained from `RealESRGAN_x4plus_anime_6B.pth` (Stage-1 anchor) | `562 ms` (256→1024) | `--mode pro-anime --dni 0.0` | ✅ Ready |

---

## 2. How to Choose a Model

- **Want to clean up a photo without upscaling (and keep file size <= original)?**
  Use **`Texelume-Mini-1x`** (`--mode mini --max-ratio 1.08`). Clean inputs pass through at `47+ dB` without harm, while noisy, blurred, or JPEG-compressed photos are cleanly restored.
- **Want fast 4× upscaling on a laptop / Apple Silicon / video frames?**
  Use **`Texelume-Plus-Photo`** (`--mode plus`) for real photos, portraits, wildlife, and DSLR captures, or **`Texelume-Plus-Anime`** (`--mode plus-anime`) for 2D/3D animation and comics.
- **Want maximum 4× restoration quality regardless of latency (low-light bricks, fine foliage, heavily compressed vintage cartoons, or faint pencil sketches)?**
  Use **`Texelume-Pro-Photo`** (`--mode pro`) or **`Texelume-Pro-Anime`** (`--mode pro-anime`).

---

## 3. Model Characteristics & Benchmarks

- **Texelume Mini (`1×`, from scratch)**: Clean-image pass-through at `47+ dB` (`51.8 dB` 2-pass idempotency) with `0.75× – 1.07×` WebP-RD file-size ratio. Design details: [docs/designs/texelume-mini.md](designs/texelume-mini.md).
- **Texelume Plus (`4×`, lightweight on-device)**: Fast `SRVGG32/16` models tailored for laptops, Apple Silicon, and video frames with natural textures and smooth contours. Design details: [docs/designs/texelume-plus.md](designs/texelume-plus.md).
- **Texelume Pro (`4×`, flagship quality)**: High-capacity `RRDBNet-23/6B` models for fine micro-textures, sharp vintage anime ink, natural 3D shading, and faint pencil/UI line preservation. Design details: [docs/designs/texelume-pro.md](designs/texelume-pro.md).
- **Full Benchmarks**: See [docs/evaluation.md](evaluation.md) for complete quantitative comparisons against Real-ESRGAN and Waifu2x.
