## <div align="center"><b><a href="README.md">English</a> | <a href="README_CN.md">简体中文</a></b></div>

# Texelume Architecture & Engineering Design Overview

Texelume is structured into three cleanly decoupled model lines organized by **compute budget × restoration objective**:

| Product Line | Training Origin | Architecture / Params | Single Weight Size | Apple M1 MPS Latency | Core Objective | Design Doc |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **Texelume Mini (`1×`)** | **Trained from scratch** (NAFNet-inspired, zero upstream weights) | `NAFNetMini` (3.9M) + WebP-RD | 15 MB | `327 ms` (512²) | Native denoising, deblocking, deblurring & text clarity, `47+ dB` clean no-harm, zero file-size bloat | [texelume-mini.md](texelume-mini.md) |
| **Texelume Plus (`4×`)** | **Post-trained** (`realesr-general-x4v3` / `animevideov3`) + DNI | `SRVGG32` (1.21M) / `SRVGG16` (0.62M) | 4.8 MB / 2.5 MB | `144 ms` / `83 ms` (256→1024) | Ultra-fast on-device 4× SR (16× faster than RRDB-23), beating same-size upstream `Real-ESRGAN v3` checkpoints | [texelume-plus.md](texelume-plus.md) |
| **Texelume Pro (`4×`)** | **Direct post-trained** (`RealESRGAN_x4plus` / `anime_6B`) | `RRDBNet-23` (16.7M) / `RRDBNet-6B` (4.5M) | 64 MB / 18 MB | `~2.3 s` / `~0.76 s` (256→1024) | Breaks lightweight capacity ceiling on low-light micro-textures, fine twigs, vintage cartoons & faint pencil lines | [texelume-pro.md](texelume-pro.md) |

---

## 1. End-to-End System & Inference Architecture

```mermaid
flowchart LR
  subgraph Data["1. Anti-Leakage 48K Dataset"]
    D1["Open-Source Corpora<br/>LSDIR / DIV2K / FFHQ / OCR / SIDD / Danbooru"] --> D2["959-Hash Firewall<br/>SHA-256 + 64-bit dHash"]
    D2 --> D3["48,384 HQ WebP-98<br/>(manifest.jsonl)"]
  end
  subgraph Train["2. Domain-Specific Training"]
    D3 --> T1["Mini 1x (From Scratch)<br/>NAFNetMini + 70/30 Mini-v2"]
    D3 --> T2["Plus 4x (Post-Trained)<br/>SRVGG32/16 + Stabilized GAN"]
    D3 --> T3["Pro 4x (Post-Trained)<br/>RRDB23/6B + Anime-v2 3-Layer"]
  end
  subgraph Gate["3. Calibration & Promotion"]
    T1 --> G1["EMA + S1 Anchor"]
    T2 --> G1
    T3 --> G1
    G1 --> G2["Linear DNI Calibration<br/>(Single Weight, Zero Cost)"]
    G2 --> G3["Zero-Regression Gate<br/>Multi-Bucket LPIPS + 1:1 Visual"]
    G3 -->|"PASS"| P["weights/ Release"]
  end
```

```mermaid
flowchart TD
  IN["Input Image / Video Frame"] --> Q{"Need 4x Upscaling?"}
  Q -->|"No (Native 1x)"| M["Texelume Mini 1x<br/>NAFNetMini 3.9M + WebP-RD<br/>(327 ms, size <= 1.08x)"]
  Q -->|"Yes (4x)"| S{"Latency vs Flagship?"}
  S -->|"Fast On-Device"| PL{"Photo or Anime?"}
  PL -->|"Photo / DSLR / Face"| PP["Texelume Plus-Photo<br/>SRVGG32 4.8 MB (144 ms)"]
  PL -->|"Anime / Comic / 3D"| PA["Texelume Plus-Anime<br/>SRVGG16 2.5 MB (83 ms)"]
  S -->|"Flagship Quality"| PR{"Photo or Anime?"}
  PR -->|"Photo / Dark Bricks / Twigs"| RP["Texelume Pro-Photo<br/>RRDBNet-23 64 MB"]
  PR -->|"Vintage Anime / Faint Lines"| RA["Texelume Pro-Anime<br/>RRDBNet-6B 18 MB"]
```

## 2. Anti-Leakage Multi-Domain HQ Dataset (48,384 Images)

Built automatically via [build_dataset.py](../../training/pipeline/build_dataset.py) in high-quality WebP-98 (~8.1 GB total). Every candidate image passes a **959-fingerprint SHA-256 + 64-bit dHash holdout firewall** ([holdout_firewall.json](../../training/pipeline/holdout_firewall.json)) plus resolution, blockiness, and sharpness gates:

| Domain | Sources | Images | Purpose |
| :--- | :--- | ---: | :--- |
| `photo` | LSDIR + DIV2K + COCO2017 HQ filtered | 21,038 | Generalization across landscapes, architecture, fur, metal, fine twigs |
| `anime` | Genshin HQ + Danbooru2024 SFW | 12,391 | Clean anime contours, cel-shaded fills, 2D characters |
| `face` | FFHQ + Portrait HQ | 9,552 | Natural skin texture, hair strands, realistic eyes/brows |
| `text` | Real OCR invoices + 4,000 300-DPI ZH/EN renders (Noto CJK / SourceCodePro) | 4,125 | Crisp CJK & Latin strokes without warping or hollow ringing |
| `camera_pair` | DrealSR + 1,200 real SIDD 4K smartphone noisy/GT pairs | 1,278 | Real camera sensor ISO noise & optical PSF alignment |
| **Total** | **5 complementary domains (zero test leakage)** | **48,384** | Shared training foundation for Mini, Plus, and Pro |

---

## 3. Five Key Engineering Decisions (Empirically Driven)

1. **Direct Post-Training from Upstream Pretrained Checkpoints Beats From-Scratch `SPAN-48` for 4× Blind SR**
   - Empirical testing of a 60k-step from-scratch `SPAN-48` triggered our non-regression redline: **2× slower on Apple M1 MPS** (`283.9 ms` vs `SRVGG32 144.7 ms`) and visibly blurry/under-converged (`r3_regular` LPIPS `0.3370` vs `0.2299`).
   - Switching to direct Stage-2 low-LR post-training from upstream pretrained checkpoints (`realesr-general-x4v3`, `realesr-animevideov3`, `RealESRGAN_x4plus`, `RealESRGAN_x4plus_anime_6B`) surpassed 60k-step from-scratch metrics within **200 steps**.
2. **Five-Part GAN Collapse Prevention ([train_pro.py](../../training/pipeline/train_pro.py))**
   - Eliminated early discriminator dominance (`d -> 0.018`, `gan -> 10.28`) using **TTUR (`d_lr = 0.5 × g_lr`) + synchronized G/D warmup & cosine decay + one-sided soft real label (`0.95`) + adaptive D throttle (`skip D step if loss_d < 0.30`) + `l_gan.clamp(max=4.0)` + `16×16` low-frequency color anchor `l_color`**, locking `d` stably at `0.45–0.68`.
3. **Linear Mode-Connected DNI Blending (Single Weight, Zero Overhead)**
   - Post-trained checkpoints share the same linear basin as their upstream pretrained base and companion GAN-free `S1` anchor.
   - When pure Stage-2 overshoots high-frequency Laplacian energy (`Lap/GT`), linear interpolation (`0.55 S2 + 0.45 v3` for Plus-Photo; `0.50 S2 + 0.50 av3` for Plus-Anime) eliminates text ringing, flat-area grain, and double-edge ghosting artifacts with **zero runtime cost**.
4. **Domain-Specific Line Losses: Photo `3×3 Black-Hat` vs Anime Band-Pass `weak_edge_preservation_loss`**
   - 30-case 2× visual inspection revealed that `3×3` morphological `w_thin` protects 1px photo twigs, yet sharpens 1px JPEG ringing halos beside thick anime contours into double-edge ghosting artifacts.
   - `Pro-Anime v2` disables `w_thin=0.0` and introduces [weak_edge_preservation_loss](../../training/pipeline/losses_pro.py) (active strictly on `0.015 < ||∇GT|| < 0.15`, strictly `0.0` on flat backgrounds and bold black contours) paired with 8% synchronized low-contrast sketch augmentation.
5. **Strict Zero-Regression Promotion Gate**
   - Every candidate weight lands in staging first and is promoted to `weights/` **only** after passing multi-degradation quantitative suites AND 1:1 original-pixel visual inspection.
