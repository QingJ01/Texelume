## <div align="center"><b><a href="README.md">English</a> | <a href="README_CN.md">简体中文</a></b></div>

# Texelume Multi-Domain Dataset & Unified Training Pipeline (Mini / Plus / Pro)

This directory contains the complete dataset builder (**48,384 HQ anti-leakage images**), degradation pipelines, perceptual/GAN/weak-edge losses, architecture definitions, and multi-stage training runners covering all three Texelume product lines:
- **Texelume Mini (`1×`)**: `NAFNetMini` (3.9M) from-scratch native restoration + zero-regression v2 fine-tuning ([Design Doc](../../docs/designs/texelume-mini.md))
- **Texelume Plus (`4×`)**: `SRVGG32 Photo` & `SRVGG16 Anime` direct post-training ([Design Doc](../../docs/designs/texelume-plus.md))
- **Texelume Pro (`4×`)**: `RRDBNet-23 Photo` & `RRDBNet-6B Anime` flagship post-training with 3-layer anime contour & faint-line protection ([Design Doc](../../docs/designs/texelume-pro.md))

---

## 1. Pipeline Architecture & Module Dependencies

```mermaid
flowchart TD
  FW["holdout_firewall.json<br/>(959 SHA-256 + dHash)"] --> BD["build_dataset.py"]
  BD --> DS["manifest.jsonl<br/>(48,384 HQ WebP-98)"]
  DS --> DG1["degradations_gpu.py<br/>(1x & 4x 2nd-Order)"]
  DS --> DG2["degradations_anime_v2.py<br/>(8% Low-Contrast + 17% Clean + 15% Q14-34 + 60% 2nd)"]
  DS --> DG3["degradations_mini_v2.py<br/>(70% v1/Clean + 30% WebP/Anime/Band/Motion/UI)"]
  ARCH["archs.py + nafnet_mini.py<br/>(NAFNetMini / SRVGG32 / SRVGG16 / RRDB23 / RRDB6)"] --> TP["train_pro.py<br/>(TTUR + Soft Label 0.95 + D-Throttle)"]
  LOSS["losses_pro.py<br/>(VGG19 + DISTS + LDL + ThinLine + WeakEdge + UNet-SN64)"] --> TP
  DG1 --> TP
  DG2 --> TP
  ARCH --> TM["train_mini_v2.py<br/>(Warm-Start v1 + Flat/Color Regularizer)"]
  LOSS --> TM
  DG3 --> TM
  TP --> SH1["run_bw_posttrain_all3.sh<br/>(Plus -> Pro -> Mini v2)"]
  TP --> SH2["run_bw_pro_anime_and_miniv2.sh<br/>(Pro-Anime v2 -> Mini v2)"]
  TM --> SH1
  TM --> SH2
```

## 2. File Inventory

| File | Purpose |
| :--- | :--- |
| [build_dataset.py](build_dataset.py) | 48K anti-leakage dataset builder (**48,384 WebP-98 images**, ~8.1 GB, guarded by 959-hash dHash/SHA-256 firewall) |
| [prepare_dataset.py](prepare_dataset.py) / [datasets_catalog.json](datasets_catalog.json) | Hugging Face dataset downloader & source catalog |
| [holdout_firewall.json](holdout_firewall.json) | 959 SHA-256 + 64-bit dHash fingerprints preventing train/val/test leakage |
| [nafnet_mini.py](nafnet_mini.py) | `NAFNetMini` 1× backbone (SimpleGate + SCA, 3.9M params) |
| [archs.py](archs.py) | Unified model factory (`nafnet_mini`, `srvgg32`, `srvgg16`, `rrdb23`, `rrdb6`, `span48`) & weight loader |
| [losses_pro.py](losses_pro.py) | VGG19 + DISTS perceptual/texture loss, photo 3×3 `morphological_thin_line_loss`, anime band-pass `weak_edge_preservation_loss`, UNet-SN64 discriminator, and LDL artifact loss |
| [degradations_gpu.py](degradations_gpu.py) | Standard 1× and 4× 2nd-order degradation pipeline (anisotropic/generalized Gaussian/plateau blur, sinc ringing, Poisson-Gaussian noise, JPEG) |
| [degradations_anime_v2.py](degradations_anime_v2.py) | **Pro-Anime v2 3-layer degradation** (8% synchronized low-contrast sketch/dark-UI aug + 17% clean/light + 15% vintage Q14–Q34 cartoon blocks + 60% standard 2nd-order) |
| [degradations_mini_v2.py](degradations_mini_v2.py) | **Mini 1× v2 70/30 zero-regression degradation** (56% v1 + 14% clean identity + 10% WebP + 8% anime/text double-recompression + 5% banding + 4% directional motion blur + 3% micro UI text) |
| [train_pro.py](train_pro.py) | Unified trainer (TTUR, synced G/D cosine warmup, soft real label `0.95`, adaptive D throttle `d>=0.30`, low-frequency color anchor, bf16 AMP, EMA, `--resume`, `--anime-v2`, `--w-weak-edge`) |
| [train_mini_v2.py](train_mini_v2.py) | Mini 1× v2 fine-tuner (warm-starts from v1, `w_flat` flat-region regularizer, `w_color` anchor, exports `5k / 10k / 15k` candidates) |
| [run_bw_posttrain_all3.sh](run_bw_posttrain_all3.sh) | Full 3-line cloud post-training runner (`Plus` → `Pro` → `Mini v2`) |
| [run_bw_pro_anime_and_miniv2.sh](run_bw_pro_anime_and_miniv2.sh) | Dedicated cloud runner for `Pro-Anime v2` (3-layer kit) + `Mini 1× v2` |

---

## 3. Dataset Composition (48,384 HQ Images)

| Domain | Count | Sources |
| :--- | ---: | :--- |
| `photo` | 21,038 | LSDIR + DIV2K + COCO2017 HQ filtered |
| `anime` | 12,391 | Genshin HQ + Danbooru2024 SFW |
| `face` | 9,552 | FFHQ + Portrait HQ |
| `text` | 4,125 | Real OCR invoices + 4,000 crisp 300-DPI ZH/EN typography renders |
| `camera_pair` | 1,278 | DrealSR + 1,200 real SIDD 4K smartphone noisy/GT pairs |

---

## 4. Reproduction Commands

```bash
# 1. Build the 48K anti-leakage dataset (~8.1 GB WebP-98)
python training/pipeline/build_dataset.py --out-dir ./datasets/texelume_dataset

# 2. Direct post-training for Plus / Pro 4x (CUDA or ROCm/DTK bf16)
python training/pipeline/train_pro.py \
  --task sr4x --arch rrdb23 --stage 2 \
  --init-weights baselines/RealESRGAN_x4plus.pth \
  --data-dir ./datasets/texelume_dataset --domains photo camera_pair face text \
  --out-dir runs/pro_photo --steps 30000 --batch-size 16 --hr-size 256 --lr 4e-5 \
  --w-pix 0.8 --w-thin 0.35 --w-perc 1.0 --w-dists 0.60 --w-gan 0.05 --w-ldl 0.65 \
  --workers 10 --amp --amp-dtype bf16 --resume

# 3. Pro-Anime v2 (w_thin=0.0 eliminates double lines + --anime-v2 + band-pass weak-edge loss)
python training/pipeline/train_pro.py \
  --task sr4x --arch rrdb6 --stage 2 --anime-v2 \
  --init-weights baselines/RealESRGAN_x4plus_anime_6B.pth \
  --data-dir ./datasets/texelume_dataset --domains anime \
  --out-dir runs/pro_anime_v2 --steps 20000 --batch-size 24 --hr-size 256 --lr 4e-5 \
  --w-pix 1.2 --w-thin 0.0 --w-weak-edge 0.25 --w-perc 0.85 --w-dists 0.35 --w-gan 0.03 --w-ldl 0.80 \
  --workers 10 --amp --amp-dtype bf16 --resume

# 4. Mini 1x v2 zero-regression fine-tune (warm-start from v1, exports 5k / 10k / 15k)
python training/pipeline/train_mini_v2.py \
  --init-weights exported_weights/Texelume-Mini-1x.pth \
  --data-dir ./datasets/texelume_dataset --out-dir runs/mini_v2 --export-dir exported_weights \
  --steps 15000 --batch-size 24 --hr-size 256 --workers 10 \
  --lr 3e-5 --d-lr 1.5e-5 --w-gan 0.025 --w-color 0.25 --w-flat 0.20 --w-ldl 1.0 \
  --ema-decay 0.9995 --resume
```
