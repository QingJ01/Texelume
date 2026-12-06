## <div align="center"><b><a href="roadmap.md">English</a> | <a href="roadmap_CN.md">简体中文</a></b></div>

# 🗺️ Texelume Roadmap

This document outlines the development milestones of **Texelume**, from finalizing the **v1.0 Image Restoration Suite** (`Mini 1×`, `Plus 4×`, `Pro 4×`) to building the next-generation **`Texelume-Video`** temporal super-resolution suite based on **`AnimeSR`** and **`RealBasicVSR`**.

---

## 1. Milestone Overview

```mermaid
flowchart LR
    M1["✅ v0.9 Image Foundation<br/>Mini 1x v1 · Plus-Photo 4x · Plus-Anime 4x<br/>48K Anti-Leakage Dataset · EN/CN Docs"]
    M2["🚧 v1.0 Image Suite Release<br/>Pro-Photo (RRDB-23) · Pro-Anime v2 (RRDB-6B)<br/>Mini 1x v2 (Zero-Regression) · Final Checkpoints"]
    M3["🧭 v1.5 Video Streaming Pipeline<br/>code/video.py (FFmpeg Pipe + Audio Passthrough)<br/>Scene-Cut Reset + Baseline Audit (AnimeSR / RealBasicVSR)"]
    M4["🚀 v2.0 Texelume-Video Models<br/>Video-Anime (AnimeSR Post-Train + DNI)<br/>Video-Photo (RealBasicVSR Post-Train + DNI)"]
    M5["🔭 v2.x Edge Video 1x (Optional)<br/>Texelume-Video-Mini (1x Temporal Denoise & Deblock)"]

    M1 --> M2 --> M3 --> M4 --> M5
```

| Phase | Target | Key Deliverables | Status |
| :--- | :--- | :--- | :---: |
| **Phase 1** | **Image Foundation** | `Mini 1× v1` (from scratch), `Plus-Photo 4×`, `Plus-Anime 4×`, Waifu2x/Real-ESRGAN Pareto curves, EN/CN docs | ✅ Done |
| **Phase 2** | **Image Suite v1.0** | `Pro-Photo 4×` (`RRDBNet-23`), `Pro-Anime v2 4×` (`RRDBNet-6B` 3-layer weak-edge kit), `Mini 1× v2` (70/30 zero-regression fine-tune), final `WEIGHTS.sha256` | 🚧 In Progress |
| **Phase 3** | **Video Inference & Audit** | `code/video.py` streaming FFmpeg pipeline (audio/subtitle/color passthrough + scene-cut detection + windowed bidirectional chunking), 10-clip baseline audit of upstream `AnimeSR` & `RealBasicVSR` | 📋 Planned |
| **Phase 4** | **`Texelume-Video-Anime`** | Direct post-training from `AnimeSR` (flow-free unidirectional recurrent) + modern H.264/HEVC/VP9 degradation + weak-edge loss + paired `-S1` DNI flicker dial | 📋 Planned |
| **Phase 5** | **`Texelume-Video-Photo`** | Direct post-training from `RealBasicVSR` (pre-cleaning + SpyNet flow + bidirectional) + temporal warping loss + subtitle/portrait coverage + paired `-S1` DNI flicker dial | 📋 Planned |

---

## 2. `Texelume-Video` Architecture & Dual-Line Strategy

Mirroring our decoupled image tiers, **`Texelume-Video`** splits into two specialized temporal architectures rather than forcing one network onto conflicting motion priors:

| Model | Upstream Base | Temporal Mechanism | Target Scenarios | On-Device Goal (Apple M1 MPS) |
| :--- | :--- | :--- | :--- | :--- |
| **`Texelume-Video-Anime`** | **`AnimeSR`** (Flow-free unidirectional recurrent) | `[I_{t-1}, I_t, I_{t+1}]` + hidden state `h_{t-1}` + `PixelUnshuffle(y_{t-1})` | 2D anime, 3D animated films, CG cutscenes, low-bitrate streaming episodes | `~80–120 ms / frame` (fast streaming) |
| **`Texelume-Video-Photo`** | **`RealBasicVSR`** (Pre-cleaning + SpyNet flow + bidirectional) | Pre-cleaning denoiser → flow-aligned bidirectional propagation → reconstruction | Real-world handheld clips, low-light mobile videos, archival footage, documentaries | Chunked bidirectional (`16–32` frames/chunk, `<2 GB` peak RAM) |

```mermaid
flowchart TB
    subgraph VA["Texelume-Video-Anime (Flow-Free Unidirectional)"]
        A1["Window [I_{t-1}, I_t, I_{t+1}]"] --> A2["Scene-Cut Gate<br/>(Reset h_{t-1}, y_{t-1} on cut)"]
        A2 --> A3["Recurrent CNN Trunk<br/>+ PixelUnshuffle(y_{t-1})"]
        A3 --> A4["4x Output y_t<br/>(--dni 0.0..1.0 Flicker Dial)"]
    end

    subgraph VP["Texelume-Video-Photo (Flow-Aligned Bidirectional)"]
        P1["Video Chunk (16–32 frames)"] --> P2["Pre-Cleaning Module<br/>(Remove H.264/HEVC Noise)"]
        P2 --> P3["SpyNet Optical Flow +<br/>Bidirectional Feature Propagation"]
        P3 --> P4["4x Reconstruction<br/>(--dni 0.0..1.0 Flicker Dial)"]
    end
```

---

## 3. Upstream Checkpoint Diagnosis & Post-Training Targets

### 3.1 Upstream `AnimeSR` Weaknesses → Our Improvements
| Known Weakness in Upstream `AnimeSR` | `Texelume-Video-Anime` Upgrade |
| :--- | :--- |
| **Outdated codec prior**: Primarily trained on older MPEG2 / basic H.264; leaves 8-bit banding and plastic blocks on modern low-bitrate HEVC/VP9 and 2-pass platform transcodes. | Offline multi-tier FFmpeg degradation (**H.264 / H.265 HEVC / VP9, CRF 24–42**, 720p→360p double-transcode, 12fps anime frame duplication). |
| **Over-sharpened contours & faint-line dropout**: Amplifies compression halos near bold lines while erasing or flickering low-contrast pencil/hair/dark-UI lines. | Port our proven **band-pass `weak_edge_preservation_loss`** + 8% low-contrast linework augmentation (strictly disabling photo-only Black-Hat loss). |
| **Scene-cut / fast-motion ghosting**: Direct `y_{t-1}` feedback bleeds previous-shot silhouettes across hard cuts or sudden pans. | Inject **random hard scene cuts during training** + automatic **scene-cut state reset** in `code/video.py`. |
| **Weak 3D animation generalization**: Flattens 3D CG fur, depth-of-field, and volumetric lighting into flat 2D cel shading. | Mix high-bitrate CC-BY 3D animated films alongside 2D anime clips. |
| **Fixed GAN sharpness (no flicker dial)**: Slight static-background shimmer cannot be tuned down at inference. | Export paired GAN-free **`-S1.pth` anchor** for continuous `--dni 0.0..1.0` sharpness/stability control. |

### 3.2 Upstream `RealBasicVSR` Weaknesses → Our Improvements
| Known Weakness in Upstream `RealBasicVSR` | `Texelume-Video-Photo` Upgrade |
| :--- | :--- |
| **GAN "boiling grain" flicker**: Static walls, skies, and faces generate slightly different high-frequency grain every frame, causing visible temporal crawling. | Combine **Optical-Flow Warping Consistency Loss (`E_warp`)** + **DISTS + R1-Stabilized Spectral-Norm PatchGAN** + paired **`-S1.pth` DNI anchor** (`--dni 0.65` for rock-solid zero-flicker output). |
| **Subtitle & small-face distortion**: Trained mainly on outdoor street clips (`REDS`); scrambles small CJK/Latin subtitles, screen UI, and distant faces. | Add **10–15% dynamic vector CJK/English subtitles & UI overlays** (crisp GT, real codec-compressed LQ) + open-license talking-head portrait clips. |
| **Over-aggressive pre-cleaning**: Washes out genuine skin pores and foliage on mildly noisy mobile clips before GAN hallucination. | Add clean/light-degradation identity regularization on the pre-cleaning branch to prevent plastic smoothing. |
| **Modern mobile/social codec mismatch**: Lacks HEVC/AV1 low-bitrate blocks, phone oversharpening halos, and EIS motion blur. | Expand degradation suite with modern HEVC/H.264 CRF sweeps, low-light shot/read noise, and mild directional motion blur. |
| **High memory footprint on long videos**: Whole-sequence bidirectional propagation causes OOM on 8 GB laptops / Apple Silicon. | Streaming **windowed chunk inference (`16–32` frames + overlap + scene-cut split)** keeping peak RAM `<2 GB`. |

---

## 4. Why Direct Post-Training (vs From-Scratch) for `4×` Video

| Criterion | Direct Post-Training (`AnimeSR` / `RealBasicVSR` Init) | From-Scratch Training (Random Init) |
| :--- | :--- | :--- |
| **Dataset Footprint** | **Curated medium corpus** (`300–800` high-bitrate clips, `~80–150 GB`) | Multi-thousand lossless sources (`TB`-scale storage & IO) |
| **Single-Card 64 GB Compute** | `Video-Anime`: **~4–6 h**; `Video-Photo`: **~8–12 h** | **5–14 days** (long Stage-1 warmup + flow stabilization) |
| **Temporal / Flow Convergence** | **High stability**: inherits proven multi-frame alignment & recurrent basin | **High risk**: prone to flow collapse or degenerating into single-frame behavior |
| **Zero-Regression Safety Net** | **Mode-connected linear DNI blend** with upstream weights at zero runtime cost | No upstream anchor for safe linear calibration |
| **Decision** | **✅ Adopted for `Texelume-Video-Anime` & `Texelume-Video-Photo`** | Reserved only for future `1×` native video denoising (`Texelume-Video-Mini`), where no lightweight upstream peer exists |

---

## 5. Video Dataset & Anti-Leakage Degradation Pipeline

Rather than scraping low-bitrate re-encoded footage (which teaches compression artifacts as ground truth), `Texelume-Video` uses a **curated, license-clean, high-bitrate corpus (~80–150 GB)**:

1. **Real-World Video Corpus (`Video-Photo`, ~400–600 clips, 1080p/4K)**:
   - **REDS** (120 fps sharp handheld motion & complex textures);
   - **Vimeo-90K (sharpness-filtered)**, **BVI-DVC**, and **Xiph Derf lossless sequences** (landscapes, masonry, water, foliage, fabric);
   - **HDTF open portrait clips** (temporal stability for skin, eyes, and speech);
   - **10–15% dynamic CJK/Latin subtitle & UI overlay synthesis** (sharp vector GT paired with real codec-compressed LQ).
2. **Anime & 3D Animation Corpus (`Video-Anime`, ~300–500 clips, 1080p/4K)**:
   - **Blender Open Movies (CC-BY, lossless/high-bitrate masters)**: *Hero* (2D hand-drawn lineart), *Charge*, *Spring*, *Sprite Fright*, *Wing It!*, *Caminandes*;
   - **Curated high-bitrate open-license 2D animation clips**;
   - **15% synthetic smooth camera pans from our 12,391-image clean anime corpus** (sub-pixel pan/zoom + simulated 12fps duplicate frames + 8% low-contrast faint-line motion clips) to transfer broad art-style diversity at minimal storage cost.
3. **Storage, IO & Leakage Isolation**:
   - **Strict Source-Video ID Isolation**: No source movie or sequence may appear in both train and holdout splits. Reserve **20–30 diverse holdout clips** (2D anime, 3D CG, low-light handheld, portraits, scrolling subtitles).
   - **Offline Multi-Tier Real Codec Pre-Degradation + Online Light Augmentation**: Cut GT into 32-frame sequences and pre-encode **3 real FFmpeg streams offline** (`H.264 CRF 28`, `H.265 CRF 34`, `360p→re-encode CRF 36`), randomly sampling one stream per epoch and applying fast online blur, ISO noise, 12fps frame-dup, and random hard scene cuts — keeping GPU utilization `>90%` without CPU DataLoader bottlenecks.

---

## 6. Video Acceptance Gates (Mandatory Before Weight Release)

Every `Texelume-Video` candidate must clear **both quantitative and playback gates** against upstream `AnimeSR`, `RealBasicVSR`, and single-frame `Texelume Plus`:
1. **Per-Frame Quality**: Beats upstream baseline on mean `LPIPS↓` and preserves `PSNR↑` / `SSIM↑` across H.264, HEVC, and double-transcode holdout clips.
2. **Temporal Stability**: Strictly lower **Optical-Flow Warping Error (`E_warp↓`)** and **`tLPIPS↓`** (zero GAN boiling grain on static walls/skies/faces).
3. **Artifact-Free Playback Audit**: 1:1 visual & playback inspection verifying **zero scene-cut ghosting**, **clean CJK/Latin subtitles**, **smooth vintage anime contours**, and **preserved faint pencil/UI lines**.
4. **On-Device Latency & Memory**: Verified streaming throughput and `<2 GB` peak RAM on Apple Silicon MPS via `code/video.py`.
