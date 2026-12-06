## <div align="center"><b><a href="texelume-pro.md">English</a> | <a href="texelume-pro_CN.md">简体中文</a></b></div>

# Texelume Pro (`4×` Flagship Quality SR) Design Document

## 1. Product Positioning & Architecture

Texelume Pro is our **maximum-quality `4×` restoration line**, built to break the physical capacity ceiling of lightweight `SRVGG` models on low-light micro-textures, fine twigs, printed documents, severely compressed vintage cartoons, and faint pencil sketches:

| Model | Architecture | Params / Size | Upstream Base | Target Strengths |
| :--- | :--- | :---: | :--- | :--- |
| **`Texelume-Pro-Photo`** | `RRDBNet(num_block=23)` | 16.7M / 64 MB | `RealESRGAN_x4plus.pth` | Flagship photos, low-light bricks/metal, fine twigs, crisp text, free of high-frequency dark-speck artifacts |
| **`Texelume-Pro-Anime`** | `RRDBNet(num_block=6)` | 4.5M / 18 MB | `RealESRGAN_x4plus_anime_6B.pth` | Vector-smooth vintage anime contours + **faint low-contrast pencil & dark-UI line preservation** |

Both models export paired GAN-free **`-S1.pth`** anchors (`3k–4k` steps) for continuous `--dni` control at inference.

---

## 2. Network Topology & `Pro-Anime v2` 3-Layer Pipeline

```mermaid
flowchart LR
  subgraph RRDB["RRDBNet Backbone (Flagship Capacity)"]
    X["LR Input"] --> CF["Conv 3x3<br/>(3 -> 64)"] --> BODY["N x RRDB Blocks (3 RDB each)<br/>Photo: N=23 (64 MB)<br/>Anime: N=6 (18 MB)"]
    BODY --> CB["Conv 3x3 + Skip"] --> U1["Nearest 2x + Conv"] --> U2["Nearest 2x + Conv"] --> CL["HR Conv + Last"]
    CF --> CB
  end
  subgraph AnimeV2["Pro-Anime v2 3-Layer Anti-Artifact Pipeline"]
    GT["Anime HQ GT"] --> D["Layer 1 & 2 Degradation<br/>8% Sync Low-Contrast Sketch<br/>17% Clean/Light | 15% Q14-34 Vintage | 60% 2nd-Order"]
    D --> NET["RRDBNet-6B"]
    NET --> L["Layer 3 Losses<br/>w_thin = 0.0 (No Double Lines)<br/>+ Band-Pass Weak-Edge Loss (0.015 < g < 0.15)<br/>+ L1 + VGG19 + DISTS + TTUR GAN + LDL"]
  end
```

## 3. `Texelume-Pro-Photo` (`RRDBNet-23`) Training Recipe

Scripts: [run_bw_posttrain_all3.sh](../../training/pipeline/run_bw_posttrain_all3.sh) / [train_pro.py](../../training/pipeline/train_pro.py)

- **Direct Stage-2 Post-Training**: Warm-started directly from 1M-step `RealESRGAN_x4plus.pth` (avoiding an L1-only warm-up that softens the pretrained baseline's sharpness), trained 30,000 steps (`lr=4e-5, bsz=16, hr=256, bf16`) on 35,993 `photo + camera_pair + face + text` HQ images.
- **Loss Formulation**:
  - `0.8 × Charbonnier L1` + `0.35 × morphological_thin_line_loss` (retained for photo domain to protect 1–2px twigs & text strokes) + `0.20 × l_color` (`16×16` low-frequency color anchor);
  - `1.0 × VGG19 (conv1_2–conv5_4)` + `0.60 × DISTS` + `0.05 × UNet-SN GAN` (TTUR + adaptive throttle `d>=0.30` + soft real label `0.95`) + `0.65 × LDL` (suppresses high-frequency dark-speck artifacts).
- **Stage-1 Anchor**: Independent 4,000-step structure anchor (`Texelume-Pro-Photo-S1.pth`) for DNI calibration during acceptance.

---

## 4. `Texelume-Pro-Anime v2` (`RRDBNet-6B`) 3-Layer Root-Cause Solution

Visual inspection of our 30-case audit uncovered two structural failure modes across anime SR models (including upstream `RealESRGAN_x4plus_anime_6B`):
1. `3×3` `w_thin` sharpens JPEG ringing halos next to bold contours into double-edge ghosting artifacts on heavily compressed vintage animation;
2. Heavy synthetic noise + absolute-magnitude L1 causes networks to **erase low-contrast faint lines** (such as low-contrast grey pencil linework and thin lines on dark backgrounds) as "background noise".

We engineered a **3-layer closed-loop fix** in [degradations_anime_v2.py](../../training/pipeline/degradations_anime_v2.py), [losses_pro.py](../../training/pipeline/losses_pro.py), and [run_bw_pro_anime_and_miniv2.sh](../../training/pipeline/run_bw_pro_anime_and_miniv2.sh):

### Layer 1: Balanced 3-Branch Degradation Distribution
- **25% Clean / Light Downscale** (8% via Layer 2 below) so faint structures are not reflexively erased as noise;
- **15% Vintage / Reposted Cartoon Heavy Compression**: `0.25×–0.45×` resize + low-bitrate JPEG/WebP (`Q14–Q34`) + `sinc` ringing + secondary re-save (`Q28–Q78`) targeting heavily compressed vintage and reposted animation;
- **60% Standard 2nd-Order Real-ESRGAN Degradation**: Preserves full heavy blur/noise/compression restoration strength.

### Layer 2: 8% Synchronized Low-Contrast Sketch / Dark-UI Augmentation
Because 95% of open-source anime datasets feature bold black ink on bright backgrounds, Layer 2 applies a synchronized contrast compression to **both `GT` and `LQ`** on 8% of samples:
- Optional desaturation (`60%` probability) mimicking pencil storyboards;
- Linear contrast compression `c ∈ [0.18, 0.40]` centered on mid-grey (`0.42–0.62`) or dark-grey (`0.14–0.32`):
  $$\text{img}_{\text{lc}} = \text{bg} + c \cdot (\text{img} - \bar{\text{img}})$$
- Followed by `4×` downscaling and moderate JPEG (`Q65–Q92`), providing abundant true faint-line supervision.

### Layer 3: Disable `w_thin=0.0` + Band-Pass Normalized `weak_edge_preservation_loss`
- **`--w-thin 0.0`**: Completely removes double-edge ghosting artifacts along bold contours.
- **`weak_edge_preservation_loss` (`--w-weak-edge 0.25`)**: Computes Sobel luminance gradient magnitudes $g_{\text{gt}} = \|\nabla \text{GT}\|_2$ and $g_{\text{out}} = \|\nabla \text{Out}\|_2$, applying relative gradient error **strictly inside the weak-edge band** $0.015 < g_{\text{gt}} < 0.15$:
  $$\mathcal{L}_{\text{weak}} = \frac{\sum \mathbf{1}_{0.015 < g_{\text{gt}} < 0.15} \cdot \min\!\left(2.0,\; \frac{|g_{\text{out}} - g_{\text{gt}}| + 0.5(|\nabla_x| + |\nabla_y|)}{g_{\text{gt}} + 0.02}\right)}{\max\!\left(1,\; \sum \mathbf{1}_{0.015 < g_{\text{gt}} < 0.15}\right)}$$
- **Unit-Tested Zero-Side-Effect Invariants**:
  - Flat noisy background ($g_{\text{gt}} \le 0.015$): loss & grad **strictly `0.0000`** (never amplifies background noise);
  - High-contrast bold contour ($g_{\text{gt}} \ge 0.15$, e.g., bold cartoon ink outlines): loss & grad **strictly `0.0000`** (never introduces double-edge ghosting);
  - Erased faint grey line ($\Delta \approx 18/255$): penalty surges to **`1.17`**; accurately preserved line: **`0.000000`**.

---

## 5. Promotion Acceptance Gates
- **`Pro-Photo`**: Must beat/match upstream `RealESRGAN_x4plus` across 5 degradation buckets + low-light architectural micro-textures, fine foliage, natural fur, portraits, and ZH/EN documents with free of high-frequency dark-speck artifacts.
- **`Pro-Anime`**: Must beat/match upstream `RealESRGAN_x4plus_anime_6B` across 4 `r3_animation` buckets + 15 visual cases, explicitly verifying **smooth, continuous contours on heavily compressed vintage animation (free of double-edge ghosting)** and **preserved faint lines on low-contrast pencil linework and dark-background thin lines**.
