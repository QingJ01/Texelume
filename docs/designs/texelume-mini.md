## <div align="center"><b><a href="texelume-mini.md">English</a> | <a href="texelume-mini_CN.md">简体中文</a></b></div>

# Texelume Mini (`1×` Native Restoration) Design Document

## 1. Product Positioning & Goals

Texelume Mini targets everyday native-resolution (`1×`) restoration where users want **cleaner, sharper images without changing dimensions or bloating file sizes** (messaging compression, smartphone dark ISO noise, mild defocus, document screenshots, compressed anime, and mixed batches containing already-clean photos):

1. **One Unified `1×` Model**: Replaces legacy fragmented `1×` specialist weights (`Base / Denoise / Face / Text-Fixed`) and brittle heuristic routers.
2. **Clean-Image No-Harm Identity**: Already-clean HQ inputs pass through at `>= 45 dB` PSNR (no halos, no color drift).
3. **2-Pass Idempotency**: Running Mini twice on the same image causes virtually zero secondary degradation (`51.77 dB` measured).
4. **Rate-Distortion Minimal Size (`WebP-RD`)**: Paired with our binary-search quality encoder (`within_rd_budget`, default `--max-ratio 1.08`), restored photos typically end up **10%–35% smaller** than the input while looking visibly cleaner.

---

## 2. Architecture: `NAFNetMini` (3.9M Params, 15 MB)

```mermaid
flowchart LR
  X["Input RGB<br/>(H x W)"] --> I["Conv 3x3<br/>(3 -> 24)"]
  I --> E1["Enc 1 (1x NAFBlock)<br/>24 ch, H x W"] --> E2["Enc 2 (1x NAFBlock)<br/>48 ch, H/2"] --> E3["Enc 3 (2x NAFBlock)<br/>96 ch, H/4"] --> E4["Enc 4 (2x NAFBlock)<br/>192 ch, H/8"]
  E4 --> MID["Middle (2x NAFBlock)<br/>384 ch, H/16"]
  MID --> D4["Dec 4 + Skip"] --> D3["Dec 3 + Skip"] --> D2["Dec 2 + Skip"] --> D1["Dec 1 + Skip"]
  D1 --> O["Conv 3x3 (24 -> 3)"] --> ADD(("+ Residual"))
  X --> ADD
  ADD --> RD["WebP-RD Binary Budget Solver<br/>(max_ratio <= 1.08x)"]
```

> Inside each **NAFBlock**: `LayerNorm2d -> Conv 1x1 -> DWConv 3x3 -> SimpleGate -> SCA (Global AvgPool Channel Gate) -> Conv 1x1 + Skip`.

Implementation: [nafnet_mini.py](../../training/pipeline/nafnet_mini.py) / [texelume_archs.py](../../code/texelume_archs.py)

- **Backbone**: 4-stage multi-scale UNet (`width=24`, `enc_blk_nums=(1, 1, 2, 2)`, `middle_blk_num=2`, `dec_blk_nums=(1, 1, 1, 1)`) with global residual `output = x + body(x)`.
- **Activation-Free Blocks** (inspired by NAFNet):
  - `LayerNorm2d` + `1×1 Conv` + `3×3 Depthwise Conv`
  - `SimpleGate` (channel-split elementwise multiplication replacing GELU/ReLU)
  - `Simplified Channel Attention (SCA)` (global context gating for consistent color and exposure)
- **Latency**: **`327.3 ms`** for `512×512` on Apple M1 MPS (`1.46×` faster than legacy `1×` SRVGG `477.1 ms`).

---

## 3. v1 From-Scratch Training & Benchmarks

- **Dataset**: 48,384 anti-leakage multi-domain HQ images (including 1,278 real SIDD/DrealSR smartphone pairs and 4,125 300-DPI ZH/EN text images) — **trained completely from scratch with zero Real-ESRGAN weights**.
- **Two-Stage Schedule**:
  - Stage 1 (`Texelume-Mini-1x-S1.pth`): Charbonnier L1 + thin-line loss + low-frequency color anchor (clean DNI fidelity anchor).
  - Stage 2 (`Texelume-Mini-1x.pth`): VGG19 + DISTS + UNet-SN GAN + LDL artifact suppression.
- **6-Domain Results vs Legacy `1×` Weights**:
  - Beats legacy `1×` across all 6 domains (`JPEG Q28`, `Sensor Noise σ=22`, `FFHQ Face`, `ZH/EN Text`, `Anime`, `Clean`).
  - **Clean No-Harm Fidelity**: **`47.26 dB`** vs legacy `1×` `30.78 dB` (`+16.5 dB`).
  - **WebP-RD Output/Input Size Ratio**: `0.75× – 1.07×` (e.g., `100039.jpg` `92 KB → 59 KB`, `-35.8%`).

---

## 4. 10-Scenario Stress Audit & Mini v2 Zero-Regression Fine-Tuning

An adversarial 10-scenario stress audit confirmed strong wins on heavy defocus (`r=2.0`), dark ISO (`σ=34`), `0.5×→2×` web blur, and 2-pass idempotency (`51.77 dB`), while isolating **5 edge weaknesses**:
1. Low-bitrate WebP (`Q20`) block blur;
2. Downscaled double-recompressed downscaled, double-recompressed (`Q22→Q78`) animation and social-media images;
3. `12px` dark-mode UI micro-text;
4. Mild color drift (`Δ5.59`) and flat-sky GAN grain (`0.738`) on 5-bit sky banding;
5. `9px` directional linear motion blur.

### Mini v2 Zero-Regression Fine-Tune ([degradations_mini_v2.py](../../training/pipeline/degradations_mini_v2.py) + [train_mini_v2.py](../../training/pipeline/train_mini_v2.py))
- **Strict 70/30 Anti-Forgetting Mixture**:
  - **56%** exact v1 degradation distribution + **14%** clean identity (including sharp downscaled lines & smooth gradients);
  - **10%** low-bitrate WebP (`Q16–Q55`) + **8%** domain-aware `0.40×–0.75×` anime/text double-recompression + **5%** 5–6 bit banding + **4%** 5–11px directional motion blur + **3%** on-the-fly 10–14px dark/light UI micro-text.
- **Optimization & Promotion Contract**:
  - Warm-started from verified `Texelume-Mini-1x.pth` at low LR (`lr=3e-5`, `d_lr=1.5e-5`, `ema=0.9995`), reduced `w_gan=0.025`, flat-region smoothness regularizer `w_flat=0.20`, color anchor `w_color=0.25`, and `w_ldl=1.0`.
  - Exports independent `5k / 10k / 15k` candidates; promoted **only** if all 6 core non-regression redlines pass while fixing the 5 weaknesses.
