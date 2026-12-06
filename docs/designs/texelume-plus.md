## <div align="center"><b><a href="texelume-plus.md">English</a> | <a href="texelume-plus_CN.md">简体中文</a></b></div>

# Texelume Plus (`4×` Fast Lightweight SR) Design Document

## 1. Product Positioning & Architecture Choice

Texelume Plus is our **on-device fast `4×` super-resolution line** — delivering compact weights (`2.5–4.8 MB`) and low latency (`83–144 ms` on Apple M1 MPS) while significantly outperforming same-size upstream `Real-ESRGAN v3` checkpoints.

### Why We Rejected From-Scratch `SPAN-48` and Chose Post-Trained `SRVGG32 / SRVGG16`
We trained `SPAN-48` from scratch for 60,000 steps on the full 48K dataset and benchmarked it head-to-head:
- **2× Slower on M1 MPS**: `SPAN-48` took `283.9 ms` vs `SRVGG32` `144.7 ms` (`256→1024`).
- **Under-Converged Quality**: `r3_regular_photo` LPIPS `0.3370` vs post-trained `SRVGG32` `0.197–0.221`.

Therefore Texelume Plus uses **direct post-training from upstream `SRVGGNetCompact` pretrained checkpoints**:

| Model | Architecture | Params / Size | Apple M1 MPS (256→1024) | Upstream Base | Best Use Case |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`Texelume-Plus-Photo`** | `SRVGGNetCompact(num_conv=32)` | 1.21M / 4.88 MB | `144.7 ms` (16.4× faster than x4plus) | `realesr-general-x4v3.pth` | Natural photos, portraits, DSLR, wildlife, architecture |
| **`Texelume-Plus-Anime`** | `SRVGGNetCompact(num_conv=16)` | 0.62M / 2.50 MB | `83.1 ms` (9.1× faster than Anime-6B) | `realesr-animevideov3.pth` | Anime, comics, 3D animation, video frames |

---

## 2. Architecture & Linear DNI Weight Blending

```mermaid
flowchart LR
  subgraph Net["SRVGGNetCompact (Zero Multi-Scale Overhead)"]
    X["LR Input<br/>(H x W)"] --> C0["Conv 3x3 + PReLU<br/>(3 -> 64)"]
    C0 --> B["N x (Conv 3x3 + PReLU)<br/>Photo: N=32 (144 ms)<br/>Anime: N=16 (83 ms)"]
    B --> PS["Conv 3x3 (64 -> 48)<br/>+ PixelShuffle(4x)"]
    PS --> ADD(("+ Residual"))
    X --> NN["Nearest Upsample 4x"] --> ADD
    ADD --> Y["HR Output (4H x 4W)"]
  end
  subgraph Blend["Linear Mode-Connected Release Blend"]
    W1["Post-Trained Stage-2<br/>(Crisp Textures & De-Blur)"] --> M["Weighted Avg<br/>Photo: 0.55 S2 + 0.45 v3<br/>Anime: 0.50 S2 + 0.50 av3"]
    W2["Upstream Pretrained Anchor<br/>(Zero Ringing / Smooth Lines)"] --> M
    M --> WOUT["Single Compact .pth<br/>(Zero Runtime Overhead)"]
  end
```

## 3. Post-Training Recipes & Visual-Audit-Driven Refinements

Scripts: [run_bw_posttrain_all3.sh](../../training/pipeline/run_bw_posttrain_all3.sh) / [train_pro.py](../../training/pipeline/train_pro.py)

### 3.1 `Texelume-Plus-Photo` (`SRVGG32`)
- **Direct Post-Training**: Initialized from `realesr-general-x4v3.pth`, trained 25k Stage-2 steps (`lr=5e-5, bsz=24, bf16`) + 4k GAN-free Stage-1 anchor on 35,993 `photo + camera_pair + face + text` HQ images.
- **12-Case Audit Finding**: Pure Stage-2 achieved exceptional natural textures (`clean` LPIPS `0.1525`, beating 64 MB `x4plus`), but overshot high-frequency Laplacian energy (`Lap/GT = 0.64–1.37`), introducing hollow ringing on small text and micro-grain on compressed clothes.
- **Linear Mode-Connected Resolution**: Single-weight blend **`0.55 × Plus-Photo-S2(25k) + 0.45 × realesr-general-x4v3`** (zero runtime overhead):
  - Completely removes text ringing and flat-cloth grain while keeping full twig, fur, and deblur gains.
  - 5-bucket mean LPIPS **`0.2215`** (beating `realesr-general-x4v3` `0.2721` and legacy Plus `0.2267`); wins **10/11** photo/DSLR cases in our 15-case photo audit (including 2 wins over 16× slower `RealESRGAN_x4plus`).

### 3.2 `Texelume-Plus-Anime` (`SRVGG16`)
- **Direct Post-Training**: Initialized from `realesr-animevideov3.pth`, trained 18k Stage-2 steps (`lr=5e-5, bsz=24`) + 3k Stage-1 anchor on 12,391 anime HQ images.
- **30-Case 2× Zoom Visual Audit Finding**:
  - Pure Stage-2 reached `0.1572` LPIPS (13/13 over `animevideov3`), yet 2× zoom inspection on heavily compressed vintage animation exposed **double-edge ghosting artifacts** caused by `3×3` morphological `w_thin=0.35` sharpening JPEG ringing halos beside thick contours.
- **Clean Production Blend**: Smooth blend **`0.50 × Plus-Anime-S2(18k) + 0.50 × realesr-animevideov3`** (`2.50 MB`, `83 ms`):
  - Eliminates 100% of double-edge ghosting artifacts on vintage cartoons and recovers faint pencil/UI lines.
  - Beats `realesr-animevideov3` across all 4 degradation buckets with zero regression: PSNR **`27.67 dB`** (vs `27.48`), SSIM **`0.8095`** (vs `0.8003`), LPIPS **`0.2079`** (vs `0.2807`, `-26.0%`).

---

## 4. Clear Capacity Boundary (Handed Off to Texelume Pro)

GT-anchored diagnostics identified two physical capacity limits of 2.5–4.8 MB flat CNNs:
- Very low-contrast dark-scene micro-structures (e.g., low-light brick mortar and subtle fabric weave vs 64 MB `RRDBNet-23`);
- Vector-grade redrawing of severely compressed heavily compressed vintage animation (compared against 18 MB `RRDBNet-6B`).

Both domains are explicitly owned by our flagship **[Texelume Pro](texelume-pro.md)** line.
