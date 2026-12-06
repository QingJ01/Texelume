## <div align="center"><b><a href="evaluation.md">English</a> | <a href="evaluation_CN.md">简体中文</a></b></div>

# Texelume Benchmarks & Evaluation Protocol

All evaluations follow strict **train/test isolation** enforced by our 959-fingerprint SHA-256 + 64-bit dHash firewall ([holdout_firewall.json](../training/pipeline/holdout_firewall.json)). Every model must pass both **multi-degradation quantitative suites** and **1:1 original-pixel visual inspection** before promotion to `weights/`.

---

## 1. Texelume Mini (`1×` Native Restoration, From Scratch)

Tested on Apple M1 MPS (`512×512` latency: **`327.3 ms`** vs legacy 1× `477.1 ms`, `1.46×` faster).

### 1.1 Six-Domain Benchmark vs Legacy `1×` Weights

| Domain / Test Case | Legacy `1×` Best | **Texelume Mini (`1×` v1)** | WebP-RD Output/Input Size | Result |
| :--- | :---: | :---: | :---: | :---: |
| Clean Original (No-Harm Identity) | `30.78 dB` | **`47.26 dB`** | `0.75× – 1.07×` | **`+16.48 dB` (Zero Harm)** |
| 2-Pass Idempotency (Run Twice) | — | **`51.77 dB`** | Stable | Zero secondary degradation |
| JPEG Q28 Deblocking | Baseline | **Wins PSNR / SSIM / LPIPS** | Smaller than input | Clean blocks, natural edges |
| Sensor Noise (`σ=22`) | Baseline | **Wins PSNR / SSIM / LPIPS** | Smaller than input | Clean denoising, texture kept |
| FFHQ Face / ZH-EN Text / Anime | Baseline | **Wins all 3 domains** | `<= 1.08×` budget | Unified single model |

### 1.2 10-Scenario Adversarial Stress Audit (Driving Mini v2)
- **Verified Strengths**: Heavy defocus (`r=2.0`), dark ISO (`σ=34`), `0.5×→2×` web blur, clean no-harm (`47.26 dB`), 2-pass idempotency (`51.77 dB`).
- **5 Edge Cases Targeted by Mini v2 (70/30 Zero-Regression Fine-Tune)**: Low-bitrate WebP `Q20`, downscaled double-JPEG heavily compressed vintage animation, `12px` dark-mode UI text, 5-bit sky banding color drift/grain, and `9px` directional motion blur.

---

## 2. Texelume Plus (`4×` Lightweight On-Device SR)

### 2.1 `Texelume-Plus-Photo` (`SRVGG32`, 4.88 MB, `144.7 ms` on M1 MPS — `16.4×` faster than `x4plus`)

Evaluated across 5 independent degradation buckets (`r3_regular` 48 pairs + `r3_real_camera` 16 Canon/Nikon DSLR pairs):

| Model | Clean LPIPS↓ | Comp LPIPS↓ | Blur LPIPS↓ | Noise LPIPS↓ | Real Camera LPIPS↓ | **5-Bucket Mean LPIPS↓** | **Lap/GT** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Upstream `realesr-general-x4v3` (4.8 MB) | 0.2314 | 0.3023 | 0.3638 | 0.2439 | 0.2192 | `0.2721` | `0.384` (soft) |
| Legacy `Plus-Photo` (small-data) | 0.1740 | 0.2683 | 0.3083 | **0.2045** | **0.1782** | `0.2267` | `0.542` |
| **Texelume Plus-Photo (`0.55 S2 + 0.45 v3`)** | **0.1741** | **0.2632** | **0.2743** | 0.2076 | 0.1880 | **`0.2215`** | **`0.565` (balanced)** |

- **15-Case Real Photo & DSLR Visual Audit**: Wins **10 / 11** real photo & Canon/Nikon DSLR cases over `realesr-general-x4v3` (and beats 16× slower 64 MB `RealESRGAN_x4plus` on 2 cases on challenging real-camera scenes), with natural eyebrows/eyes on FFHQ faces and crisp fur/twigs/stone textures.
- **Why From-Scratch `SPAN-48` Was Rejected**: Benchmarked at `283.9 ms` (`2×` slower) and `0.3370` LPIPS on `r3_regular_photo` (under-converged).

### 2.2 `Texelume-Plus-Anime` (`SRVGG16`, 2.50 MB, `83.1 ms` on M1 MPS — `9.1×` faster than `Anime-6B`)

Evaluated across 4 independent anime degradation buckets (`r3_animation`, 48 pairs):

| Model | M1 Latency | 4-Bucket PSNR↑ | 4-Bucket SSIM↑ | **4-Bucket LPIPS↓** | Heavily Compressed Vintage Animation Contours |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Upstream `realesr-animevideov3` (2.5 MB) | `82.3 ms` | 27.48 dB | 0.8003 | `0.2807` | Smooth, slightly hazy |
| Legacy `Plus-Anime` | `80.6 ms` | **28.08 dB** | **0.8105** | `0.2223` | Soft |
| **Texelume Plus-Anime (`0.50 S2 + 0.50 av3`)** | **`83.1 ms`** | **27.67 dB** | **0.8095** | **`0.2079` (-26.0% vs av3)** | **Smooth, free of double-edge ghosting artifacts** |
| Upstream `RealESRGAN_x4plus_anime_6B` (18 MB) | `758.7 ms` | 25.91 dB | 0.7892 | `0.1812` | Vector-sharp (9× slower, Pro tier) |

---

## 3. Cross-Family Peer Benchmarks (vs Waifu2x & Real-ESRGAN)

Measured on the exact same **Apple M1 MPS** machine (`256→1024` for `4×`; `512×512` for `1×`) and identical **strictly stratified** held-out test sets (`photo=28`: 5 `clean` + 5 `compression` + 5 `blur` + 5 `noise` + 8 Canon/Nikon DSLR `real_camera`; `anime=24`: 6 `clean` + 6 `compression` + 6 `blur` + 6 `noise`; `1x=16`: `JPEG Q28`, `SensorNoise σ=22+Blur+Q72`, and `Clean No-Harm`).

<p align="center">
  <img src="../assets/perf_pareto_4x.png" alt="4x Speed-Quality Pareto Curves" width="100%">
</p>

### 3.1 `4×` Real-World Photography (5 Balanced Buckets)
| Model | Family | Size | M1 MPS (`256→1024`) | PSNR↑ | SSIM↑ | **LPIPS↓** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Texelume Pro-Photo`** | **Texelume** | **63.91 MB** | **`1,614.9 ms`** | 22.13 dB | 0.6622 | **`0.1926`** |
| `RealESRGAN_x4plus` (`RRDB-23`) | Real-ESRGAN | 63.94 MB | `1,631.7 ms` | 21.33 dB | 0.6445 | `0.2087` |
| `Waifu2x Swin-UNet-Photo` (`4×`) | Waifu2x | 16.41 MB | `1,772.2 ms` | 22.71 dB | **0.6812** | `0.2258` |
| **`Texelume Plus-Photo`** | **Texelume** | **4.65 MB** | **`113.6 ms`** | 22.01 dB | 0.6683 | **`0.2323`** |
| `realesr-general-wdn-x4v3` | Real-ESRGAN | 4.66 MB | `112.1 ms` | 21.73 dB | 0.6418 | `0.2508` |
| `realesr-general-x4v3` | Real-ESRGAN | 4.66 MB | `110.4 ms` | 21.27 dB | 0.6670 | `0.2707` |
| `Waifu2x UpConv7-Photo` (`2×→4×`) | Waifu2x | 4.22 MB | `566.8 ms` | **23.00 dB** | 0.6794 | `0.3651` |
| `Bicubic 4×` | Baseline | — | `6.3 ms` | 22.48 dB | 0.6498 | `0.4554` |

> **Known boundary on `Pro-Photo` v1**: Beats `RealESRGAN_x4plus` on 5/5 degradation buckets overall and eliminates texture hallucination on woven fabrics (`Nikon_021/027`), fur, and twigs, while remaining slightly softer on extreme low-luminance out-of-focus optical blur (e.g., dark bricks `Nikon_015`, where `w_ldl=0.80` favors PSNR `+2.6 dB` over high-frequency contrast). Targeted for a `Pro-Photo v2` dark-crop fine-tune.

### 3.2 `4×` Anime & 3D Animation (4 Balanced Degradation Buckets)
| Model | Family | Size | M1 MPS (`256→1024`) | PSNR↑ | SSIM↑ | **LPIPS↓** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Texelume Pro-Anime`** | **Texelume** | **17.10 MB** | **`561.8 ms`** | 23.93 dB | 0.7815 | **`0.1520`** |
| `RealESRGAN_x4plus_anime_6B` | Real-ESRGAN | 17.11 MB | `535.9 ms` | 22.58 dB | 0.7598 | `0.1693` |
| **`Texelume Plus-Anime`** | **Texelume** | **2.39 MB** | **`63.0 ms`** | 25.09 dB | 0.7913 | **`0.1950`** |
| `Waifu2x Swin-UNet-Art` (`4×`) | Waifu2x | 16.41 MB | `1,760.2 ms` | **26.15 dB** | **0.7978** | `0.2421` |
| `realesr-animevideov3` | Real-ESRGAN | 2.39 MB | `63.8 ms` | 24.94 dB | 0.7812 | `0.2465` |
| `Waifu2x UpConv7-Art` (`2×→4×`) | Waifu2x | 4.22 MB | `576.0 ms` | 25.61 dB | 0.7787 | `0.2663` |
| `Waifu2x CUnet-Art` (`2×→4×`) | Waifu2x | 9.80 MB | `1,160.2 ms` | 25.64 dB | 0.7824 | `0.2679` |
| `Bicubic 4×` | Baseline | — | `6.3 ms` | 24.84 dB | 0.7316 | `0.4226` |

> **Full 96-image `r3_animation` verification (`Pro-Anime v2` `0.35 S2 + 0.65 6B`)**: `PSNR 25.94 dB` vs `anime_6B` `24.67 dB` (`+1.27 dB`), `SSIM 0.7980` vs `0.7766`, **`LPIPS 0.1492` vs `0.1791` (`-16.7%`, 4/4 buckets sweep)**, and `-28%` lower color drift (`dRGB 1.83` vs `2.53`). Passed all 7 visual gates (razor-sharp ghost-free vintage cartoon contours, intact 1px dark-UI wires, natural 3D film shading, crisp comic ink with preserved faint pencil strokes).

### 3.3 `1×` Native Restoration (vs Waifu2x `1×` Denoise) & Continuous `--dni` Curves
<p align="center">
  <img src="../assets/perf_mini_and_dni.png" alt="1x Native Restoration vs Waifu2x 1x and DNI Curves" width="100%">
</p>

| Model | Family | M1 MPS (`512²`) | Degraded Mean LPIPS↓ | Degraded Mean PSNR↑ | **Clean No-Harm PSNR↑** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Texelume Mini 1×`** | **Texelume** | **`321.2 ms`** | **`0.1056`** | `31.07 dB` (`31.57 dB` at S1) | **`53.70 dB`** |
| `Waifu2x Swin-UNet-Photo 1×` | Waifu2x | `5,895.4 ms` | `0.1328` | **`31.93 dB`** | `42.37 dB` |
| `Legacy Texelume v0.0.1 1×` | Legacy | `483.5 ms` | `0.1542` | `29.42 dB` | `31.81 dB` |
| `Waifu2x UpConv7-Photo 1×` | Waifu2x | `194.1 ms` | `0.2054` | `29.62 dB` | `50.92 dB` |
| `Degraded Input` | Baseline | — | `0.2465` | `28.44 dB` | `∞` |

---

## 4. Texelume Pro (`4×` Flagship SR) — Acceptance Gates

`Texelume-Pro-Photo` (`RRDBNet-23`) and `Texelume-Pro-Anime` (`RRDBNet-6B` v2) are evaluated against upstream `RealESRGAN_x4plus` & `RealESRGAN_x4plus_anime_6B` on:
1. All 5 photo degradation buckets + low-light architectural micro-textures, fine high-contrast foliage, wildlife fur, portraits, and ZH/EN documents (free of high-frequency dark-speck artifacts);
2. All 4 anime degradation buckets + 15 visual cases explicitly verifying **smooth, continuous contours on heavily compressed vintage animation (free of double-edge ghosting)** and **faint low-contrast line retention on low-contrast pencil linework and dark-background thin lines**.

> Historical `v0.0.1` evaluation artifacts are archived in [`evidence/`](../evidence/).
