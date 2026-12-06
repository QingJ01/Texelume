<p align="center">
  <img src="assets/texelume_logo.png" alt="Texelume Logo" height="96">
</p>

<h1 align="center">Texelume</h1>

## <div align="center"><b><a href="README.md">English</a> | <a href="README_CN.md">简体中文</a></b></div>

<div align="center">

👀 [**Showcase**](#-visual-showcase) **|** 📈 [**Benchmarks**](#-performance-curves-vs-waifu2x--real-esrgan) **|** 🏰 [**Model Zoo**](docs/model_zoo.md) **|** ⚡ [**Inference**](#-quick-inference) **|** 💻 [**Training**](#-training) **|** 📐 [**Designs**](docs/designs/README.md) **|** 🗺️ [**Roadmap**](docs/roadmap.md)

[![GitHub stars](https://img.shields.io/github/stars/QingJ01/Texelume?style=flat)](https://github.com/QingJ01/Texelume/stargazers)
[![Open Issues](https://img.shields.io/github/issues/QingJ01/Texelume)](https://github.com/QingJ01/Texelume/issues)
[![License](https://img.shields.io/github/license/QingJ01/Texelume.svg)](https://github.com/QingJ01/Texelume/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

</div>

---

**Texelume** is an open-source **multi-tier image restoration and 4× super-resolution model suite**, built for practical real-world photography, documents, anime, and on-device deployment.

It provides three decoupled model families tailored to distinct compute and quality budgets:

- 🔥 **Texelume Mini (`1×`, trained from scratch)** — Compact `NAFNetMini` (3.9M, 15 MB) + rate-distortion WebP encoder for native-resolution denoising, deblocking, and deblurring with **zero file-size bloat** and **47+ dB clean-image fidelity**.
- 🔥 **Texelume Plus (`4×`, lightweight on-device)** — Ultra-fast `SRVGG32` Photo (4.8 MB, `144 ms` on Apple M1 MPS) and `SRVGG16` Anime (2.5 MB, `83 ms` on Apple M1 MPS), post-trained on our 48,384-image anti-leakage corpus with linear weight interpolation for ringing-free, contour-smooth output.
- 🔥 **Texelume Pro (`4×`, flagship quality)** — High-capacity `RRDBNet-23` Photo (64 MB) and `RRDBNet-6B` Anime (18 MB) post-trained for low-light micro-textures, fine twigs, crisp documents, vintage anime contours, and **faint low-contrast pencil/UI line preservation**.

## 👀 Visual Showcase

### Split-View Overview (Left: Degraded Input · Right: Texelume)
Half-and-half before/after comparison across wildlife photography (`4×`), 2D anime illustration (`4×`), 3D animated character (`4×`), and high-ISO native restoration (`1×`):

<p align="center">
  <img src="assets/showcase_split_hero.jpg" alt="Texelume Split-View Before and After Showcase" width="100%">
</p>

### 1. Texelume Mini (`1×`, From-Scratch `NAFNetMini` · 15 MB · `327 ms`) vs Legacy `v0.0.1`
Native-resolution high-ISO sensor denoising, heavy JPEG deblocking on wildlife fur & bark, and bilingual document halo removal without file-size bloat:

<p align="center">
  <img src="assets/showcase_mini_1x.jpg" alt="Texelume Mini 1x Comparison Showcase" width="100%">
</p>

### 2. Texelume Plus-Photo (`4×`, `SRVGG32` · 4.8 MB · `144 ms`) vs Upstream `realesr-general-x4v3`
Preserves fine winter twigs, natural clouded-leopard fur, historic stone masonry, and action sports turf without oil-paint smearing:

<p align="center">
  <img src="assets/showcase_plus_photo_4x.jpg" alt="Texelume Plus-Photo 4x vs realesr-general-x4v3" width="100%">
</p>

### 3. Texelume Plus-Anime (`4×`, `SRVGG16` · 2.5 MB · `83 ms`) vs Upstream `realesr-animevideov3`
Cleaner 2D anime lineart, crisper 3D animated film frames, and stronger noise removal on character feathers at the same `83 ms` on-device budget:

<p align="center">
  <img src="assets/showcase_plus_anime_4x.jpg" alt="Texelume Plus-Anime 4x vs realesr-animevideov3" width="100%">
</p>

### 4. Texelume Pro-Photo (`4×`, `RRDBNet-23` · 64 MB · `1.61 s`) vs Upstream `RealESRGAN_x4plus`
Wins **5 / 5** photo degradation buckets (`LPIPS 0.1926` vs `0.2087`, `+0.80 dB` PSNR), eliminating oil-paint fur smearing and harsh low-light halo overshoot:

<p align="center">
  <img src="assets/showcase_pro_photo_4x.jpg" alt="Texelume Pro-Photo 4x vs RealESRGAN_x4plus" width="100%">
</p>

### 5. Texelume Pro-Anime (`4×`, `RRDBNet-6B` · 17.1 MB · `629 ms`) vs Upstream `RealESRGAN_x4plus_anime_6B`
Wins **4 / 4** anime degradation buckets (`LPIPS 0.1492` vs `0.1791`, **`-16.7%`**, `+1.27 dB` PSNR, `-28%` color drift) with razor-sharp ghost-free vintage contours, intact 1px dark-UI wires, natural 3D film shading, and preserved faint pencil strokes:

<p align="center">
  <img src="assets/showcase_pro_anime_4x.jpg" alt="Texelume Pro-Anime 4x vs RealESRGAN_x4plus_anime_6B" width="100%">
</p>

---

## 📈 Performance Curves vs Waifu2x & Real-ESRGAN

All models are measured under identical hardware (**Apple M1 MPS**) and identical held-out multi-degradation test sets (`r3_regular + Canon/Nikon DSLR`, `r3_animation`, and `1×` JPEG/ISO/Clean suites). Full tables in [**docs/evaluation.md**](docs/evaluation.md).

### 1. Speed–Quality Pareto Frontier (`4×` Photo & `4×` Anime, `256→1024`)
- **`Texelume Pro-Photo`** (`1615 ms`, `63.9 MB`, `LPIPS 0.193`): **#1 overall on the 4× photo Pareto frontier** — wins **5/5** degradation buckets over `RealESRGAN_x4plus` (`0.209`, **-7.7% LPIPS & +0.80 dB PSNR**) and beats `Waifu2x Swin-UNet-Photo` (`1772 ms`, `0.226`, **-14.7% LPIPS**).
- **`Texelume Plus-Photo`** (`114 ms`, `4.7 MB`, `LPIPS 0.232`): **-14.2% LPIPS & +0.74 dB PSNR** over `realesr-general-x4v3` at the same latency, **5.0× faster & -36.4% LPIPS** over `Waifu2x UpConv7-Photo`, and closely tracks `Waifu2x Swin-UNet-Photo` (`1772 ms`, `0.226`) at **15.6× faster speed**.
- **`Texelume Pro-Anime`** (`629 ms`, `17.1 MB`, `LPIPS 0.141`): **#1 overall on the 4× anime Pareto frontier** — wins **4/4** degradation buckets over `RealESRGAN_x4plus_anime_6B` (`0.169`, **-16.8% LPIPS & +2.41 dB PSNR**) and crushes `Waifu2x Swin-UNet-Art` (`1760 ms`, `0.242`, **2.8× faster & -41.8% LPIPS**).
- **`Texelume Plus-Anime`** (`63 ms`, `2.4 MB`, `LPIPS 0.195`): **-20.9% LPIPS** over `realesr-animevideov3` at identical speed, and **outperforms the entire Waifu2x anime family on both speed and perceptual quality** — beating `Waifu2x Swin-UNet-Art` (`1760 ms`, `0.242`, **27.9× faster & -19.5% LPIPS**), `Waifu2x UpConv7-Art` (`576 ms`, `0.266`, **9.1× faster**), and `Waifu2x CUnet-Art` (`1160 ms`, `0.268`, **18.4× faster**).

<p align="center">
  <img src="assets/perf_pareto_4x.png" alt="Texelume 4x Speed-Quality Pareto Curves vs Waifu2x and Real-ESRGAN" width="100%">
</p>

### 2. `1×` Native Restoration (vs Waifu2x `1×` Denoise) & Continuous `--dni` Curves
- **`Texelume Mini 1×`** (`321 ms @ 512²`): achieves **`LPIPS 0.106`** and **`53.7 dB`** clean-image no-harm PSNR — beating `Waifu2x Swin-UNet-Photo 1×` (`0.133`, `42.4 dB`, `5895 ms`, **18.4× faster**), `Waifu2x UpConv7-Photo 1×` (`0.205`, `50.9 dB`), and legacy `v0.0.1` (`0.154`, `31.8 dB`).
- **Continuous `--dni 0.0→1.0` Control**: smoothly sweeps the Distortion–Perception frontier (`PSNR` vs `LPIPS`) at zero extra compute.

<p align="center">
  <img src="assets/perf_mini_and_dni.png" alt="Texelume Mini 1x vs Waifu2x 1x and Continuous DNI Curves" width="100%">
</p>

---

## 🚩 Updates

- ✅ **Model Design Docs & Unified Training Code Released**: Full architecture specs ([docs/designs/](docs/designs/README.md)), anti-leakage 48,384-image dataset builder (`build_dataset.py`), GAN-stabilized trainer (`train_pro.py`), Pro-Anime v2 3-layer weak-edge kit (`degradations_anime_v2.py` + `weak_edge_preservation_loss`), and Mini 1× v2 zero-regression fine-tuning kit (`train_mini_v2.py`).
- ✅ **Texelume Plus (`4×`) Photo & Anime Verified**: Passed 30-case 1:1 visual audit and multi-degradation LPIPS benchmarks (`Plus-Photo` `0.2215` vs `realesr-general-x4v3` `0.2721`; `Plus-Anime` `0.2079` vs `realesr-animevideov3` `0.2807`, free of double-edge ghosting artifacts).
- ✅ **Texelume Mini (`1×`) v1 Verified**: Outperforms legacy 1× weights across all 6 domains with `47.26 dB` clean no-harm PSNR, `51.77 dB` 2-pass idempotency, and `0.75×–1.07×` WebP-RD output file size ratio.
- ✅ **Texelume Pro-Anime v2 (`4×`, `RRDBNet-6B`) Verified**: Passed all 7 visual gates (razor-sharp ghost-free vintage cartoon contours, intact 1px dark-UI wires & faint pencil strokes, natural 3D film shading) and sweeps 4/4 `r3_animation` buckets (`LPIPS 0.1492` vs `RealESRGAN_x4plus_anime_6B` `0.1791`, `-16.7%`, `+1.27 dB` PSNR).
- ✅ **Texelume Pro-Photo (`4×`, `RRDBNet-23`) Verified**: Beats upstream `RealESRGAN_x4plus` on **5 / 5** degradation buckets (`LPIPS 0.1926` vs `0.2087`, `-7.7%`, `+0.80 dB` PSNR) and leads the 4× photo Pareto frontier.
- 🚧 **Texelume Mini 1× v2 Training**: Running 70/30 zero-regression fine-tune (`5k/10k/15k`) before final `v1.0` weight seal.

---

## 🏰 Model Zoo

See the full [**Model Zoo**](docs/model_zoo.md) for complete benchmarks, SHA-256 verification, and architecture trade-offs.

| Model | Scale | Architecture / Size | Training Origin | Apple M1 MPS | Best For | Design Doc |
| :--- | :---: | :--- | :--- | :---: | :--- | :---: |
| **`Texelume-Mini-1x`** | `1×` | `NAFNetMini` (3.9M · 15 MB) | **Trained from scratch** (48K multi-domain dataset) | `327 ms` (512²) | Native denoising, deblocking, deblurring, zero size bloat | [Mini](docs/designs/texelume-mini.md) |
| **`Texelume-Plus-Photo`** | `4×` | `SRVGG32` (1.21M · 4.8 MB) | Post-trained from `realesr-general-x4v3` + DNI | `144 ms` (256→1024) | Fast real-world photos, portraits, DSLR, wildlife | [Plus](docs/designs/texelume-plus.md) |
| **`Texelume-Plus-Anime`** | `4×` | `SRVGG16` (0.62M · 2.5 MB) | Post-trained from `realesr-animevideov3` + DNI | `83 ms` (256→1024) | Fast anime, comics, 3D animation, video frames | [Plus](docs/designs/texelume-plus.md) |
| **`Texelume-Pro-Photo`** | `4×` | `RRDBNet-23` (16.7M · 64 MB) | Post-trained from `RealESRGAN_x4plus` + DNI | `1.61 s` (256→1024) | Flagship photos, low-light bricks, twigs, fur, text | [Pro](docs/designs/texelume-pro.md) |
| **`Texelume-Pro-Anime`** | `4×` | `RRDBNet-6B` (4.5M · 17.1 MB) | Post-trained from `RealESRGAN_x4plus_anime_6B` (3-layer v2) + DNI | `629 ms` (256→1024) | Flagship vintage anime, crisp contours, 3D films, faint pencil/UI lines | [Pro](docs/designs/texelume-pro.md) |

> Every model exports a paired GAN-free **`-S1.pth`** anchor for continuous sharpness/denoising control via `--dni 0.0..1.0`. Earlier `v0.0.1` 1× experimental branches (`photo`, `auto1x`, `native`, `face`, `text`) have been consolidated into **Texelume Mini (`1×`)**.

---

## 🔧 Dependencies and Installation

- Python >= 3.10
- PyTorch >= 2.0 (supports **NVIDIA CUDA**, **Apple Silicon MPS**, **Hygon DCU/ROCm**, and **CPU**)

```bash
git clone https://github.com/QingJ01/Texelume.git
cd Texelume
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## ⚡ Quick Inference

```bash
# 1. Texelume Mini 1x — native restoration with WebP-RD size control (default max ratio 1.08x)
python code/enhance.py input.jpg --mode mini --max-ratio 1.08 --out-dir enhanced

# 2. Texelume Plus 4x — lightweight on-device super-resolution
python code/enhance.py input.jpg --mode plus --out-dir enhanced
python code/enhance.py input.jpg --mode plus-anime --out-dir enhanced
python code/enhance.py input.jpg --mode plus-auto --out-dir enhanced   # adaptive degradation-aware DNI

# 3. Texelume Plus 4x — ordered video frame sequence
python code/frames_plus.py input_frames output_frames --mode plus-anime --device mps

# 4. Texelume Pro 4x — flagship quality (optional --dni 0.0..1.0)
python code/enhance.py input.jpg --mode pro --out-dir enhanced
python code/enhance.py input.jpg --mode pro-anime --out-dir enhanced
```

Common flags:
- `--device {auto,mps,cuda,cpu}`: Select inference backend (auto-detects CUDA / Apple MPS).
- `--dni 0.0..1.0`: Continuous interpolation between Stage-2 sharpness (`1.0`) and Stage-1 structure anchor (`0.0`).
- `--max-ratio`: Output/input byte budget for `mini` mode (e.g., `1.08` or `1.00`).
- Verify local weights anytime via `shasum -a 256 -c WEIGHTS.sha256`.

---

## 💻 Training

All training code, dataset builders, anti-leakage holdout firewall, degradation pipelines, and loss implementations live in [`training/pipeline/`](training/pipeline/README.md):

1. **Build the anti-leakage open-source dataset (48,384 HQ images, ~8.1 GB WebP-98)**:
   ```bash
   python training/pipeline/build_dataset.py --out-dir ./datasets/texelume_dataset
   ```
2. **Train Plus / Pro 4× (`SRVGG32`, `SRVGG16`, `RRDBNet-23`, `RRDBNet-6B`)**:
   ```bash
   # Example: Texelume Pro-Anime v2 (3-layer smooth contour + faint-line preservation)
   python training/pipeline/train_pro.py \
     --task sr4x --arch rrdb6 --stage 2 --anime-v2 \
     --init-weights baselines/RealESRGAN_x4plus_anime_6B.pth \
     --data-dir ./datasets/texelume_dataset --domains anime \
     --out-dir runs/pro_anime_v2 --steps 20000 --batch-size 24 --hr-size 256 --lr 4e-5 \
     --w-pix 1.2 --w-thin 0.0 --w-weak-edge 0.25 --w-perc 0.85 --w-dists 0.35 --w-gan 0.03 --w-ldl 0.80 \
     --workers 10 --amp --amp-dtype bf16 --resume
   ```
3. **Fine-tune Texelume Mini 1× v2 (70/30 zero-regression fine-tune)**:
   ```bash
   python training/pipeline/train_mini_v2.py \
     --init-weights weights/Texelume-Mini-1x.pth \
     --data-dir ./datasets/texelume_dataset \
     --out-dir runs/mini_v2 --export-dir exported_weights --steps 15000 --resume
   ```

See [`training/pipeline/README.md`](training/pipeline/README.md) for the complete training guide and multi-stage cloud shell runners.

---

## 📐 Architecture & Design Docs

- [System Overview & Engineering Decisions](docs/designs/README.md) — Why we rejected from-scratch `SPAN-48`, GAN TTUR + adaptive throttling, DNI ringing removal, and zero-regression gates.
- [Texelume Mini (`1×`) Design](docs/designs/texelume-mini.md) — `NAFNetMini`, WebP-RD budget solver, 10-scenario stress audit, and Mini v2 70/30 fine-tuning.
- [Texelume Plus (`4×`) Design](docs/designs/texelume-plus.md) — `SRVGG32/16` direct post-training, linear mode connectivity blends, and 30-case audit findings.
- [Texelume Pro (`4×`) Design](docs/designs/texelume-pro.md) — `RRDBNet-23/6B` flagship recipes and the 3-layer `Pro-Anime v2` solution (`weak_edge_preservation_loss` + online low-contrast sketch augmentation).
- [🗺️ Roadmap (`Texelume-Video` & v1.0→v2.0)](docs/roadmap.md) — Upstream `AnimeSR` & `RealBasicVSR` checkpoint diagnosis, dual-line temporal post-training plan, and curated video dataset pipeline.
- [Model Zoo](docs/model_zoo.md) · [Weights & Licenses](docs/models.md) · [Benchmarks](docs/evaluation.md)

---

## 🙏 Acknowledgements & License

Texelume builds on or draws inspiration from the following open-source projects and research papers:

- **[NAFNet](https://github.com/megvii-research/NAFNet)** (Chen et al., ECCV 2022) — SimpleGate & Simplified Channel Attention design inspiring our from-scratch **Texelume Mini (`NAFNetMini`)**.
- **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) / [BasicSR](https://github.com/XPixelGroup/BasicSR)** (Wang et al., ICCV 2021) — `SRVGGNetCompact` & `RRDBNet` architectures, 2nd-order degradation paradigm, UNet-SN discriminator design, and the four upstream 4× pretrained checkpoints post-trained by **Texelume Plus / Pro** (`realesr-general-x4v3`, `realesr-animevideov3`, `RealESRGAN_x4plus`, `RealESRGAN_x4plus_anime_6B`).
- **[LDL](https://github.com/csjliang/LDL)** (Liang et al., CVPR 2022) — Local discriminative artifact suppression.
- **[DISTS](https://github.com/dingkeyan93/DISTS)** (Ding et al., TPAMI 2020) — Structure and texture perceptual similarity.
- **[DNI](https://github.com/xinntao/DNI)** (Wang et al., CVPR 2019) — Deep network interpolation for continuous sharpness/smoothness control.
- **[SPAN](https://github.com/hongyuanyu/SPAN)** (Wan et al., NTIRE 2024) — Included as an architecture benchmark reference in `training/pipeline/archs.py`.
- Open-source datasets & evaluation helpers: LSDIR, DIV2K, COCO2017, FFHQ, DrealSR, SIDD, Danbooru2024, [EasyOCR](https://github.com/JaidedAI/EasyOCR), and [OpenCV Zoo](https://github.com/opencv/opencv_zoo).

Released under the [BSD-3-Clause License](LICENSE) (preserving upstream attributions and third-party component notices).
