# Texelume Technical Report

**Texelume: A Multi-Tier Practical Image Restoration and Blind Super-Resolution Suite via Stabilized Post-Training and Weak-Edge Preservation**

*Author*: **Kai Ma** (`qingj1314@163.com`) · *Status*: Submitted to arXiv (`cs.CV`, pending announcement)

[![GitHub](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/QingJ01/Texelume)
[![Hugging Face](https://img.shields.io/badge/Weights-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/QingJ01/Texelume)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](../LICENSE)

<p align="center">
  <img src="figures/fig_teaser.jpg" width="100%" alt="Texelume split-view visual overview across Pro-Photo, Pro-Anime, Plus-Anime, and Mini 1x">
</p>

## Compiled PDFs
- **English Version (13 pages, arXiv two-column format)**: [Texelume_Technical_Report.pdf](Texelume_Technical_Report.pdf)
- **Chinese Translation (12 pages, 中文翻译版)**: [Texelume_Technical_Report_CN.pdf](Texelume_Technical_Report_CN.pdf)

## Abstract

Practical blind super-resolution models such as Real-ESRGAN and Waifu2x still struggle in everyday deployment: they lack native 1x restoration, introduce ringing or hallucinated textures on compressed animation and text, erase faint low-contrast lines, and cover only parts of the speed-quality frontier. We present **Texelume**, an open-source three-tier restoration suite trained on a 48,384-image multi-domain corpus: **Mini** (1x NAFNetMini with a rate-distortion WebP solver), **Plus** (4x on-device SRVGG), and **Pro** (4x flagship RRDBNet). Texelume combines stabilized GAN post-training, domain-specific line supervision (morphological losses for photography and a three-layer weak-edge pipeline for animation), and linear weight calibration with GAN-free Stage-1 anchors for continuous perception-distortion control. On held-out Apple M1 benchmarks, **Pro-Photo** lowers LPIPS by **7.7%** (+0.80 dB PSNR) over `RealESRGAN_x4plus`; **Pro-Anime** lowers LPIPS by **16.7%** (+1.27 dB PSNR) over `RealESRGAN_x4plus_anime_6B`; **Plus-Anime** runs in **63 ms** while outperforming the Waifu2x anime family in both speed (up to **27.9x**) and quality; and **Mini 1x** achieves **0.1008** degraded LPIPS with **53.93 dB** clean pass-through (**17.9x** faster than `Waifu2x Swin-UNet 1x`). Code and weights are released under BSD-3-Clause.

<details>
<summary><b>中文摘要（展开查看）</b></summary>

Real-ESRGAN 与 Waifu2x 等实用盲超分辨率模型在日常部署中仍面临明显短板：缺乏原生 1x 体积受控修复、在重度压缩动漫与文档上易出现振铃或纹理幻觉、容易抹除低对比度浅色细线，且在速度-质量前沿上存在大段空白。本文提出开源三档位图像修复与盲超分辨率套件 **Texelume**，基于 48,384 张多域高质量语料库训练，涵盖 **Mini**（1x `NAFNetMini` 结合率失真 WebP 求解器）、**Plus**（端侧 4x `SRVGG`）与 **Pro**（旗舰 4x `RRDBNet`）。Texelume 融合了稳定化 GAN 后训练、分域线条几何监督（面向摄影的形态学损失与面向动漫的三层弱边缘保护管线），以及结合无 GAN 一阶段锚点的线性权重校准以实现连续感知-失真调控。在 Apple M1 隔离基准测试中，**Pro-Photo** 相比 `RealESRGAN_x4plus` 降低 **7.7%** LPIPS（+0.80 dB PSNR）；**Pro-Anime** 相比 `RealESRGAN_x4plus_anime_6B` 降低 **16.7%** LPIPS（+1.27 dB PSNR）；**Plus-Anime** 仅需 **63 ms** 即可在速度（最高快 **27.9x**）与画质上全面超越 Waifu2x 动漫模型家族；**Mini 1x** 取得 **0.1008** 退化 LPIPS 与 **53.93 dB** 原图无损保真度（较 `Waifu2x Swin-UNet 1x` 快 **17.9x**）。全部代码与权重均以 BSD-3-Clause 协议开源。

</details>

## Headline Benchmarks (Apple M1 MPS)

| Tier & Model | Scale | M1 Latency | Headline Improvement |
| :--- | :---: | :---: | :--- |
| **Texelume Pro-Photo** (`RRDBNet-23`) | 4x | 1,738 ms | **-7.7% LPIPS**, **+0.80 dB PSNR** vs. `RealESRGAN_x4plus` |
| **Texelume Pro-Anime** (`RRDBNet-6B`) | 4x | 562 ms | **-16.7% LPIPS**, **+1.27 dB PSNR**, **-28% color drift** vs. `RealESRGAN_x4plus_anime_6B` |
| **Texelume Plus-Anime** (`SRVGG16`) | 4x | **63 ms** | **-20.9% LPIPS** vs. `realesr-animevideov3`; **9.1x-27.9x faster** & sharper than all Waifu2x anime models |
| **Texelume Mini** (`NAFNetMini`, from scratch) | 1x | **329 ms** | **0.1008** degraded LPIPS, **53.93 dB** clean pass-through (**17.9x faster** than `Waifu2x Swin-UNet 1x`) |

## Source Files & Figures
- `main.tex`, `references.bib`, `main.bbl` — English LaTeX source (`pdfLaTeX` / `TeX Live 2025` / `Tectonic` / Overleaf compatible)
- `main_cn.tex` — Chinese LaTeX source (`XeLaTeX` / `Tectonic` + `xeCJK`)
- `figures/` — All 9 publication figures:
  - `fig_teaser.jpg` — Split-view 3-tier overview
  - `fig_architecture.pdf` — System & decoupled multi-tier architecture diagram
  - `fig_loss_heatmap.pdf` — Pixel-level response heatmaps contrasting morphological thin-line vs. 3-layer weak-edge supervision
  - `fig_pareto_4x.pdf` — 4x Photo & 4x Anime speed-quality Pareto frontiers
  - `fig_mini_and_dni.pdf` — Native 1x restoration benchmark & continuous `--dni` interpolation curves
  - `fig_blend_sweep.pdf` — Mode-connected `Pro-Anime` linear weight calibration sweep (`B25-B50`)
  - `fig_visual_photo.jpg`, `fig_visual_anime.jpg`, `fig_visual_mini.jpg` — 4x3 full-page visual comparison grids

## Rebuilding Locally
```bash
# English version (pdfLaTeX or Tectonic)
tectonic main.tex

# Chinese version (XeLaTeX or Tectonic)
tectonic main_cn.tex
```

## Citation
```bibtex
@misc{ma2026texelume,
  title        = {Texelume: A Multi-Tier Practical Image Restoration and Blind Super-Resolution Suite via Stabilized Post-Training and Weak-Edge Preservation},
  author       = {Ma, Kai},
  year         = {2026},
  howpublished = {\url{https://github.com/QingJ01/Texelume}}
}
```
