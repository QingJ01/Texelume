## <div align="center"><b><a href="models.md">English</a> | <a href="models_CN.md">简体中文</a></b></div>

# Model Weights, Upstream Origins, and Licenses

Texelume strictly distinguishes between **models trained from scratch** and **models post-trained from upstream pretrained checkpoints**. All released weights are verified against [WEIGHTS.sha256](../WEIGHTS.sha256).

---

## 1. Models Trained From Scratch (Zero Real-ESRGAN Weight Dependency)

- **Texelume Mini (`1×` native restoration)**:
  - `Texelume-Mini-1x.pth` / `Texelume-Mini-1x-S1.pth` (`NAFNetMini`, 3.9M params, 15 MB)
  - **Architecture inspiration**: Compact UNet inspired by NAFNet (Chen et al., ECCV 2022 — SimpleGate & Simplified Channel Attention), implemented in [nafnet_mini.py](../training/pipeline/nafnet_mini.py).
  - **Training**: Randomly initialized and trained completely from scratch on our 48,384-image anti-leakage multi-domain dataset, paired with our WebP-RD rate-distortion encoder.

---

## 2. Post-Trained Models (Initialized from Upstream Checkpoints)

All `4×` models start from upstream Real-ESRGAN pretrained checkpoints and undergo domain-specific direct post-training on our 48K multi-domain HQ dataset with stabilized GAN + DISTS + LDL + thin-line / weak-edge losses (see [Design Docs](designs/README.md)):

- **Texelume Plus (`4×` fast lightweight, `SRVGGNetCompact`)**:
  - `Texelume-Plus-Photo.pth` (`SRVGG32`, 1.21M, 4.88 MB): Post-trained 25k steps from **`realesr-general-x4v3.pth`** and linearly blended (`0.55 S2 + 0.45 v3`), paired with GAN-free `Texelume-Plus-Photo-S1.pth`.
  - `Texelume-Plus-Anime.pth` (`SRVGG16`, 0.62M, 2.50 MB): Post-trained 18k steps from **`realesr-animevideov3.pth`** on 12,391 anime HQ images and smoothly blended (`0.50 S2 + 0.50 av3`), paired with `Texelume-Plus-Anime-S1.pth`.
- **Texelume Pro (`4×` flagship quality, `RRDBNet`)**:
  - `Texelume-Pro-Photo.pth` (`RRDBNet-23`, 16.7M, 64 MB): Direct post-trained from **`RealESRGAN_x4plus.pth`**, paired with `Texelume-Pro-Photo-S1.pth`.
  - `Texelume-Pro-Anime.pth` (`RRDBNet-6B`, 4.5M, 18 MB): Direct post-trained from **`RealESRGAN_x4plus_anime_6B.pth`** with our 3-layer smooth contour & faint-line preservation pipeline, paired with `Texelume-Pro-Anime-S1.pth`.

> Note: Earlier `v0.0.1` experimental `1×` weights (`Texelume.pth` and specialist heads) have been consolidated into **Texelume Mini (`1×`)** and remain only for backward CLI compatibility.

---

## 3. Upstream Projects & Licensing

- Upstream `SRVGGNetCompact` / `RRDBNet` implementations and base weights follow [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause) and [BasicSR](https://github.com/XPixelGroup/BasicSR) (Apache-2.0); copyright notices are preserved in [LICENSE](../LICENSE).
- `NAFNetMini` design draws from [NAFNet](https://github.com/megvii-research/NAFNet) (MIT).
- Loss and weight-interpolation techniques build on [LDL](https://github.com/csjliang/LDL), [DISTS](https://github.com/dingkeyan93/DISTS), and [DNI](https://github.com/xinntao/DNI).
- Evaluation OCR teacher components preserve [EasyOCR](https://github.com/JaidedAI/EasyOCR) attribution in `code/reader`, and face evaluation references [OpenCV Zoo](https://github.com/opencv/opencv_zoo).

Verification logs: [evidence/repack.json](../evidence/repack.json) · [WEIGHTS.sha256](../WEIGHTS.sha256)
