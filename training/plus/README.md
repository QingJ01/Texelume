> **Archived / 历史归档**：本目录为早期本机小数据集 Plus 训练脚本，现行 48K 多域统一训练管线请见 [`training/pipeline/`](../pipeline/README_CN.md)（[English](../pipeline/README.md)）。

# Texelume Plus 训练与复现说明

Texelume Plus 是原 4× 轻量超分辨率线的全面重构版本，解决早期 4× 后训练中“主干冻结特征塌缩、参数微扰 (<0.05%)、回归模糊损失与强官方锚定”导致的低画质与油画涂抹问题。

## 核心配方变更

1. **分领域专用**：拆分为 `Texelume-Plus-Photo`（32 层 `SRVGGNetCompact`，以 `realesr-general-wdn-x4v3.pth` 初始化）与 `Texelume-Plus-Anime`（16 层 `SRVGGNetCompact`，以 `realesr-animevideov3.pth` 初始化），避免 1.2M 容量下照片纹理与二次元线条互斥。
2. **全网解冻 + 分层学习率 + EMA**：前/中/后主干与末层分别使用 `0.25× / 0.50× / 0.75× / 1.00×` 基准学习率（Cosine 衰减）+ `EMA=0.996`，不再冻结前 28 层。
3. **高清晰训练数据 + 二阶退化**：严格使用 train 划分的高分辨率 RealSR 光学成对图（`1000×1000`–`2400×1600`）、全分辨率动画原帧（最高 4K–8K）与 BSDS500，配合两阶段随机模糊/缩放/噪声/压缩退化。
4. **防糊组合目标**：低频结构 L1 + 轻全像素 Charbonnier L1 + 径向加权 Log-FFT/局部高频包络损失 + 多尺度 MobileNetV2（含早层 Gram 纹理匹配）+ **Real-ESRGAN 同款 UNet-SN 逐像素判别器**（先做纯判别器预热）+ **LDL 局部残差方差伪影抑制**。LPIPS-SqueezeNet 全程不参与训练，仅作独立评测。

## 训练命令（在工作区根目录执行）

```sh
# 1. 训练 Texelume-Plus-Photo（1200 步）
.venv/bin/python work/texelume-plus/code/train_plus.py \
  --name plus-photo --mode photo --init wdn \
  --steps 1200 --batch-size 6 --lq-size 48 --lr 8e-5 --d-lr 1.2e-4 --d-nf 40 --d-warmup 60 \
  --ema-decay 0.996 --w-pix 0.18 --w-lf 0.55 --w-freq 0.28 --w-perc 0.38 --gram-weight 1.4 \
  --gan-weight 0.11 --ldl-weight 0.22 --save-steps 400 800 1000 1200 --seed 20261204 \
  --out-dir work/texelume-plus/checkpoints/photo

# 2. 训练 Texelume-Plus-Anime（1200 步）
.venv/bin/python work/texelume-plus/code/train_plus.py \
  --name plus-anime --mode anime --init anime \
  --steps 1200 --batch-size 6 --lq-size 48 --lr 8e-5 --d-lr 1.0e-4 --d-nf 36 --d-warmup 50 \
  --ema-decay 0.996 --w-pix 0.25 --w-lf 0.55 --w-ssim 0.20 --w-freq 0.22 --w-perc 0.38 \
  --gram-weight 0.8 --gan-weight 0.06 --ldl-weight 0.30 --save-steps 400 800 1000 1200 --seed 20261205 \
  --out-dir work/texelume-plus/checkpoints/anime
```

## 验证选模与独立评测

```sh
.venv/bin/python work/texelume-plus/code/eval_full_plus.py \
  --photo Texelume/weights/Texelume-Plus-Photo.pth \
  --anime Texelume/weights/Texelume-Plus-Anime.pth \
  --device mps \
  --out-json work/texelume-plus/locked/test-report.json \
  --out-html outputs/Texelume_Plus_实图对照.html \
  --out-png outputs/Texelume_Plus_实图对照速览.png
```
