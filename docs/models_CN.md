## <div align="center"><b><a href="models.md">English</a> | <a href="models_CN.md">简体中文</a></b></div>

# 模型权重、上游来源与许可证说明

Texelume 严格区分 **从零独立训练的自研模型** 与 **基于上游预训练权重开展后训练（Post-Training）的模型**，所有随仓发布权重均通过 [WEIGHTS.sha256](../WEIGHTS.sha256) 校验。

---

## 1. 从零独立训练模型（不依赖任何 Real-ESRGAN 权重）

- **Texelume Mini（`1×` 原尺寸修复）**：
  - `Texelume-Mini-1x.pth` / `Texelume-Mini-1x-S1.pth`（`NAFNetMini`，3.9M 参数，15 MB）
  - **结构来源**：参考 NAFNet（Chen et al., ECCV 2022）的 SimpleGate 与 SCA 思想自主精简实现（见 [nafnet_mini.py](../training/pipeline/nafnet_mini.py)）；
  - **训练方式**：在自建防泄露开源多域数据集（48,384 张）上**从零随机初始化独立训练**，配合 WebP-RD 最小体积编码器。

---

## 2. 基于上游预训练权重的后训练模型（Post-Training）

4× 超分系列均基于 Real-ESRGAN 上游预训练权重初始化，在 48K 多域高清数据集上使用自研防坍塌 GAN + DISTS + LDL + 细线/弱边缘保护损失进行后训练精修（详见 [设计文档总览](designs/README_CN.md)）：

- **Texelume Plus 系列（4× 极速轻量，`SRVGGNetCompact`）**：
  - `Texelume-Plus-Photo.pth`（`SRVGG32`，1.21M 参数，4.88 MB）：基于上游 **`realesr-general-x4v3.pth`** 直接后训练 25k 步并与底座线性模式连通融合（`0.55 S2 + 0.45 v3`），配套无 GAN 锚点 `Texelume-Plus-Photo-S1.pth`。
  - `Texelume-Plus-Anime.pth`（`SRVGG16`，0.62M 参数，2.50 MB）：基于上游 **`realesr-animevideov3.pth`** 在 12,391 张动漫池直接后训练 18k 步并与底座平滑融合（`0.50 S2 + 0.50 av3`），消除重度压缩老动画的轮廓重影伪影，配套 `Texelume-Plus-Anime-S1.pth`。
- **Texelume Pro 系列（4× 旗舰画质，`RRDBNet`）**：
  - `Texelume-Pro-Photo.pth`（`RRDBNet-23`，16.7M 参数，64 MB）：基于上游 **`RealESRGAN_x4plus.pth`** 直接后训练，配套 `Texelume-Pro-Photo-S1.pth`。
  - `Texelume-Pro-Anime.pth`（`RRDBNet-6B`，4.5M 参数，18 MB）：基于上游 **`RealESRGAN_x4plus_anime_6B.pth`** 采用三层轮廓平滑与弱边缘保护方案直接后训练，配套 `Texelume-Pro-Anime-S1.pth`。

> 说明：早期 `v0.0.1` 的 1× 实验权重（`Texelume.pth` 及挂载末层）已全部并入 **Texelume Mini (`1×`)** 单一模型替代，仅保留于历史归档与 CLI 兼容入口。

---

## 3. 参考项目与许可声明

- 上游 `SRVGGNetCompact` / `RRDBNet` 实现与权重遵循 [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)（BSD-3-Clause）与 [BasicSR](https://github.com/XPixelGroup/BasicSR)（Apache-2.0），仓库根目录 [LICENSE](../LICENSE) 保留原版权声明；
- `NAFNetMini` 架构思想参考 [NAFNet](https://github.com/megvii-research/NAFNet)（MIT）；
- 损失与融合参考 [LDL](https://github.com/csjliang/LDL)、[DISTS](https://github.com/dingkeyan93/DISTS)、[DNI](https://github.com/xinntao/DNI)；
- 评测阶段 OCR 教师组件与字表保留 [EasyOCR](https://github.com/JaidedAI/EasyOCR) 来源与许可（见 `code/reader`），人脸评测教师参考 [OpenCV Zoo](https://github.com/opencv/opencv_zoo)。

校验记录：[逐权重核对记录](../evidence/repack.json) · [文件校验清单](../WEIGHTS.sha256)
