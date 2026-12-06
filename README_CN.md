<p align="center">
  <img src="assets/texelume_logo.png" alt="Texelume Logo" height="96">
</p>

<h1 align="center">Texelume</h1>

## <div align="center"><b><a href="README.md">English</a> | <a href="README_CN.md">简体中文</a></b></div>

<div align="center">

👀 [**效果展示**](#-效果展示) **|** 📈 [**性能曲线**](#-性能曲线对比waifu2x--real-esrgan) **|** 🏰 [**模型库**](docs/model_zoo_CN.md) **|** ⚡ [**快速推理**](#-快速推理) **|** 💻 [**训练复现**](#-训练与复现) **|** 📐 [**设计文档**](docs/designs/README_CN.md) **|** 🗺️ [**路线图**](docs/roadmap_CN.md)

[![GitHub stars](https://img.shields.io/github/stars/QingJ01/Texelume?style=flat)](https://github.com/QingJ01/Texelume/stargazers)
[![Open Issues](https://img.shields.io/github/issues/QingJ01/Texelume)](https://github.com/QingJ01/Texelume/issues)
[![License](https://img.shields.io/github/license/QingJ01/Texelume.svg)](https://github.com/QingJ01/Texelume/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

</div>

---

**Texelume** 是一个面向真实场景的**开源多线图像修复与 4× 超分辨率模型仓库**，覆盖自然摄影、实拍相机、中英文文档、动漫插画及端侧轻量化部署。

仓库按「算力预算 × 画质目标」清晰拆分为三条解耦的模型产品线：

- 🔥 **Texelume Mini（`1×`，从零独立训练）**：精简 `NAFNetMini`（3.9M, 15 MB）配合 WebP 码率-失真最小体积编码，专攻原尺寸去噪、去块、去模糊与文字清晰化，**清晰原图 47+ dB 无损且输出体积不膨胀**。
- 🔥 **Texelume Plus（`4×`，端侧极速轻量）**：`SRVGG32` 通用照片版（4.8 MB，Apple M1 MPS 仅 **`144 ms`**）与 `SRVGG16` 动漫版（2.5 MB，M1 仅 **`83 ms`**），在自建 48,384 张防泄露多域高清数据集上开展直接后训练与线性权重融合，抑制边缘振铃与轮廓重影。
- 🔥 **Texelume Pro（`4×`，旗舰画质）**：`RRDBNet-23` 照片旗舰（64 MB）与 `RRDBNet-6B` 动漫旗舰（18 MB），针对暗光微纹理（砖墙/金属/毛发）、细树枝、重压老动画线条及**低对比度浅铅笔/暗灰细线防丢失**开展专项后训练。

## 👀 效果展示

### 对半直出对比（左侧：退化原图 · 右侧：Texelume 输出）
覆盖自然野生动物毛发（`4×`）、二次元动漫插画（`4×`）、3D 动画角色（`4×`）与高 ISO 实拍去噪（`1×`）的对半切分效果总览：

<p align="center">
  <img src="assets/showcase_split_hero.jpg" alt="Texelume 对半直出前后对比总览" width="100%">
</p>

### 1. Texelume Mini（`1×`，从零训练 `NAFNetMini` · 15 MB · `327 ms`）对比早期 `v0.0.1`
原尺寸高 ISO 传感器去噪、野生动物毛发/树皮重度 JPEG 去块与中英文文档去振铃，同时通过 WebP-RD 控制输出体积不膨胀：

<p align="center">
  <img src="assets/showcase_mini_1x.jpg" alt="Texelume Mini 1x 对比展示" width="100%">
</p>

### 2. Texelume Plus-Photo（`4×`，`SRVGG32` · 4.8 MB · `144 ms`）对比上游 `realesr-general-x4v3`
在同等轻量耗时下完整保留高反差细树枝、自然云豹毛发、古建筑石砌细节与运动草坪质感，避免油画涂抹与塑料平滑：

<p align="center">
  <img src="assets/showcase_plus_photo_4x.jpg" alt="Texelume Plus-Photo 4x 对比 realesr-general-x4v3" width="100%">
</p>

### 3. Texelume Plus-Anime（`4×`，`SRVGG16` · 2.5 MB · `83 ms`）对比上游 `realesr-animevideov3`
同等 `83 ms` 端侧轻量预算下，二次元人像发丝轮廓、3D 动画电影帧与角色柔羽去噪清理能力全面领先：

<p align="center">
  <img src="assets/showcase_plus_anime_4x.jpg" alt="Texelume Plus-Anime 4x 对比 realesr-animevideov3" width="100%">
</p>

### 4. Texelume Pro-Photo（`4×`，`RRDBNet-23` · 64 MB · `1.61 s`）对比上游 `RealESRGAN_x4plus`
在 5 个照片退化分桶实现 **5 / 5 零退化全胜**（`LPIPS 0.1926` vs `0.2087`，PSNR `+0.80 dB`），彻底消除油画涂抹与暗光过冲白边：

<p align="center">
  <img src="assets/showcase_pro_photo_4x.jpg" alt="Texelume Pro-Photo 4x 对比 RealESRGAN_x4plus" width="100%">
</p>

### 5. Texelume Pro-Anime（`4×`，`RRDBNet-6B` · 17.1 MB · `629 ms`）对比上游 `RealESRGAN_x4plus_anime_6B`
在 96 张全量 4 桶动漫退化测试中实现 **4 / 4 零退化完胜**（`LPIPS 0.1492` vs `0.1791`，**降 16.7%**，PSNR **`+1.27 dB`**，色偏降 28%），同时通过全部 7 项视觉门禁（老番墨线锐利零重影、暗底 1px 细线不断、3D 电影不生硬套黑边、浅灰铅笔线完整保留）：

<p align="center">
  <img src="assets/showcase_pro_anime_4x.jpg" alt="Texelume Pro-Anime 4x 对比 RealESRGAN_x4plus_anime_6B" width="100%">
</p>

---

## 📈 性能曲线对比（Waifu2x & Real-ESRGAN）

所有模型均在**同一台设备（Apple M1 MPS）**与**同一批隔离测试集**（`r3_regular + Canon/Nikon 单反`、`r3_animation` 4 种退化及 `1×` JPEG/高 ISO/清晰无损集）上统一实测。详细分桶数据见 [**docs/evaluation_CN.md**](docs/evaluation_CN.md)。

### 1. 速度–画质 Pareto 前沿曲线（`4×` 照片与 `4×` 动漫，`256→1024`）
- **`Texelume Pro-Photo`**（`1615 ms` · `63.9 MB` · `LPIPS 0.193`）：**4× 真实照片 Pareto 前沿全场第一**——5 桶全胜 `RealESRGAN_x4plus`（`0.209`，**LPIPS 降 7.7%、PSNR 高 +0.80 dB**），且全面领先 `Waifu2x Swin-UNet-Photo`（`1772 ms`, `0.226`，**LPIPS 降 14.7%**）。
- **`Texelume Plus-Photo`**（`114 ms` · `4.7 MB` · `LPIPS 0.232`）：同等速度下较 `realesr-general-x4v3` LPIPS 降 **14.2%**、PSNR 高 **+0.74 dB**；较 `Waifu2x UpConv7-Photo` 快 **5.0×** 且 LPIPS 降 **36.4%**；以 **15.6× 速度优势** 紧贴 `Waifu2x Swin-UNet-Photo`（`1772 ms`, `0.226`）。
- **`Texelume Pro-Anime`**（`629 ms` · `17.1 MB` · `LPIPS 0.141`）：**4× 动漫 Pareto 前沿全场第一**——4 桶全胜 `RealESRGAN_x4plus_anime_6B`（`0.169`，**LPIPS 降 16.8%、PSNR 高 +2.41 dB**），较 `Waifu2x Swin-UNet-Art`（`1760 ms`, `0.242`）**快 2.8× 且 LPIPS 降 41.8%**。
- **`Texelume Plus-Anime`**（`63 ms` · `2.4 MB` · `LPIPS 0.195`）：同等速度下较 `realesr-animevideov3`（`0.246`）降 **20.9%**；**在 4 类真实动漫退化均值上速度与画质全面领先 Waifu2x 全系**——领先 `Waifu2x Swin-UNet-Art`（`1760 ms`, `0.242`，快 **27.9×** 且 LPIPS 降 **19.5%**）、`Waifu2x UpConv7-Art`（`576 ms`, `0.266`，快 **9.1×**）与 `Waifu2x CUnet-Art`（`1160 ms`, `0.268`，快 **18.4×**）。

<p align="center">
  <img src="assets/perf_pareto_4x_CN.png" alt="Texelume 4x 速度与画质 Pareto 曲线对比 Waifu2x 与 Real-ESRGAN" width="100%">
</p>

### 2. `1×` 原尺寸修复（对比 Waifu2x `1×` 去噪）与连续 `--dni` 失真–感知曲线
- **`Texelume Mini 1×`**（`512²` 耗时 `321 ms`）：退化修复均方感知距离达 **`LPIPS 0.106`**、清晰原图无损度达 **`53.7 dB`**，全面优于 `Waifu2x Swin-UNet-Photo 1×`（`0.133` / `42.4 dB` / `5895 ms`，快 **18.4×**）、`Waifu2x UpConv7-Photo 1×`（`0.205` / `50.9 dB`）与早期 `v0.0.1`（`0.154` / `31.8 dB`）。
- **连续 `--dni 0.0→1.0` 曲线**：零额外算力即可沿失真–感知前沿连续调节保真度（PSNR）与锐利度（LPIPS）。

<p align="center">
  <img src="assets/perf_mini_and_dni_CN.png" alt="Texelume Mini 1x 对比 Waifu2x 1x 及连续 DNI 曲线" width="100%">
</p>

---

## 🚩 更新动态

- ✅ **开源全套模型设计文档与全线训练代码**：发布 [Mini / Plus / Pro 独立设计文档](docs/designs/README_CN.md)、48,384 张防泄露数据集构建脚本（`build_dataset.py`）、防坍塌 GAN 训练器（`train_pro.py`）、`Pro-Anime v2` 三层轮廓平滑与弱边缘保护套件（`degradations_anime_v2.py` + `weak_edge_preservation_loss`）与 `Mini 1× v2` 零退化微调管线（`train_mini_v2.py`）。
- ✅ **Texelume Plus（`4×`）Photo & Anime 通过 30 例盲测验收**：`Plus-Photo` 5 桶 LPIPS `0.2215`（优于 `realesr-general-x4v3` 的 `0.2721`）；`Plus-Anime` 4 桶 LPIPS `0.2079`（优于 `realesr-animevideov3` 的 `0.2807`，-26%），有效消除重度压缩老动画的轮廓重影伪影。
- ✅ **Texelume Mini（`1×`）v1 通过 6 域全量验收**：全面替代早期 1× 实验分支，清晰原图无损度达 `47.26 dB`，二次处理幂等性 `51.77 dB`，WebP-RD 平均输出体积为原图 `0.75×–1.07×`。
- ✅ **Texelume Pro-Anime v2（`4×`, `RRDBNet-6B`）全 7 门禁验收晋升**：在全量 96 图 4 桶 `r3_animation` 上全面超越 `RealESRGAN_x4plus_anime_6B`（`LPIPS 0.1492` vs `0.1791`，`-16.7%`，PSNR `+1.27 dB`），老番轮廓锐利无重影、暗底 1px 细线与浅灰铅笔稿完整保留、3D 动画光影自然。
- ✅ **Texelume Pro-Photo（`4×`, `RRDBNet-23`）通过全 5 桶验收**：在 5 个独立退化桶全面超越上游 `RealESRGAN_x4plus`（`LPIPS 0.1926` vs `0.2087`，`-7.7%`，PSNR `+0.80 dB`），登顶 4× 真实照片 Pareto 前沿。
- 🚧 **Texelume Mini 1× v2 训练中**：正在云端执行 70/30 零退化微调（`5k/10k/15k`），验收达标后统一封版。

---

## 🏰 模型库（Model Zoo）

完整参数表、训练来源与评测详情见 [**docs/model_zoo_CN.md**](docs/model_zoo_CN.md)。

| 模型 | 倍率 | 架构 / 体积 | 训练方式与上游底座 | M1 MPS 耗时 | 适用场景 | 设计文档 |
| :--- | :---: | :--- | :--- | :---: | :--- | :---: |
| **`Texelume-Mini-1x`** | `1×` | `NAFNetMini` (3.9M · 15 MB) | **从零独立训练**（无上游权重，48K 多域数据集） | `327 ms` (512²) | 原尺寸去噪/去块/去模糊/保文字，体积零膨胀 | [Mini](docs/designs/texelume-mini_CN.md) |
| **`Texelume-Plus-Photo`** | `4×` | `SRVGG32` (1.21M · 4.8 MB) | 基于 `realesr-general-x4v3` 后训练 + DNI 融合 | `144 ms` (256→1024) | 照片、人像、实拍单反、毛发与自然风光极速超分 | [Plus](docs/designs/texelume-plus_CN.md) |
| **`Texelume-Plus-Anime`** | `4×` | `SRVGG16` (0.62M · 2.5 MB) | 基于 `realesr-animevideov3` 后训练 + DNI 融合 | `83 ms` (256→1024) | 二次元、漫画、3D 动画与视频帧极速超分 | [Plus](docs/designs/texelume-plus_CN.md) |
| **`Texelume-Pro-Photo`** | `4×` | `RRDBNet-23` (16.7M · 64 MB) | 基于 `RealESRGAN_x4plus` 后训练 + DNI 融合 | `1.61 s` (256→1024) | 暗光砖墙/毛发/细树枝/文档 4× 旗舰超分 | [Pro](docs/designs/texelume-pro_CN.md) |
| **`Texelume-Pro-Anime`** | `4×` | `RRDBNet-6B` (4.5M · 17.1 MB) | 基于 `RealESRGAN_x4plus_anime_6B` 三层升级 + DNI 融合 | `629 ms` (256→1024) | 重压老动画顺滑线稿、3D 动画、暗底细线与浅铅笔稿旗舰 | [Pro](docs/designs/texelume-pro_CN.md) |

> 每个模型均配套导出无 GAN 的 **`-S1.pth`** 锚点，推理端支持 `--dni 0.0..1.0` 连续调节锐度与去噪平滑度。早期 `v0.0.1` 的 1× 实验分支（`photo / auto1x / native / face / text`）已统一并入并由 **Texelume Mini (`1×`)** 替代。

---

## 🔧 环境与安装

- Python >= 3.10
- PyTorch >= 2.0（支持 **NVIDIA CUDA**、**Apple Silicon MPS**、**海光 DCU/ROCm** 及 **CPU**）

```bash
git clone https://github.com/QingJ01/Texelume.git
cd Texelume
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## ⚡ 快速推理

```bash
# 1. Texelume Mini 1× —— 原尺寸修复 + WebP-RD 体积零膨胀（默认体积上限 1.08×）
python code/enhance.py input.jpg --mode mini --max-ratio 1.08 --out-dir enhanced

# 2. Texelume Plus 4× —— 端侧极速轻量超分
python code/enhance.py input.jpg --mode plus --out-dir enhanced
python code/enhance.py input.jpg --mode plus-anime --out-dir enhanced
python code/enhance.py input.jpg --mode plus-auto --out-dir enhanced   # 退化感知自适应 DNI

# 3. Texelume Plus 4× —— 有序视频帧批量超分
python code/frames_plus.py input_frames output_frames --mode plus-anime --device mps

# 4. Texelume Pro 4× —— 旗舰高画质超分（可选 --dni 0.0..1.0）
python code/enhance.py input.jpg --mode pro --out-dir enhanced
python code/enhance.py input.jpg --mode pro-anime --out-dir enhanced
```

常用参数：
- `--device {auto,mps,cuda,cpu}`：选择推理后端（默认自动检测 CUDA / Apple MPS）。
- `--dni 0.0..1.0`：在 Stage-2 锐利纹理（`1.0`）与 Stage-1 结构锚点（`0.0`）间连续插值。
- `--max-ratio`：`mini` 模式输出相对原图的字节体积上限（如 `1.08` 或 `1.00`）。
- 权重完整性可在仓库根目录执行 `shasum -a 256 -c WEIGHTS.sha256` 校验。

---

## 💻 训练与复现

全部数据构建脚本、防泄露指纹库、退化管线、损失函数与多阶段训练脚本均位于 [`training/pipeline/`](training/pipeline/README_CN.md)：

1. **构建 防泄露多域高清数据集（48,384 张 WebP-98，约 8.1 GB）**：
   ```bash
   python training/pipeline/build_dataset.py --out-dir ./datasets/texelume_dataset
   ```
2. **训练 Plus / Pro 4× 模型（支持 `srvgg32` / `srvgg16` / `rrdb23` / `rrdb6`）**：
   ```bash
   # 示例：Texelume Pro-Anime v2（关闭 w_thin 消除轮廓重影伪影 + 启用三层保浅线升级）
   python training/pipeline/train_pro.py \
     --task sr4x --arch rrdb6 --stage 2 --anime-v2 \
     --init-weights baselines/RealESRGAN_x4plus_anime_6B.pth \
     --data-dir ./datasets/texelume_dataset --domains anime \
     --out-dir runs/pro_anime_v2 --steps 20000 --batch-size 24 --hr-size 256 --lr 4e-5 \
     --w-pix 1.2 --w-thin 0.0 --w-weak-edge 0.25 --w-perc 0.85 --w-dists 0.35 --w-gan 0.03 --w-ldl 0.80 \
     --workers 10 --amp --amp-dtype bf16 --resume
   ```
3. **微调 Texelume Mini 1× v2（70/30 零退化精修）**：
   ```bash
   python training/pipeline/train_mini_v2.py \
     --init-weights weights/Texelume-Mini-1x.pth \
     --data-dir ./datasets/texelume_dataset \
     --out-dir runs/mini_v2 --export-dir exported_weights --steps 15000 --resume
   ```

完整训练说明与云端一键脚本见 [`training/pipeline/README_CN.md`](training/pipeline/README_CN.md)。

---

## 📐 模型设计文档

- [三线总架构与工程决策总览](docs/designs/README_CN.md) — 48,384 张数据构成、为何放弃从零训 `SPAN-48`、GAN 防坍塌五件套、DNI 融合与零退化门禁。
- [Texelume Mini（`1×`）设计文档](docs/designs/texelume-mini_CN.md) — `NAFNetMini`、WebP-RD 体积求解器、10 场景极限排查与 Mini v2 零退化微调。
- [Texelume Plus（`4×`）设计文档](docs/designs/texelume-plus_CN.md) — `SRVGG32/16` 直接后训练、线性模式连通融合与 30 例肉眼盲测复盘。
- [Texelume Pro（`4×`）设计文档](docs/designs/texelume-pro_CN.md) — `RRDBNet-23/6B` 旗舰配方与 `Pro-Anime v2` 三层轮廓平滑与弱边缘保护根治方案。
- [🗺️ 路线图 Roadmap（`Texelume-Video` 与 v1.0→v2.0）](docs/roadmap_CN.md) — `AnimeSR` / `RealBasicVSR` 原权重痛点诊断、双线时序后训练方案与视频数据集构建管线。
- [模型库 Model Zoo](docs/model_zoo_CN.md) · [权重来源与许可](docs/models_CN.md) · [分场景评测记录](docs/evaluation_CN.md)

---

## 🙏 致谢与许可

Texelume 的模型设计、训练管线与后训练底座基于或参考了以下开源项目与学术工作：

- **[NAFNet](https://github.com/megvii-research/NAFNet)**（Chen et al., ECCV 2022）：SimpleGate 与 Simplified Channel Attention 思路，用于自主构建并从零训练 **Texelume Mini (`NAFNetMini`)**。
- **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) / [BasicSR](https://github.com/XPixelGroup/BasicSR)**（Wang et al., ICCV 2021）：提供 `SRVGGNetCompact` 与 `RRDBNet` 架构、二阶退化范式、UNet-SN 判别器思路，以及 **Texelume Plus / Pro** 四套 4× 后训练初始化底座（`realesr-general-x4v3`、`realesr-animevideov3`、`RealESRGAN_x4plus`、`RealESRGAN_x4plus_anime_6B`）。
- **[LDL](https://github.com/csjliang/LDL)**（Liang et al., CVPR 2022）：局部判别伪影抑制损失。
- **[DISTS](https://github.com/dingkeyan93/DISTS)**（Ding et al., TPAMI 2020）：结构与纹理联合感知相似度思想。
- **[DNI](https://github.com/xinntao/DNI)**（Wang et al., CVPR 2019）：深度网络权重插值，用于平衡锐度与平滑度。
- **[SPAN](https://github.com/hongyuanyu/SPAN)**（Wan et al., NTIRE 2024）：在轻量 4× 架构选型阶段作为对照实现保留于 `training/pipeline/archs.py`。
- 开源数据与评测工具：LSDIR、DIV2K、COCO2017、FFHQ、DrealSR、SIDD、Danbooru2024、[EasyOCR](https://github.com/JaidedAI/EasyOCR)、[OpenCV Zoo](https://github.com/opencv/opencv_zoo)。

本仓库遵循 [BSD-3-Clause License](LICENSE) 开源协议，并完整保留上游项目与第三方组件版权声明。
