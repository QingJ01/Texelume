## <div align="center"><b><a href="README.md">English</a> | <a href="README_CN.md">简体中文</a></b></div>

# Texelume 多域高清数据集与三线统一训练管线（Mini / Plus / Pro）

本目录包含 Texelume **防泄露开源多域数据集（48,384 张高清真值）** 的完整构建脚本、退化管线、损失函数、网络定义以及云端全自动训练入口，覆盖全部三条产品线：
- **Texelume Mini（`1×`）**：`NAFNetMini`（3.9M）从零独立训练原尺寸修复 + 零退化 v2 精修（见 [设计文档](../../docs/designs/texelume-mini_CN.md)）；
- **Texelume Plus（`4×`）**：`SRVGG32 Photo` / `SRVGG16 Anime` 基于上游预训练权重直接后训练（见 [设计文档](../../docs/designs/texelume-plus_CN.md)）；
- **Texelume Pro（`4×`）**：`RRDBNet-23 Photo` / `RRDBNet-6B Anime` 旗舰直接后训练 + 动漫三层轮廓平滑与弱边缘保护升级（见 [设计文档](../../docs/designs/texelume-pro_CN.md)）。

---

## 一、训练管线架构与脚本依赖图

```mermaid
flowchart TD
  FW["holdout_firewall.json<br/>（959 条 SHA-256 + dHash）"] --> BD["build_dataset.py"]
  BD --> DS["manifest.jsonl<br/>（48,384 张高清 WebP-98）"]
  DS --> DG1["degradations_gpu.py<br/>（通用 1× 与 4× 二阶退化）"]
  DS --> DG2["degradations_anime_v2.py<br/>（8% 浅线增强 + 17% 轻噪 + 15% 老片重压 + 60% 二阶）"]
  DS --> DG3["degradations_mini_v2.py<br/>（70% v1/清晰 + 30% WebP/双压/色带/运动/UI）"]
  ARCH["archs.py + nafnet_mini.py<br/>（NAFNetMini / SRVGG32 / SRVGG16 / RRDB23 / RRDB6）"] --> TP["train_pro.py<br/>（TTUR + 软标签 0.95 + 自适应 D 节流）"]
  LOSS["losses_pro.py<br/>（VGG19 + DISTS + LDL + ThinLine + WeakEdge + UNet-SN64）"] --> TP
  DG1 --> TP
  DG2 --> TP
  ARCH --> TM["train_mini_v2.py<br/>（热启 v1 + 纯平区/色彩防偏正则）"]
  LOSS --> TM
  DG3 --> TM
  TP --> SH1["run_bw_posttrain_all3.sh<br/>（Plus -> Pro -> Mini v2）"]
  TP --> SH2["run_bw_pro_anime_and_miniv2.sh<br/>（Pro-Anime v2 -> Mini v2）"]
  TM --> SH1
  TM --> SH2
```

## 二、文件清单

| 文件 | 作用 |
| :--- | :--- |
| [build_dataset.py](build_dataset.py) | 48K 防泄露数据集构建器（实测入库 **48,384 张 WebP-98**，约 8.1 GB，内置 959 条 dHash 防泄露防火墙） |
| [prepare_dataset.py](prepare_dataset.py) / [datasets_catalog.json](datasets_catalog.json) | Hugging Face 镜像数据拉取入口与源目录清单 |
| [holdout_firewall.json](holdout_firewall.json) | 959 条本地评测集 SHA-256 + 64-bit dHash 防泄露指纹库 |
| [nafnet_mini.py](nafnet_mini.py) | `NAFNetMini` 1× 骨干网络（SimpleGate + SCA，3.9M 参数） |
| [archs.py](archs.py) | 全线统一网络工厂（`nafnet_mini` / `srvgg32` / `srvgg16` / `rrdb23` / `rrdb6` / `span48`）与通用权重加载 |
| [losses_pro.py](losses_pro.py) | VGG19 + DISTS 感知纹理损失、照片 3×3 `morphological_thin_line_loss`、动漫带通归一化 `weak_edge_preservation_loss`、UNet-SN64 判别器与 LDL 伪影抑制 |
| [degradations_gpu.py](degradations_gpu.py) | 通用 1× 与 4× 二阶退化管线（各向异性高斯/广义高斯/平台核、`sinc` 振铃、泊松-高斯噪点、双重 JPEG） |
| [degradations_anime_v2.py](degradations_anime_v2.py) | **Pro-Anime v2 专用三层退化管线**（8% 同步低对比度浅铅笔/暗 UI 线增强 + 17% 干净/轻噪 + 15% 老片重压 Q14–Q34 + 60% 标准二阶） |
| [degradations_mini_v2.py](degradations_mini_v2.py) | **Mini 1× v2 严格 70/30 零退化微调退化管线**（56% v1 退化 + 14% 清晰直通 + 10% WebP + 8% 动漫/文字二次重压 + 5% 色带 + 4% 方向运动模糊 + 3% 微型 UI 文字） |
| [train_pro.py](train_pro.py) | 统一训练器（支持 TTUR、G/D 同步退火、软标签 0.95、自适应 D 节流 `d>=0.30`、低频色彩锚点、bf16 AMP、EMA、自动 `--resume`、`--anime-v2` 与 `--w-weak-edge`） |
| [train_mini_v2.py](train_mini_v2.py) | Mini 1× v2 专用零退化精修训练器（热启 v1、`w_flat` 纯平区正则、`w_color` 色彩锚点，独立导出 `5k / 10k / 15k` 候选权重） |
| [run_bw_posttrain_all3.sh](run_bw_posttrain_all3.sh) | 全线基于上游预训练权重直接后训练云端一键脚本（Plus → Pro → Mini v2） |
| [run_bw_pro_anime_and_miniv2.sh](run_bw_pro_anime_and_miniv2.sh) | `Pro-Anime v2`（三层轮廓平滑与弱边缘保护）+ `Mini 1× v2` 独立云端接力脚本 |

---

## 三、数据集构成（48,384 张）

| 数据域 | 入库张数 | 来源 |
| :--- | ---: | :--- |
| `photo` | 21,038 | LSDIR + DIV2K + COCO2017 高清筛图 |
| `anime` | 12,391 | Genshin 原画 + Danbooru2024 SFW |
| `face` | 9,552 | FFHQ + Portrait HQ |
| `text` | 4,125 | 真实 OCR 单据 + 4,000 张 300-DPI 中英文矢量排版 |
| `camera_pair` | 1,278 | DrealSR + 1,200 对真实 SIDD 4K 手机噪声/真值对 |

---

## 四、快速复现命令

```bash
# 1. 构建 48K 防泄露多域高清数据集（推荐 SSD，约 8.1 GB）
python training/pipeline/build_dataset.py --out-dir ./datasets/texelume_dataset

# 2. Plus / Pro 4× 直接后训练（支持 CUDA & 海光 DCU/ROCm bf16）
python training/pipeline/train_pro.py \
  --task sr4x --arch rrdb23 --stage 2 \
  --init-weights baselines/RealESRGAN_x4plus.pth \
  --data-dir ./datasets/texelume_dataset --domains photo camera_pair face text \
  --out-dir runs/pro_photo --steps 30000 --batch-size 16 --hr-size 256 --lr 4e-5 \
  --w-pix 0.8 --w-thin 0.35 --w-perc 1.0 --w-dists 0.60 --w-gan 0.05 --w-ldl 0.65 \
  --workers 10 --amp --amp-dtype bf16 --resume

# 3. Pro-Anime v2（关闭 w_thin 消除轮廓重影伪影 + 启用 --anime-v2 + 带通弱边缘损失）
python training/pipeline/train_pro.py \
  --task sr4x --arch rrdb6 --stage 2 --anime-v2 \
  --init-weights baselines/RealESRGAN_x4plus_anime_6B.pth \
  --data-dir ./datasets/texelume_dataset --domains anime \
  --out-dir runs/pro_anime_v2 --steps 20000 --batch-size 24 --hr-size 256 --lr 4e-5 \
  --w-pix 1.2 --w-thin 0.0 --w-weak-edge 0.25 --w-perc 0.85 --w-dists 0.35 --w-gan 0.03 --w-ldl 0.80 \
  --workers 10 --amp --amp-dtype bf16 --resume

# 4. Mini 1× v2 零退化微调（从已验证 Mini v1 热启，导出 5k / 10k / 15k 候选）
python training/pipeline/train_mini_v2.py \
  --init-weights exported_weights/Texelume-Mini-1x.pth \
  --data-dir ./datasets/texelume_dataset --out-dir runs/mini_v2 --export-dir exported_weights \
  --steps 15000 --batch-size 24 --hr-size 256 --workers 10 \
  --lr 3e-5 --d-lr 1.5e-5 --w-gan 0.025 --w-color 0.25 --w-flat 0.20 --w-ldl 1.0 \
  --ema-decay 0.9995 --resume
```
