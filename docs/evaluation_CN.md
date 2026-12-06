## <div align="center"><b><a href="evaluation.md">English</a> | <a href="evaluation_CN.md">简体中文</a></b></div>

# Texelume 分场景评测与验收门禁

全部评测严格执行 **训练/测试零泄露隔离**（由 959 条 SHA-256 + 64-bit dHash 防火墙 [holdout_firewall.json](../training/pipeline/holdout_firewall.json) 强制把关）。任何候选权重必须同时通过 **多退化分桶定量评测** 与 **1:1 原像素肉眼盲测** 才允许写入 `weights/`。

---

## 1. Texelume Mini（`1×` 原尺寸修复，从零独立训练）

Apple M1 MPS `512×512` 推理耗时 **`327.3 ms`**（比早期 1× 权重 `477.1 ms` 快 `1.46×`）。

### 1.1 六大场景对比早期 `1×` 权重

| 测试域 | 早期 `1×` 最优 | **Texelume Mini (`1×` v1)** | WebP-RD 输出/输入体积比 | 结论 |
| :--- | :---: | :---: | :---: | :---: |
| 清晰原图（无损恒等性） | `30.78 dB` | **`47.26 dB`** | `0.75× – 1.07×` | **`+16.48 dB`（零伤害）** |
| 二次处理幂等性（连跑两遍） | — | **`51.77 dB`** | 体积稳定 | 几乎无二次劣化 |
| JPEG Q28 重度去块 | 基线 | **PSNR / SSIM / LPIPS 全胜** | 小于原图 | 去块干净、边缘自然 |
| 传感器噪声（`σ=22`） | 基线 | **PSNR / SSIM / LPIPS 全胜** | 小于原图 | 去噪彻底、纹理保留 |
| FFHQ 人脸 / 中英文字 / 动漫 | 基线 | **3 域全胜** | `<= 1.08×` 预算 | 单模型统一替代 |

### 1.2 10 场景极限压力排查（驱动 Mini v2 微调）
- **已验证强项**：重度失焦（`r=2.0`）、暗光高 ISO（`σ=34`）、`0.5×→2×` 网页糊图、清晰原图无损（`47.26 dB`）、二次处理幂等（`51.77 dB`）。
- **Mini v2（70/30 零退化微调）定向修复 5 项弱点**：低码率 WebP `Q20`、缩图二次重压缩动画/社交图、`12px` 暗黑模式 UI 微型文字、5-bit 天空色带偏色与平区微颗粒、`9px` 方向运动模糊。

---

## 2. Texelume Plus（`4×` 端侧极速轻量超分）

### 2.1 `Texelume-Plus-Photo`（`SRVGG32`, 4.88 MB, M1 `144.7 ms` —— 比 `x4plus` 快 `16.4×`）

在 5 个独立退化分桶（`r3_regular` 48 对 + `r3_real_camera` 16 对 Canon/Nikon 实拍单反）上实测：

| 模型 | Clean LPIPS↓ | Comp LPIPS↓ | Blur LPIPS↓ | Noise LPIPS↓ | 实拍单反 LPIPS↓ | **5 桶均值 LPIPS↓** | **Lap/GT** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 上游 `realesr-general-x4v3` (4.8 MB) | 0.2314 | 0.3023 | 0.3638 | 0.2439 | 0.2192 | `0.2721` | `0.384`（偏柔） |
| 旧版 `Plus-Photo`（小数据集） | 0.1740 | 0.2683 | 0.3083 | **0.2045** | **0.1782** | `0.2267` | `0.542` |
| **Texelume Plus-Photo（`0.55 S2 + 0.45 v3`）** | **0.1741** | **0.2632** | **0.2743** | 0.2076 | 0.1880 | **`0.2215`** | **`0.565`（最均衡）** |

- **15 例照片与单反 1:1 实测**：在 11 例真实照片与 Canon/Nikon 单反上 **10 / 11** 胜 `realesr-general-x4v3`（并在 2 例高难度实拍场景中优于 64 MB `RealESRGAN_x4plus`），毛发/细枝/石墙纹理与人像眉眼自然度显著占优。
- **否决从零训练 `SPAN-48` 的实测证据**：M1 耗时 `283.9 ms`（慢 2×）且 `r3_regular_photo` LPIPS 仅 `0.3370`（明显欠收敛发糊）。

### 2.2 `Texelume-Plus-Anime`（`SRVGG16`, 2.50 MB, M1 `83.1 ms` —— 比 `Anime-6B` 快 `9.1×`）

在 4 个独立动漫退化分桶（`r3_animation`, 48 对）上实测：

| 模型 | M1 耗时 | 4 桶 PSNR↑ | 4 桶 SSIM↑ | **4 桶 LPIPS↓** | 重度压缩老动画线条表现 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 上游 `realesr-animevideov3` (2.5 MB) | `82.3 ms` | 27.48 dB | 0.8003 | `0.2807` | 顺滑但整体偏糊 |
| 旧版 `Plus-Anime` | `80.6 ms` | **28.08 dB** | **0.8105** | `0.2223` | 偏软 |
| **Texelume Plus-Anime（`0.50 S2 + 0.50 av3`）** | **`83.1 ms`** | **27.67 dB** | **0.8095** | **`0.2079`（较 av3 降 26.0%）** | **流畅干净，无轮廓重影** |
| 上游 `RealESRGAN_x4plus_anime_6B` (18 MB) | `758.7 ms` | 25.91 dB | 0.7892 | `0.1812` | 矢量级硬线（慢 9×，对标 Pro） |

---

## 3. 同品类开源模型横向实测（对比 Waifu2x 与 Real-ESRGAN）

所有模型均在同一台 **Apple M1 MPS** 设备（`4×` 测 `256→1024`，`1×` 测 `512×512`）与同一批**严格分层均衡隔离测试集**（`photo=28`：5 `clean` + 5 `compression` + 5 `blur` + 5 `noise` + 8 Canon/Nikon 单反；`anime=24`：6 `clean` + 6 `compression` + 6 `blur` + 6 `noise`；`1×=16`：`JPEG Q28`、`传感器噪声 σ=22+模糊+Q72` 及 `清晰原图无损`）上统一实测。

<p align="center">
  <img src="../assets/perf_pareto_4x_CN.png" alt="4x 速度与画质 Pareto 曲线对比" width="100%">
</p>

### 3.1 `4×` 真实照片超分对比（5 桶均衡）
| 模型 | 所属家族 | 体积 | M1 MPS (`256→1024`) | PSNR↑ | SSIM↑ | **LPIPS↓** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Texelume Pro-Photo`** | **Texelume** | **63.91 MB** | **`1,614.9 ms`** | 22.13 dB | 0.6622 | **`0.1926`** |
| `RealESRGAN_x4plus` (`RRDB-23`) | Real-ESRGAN | 63.94 MB | `1,631.7 ms` | 21.33 dB | 0.6445 | `0.2087` |
| `Waifu2x Swin-UNet-Photo` (`4×`) | Waifu2x | 16.41 MB | `1,772.2 ms` | 22.71 dB | **0.6812** | `0.2258` |
| **`Texelume Plus-Photo`** | **Texelume** | **4.65 MB** | **`113.6 ms`** | 22.01 dB | 0.6683 | **`0.2323`** |
| `realesr-general-wdn-x4v3` | Real-ESRGAN | 4.66 MB | `112.1 ms` | 21.73 dB | 0.6418 | `0.2508` |
| `realesr-general-x4v3` | Real-ESRGAN | 4.66 MB | `110.4 ms` | 21.27 dB | 0.6670 | `0.2707` |
| `Waifu2x UpConv7-Photo` (`2×→4×`) | Waifu2x | 4.22 MB | `566.8 ms` | **23.00 dB** | 0.6794 | `0.3651` |
| `Bicubic 4×` | 插值基线 | — | `6.3 ms` | 22.48 dB | 0.6498 | `0.4554` |

> **`Pro-Photo` v1 已知边界说明**：在全部 5 个退化分桶均值上完胜 `RealESRGAN_x4plus`，并在织物（`Nikon_021/027`）、动物毛发、细枝与常规单反上大幅消除假纹理幻觉；但在极暗低反差光学失焦场景（如暗光砖墙 `Nikon_015`）下受 `w_ldl=0.80` 约束偏保守（PSNR 高 `+2.6 dB` 但砖缝对比度略软），已列入 `Pro-Photo v2` 暗光专项微调项。

### 3.2 `4×` 动漫与 3D 动画超分对比（4 类退化均衡）
| 模型 | 所属家族 | 体积 | M1 MPS (`256→1024`) | PSNR↑ | SSIM↑ | **LPIPS↓** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Texelume Pro-Anime`** | **Texelume** | **17.10 MB** | **`561.8 ms`** | 23.93 dB | 0.7815 | **`0.1520`** |
| `RealESRGAN_x4plus_anime_6B` | Real-ESRGAN | 17.11 MB | `535.9 ms` | 22.58 dB | 0.7598 | `0.1693` |
| **`Texelume Plus-Anime`** | **Texelume** | **2.39 MB** | **`63.0 ms`** | 25.09 dB | 0.7913 | **`0.1950`** |
| `Waifu2x Swin-UNet-Art` (`4×`) | Waifu2x | 16.41 MB | `1,760.2 ms` | **26.15 dB** | **0.7978** | `0.2421` |
| `realesr-animevideov3` | Real-ESRGAN | 2.39 MB | `63.8 ms` | 24.94 dB | 0.7812 | `0.2465` |
| `Waifu2x UpConv7-Art` (`2×→4×`) | Waifu2x | 4.22 MB | `576.0 ms` | 25.61 dB | 0.7787 | `0.2663` |
| `Waifu2x CUnet-Art` (`2×→4×`) | Waifu2x | 9.80 MB | `1,160.2 ms` | 25.64 dB | 0.7824 | `0.2679` |
| `Bicubic 4×` | 插值基线 | — | `6.3 ms` | 24.84 dB | 0.7316 | `0.4226` |

> **全量 96 图 `r3_animation` 实测（`Pro-Anime v2` `0.35 S2 + 0.65 6B`）**：`PSNR 25.94 dB` vs `anime_6B` `24.67 dB`（`+1.27 dB`）、`SSIM 0.7980` vs `0.7766`、**`LPIPS 0.1492` vs `0.1791`（`-16.7%`，4 桶全胜）**、色偏降 28%（`dRGB 1.83` vs `2.53`），并通过全部 7 项 1:1 视觉门禁（老番墨线锐利无重影、暗底 1px 细线完整、3D 电影光影自然、线稿清晰且浅灰铅笔稿不丢失）。

### 3.3 `1×` 原尺寸修复（对比 Waifu2x `1×` 去噪）与连续 `--dni` 曲线
<p align="center">
  <img src="../assets/perf_mini_and_dni_CN.png" alt="1x 原尺寸修复对比 Waifu2x 1x 与连续 DNI 曲线" width="100%">
</p>

| 模型 | 所属家族 | M1 MPS (`512²`) | 退化均值 LPIPS↓ | 退化均值 PSNR↑ | **清晰原图无损 PSNR↑** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Texelume Mini 1×`** | **Texelume** | **`321.2 ms`** | **`0.1056`** | `31.07 dB`（S1 达 `31.57 dB`） | **`53.70 dB`** |
| `Waifu2x Swin-UNet-Photo 1×` | Waifu2x | `5,895.4 ms` | `0.1328` | **`31.93 dB`** | `42.37 dB` |
| `早期 Texelume v0.0.1 1×` | 旧版基线 | `483.5 ms` | `0.1542` | `29.42 dB` | `31.81 dB` |
| `Waifu2x UpConv7-Photo 1×` | Waifu2x | `194.1 ms` | `0.2054` | `29.62 dB` | `50.92 dB` |
| `退化输入` | 原图基线 | — | `0.2465` | `28.44 dB` | `∞` |

---

## 4. Texelume Pro（`4×` 旗舰超分）验收红线

`Texelume-Pro-Photo`（`RRDBNet-23`）与 `Texelume-Pro-Anime`（`RRDBNet-6B` v2）直接对标上游 `RealESRGAN_x4plus` 与 `RealESRGAN_x4plus_anime_6B`：
1. **Photo 门禁**：5 大退化分桶 + 暗光低反差建筑微纹理、高反差细枝、动物毛发 + 人像 + 中英文文档，要求零退化并抑制高频暗点伪影；
2. **Anime 门禁**：4 大动漫退化分桶 + 15 例 1:1 盲测，重点核验 **重度压缩老动画轮廓平滑连续、无双边缘重影** 以及 **低对比度浅灰铅笔线稿与暗背景细线条完整保留**。

> 早期 `v0.0.1` 历史评测证据归档于 [`evidence/`](../evidence/) 目录。
