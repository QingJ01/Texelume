## <div align="center"><b><a href="texelume-plus.md">English</a> | <a href="texelume-plus_CN.md">简体中文</a></b></div>

# Texelume Plus（4× 极速轻量超分）设计文档

## 1. 产品定位与架构选型

Texelume Plus 定位为**「消费级端侧实时/准实时 4× 超分主力」**——在极低体积（2.5–4.8 MB）与极低延迟（Apple M1 MPS 83–144 ms）下，提供全面超越同体量官方 `Real-ESRGAN v3` 系列的真实清晰度。

### 关键架构复盘：为何否决从零训练 `SPAN-48` 而回归 `SRVGG32 / SRVGG16`？
我们在 48K 多域高清数据集上实际跑完了 60,000 步从零训练的 `SPAN-48` 并做端到端验收，结果触发明确的**不退化红线**：
- **速度慢 2×**：Apple M1 MPS 256→1024 实测 `SPAN-48 = 283.9 ms` vs `SRVGG32 = 144.7 ms`；
- **画质欠收敛**：从零训练仅 60k 步远不足以匹敌官方百万步盲超分先验，`r3_regular_photo` LPIPS 仅 `0.3370`（远劣于后训练 `SRVGG32` 的 `0.197–0.221`）。

因此 Texelume Plus 最终定型为 **100% 官方百万步 `SRVGGNetCompact` 底座直接后训练**：

| 子模型 | 架构 | 参数量 / 体积 | M1 MPS (256→1024) | 官方底座 | 适用场景 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`Texelume-Plus-Photo`** | `SRVGGNetCompact(num_conv=32)` | 1.21M / 4.88 MB | `144.7 ms`（比 x4plus 快 16.4×） | `realesr-general-x4v3.pth` | 自然摄影、建筑、毛发、人像、实拍单反、一般文档 |
| **`Texelume-Plus-Anime`** | `SRVGGNetCompact(num_conv=16)` | 0.62M / 2.50 MB | `83.1 ms`（比 Anime-6B 快 9.1×） | `realesr-animevideov3.pth` | 二次元插画、手绘漫画、3D 动画、老动画、视频帧 |

---

## 2. 网络结构与线性 DNI 权重融合机制

```mermaid
flowchart LR
  subgraph Net["SRVGGNetCompact（极简端侧高速推理）"]
    X["低清输入<br/>(H × W)"] --> C0["Conv 3×3 + PReLU<br/>(3 -> 64)"]
    C0 --> B["N × (Conv 3×3 + PReLU)<br/>Photo: N=32 (144 ms)<br/>Anime: N=16 (83 ms)"]
    B --> PS["Conv 3×3 (64 -> 48)<br/>+ PixelShuffle(4×)"]
    PS --> ADD(("+ 全局残差"))
    X --> NN["最近邻 4× 上采样"] --> ADD
    ADD --> Y["高清输出 (4H × 4W)"]
  end
  subgraph Blend["线性模式连通单权重融合"]
    W1["48K 后训练 Stage-2<br/>（强纹理 / 去失焦 / 保细枝）"] --> M["线性权重插值<br/>Photo: 0.55 S2 + 0.45 v3<br/>Anime: 0.50 S2 + 0.50 av3"]
    W2["官方同底座锚点<br/>（零振铃 / 线条顺滑）"] --> M
    M --> WOUT["单个轻量 .pth 权重<br/>（零额外推理开销）"]
  end
```

## 3. 训练配方与两次肉眼盲测驱动的深度调优

训练脚本：[run_bw_posttrain_all3.sh](../../training/pipeline/run_bw_posttrain_all3.sh) / [train_pro.py](../../training/pipeline/train_pro.py)

### 3.1 `Texelume-Plus-Photo`（`SRVGG32`）
- **直接后训练**：从 `realesr-general-x4v3.pth` 出发，在 `photo + camera_pair + face + text` 共 35,993 张高清图上以 `lr=5e-5, bsz=24, bf16` 跑 25,000 步 Stage-2 + 4,000 步无 GAN Stage-1 锚点；
- **12 场景盲测揪出的问题**：纯 Stage-2 权重在自然毛发/树枝/失焦上表现惊艳（`clean` LPIPS `0.1525` 甚至反超 64 MB 官方 `x4plus`），但 `Lap/GT` 高频能量冲高到 `0.64–1.37`，导致中英文印刷小字边缘出现空心碎点振铃、重压衣服出现细颗粒；
- **线性模式连通融合根治**：利用同底座线性模式连通性，进行权重插值扫描，最终选定单权重融合配方 **`0.55 × Plus-Photo-S2(25k) + 0.45 × realesr-general-x4v3`**（无任何推理开销）：
  - 100% 消除文字空心振铃与平色衣服颗粒；
  - 完整保留 多域后训练带来的细树枝防断枝、熊毛/豹纹/石墙真实纹理与去失焦优势；
  - 5 桶综合 LPIPS `0.2215`（全面胜出官方 `v3` `0.2721` 与旧版 Plus `0.2267`），15 例 Photo 实测中 **10/11** 照片与单反场景胜官方 `v3`（含 2 例反杀 64 MB `x4plus`），人像眉眼自然度显著优于官方 `v3`。

### 3.2 `Texelume-Plus-Anime`（`SRVGG16`）
- **直接后训练**：从 `realesr-animevideov3.pth` 出发，在 12,391 张动漫高清图上以 `lr=5e-5, bsz=24` 跑 18,000 步 Stage-2 + 3,000 步 Stage-1 锚点；
- **30 场景 2× 放大肉眼复盘揪出的关键问题**：
  - 纯 Stage-2 在标准二次元/漫画/3D 动画上 LPIPS 低至 `0.1572`（13/13 全胜 `animevideov3` 甚至反杀 18 MB `Anime-6B`），但在 `0014.jpg`（黑猫警长重压老动画）2× 放大细看时，嘴部弧线与白手套边缘出现了**双边怪线与分叉毛刺**，且 `hero-1077` 的浅灰铅笔线被轻度抹淡；
  - 根因定位为 3×3 形态学 `w_thin=0.35` 把粗黑线旁的 1px JPEG 振铃雕成了双边线；
- **即时止损与生产定型**：
  - 采用平滑融合 **`0.50 × Plus-Anime-S2(18k) + 0.50 × realesr-animevideov3`** 固化为生产 `Texelume-Plus-Anime.pth`（`2.50 MB`, `83 ms`）；
  - 黑猫警长双边怪线与毛刺 100% 彻底消失、线条恢复流畅，同时保回 `hero-1077` 浅铅笔线与 `caminandes` 暗灰细线；
  - 4 桶定量全部零退化且大幅领先官方 `animevideov3`：PSNR **`27.67 dB`**（vs `27.48`）、SSIM **`0.8095`**（vs `0.8003`）、LPIPS **`0.2079`**（vs `0.2807`，仍强 **-26.0%**，且优于旧版 Plus-Anime `0.2223`）。

---

## 4. Plus 线的清晰能力边界（交给 Pro 线补齐）

经过 30 场景带真实 GT 的对照诊断，我们明确划出了 2.5–4.8 MB 轻量卷积架构的物理容量边界：
- **暗光极弱对比微结构**（如 `Nikon_015` 暗红砖拱砖缝）—— 4.8 MB `SRVGG32` 难以媲美 64 MB `RRDB-23`；
- **超低清重压老动画矢量级重绘**（如 `0014.jpg` 黑猫警长对比 18 MB `Anime-6B`）—— 16 层扁平卷积感受野有限。

这两类高难场景由旗舰线 **[Texelume Pro](texelume-pro_CN.md)** 全面接管。
