## <div align="center"><b><a href="texelume-pro.md">English</a> | <a href="texelume-pro_CN.md">简体中文</a></b></div>

# Texelume Pro（4× 旗舰画质超分）设计文档

## 1. 产品定位与架构

Texelume Pro 面向**「画质优先、无妥协细节还原」**的旗舰场景，专门打穿轻量 Plus 线受限于 2.5–4.8 MB 架构容量的两块硬骨头（暗光复杂微纹理如砖墙/金属/毛发，以及重度压缩老动画的矢量级流畅线稿重绘）：

| 子模型 | 架构 | 参数量 / 体积 | 官方底座 | 定位 |
| :--- | :--- | :---: | :--- | :--- |
| **`Texelume-Pro-Photo`** | `RRDBNet(num_block=23)` | 16.7M / 64 MB | `RealESRGAN_x4plus.pth` | 照片/人像/建筑/暗光相机/文档旗舰（消除官方黑点、保细树枝、强文字、更自然肤质） |
| **`Texelume-Pro-Anime`** | `RRDBNet(num_block=6)` | 4.5M / 18 MB | `RealESRGAN_x4plus_anime_6B.pth` | 动漫/手绘漫画/老片/3D 动画旗舰（黑猫警长级流畅纯黑线稿 + **不抹丢浅灰铅笔细线**） |

两个子模型均配套短步数无 GAN **`S1` 锚点权重**（3k–4k 步），推理端可通过 `--dni` 按输入退化程度自由调节锐度与平滑度。

---

## 2. 骨干拓扑与 `Pro-Anime v2` 三层防怪线/保浅线管线

```mermaid
flowchart LR
  subgraph RRDB["RRDBNet 旗舰骨干（大感受野高容量）"]
    X["低清输入"] --> CF["Conv 3×3<br/>(3 -> 64)"] --> BODY["N × RRDB 密集残差块（每块 3 RDB）<br/>Photo: N=23 (64 MB)<br/>Anime: N=6 (18 MB)"]
    BODY --> CB["Conv 3×3 + 跳跃连接"] --> U1["2× 上采样 + Conv"] --> U2["2× 上采样 + Conv"] --> CL["HR Conv + 输出"]
    CF --> CB
  end
  subgraph AnimeV2["Pro-Anime v2 三层根治管线"]
    GT["动漫高清真值"] --> D["第 1 & 2 层退化与增强<br/>8% 同步低对比度浅线增强<br/>17% 干净轻噪 | 15% Q14-34 老片 | 60% 标准二阶"]
    D --> NET["RRDBNet-6B"]
    NET --> L["第 3 层损失约束<br/>w_thin = 0.0（根除双边怪线）<br/>+ 带通弱边缘损失（0.015 < g < 0.15）<br/>+ L1 + VGG19 + DISTS + TTUR GAN + LDL"]
  end
```

## 3. `Texelume-Pro-Photo`（`RRDBNet-23`）训练设计

训练脚本：[run_bw_posttrain_all3.sh](../../training/pipeline/run_bw_posttrain_all3.sh) / [train_pro.py](../../training/pipeline/train_pro.py)

- **直接后训练策略**：直接加载官方 100 万步 `RealESRGAN_x4plus.pth` 在 Stage-2 启动微调（避免先跑纯 L1 Stage-1 冲淡官方纹理锐度），在 35,993 张 `photo + camera_pair + face + text` 48K 多域高清数据集上以 `lr=4e-5, bsz=16, hr=256, bf16` 训练 **30,000 步**；
- **损失组合**：
  - `0.8 × Charbonnier L1` + `0.35 × morphological_thin_line_loss`（照片域保留，专门保护 1–2px 冬日细树枝与中英文字笔画）+ `0.20 × l_color`（16×16 低频防色偏）；
  - `1.0 × VGG19 (conv1_2~conv5_4)` + `0.60 × DISTS`（提升真实肌理、消除油画塑料感）+ `0.05 × UNet-SN GAN`（配 TTUR + 自适应节流 + 软标签 `0.95`）+ `0.65 × LDL`（消除官方 `x4plus` 常见的黑色碎点伪影）；
- **S1 锚点分支**：独立从官方底座跑 4,000 步纯结构保真分支（`Texelume-Pro-Photo-S1.pth`），供验收阶段与官方 `x4plus` 一并做 DNI 最优配比验证。

---

## 4. `Texelume-Pro-Anime v2`（`RRDBNet-6B`）三层根治设计

在 `Plus-Anime` 30 例肉眼复盘中，我们不仅发现了 3×3 `w_thin` 导致的“黑猫双边怪线”，更精准定位了整个动漫超分领域（包括官方 `Anime-6B` 自身！）的通病——**把低对比度浅灰细线（`hero-1077` 浅铅笔草稿、`caminandes-2434` 暗灰节点连线）误判为压缩噪点一刀抹丢**。

为此，我们在 [degradations_anime_v2.py](../../training/pipeline/degradations_anime_v2.py)、[losses_pro.py](../../training/pipeline/losses_pro.py) 与 [run_bw_pro_anime_and_miniv2.sh](../../training/pipeline/run_bw_pro_anime_and_miniv2.sh) 中为 `Pro-Anime v2` 构建了**三层闭环根治体系**：

### 第 1 层：退化分布重构（防反射性抹平 + 专攻重压老片）
- **25% 干净/轻噪下采样**（其中 8% 进入第 2 层增强）：打破“所有弱信号都是噪点”的偏置；
- **15% 复古/二次转发老动画重压缩分支**：`0.25×–0.45×` 下采 + 重度低码率 JPEG/WebP（`Q14–Q34`）+ `sinc` 振铃 + 二次重存（`Q28–Q78`），精准对标黑猫警长 `0014.jpg` 这类重度块效应老片；
- **60% 标准 Real-ESRGAN 二阶退化**：保持全强度去模糊、去噪、去压缩能力不缩水。

### 第 2 层：8% 在线同步低对比度浅线增强（解决训练样本稀缺）
动漫开源库 95% 为白底粗黑线，极少出现“灰底浅铅笔草稿”或“暗灰底细线”。第 2 层在数据加载时对 8% 样本对 **`GT` 与 `LQ` 同步施加线性对比度压缩**：
- 60% 概率压低饱和度（模拟铅笔线稿/分镜草图）；
- 将对比度线性压缩至 `c ∈ [0.18, 0.40]`，均值平移至中灰（`0.42–0.62`）或暗灰（`0.14–0.32`）：
  $$\text{img}_{\text{lc}} = \text{bg} + c \cdot (\text{img} - \bar{\text{img}})$$
- 随后施加 4× 下采样与中等 JPEG（`Q65–Q92`），生成源源不断的真实低对比度浅线监督对。

### 第 3 层：关闭 `w_thin=0.0` + 引入「带通归一化弱边缘损失 `weak_edge_preservation_loss`」
- **彻底关闭动漫域 `w_thin=0.0`**：根除粗黑线旁雕出 1px 双边怪线与分叉毛刺；
- **新增带通归一化 Sobel 弱边缘损失（`--w-weak-edge 0.25`）**：计算真值与输出的亮度 Sobel 梯度幅值 $g_{\text{gt}} = \|\nabla \text{GT}\|_2$、$g_{\text{out}} = \|\nabla \text{Out}\|_2$，仅在弱边缘带通区间 $0.015 < g_{\text{gt}} < 0.15$ 内计算相对误差：
  $$\mathcal{L}_{\text{weak}} = \frac{\sum \mathbf{1}_{0.015 < g_{\text{gt}} < 0.15} \cdot \min\!\left(2.0,\; \frac{|g_{\text{out}} - g_{\text{gt}}| + 0.5(|\nabla_x| + |\nabla_y|)}{g_{\text{gt}} + 0.02}\right)}{\max\!\left(1,\; \sum \mathbf{1}_{0.015 < g_{\text{gt}} < 0.15}\right)}$$
- **零副作用数学不变量（已通过单测验证）**：
  - 纯平带噪背景（$g_{\text{gt}} \le 0.015$）：损失与梯度**严格为 `0.0000`**（绝不放大背景噪点）；
  - 高对比粗黑线（$g_{\text{gt}} \ge 0.15$，如黑猫轮廓）：损失与梯度**严格为 `0.0000`**（绝不雕双边怪线）；
  - 浅灰细线（$\Delta \approx 18/255$）被抹平时惩罚飙升至 **`1.17`**（与粗黑线平起平坐），如实还原时为 **`0.000000`**。

---

## 5. 验收门禁标准
- **`Pro-Photo`**：对比官方 `RealESRGAN_x4plus` 与 `Plus-Photo`，覆盖 5 大退化分桶 + 暗光单反（含 `Nikon_015` 砖拱）+ 细树枝 + 人像 + 中英文文档，要求零退化、消除黑点伪影且肉眼清晰度达标；
- **`Pro-Anime`**：对比官方 `RealESRGAN_x4plus_anime_6B` 与 `Plus-Anime`，覆盖 4 桶 `r3_animation` + 15 例 1:1 肉眼盲测，重点核验 **黑猫警长 `0014.jpg` 线条极致流畅无怪线**、**`hero-1077` 浅铅笔线不丢失**、**`caminandes-2434` 暗灰细线不丢失**。
