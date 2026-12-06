## <div align="center"><b><a href="texelume-mini.md">English</a> | <a href="texelume-mini_CN.md">简体中文</a></b></div>

# Texelume Mini（1× 原尺寸修复）设计文档

## 1. 产品定位与核心目标

Texelume Mini 面向**「不放大尺寸、但想把图修干净修清楚，且文件不能越修越大」**的高频日常场景（社交压缩图、手机暗光噪点、轻微失焦、中英文文档截图、动漫二次压缩图、以及已经是高清原图的批量处理）：

1. **一模型通吃 1× 全域退化**：替代早期碎片化的 4 个独立 1× 权重（`Base / Denoise / Face / Text-Fixed`）与人工路由策略；
2. **清晰原图零伤害（No-Harm Identity）**：输入本就干净的高清图时，输出 PSNR ≥ 45 dB，不锐化出伪影、不漂色；
3. **二次处理幂等性**：同一张图连跑两遍 Mini 几乎无二次劣化（实测两遍 PSNR `51.77 dB`）；
4. **码率-失真最小体积控制（WebP-RD）**：配合 `within_rd_budget` 二分质量编码器，默认 `--max-ratio 1.08`，真实照片往往**画质变好同时体积反而缩小 10%–35%**。

---

## 2. 网络架构：`NAFNetMini`（3.9M 参数，15 MB）

```mermaid
flowchart LR
  X["输入 RGB<br/>(H × W)"] --> I["Conv 3×3<br/>(3 -> 24)"]
  I --> E1["Enc 1 (1× NAFBlock)<br/>24 ch, H×W"] --> E2["Enc 2 (1× NAFBlock)<br/>48 ch, H/2"] --> E3["Enc 3 (2× NAFBlock)<br/>96 ch, H/4"] --> E4["Enc 4 (2× NAFBlock)<br/>192 ch, H/8"]
  E4 --> MID["Middle (2× NAFBlock)<br/>384 ch, H/16"]
  MID --> D4["Dec 4 + Skip"] --> D3["Dec 3 + Skip"] --> D2["Dec 2 + Skip"] --> D1["Dec 1 + Skip"]
  D1 --> O["Conv 3×3 (24 -> 3)"] --> ADD(("+ 全局残差"))
  X --> ADD
  ADD --> RD["WebP-RD 码率二分求解器<br/>(max_ratio <= 1.08×)"]
```

> 单个 **NAFBlock** 内部结构：`LayerNorm2d -> Conv 1×1 -> DWConv 3×3 -> SimpleGate -> SCA 全局通道门控 -> Conv 1×1 + 残差`。

实现文件：[nafnet_mini.py](../../training/pipeline/nafnet_mini.py) / [texelume_archs.py](../../code/texelume_archs.py)

- **骨干结构**：4 级多尺度编码器-解码器 UNet（`width=24`, `enc_blk_nums=(1, 1, 2, 2)`, `middle_blk_num=2`, `dec_blk_nums=(1, 1, 1, 1)`），全局残差连接 `output = x + body(x)`；
- **核心算子（Nonlinear Activation Free）**：
  - `LayerNorm2d` + `1×1 Conv` + `3×3 Depthwise Conv`；
  - `SimpleGate`（通道对半相乘，替代 GELU/ReLU，降低算子开销并提升去噪/去块表达力）；
  - `Simplified Channel Attention (SCA)`（全局池化通道门控，大感受野整合整图光照与色温上下文）；
- **推理效率**：Apple M1 MPS 512×512 实测 **`327.3 ms`**（比早期 1× SRVGG 方案 `477.1 ms` **快 1.46×**），权重体积仅 `15 MB`。

---

## 3. v1 训练配方与全场景实测成绩

- **训练集**：48,384 张 48K 多域高清数据集（含 1,278 对真实 SIDD/DrealSR 手机实拍对 + 4,125 张 300-DPI 中英文字 + 人像/自然/动漫）；
- **两阶段训练**：
  - Stage 1（`Texelume-Mini-1x-S1.pth`）：Charbonnier L1 + 细线保护 + 低频色彩锚点，作为清晰保真 DNI 锚点；
  - Stage 2（`Texelume-Mini-1x.pth`）：VGG19 + DISTS + UNet-SN GAN + LDL 伪影抑制；
- **对比旧版 1× 权重（6 大域全胜）**：
  - `JPEG Q28 去块`、`传感器噪声 σ=22`、`FFHQ 人脸`、`中英文文字`、`动漫` 全线反超旧版；
  - **清晰原图无损度**：`47.26 dB` vs 旧版 1× `30.78 dB`（提升 `+16.5 dB`）；
  - **WebP-RD 体积比**：平均输出/输入体积比 `0.75×–1.07×`（如 `100039.jpg` 从 `92 KB → 59 KB`，体积直降 `-35.8%`）。

---

## 4. 10 场景极限压力排查与 Mini v2 零退化升级设计

在 10 组对抗性极限压力测试中，Mini v1 在重度失焦（`r=2.0`）、高 ISO 暗光（`σ=34`）、`0.5×→2×` 网页糊图及 2-pass 幂等性（`51.77 dB`）上表现极强，但也精准暴露出 **5 处边界弱项**：
1. **低码率 WebP（Q20）块状模糊**（v1 退化仅含 JPEG，未覆盖 WebP）；
2. **微信/老动画二次缩图重压（低清缩图后经 Q22→Q78 二次重压缩的动画与社交转发图）**；
3. **12px 暗黑模式 UI 微型文字**（暗底亮字高反差细笔画）；
4. **5-bit 天空色带轻微偏色（`Δ5.59`）与纯平区轻微 GAN 颗粒（`0.738`）**；
5. **9px 水平方向运动模糊**（v1 仅用各向异性高斯，缺少真实线性运动核）。

### Mini v2 零退化微调方案（[degradations_mini_v2.py](../../training/pipeline/degradations_mini_v2.py) + [train_mini_v2.py](../../training/pipeline/train_mini_v2.py)）
- **严格 70/30 退化混合比例（核心防遗忘！）**：
  - **56%** 保持与 v1 完全一致的退化分布；
  - **14%** 清晰恒等直通（含清晰下采样细线与平滑渐变，锁死 47+ dB 无损红线）；
  - **10%** 低码率 WebP（Q16–Q55）压缩；
  - **8%** 领域感知 `0.40×–0.75×` 动漫/文字二次重压缩（覆盖缩图后再经低码率二次重压缩的典型退化）；
  - **5%** 5–6 bit 量化色带去断层；
  - **4%** 5–11px 任意角度方向运动模糊核；
  - **3%** 在线实时渲染 10–14px 深色/浅色 UI 微型文字。
- **损失与优化器约束**：
  - 从已验证 `Texelume-Mini-1x.pth` 热启，超低学习率 `lr=3e-5`、`d_lr=1.5e-5`、`ema_decay=0.9995`；
  - 压低 GAN 权重至 `w_gan=0.025`，新增 **纯平区平滑正则 `w_flat=0.20`**（消除平坦天空颗粒）与 **低频色彩锚点 `w_color=0.25`**（消除天空偏色），加强 **`w_ldl=1.0`**；
  - 导出 `5k / 10k / 15k` 三个候选权重，不覆盖已验证 v1，必须通过 **16 项零退化验收合约**（6 项原有核心能力零退化红线全部通过且 5 大弱项显著修复）才允许晋级。
