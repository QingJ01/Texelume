## <div align="center"><b><a href="README.md">English</a> | <a href="README_CN.md">简体中文</a></b></div>

# Texelume 三线模型架构与工程设计总览

Texelume 面向真实世界图像修复与 4× 超分辨率，按「算力预算 × 任务定位」清晰拆分为三条完全解耦的产品线：

| 产品线 | 训练方式与上游底座 | 架构 / 参数量 | 单权重体积 | Apple M1 MPS 耗时 | 核心目标 | 详细设计文档 |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **Texelume Mini (1×)** | **从零独立训练**（参考 NAFNet，无上游权重） | `NAFNetMini` (3.9M) + WebP-RD | 15 MB | `327 ms` (512²) | 1× 去噪/去块/去模糊/保文字，清晰原图零伤害（47+ dB），输出体积不大于原图 | [texelume-mini.md](texelume-mini_CN.md) |
| **Texelume Plus (4×)** | **后训练**（基于 `realesr-general-x4v3` / `animevideov3`） | `SRVGG32` (1.21M) / `SRVGG16` (0.62M) | 4.8 MB / 2.5 MB | `144 ms` / `83 ms` (256→1024) | 端侧极速推理（比 RRDB-23 快 16×），显著优于同体量 `Real-ESRGAN v3` 预训练权重 | [texelume-plus.md](texelume-plus_CN.md) |
| **Texelume Pro (4×)** | **直接后训练**（基于 `RealESRGAN_x4plus` / `anime_6B`） | `RRDBNet-23` (16.7M) / `RRDBNet-6B` (4.5M) | 64 MB / 18 MB | `~2.3 s` / `~0.76 s` (256→1024) | 突破轻量架构的表达容量上限，在暗光微纹理、细树枝、老动漫线条与浅铅笔线上超越同架构上游预训练权重 | [texelume-pro.md](texelume-pro_CN.md) |

---

## 一、端到端训练与推理总架构图

```mermaid
flowchart LR
  subgraph Data["1. 48K 防泄露多域数据集"]
    D1["多源高清公开库<br/>LSDIR / DIV2K / FFHQ / OCR / SIDD / Danbooru"] --> D2["959 条防泄露防火墙<br/>SHA-256 + 64-bit dHash"]
    D2 --> D3["48,384 张高清 WebP-98<br/>(manifest.jsonl)"]
  end
  subgraph Train["2. 分域统一训练引擎"]
    D3 --> T1["Mini 1×（从零训练）<br/>NAFNetMini + 70/30 v2 精修"]
    D3 --> T2["Plus 4×（后训练）<br/>SRVGG32/16 + 防坍塌 GAN"]
    D3 --> T3["Pro 4×（直接后训练）<br/>RRDB23/6B + 动漫三层升级"]
  end
  subgraph Gate["3. 校准与零退化晋级"]
    T1 --> G1["EMA + 无 GAN S1 锚点"]
    T2 --> G1
    T3 --> G1
    G1 --> G2["线性模式连通 DNI 融合<br/>（单权重、零推理开销）"]
    G2 --> G3["零退化双门禁<br/>多退化分桶 LPIPS + 1:1 肉眼盲测"]
    G3 -->|"全部通过"| P["晋级至 weights/ 发布"]
  end
```

```mermaid
flowchart TD
  IN["输入图片 / 视频帧"] --> Q{"是否需要 4× 放大?"}
  Q -->|"否（保持 1× 原尺寸）"| M["Texelume Mini 1×<br/>NAFNetMini 3.9M + WebP-RD<br/>（327 ms，体积 <= 1.08×）"]
  Q -->|"是（4× 超分辨率）"| S{"端侧极速 vs 旗舰画质?"}
  S -->|"端侧极速轻量"| PL{"照片 还是 动漫?"}
  PL -->|"照片 / 单反 / 人像"| PP["Texelume Plus-Photo<br/>SRVGG32 4.8 MB（144 ms）"]
  PL -->|"动漫 / 漫画 / 3D"| PA["Texelume Plus-Anime<br/>SRVGG16 2.5 MB（83 ms）"]
  S -->|"旗舰画质优先"| PR{"照片 还是 动漫?"}
  PR -->|"暗光砖墙 / 细树枝 / 文档"| RP["Texelume Pro-Photo<br/>RRDBNet-23 64 MB"]
  PR -->|"老动画线条 / 浅铅笔细线"| RA["Texelume Pro-Anime<br/>RRDBNet-6B 18 MB"]
```

## 二、防泄露多域高清数据集（48,384 张）

全部训练数据由 [build_dataset.py](../../training/pipeline/build_dataset.py) 自动化构建，存储为高质量 WebP-98（总计约 8.1 GB），每一张入库前均经过 **959 条本地评测集 SHA-256 + 64-bit dHash 防泄露防火墙**（[holdout_firewall.json](../../training/pipeline/holdout_firewall.json)）与分辨率/块效应/清晰度门禁过滤：

| 数据域 | 来源构成 | 入库数量 | 作用 |
| :--- | :--- | ---: | :--- |
| `photo` | LSDIR + DIV2K + COCO2017 高清筛图 | 21,038 | 海量自然风光、建筑、毛发、金属、细枝泛化 |
| `anime` | Genshin 高清原画 + Danbooru2024 SFW | 12,391 | 动漫线稿、赛璐璐平涂、二次元角色 |
| `face` | FFHQ + Portrait HQ | 9,552 | 人脸皮肤自然质感、发丝、五官保真 |
| `text` | OCR 真实单据 + 4,000 张 300-DPI 中英矢量排版（Noto CJK / SourceCodePro） | 4,125 | 中英文小字锐度、笔画黑度、防歪字粘连 |
| `camera_pair` | DrealSR + 1,200 对真实 SIDD 4K 手机噪声/真值实拍对 | 1,278 | 真实传感器 ISO 噪点与光学 PSF 分布对齐 |
| **合计** | **5 大互补领域（100% 零评测泄露）** | **48,384** | 支撑 Mini / Plus / Pro 全线训练 |

---

## 三、五大核心工程决策（全部来自实测证伪与复盘）

1. **4× 盲超分坚持「基于上游预训练权重直接后训练」，果断弃用从零训练 `SPAN-48`**
   - 实测从零训了 60,000 步的 `SPAN-48` 在 M1 MPS 上比 `SRVGG32` **慢 2×（`283.9 ms` vs `144.7 ms`）** 且欠收敛发糊（`r3_regular` LPIPS `0.3370` vs `0.2299`）；
   - 改为直接从上游预训练权重 `realesr-general-x4v3` / `realesr-animevideov3` / `RealESRGAN_x4plus` / `RealESRGAN_x4plus_anime_6B` 底座在 Stage-2 低学习率精修后，**仅 200 步的感知与像素指标就已全面反超 60k 步从零方案**。
2. **GAN 判别器防坍塌五件套（[train_pro.py](../../training/pipeline/train_pro.py)）**
   - 早期未加节流时曾出现 `d -> 0.018`、`gan -> 10.28`、`pix` 发散；
   - 引入 **TTUR（`d_lr = 0.5 × g_lr`）+ G/D 同步 Warmup & Cosine 退火 + 单侧软真标签 `0.95` + 自适应判别器节流（`loss_d < 0.30` 跳过更新）+ `l_gan.clamp(max=4.0)` + 16×16 低频色彩锚点 `l_color`** 后，全线 `d` 稳定锁在 `0.45–0.68` 纳什均衡区。
3. **基于线性模式连通性的 DNI 权重插值（单权重、零推理开销）**
   - 所有后训练权重均与上游预训练底座共享同一参数盆地，并额外导出 3k–4k 步无 GAN `S1` 锚点；
   - 当纯 Stage-2 出现轻度高频过冲（文字空心振铃或平色颗粒）时，直接通过线性权重插值（如 Plus-Photo `0.55 S2 + 0.45 v3`、Plus-Anime `0.50 S2 + 0.50 av3`）即可把 `Lap/GT` 精准拉回黄金区间，**零推理额外耗时、一次性抑制边缘振铃与轮廓重影**。
4. **按领域拆分细线损失：照片用 `3×3 Black-Hat`，动漫彻底改用「带通归一化弱边缘损失」**
   - 30 例盲测肉眼复盘证实：3×3 形态学 `w_thin` 能保护照片 1px 细树枝，但在动漫 3–5px 粗黑线旁会把 JPEG 振铃锐化为双边缘重影；
   - 因此在 `Pro-Anime v2` 中彻底关闭 `w_thin=0.0`，改用 [weak_edge_preservation_loss](../../training/pipeline/losses_pro.py)（仅在 `0.015 < ||∇GT|| < 0.15` 弱边缘区间生效，粗黑线与平背景权重严格为 `0`）配合 8% 在线低对比度浅线增强，同时解决“粗线怪边”与“浅铅笔线被误当噪点抹丢”。
5. **严格零退化晋级门禁**
   - 任何新权重均先落盘至候选区，必须通过**多退化分桶定量指标 + 1:1 原像素多场景肉眼盲测**双重审核后，才允许晋级至生产目录 `weights/`。
