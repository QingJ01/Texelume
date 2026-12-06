## <div align="center"><b><a href="model_zoo.md">English</a> | <a href="model_zoo_CN.md">简体中文</a></b></div>

# 🏰 Texelume 模型库（Model Zoo）

本页汇总 Texelume 三条产品线（**Mini `1×`**、**Plus `4×`**、**Pro `4×`**）的全部模型规格，包括训练方式（**从零独立训练** vs **基于上游底座后训练**）、推理耗时、CLI 入口与验收状态。

---

## 1. 全线模型总表

| 模型名称 | 权重文件 | 倍率 | 架构 / 参数量 | 体积 | 训练方式与上游底座 | Apple M1 MPS 耗时 | CLI `--mode` | 状态 |
| :--- | :--- | :---: | :--- | :---: | :--- | :---: | :--- | :---: |
| **Texelume Mini (`1×`)** | `Texelume-Mini-1x.pth` | `1×` | `NAFNetMini` (3.9M) | 15 MB | **从零独立训练**（48K 多域数据集） | `327 ms` (512²) | `--mode mini` | ✅ 已验收（v2 精修中） |
| **Texelume Mini S1** | `Texelume-Mini-1x-S1.pth` | `1×` | `NAFNetMini` (3.9M) | 15 MB | **从零独立训练**（Stage-1 结构保真锚点） | `327 ms` (512²) | `--mode mini --dni 0.0` | ✅ 已验收 |
| **Texelume Plus-Photo** | `Texelume-Plus-Photo.pth` | `4×` | `SRVGG32` (1.21M) | 4.88 MB | 基于 `realesr-general-x4v3.pth` 后训练融合（`0.55 S2 + 0.45 v3`） | `144 ms` (256→1024) | `--mode plus` | ✅ 已验收 |
| **Texelume Plus-Photo S1** | `Texelume-Plus-Photo-S1.pth` | `4×` | `SRVGG32` (1.21M) | 4.88 MB | 基于 `realesr-general-x4v3.pth`（Stage-1 锚点） | `144 ms` (256→1024) | `--mode plus --dni 0.0` | ✅ 已验收 |
| **Texelume Plus-Anime** | `Texelume-Plus-Anime.pth` | `4×` | `SRVGG16` (0.62M) | 2.50 MB | 基于 `realesr-animevideov3.pth` 后训练融合（`0.50 S2 + 0.50 av3`） | `83 ms` (256→1024) | `--mode plus-anime` | ✅ 已验收 |
| **Texelume Plus-Anime S1** | `Texelume-Plus-Anime-S1.pth` | `4×` | `SRVGG16` (0.62M) | 2.50 MB | 基于 `realesr-animevideov3.pth`（Stage-1 锚点） | `83 ms` (256→1024) | `--mode plus-anime --dni 0.0` | ✅ 已验收 |
| **Texelume Pro-Photo** | `Texelume-Pro-Photo.pth` | `4×` | `RRDBNet-23` (16.7M) | 63.91 MB | 基于 `RealESRGAN_x4plus.pth` 后训练（`0.55 S2 + 0.45 x4plus`） | `1.61 s` (256→1024) | `--mode pro` | ✅ 已验收 |
| **Texelume Pro-Photo S1** | `Texelume-Pro-Photo-S1.pth` | `4×` | `RRDBNet-23` (16.7M) | 63.91 MB | 基于 `RealESRGAN_x4plus.pth` 后训练（Stage-1 锚点） | `1.61 s` (256→1024) | `--mode pro --dni 0.0` | ✅ 已验收 |
| **Texelume Pro-Anime** | `Texelume-Pro-Anime.pth` | `4×` | `RRDBNet-6B` (4.5M) | 17.10 MB | 基于 `RealESRGAN_x4plus_anime_6B.pth` 三层升级（`0.75 S2 + 0.25 6B`） | `629 ms` (256→1024) | `--mode pro-anime` | ✅ 已验收 |
| **Texelume Pro-Anime S1** | `Texelume-Pro-Anime-S1.pth` | `4×` | `RRDBNet-6B` (4.5M) | 17.10 MB | 基于 `RealESRGAN_x4plus_anime_6B.pth` 后训练（Stage-1 锚点） | `629 ms` (256→1024) | `--mode pro-anime --dni 0.0` | ✅ 已验收 |

---

## 2. 如何选择模型

- **不想放大分辨率，只想把图修干净修清晰且体积不大于原图？**
  选 **`Texelume-Mini-1x`**（`--mode mini --max-ratio 1.08`）。高清原图以 `47+ dB` 无损直通，带噪/压缩/糊图自动修复。
- **需要在笔记本、Apple Silicon 或视频帧上极速 4× 超分？**
  照片、人像、实拍单反选 **`Texelume-Plus-Photo`**（`--mode plus`）；2D/3D 动画与漫画选 **`Texelume-Plus-Anime`**（`--mode plus-anime`）。
- **追求极致 4× 画质（暗光砖墙/微纹理、冬日细树枝、重压老动画线条、浅灰铅笔草稿）？**
  选 **`Texelume-Pro-Photo`**（`--mode pro`）或 **`Texelume-Pro-Anime`**（`--mode pro-anime`）。

---

## 3. 已验证核心指标

### Texelume Mini（`1×`，从零独立训练）
- **清晰原图无损保真**：`47.26 dB`（早期 1× 权重为 `30.78 dB`）
- **二次处理幂等性**：`51.77 dB`
- **WebP-RD 输出/输入体积比**：`0.75× – 1.07×`
- 完整设计与压力排查：[docs/designs/texelume-mini_CN.md](designs/texelume-mini_CN.md)

### Texelume Plus（`4×`，后训练 + 线性权重融合）
- **`Plus-Photo`（`4.88 MB`, `144 ms`）**：
  - 5 类退化综合 LPIPS↓：**`0.2215`** vs `realesr-general-x4v3` **`0.2721`**（降幅 -18.6%）
  - 15 例真实照片与单反对比：10/11 照片/相机胜 `realesr-general-x4v3`（其中 2 例指标优于 64 MB `RealESRGAN_x4plus`）
- **`Plus-Anime`（`2.50 MB`, `83 ms`）**：
  - 4 类动漫退化综合 PSNR / SSIM / LPIPS↓：**`27.67 dB` / `0.8095` / `0.2079`** vs `realesr-animevideov3` **`27.48 dB` / `0.8003` / `0.2807`**（LPIPS 降幅 -26.0%，老动画无轮廓重影）
- 完整设计与 30 例复盘：[docs/designs/texelume-plus_CN.md](designs/texelume-plus_CN.md)

### Texelume Pro（`4×`，旗舰直接后训练）
- 完整训练配方、动漫三层保浅线设计与验收红线：[docs/designs/texelume-pro_CN.md](designs/texelume-pro_CN.md)
