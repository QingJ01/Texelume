## <div align="center"><b><a href="model_zoo.md">English</a> | <a href="model_zoo_CN.md">简体中文</a></b></div>

# 🏰 Texelume 模型库（Model Zoo）

本页汇总 Texelume 三条产品线（**Mini `1×`**、**Plus `4×`**、**Pro `4×`**）的全部模型规格，包括训练方式（**从零独立训练** vs **基于上游底座后训练**）、推理耗时与 CLI 入口。

- **权重下载**：[**GitHub Releases (`v1.0.0`)**](https://github.com/QingJ01/Texelume/releases/tag/v1.0.0) · [**🤗 Hugging Face (`QingJ01/Texelume`)**](https://huggingface.co/QingJ01/Texelume)

---

## 1. 全线模型总表

| 模型名称 | 权重文件 | 倍率 | 架构 / 参数量 | 体积 | 训练方式与上游底座 | Apple M1 MPS 耗时 | CLI `--mode` | 状态 |
| :--- | :--- | :---: | :--- | :---: | :--- | :---: | :--- | :---: |
| **Texelume Mini (`1×`)** | `Texelume-Mini-1x.pth` | `1×` | `NAFNetMini` (3.9M) | 15 MB | **从零独立训练**（48K 多域数据集） | `321 ms` (512²) | `--mode mini` | ✅ 可用 |
| **Texelume Mini S1** | `Texelume-Mini-1x-S1.pth` | `1×` | `NAFNetMini` (3.9M) | 15 MB | **从零独立训练**（Stage-1 结构保真锚点） | `321 ms` (512²) | `--mode mini --dni 0.0` | ✅ 可用 |
| **Texelume Plus-Photo** | `Texelume-Plus-Photo.pth` | `4×` | `SRVGG32` (1.21M) | 4.88 MB | 基于 `realesr-general-x4v3.pth` 后训练 + DNI | `114 ms` (256→1024) | `--mode plus` | ✅ 可用 |
| **Texelume Plus-Photo S1** | `Texelume-Plus-Photo-S1.pth` | `4×` | `SRVGG32` (1.21M) | 4.88 MB | 基于 `realesr-general-x4v3.pth`（Stage-1 锚点） | `114 ms` (256→1024) | `--mode plus --dni 0.0` | ✅ 可用 |
| **Texelume Plus-Anime** | `Texelume-Plus-Anime.pth` | `4×` | `SRVGG16` (0.62M) | 2.50 MB | 基于 `realesr-animevideov3.pth` 后训练 + DNI | `63 ms` (256→1024) | `--mode plus-anime` | ✅ 可用 |
| **Texelume Plus-Anime S1** | `Texelume-Plus-Anime-S1.pth` | `4×` | `SRVGG16` (0.62M) | 2.50 MB | 基于 `realesr-animevideov3.pth`（Stage-1 锚点） | `63 ms` (256→1024) | `--mode plus-anime --dni 0.0` | ✅ 可用 |
| **Texelume Pro-Photo** | `Texelume-Pro-Photo.pth` | `4×` | `RRDBNet-23` (16.7M) | 63.91 MB | 基于 `RealESRGAN_x4plus.pth` 后训练 + DNI | `1.61 s` (256→1024) | `--mode pro` | ✅ 可用 |
| **Texelume Pro-Photo S1** | `Texelume-Pro-Photo-S1.pth` | `4×` | `RRDBNet-23` (16.7M) | 63.91 MB | 基于 `RealESRGAN_x4plus.pth`（Stage-1 锚点） | `1.61 s` (256→1024) | `--mode pro --dni 0.0` | ✅ 可用 |
| **Texelume Pro-Anime** | `Texelume-Pro-Anime.pth` | `4×` | `RRDBNet-6B` (4.5M) | 17.10 MB | 基于 `RealESRGAN_x4plus_anime_6B.pth` 后训练 + DNI | `562 ms` (256→1024) | `--mode pro-anime` | ✅ 可用 |
| **Texelume Pro-Anime S1** | `Texelume-Pro-Anime-S1.pth` | `4×` | `RRDBNet-6B` (4.5M) | 17.10 MB | 基于 `RealESRGAN_x4plus_anime_6B.pth`（Stage-1 锚点） | `562 ms` (256→1024) | `--mode pro-anime --dni 0.0` | ✅ 可用 |

---

## 2. 如何选择模型

- **不想放大分辨率，只想把图修干净修清晰且体积不大于原图？**
  选 **`Texelume-Mini-1x`**（`--mode mini --max-ratio 1.08`）。高清原图以 `47+ dB` 无损直通，带噪/压缩/糊图自动修复。
- **需要在笔记本、Apple Silicon 或视频帧上极速 4× 超分？**
  照片、人像、实拍单反选 **`Texelume-Plus-Photo`**（`--mode plus`）；2D/3D 动画与漫画选 **`Texelume-Plus-Anime`**（`--mode plus-anime`）。
- **追求极致 4× 画质（暗光砖墙/微纹理、冬日细树枝、重压老动画线条、浅灰铅笔草稿）？**
  选 **`Texelume-Pro-Photo`**（`--mode pro`）或 **`Texelume-Pro-Anime`**（`--mode pro-anime`）。

---

## 3. 各系列特点与评测入口

- **Texelume Mini（`1×`，从零独立训练）**：清晰原图 `47+ dB` 无损直通（二次处理 `51.8 dB`），配合 WebP-RD 控制输出体积为原图 `0.75× – 1.07×`。架构设计见 [docs/designs/texelume-mini_CN.md](designs/texelume-mini_CN.md)。
- **Texelume Plus（`4×`，端侧轻量）**：基于 `SRVGG32/16` 面向笔记本、Apple Silicon 与视频帧优化，兼顾推理速度、自然纹理与顺滑线条。架构设计见 [docs/designs/texelume-plus_CN.md](designs/texelume-plus_CN.md)。
- **Texelume Pro（`4×`，旗舰画质）**：基于 `RRDBNet-23/6B` 面向暗光微纹理、重压缩老番锐利墨线、3D 动画自然影调与浅铅笔/暗底细线保留优化。架构设计见 [docs/designs/texelume-pro_CN.md](designs/texelume-pro_CN.md)。
- **完整评测数据**：与 Real-ESRGAN、Waifu2x 的完整分场景对比表见 [docs/evaluation_CN.md](evaluation_CN.md)。
