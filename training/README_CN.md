## <div align="center"><b><a href="README.md">English</a> | <a href="README_CN.md">简体中文</a></b></div>

# Texelume 训练目录导览

```mermaid
flowchart LR
  subgraph Active["现行统一训练管线（training/pipeline/）"]
    A["build_dataset.py<br/>48,384 张高清 WebP-98<br/>（959 条防泄露防火墙）"] --> B["多域退化引擎<br/>1× / 4× / Anime-v2 / Mini-v2"]
    B --> C["train_pro.py & train_mini_v2.py<br/>bf16 AMP + TTUR GAN + DISTS/LDL/WeakEdge"]
    C --> D["EMA 权重 + S1 锚点导出<br/>（SHA256SUMS）"]
  end
  subgraph Archive["历史归档脚本"]
    L1["training/plus/<br/>早期本机小数据集 Plus 脚本"]
    L2["training/initial/ & photo/<br/>早期 v0.0.1 1× 归档脚本"]
  end
```

## 目录说明

| 目录 | 状态 | 说明 |
| :--- | :---: | :--- |
| [**`training/pipeline/`**](pipeline/README_CN.md) | **主力管线（推荐）** | 覆盖 **Mini `1×`**、**Plus `4×`**、**Pro `4×`** 全线的 48K 防泄露数据集构建器、多域退化、损失函数、统一网络工厂与云端启动脚本。 |
| [`training/plus/`](plus/README.md) | 历史归档 | 早期 Apple Silicon 本机小数据集训练脚本（已被 `training/pipeline/` 全面替代）。 |
| `training/initial/`、`training/photo/` | 历史归档 | 早期 `v0.0.1` 1× 后训练脚本（已被从零训练的 **Texelume Mini `1×`** 替代）。 |

完整复现命令与脚本依赖关系请直接阅读 [**`training/pipeline/README_CN.md`**](pipeline/README_CN.md)。
