## <div align="center"><b><a href="README.md">English</a> | <a href="README_CN.md">简体中文</a></b></div>

# Texelume Training Directory Guide

```mermaid
flowchart LR
  subgraph Active["Active Unified Pipeline (training/pipeline/)"]
    A["build_dataset.py<br/>48,384 HQ WebP-98<br/>(959-hash firewall)"] --> B["Degradation Engines<br/>1x / 4x / Anime-v2 / Mini-v2"]
    B --> C["train_pro.py & train_mini_v2.py<br/>bf16 AMP + TTUR GAN + DISTS/LDL/WeakEdge"]
    C --> D["EMA + S1 Anchor Export<br/>(SHA256SUMS)"]
  end
  subgraph Archive["Archived Legacy Scripts"]
    L1["training/plus/<br/>Early local Mac Plus scripts"]
    L2["training/initial/ & photo/<br/>Archived v0.0.1 1x scripts"]
  end
```

## Directory Layout

| Directory | Status | Description |
| :--- | :---: | :--- |
| [**`training/pipeline/`**](pipeline/README.md) | **Active (Primary)** | Complete 48K anti-leakage dataset builder, degradation pipelines, losses, `NAFNetMini` / `SRVGG` / `RRDBNet` factory, and cloud training runners for **Mini `1×`**, **Plus `4×`**, and **Pro `4×`**. |
| [`training/plus/`](plus/README.md) | Archived | Early small-dataset local Apple Silicon training scripts for Plus v2 (superseded by `training/pipeline/`). |
| `training/initial/`, `training/photo/` | Archived | Historical `v0.0.1` `1×` post-training scripts (superseded by from-scratch **Texelume Mini `1×`**). |

See [**`training/pipeline/README.md`**](pipeline/README.md) for step-by-step dataset construction and reproduction commands.
