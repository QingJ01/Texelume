# Texelume Technical Report

**Texelume: A Multi-Tier Practical Image Restoration and Blind Super-Resolution Suite via Stabilized Post-Training and Weak-Edge Preservation**

*Author*: Kai Ma (`qingj1314@163.com`)

## Compiled PDFs
- **English Version (13 pages, arXiv-ready two-column format)**: [Texelume_Technical_Report.pdf](Texelume_Technical_Report.pdf)
- **Chinese Translation (12 pages, 中文翻译版)**: [Texelume_Technical_Report_CN.pdf](Texelume_Technical_Report_CN.pdf)

## Source Files
- `main.tex`, `references.bib`, `main.bbl` — English LaTeX source (pdfLaTeX / XeLaTeX / Tectonic / Overleaf compatible)
- `main_cn.tex` — Chinese LaTeX source (XeLaTeX / Tectonic + `xeCJK`)
- `figures/` — All 9 vector PDF charts, pixel-level loss heatmaps, and visual comparison grids

## Rebuilding Locally
```bash
# English version (pdfLaTeX or Tectonic)
tectonic main.tex

# Chinese version (XeLaTeX or Tectonic)
tectonic main_cn.tex
```

## Citation
```bibtex
@misc{ma2026texelume,
  title        = {Texelume: A Multi-Tier Practical Image Restoration and Blind Super-Resolution Suite via Stabilized Post-Training and Weak-Edge Preservation},
  author       = {Ma, Kai},
  year         = {2026},
  howpublished = {\url{https://github.com/QingJ01/Texelume}}
}
```
