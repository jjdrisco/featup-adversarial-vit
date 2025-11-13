# NeurIPS 2024 Paper: Enhancing Adversarial Robustness of Vision Transformers through Feature Upsampling

This directory contains the complete NeurIPS-style research paper for the DSC 291 project.

## Structure

```
Paper/
├── main.tex                    # Main LaTeX document
├── neurips_2024.sty           # NeurIPS style file
├── references.bib             # Bibliography with seminal papers
├── figures/                   # All generated figures
│   ├── comprehensive_robustness.pdf
│   ├── accuracy_robustness_tradeoff.pdf
│   ├── attack_comparison_radar.pdf
│   ├── performance_heatmap.pdf
│   ├── cross_norm_generalization.pdf
│   └── architecture_diagram.pdf
├── generate_figures.py        # Script to regenerate all figures
├── compile.sh                 # Compilation script
└── README.md                  # This file
```

## Compilation

To compile the paper:

```bash
chmod +x compile.sh
./compile.sh
```

Or manually:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Paper Content

The paper includes:

1. **Abstract**: Summary of the two-stage training approach and key results
2. **Introduction**: Problem motivation and contributions
3. **Related Work**: Adversarial attacks, ViT robustness, and feature enhancement
4. **Methodology**: Model architecture, training strategies, and evaluation setup
5. **Results**: Comprehensive evaluation across 5 model configurations and 4 attack types
6. **Discussion**: Analysis of why FeatUp enhances robustness, limitations, and future work
7. **Conclusion**: Summary of findings and practical implications

## Key Results

| Model | Clean | FGSM | BIM | PGD | C&W |
|-------|-------|------|-----|-----|-----|
| ViT Baseline | 98.26% | 12.63% | 0.49% | 0.00% | 23.13% |
| ViT + FeatUp (Clean) | 99.02% | 8.30% | 0.24% | 0.00% | 4.53% |
| ViT Adversarial Training | 91.10% | 87.45% | 79.64% | 25.37% | 70.54% |
| FeatUp Adv (Frozen ViT) | 97.90% | 96.83% | 92.44% | 49.02% | 86.34% |
| **Clean-then-Adv FeatUp** | **98.78%** | **97.66%** | **89.69%** | **39.14%** | **82.03%** |

## Figures

All figures are publication-ready at 300 DPI:

1. **comprehensive_robustness.pdf**: Bar chart comparing all models across attacks
2. **accuracy_robustness_tradeoff.pdf**: Scatter plot showing clean vs. robust accuracy
3. **attack_comparison_radar.pdf**: Radar chart for multi-attack comparison
4. **performance_heatmap.pdf**: Heatmap of all models and metrics
5. **cross_norm_generalization.pdf**: L∞ to L₂ generalization analysis
6. **architecture_diagram.pdf**: Two-stage training architecture diagram

## Regenerating Figures

To regenerate all figures:

```bash
python generate_figures.py
```

This will create all figures in the `figures/` directory.

## References

All key references are in `references.bib`:

- Dosovitskiy et al. (2021) - Vision Transformers
- Goodfellow et al. (2015) - FGSM
- Madry et al. (2018) - Adversarial training
- Carlini & Wagner (2017) - C&W attack
- Fu et al. (2024) - FeatUp
- Plus 12 additional seminal papers in adversarial robustness

## Page Count

The paper is designed to fit within 9 pages (NeurIPS limit), currently ~7-8 pages with all figures.

## License

This paper is for academic purposes as part of DSC 291 coursework.
