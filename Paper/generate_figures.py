#!/usr/bin/env python3
"""Generate figures for NeurIPS paper."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Set publication-quality style
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'figure.figsize': (6, 4),
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
})

# Results data from comprehensive evaluation
RESULTS = {
    "ViT Baseline": {
        "Clean": 98.26,
        "FGSM": 12.63,
        "BIM": 0.49,
        "PGD": 0.00,
        "C&W": 23.13
    },
    "ViT + FeatUp\n(Clean)": {
        "Clean": 99.02,
        "FGSM": 8.30,
        "BIM": 0.24,
        "PGD": 0.00,
        "C&W": 4.53
    },
    "ViT Adversarial\nTraining": {
        "Clean": 91.10,
        "FGSM": 87.45,
        "BIM": 79.64,
        "PGD": 25.37,
        "C&W": 70.54
    },
    "FeatUp Adv\n(Frozen ViT)": {
        "Clean": 97.90,
        "FGSM": 96.83,
        "BIM": 92.44,
        "PGD": 49.02,
        "C&W": 86.34
    },
    "Clean-then-Adv\nFeatUp": {
        "Clean": 98.78,
        "FGSM": 97.66,
        "BIM": 89.69,
        "PGD": 39.14,
        "C&W": 82.03
    }
}

OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(exist_ok=True)


def plot_comprehensive_bar_chart():
    """Create comprehensive bar chart comparing all models and attacks."""
    models = list(RESULTS.keys())
    attacks = ["FGSM", "BIM", "PGD", "C&W"]

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(models))
    width = 0.18
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    for i, attack in enumerate(attacks):
        values = [RESULTS[model][attack] for model in models]
        offset = (i - len(attacks)/2 + 0.5) * width
        ax.bar(x + offset, values, width, label=attack, color=colors[i], alpha=0.9)

    ax.set_xlabel('Model Configuration', fontweight='bold')
    ax.set_ylabel('Robust Accuracy (%)', fontweight='bold')
    ax.set_title('Adversarial Robustness Across Attacks and Training Strategies', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha='right')
    ax.legend(title='Attack Type', loc='upper left', framealpha=0.9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "comprehensive_robustness.pdf")
    plt.savefig(OUTPUT_DIR / "comprehensive_robustness.png")
    print(f"Saved: {OUTPUT_DIR / 'comprehensive_robustness.pdf'}")
    plt.close()


def plot_accuracy_robustness_tradeoff():
    """Plot clean accuracy vs average robust accuracy trade-off."""
    fig, ax = plt.subplots(figsize=(7, 5))

    models = list(RESULTS.keys())
    clean_acc = [RESULTS[m]["Clean"] for m in models]

    # Calculate average robust accuracy across all attacks
    avg_robust = []
    for model in models:
        attacks = ["FGSM", "BIM", "PGD", "C&W"]
        avg = np.mean([RESULTS[model][attack] for attack in attacks])
        avg_robust.append(avg)

    colors = ['#e74c3c', '#3498db', '#f39c12', '#2ecc71', '#9b59b6']
    markers = ['o', 's', '^', 'D', 'v']

    for i, model in enumerate(models):
        ax.scatter(clean_acc[i], avg_robust[i], s=150, c=colors[i],
                  marker=markers[i], label=model, alpha=0.8, edgecolors='black', linewidths=1.5)

    ax.set_xlabel('Clean Accuracy (%)', fontweight='bold')
    ax.set_ylabel('Average Robust Accuracy (%)', fontweight='bold')
    ax.set_title('Accuracy-Robustness Trade-off', fontweight='bold')
    ax.legend(loc='lower left', framealpha=0.9, fontsize=8)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_xlim(89, 100)
    ax.set_ylim(0, 75)

    # Add diagonal reference line
    diag_x = np.linspace(89, 100, 100)
    ax.plot(diag_x, diag_x * 0.7, 'k--', alpha=0.3, linewidth=1, label='_nolegend_')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy_robustness_tradeoff.pdf")
    plt.savefig(OUTPUT_DIR / "accuracy_robustness_tradeoff.png")
    print(f"Saved: {OUTPUT_DIR / 'accuracy_robustness_tradeoff.pdf'}")
    plt.close()


def plot_attack_type_comparison():
    """Create radar chart comparing different training strategies across attacks."""
    from math import pi

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))

    categories = ['FGSM', 'BIM', 'PGD', 'C&W', 'Clean']
    N = len(categories)

    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20', '40', '60', '80', '100'], size=8)
    ax.grid(True, alpha=0.3)

    # Plot selected models
    selected_models = [
        "ViT Baseline",
        "ViT Adversarial\nTraining",
        "FeatUp Adv\n(Frozen ViT)",
        "Clean-then-Adv\nFeatUp"
    ]
    colors = ['#e74c3c', '#f39c12', '#2ecc71', '#9b59b6']

    for model, color in zip(selected_models, colors):
        values = [RESULTS[model][cat] for cat in categories]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=model, color=color, markersize=6)
        ax.fill(angles, values, alpha=0.15, color=color)

    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), framealpha=0.9, fontsize=9)
    ax.set_title('Multi-Attack Robustness Comparison', size=12, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "attack_comparison_radar.pdf")
    plt.savefig(OUTPUT_DIR / "attack_comparison_radar.png")
    print(f"Saved: {OUTPUT_DIR / 'attack_comparison_radar.pdf'}")
    plt.close()


def plot_training_strategy_heatmap():
    """Create heatmap showing performance across models and metrics."""
    fig, ax = plt.subplots(figsize=(8, 6))

    models = [
        "ViT Baseline",
        "ViT + FeatUp\n(Clean)",
        "ViT Adversarial\nTraining",
        "FeatUp Adv\n(Frozen ViT)",
        "Clean-then-Adv\nFeatUp"
    ]

    metrics = ["Clean", "FGSM", "BIM", "PGD", "C&W"]

    data = np.array([[RESULTS[model][metric] for metric in metrics] for model in models])

    sns.heatmap(data, annot=True, fmt='.1f', cmap='RdYlGn', vmin=0, vmax=100,
                xticklabels=metrics, yticklabels=models, cbar_kws={'label': 'Accuracy (%)'},
                linewidths=0.5, linecolor='gray', ax=ax)

    ax.set_title('Performance Heatmap: All Models and Attacks', fontweight='bold', pad=15)
    ax.set_xlabel('Attack Type', fontweight='bold')
    ax.set_ylabel('Model Configuration', fontweight='bold')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "performance_heatmap.pdf")
    plt.savefig(OUTPUT_DIR / "performance_heatmap.png")
    print(f"Saved: {OUTPUT_DIR / 'performance_heatmap.pdf'}")
    plt.close()


def plot_cross_norm_generalization():
    """Visualize L_inf trained models' performance on L2 (C&W) attack."""
    fig, ax = plt.subplots(figsize=(7, 5))

    models = list(RESULTS.keys())
    linf_attacks = ["FGSM", "BIM", "PGD"]

    x = np.arange(len(models))
    width = 0.22

    # Plot L_inf attacks
    colors_linf = ['#3498db', '#e74c3c', '#f39c12']
    for i, attack in enumerate(linf_attacks):
        values = [RESULTS[model][attack] for model in models]
        offset = (i - len(linf_attacks)/2 + 0.5) * width
        ax.bar(x + offset, values, width, label=f'{attack} (L∞)',
               color=colors_linf[i], alpha=0.8)

    # Plot C&W (L2) with different pattern
    cw_values = [RESULTS[model]["C&W"] for model in models]
    offset = (len(linf_attacks) - len(linf_attacks)/2 + 0.5) * width
    ax.bar(x + offset, cw_values, width, label='C&W (L₂)',
           color='#2ecc71', alpha=0.8, hatch='//')

    ax.set_xlabel('Model Configuration', fontweight='bold')
    ax.set_ylabel('Robust Accuracy (%)', fontweight='bold')
    ax.set_title('Cross-Norm Generalization: L∞ Training → L₂ Robustness', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha='right')
    ax.legend(loc='upper left', framealpha=0.9, ncol=2, fontsize=8)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cross_norm_generalization.pdf")
    plt.savefig(OUTPUT_DIR / "cross_norm_generalization.png")
    print(f"Saved: {OUTPUT_DIR / 'cross_norm_generalization.pdf'}")
    plt.close()


def create_architecture_diagram():
    """Create a simplified architecture diagram using matplotlib."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')

    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    # Colors
    color_input = '#ecf0f1'
    color_vit = '#3498db'
    color_featup = '#e74c3c'
    color_classifier = '#2ecc71'

    # Component positions (x, y, width, height)
    components = {
        'input': (0.5, 0.5, 1.5, 0.8, color_input, 'Input Image\n224×224×3'),
        'vit': (3, 0.3, 2, 1.2, color_vit, 'Vision Transformer\n(ViT-Base/16)\n768-dim features'),
        'featup': (6, 0.3, 2, 1.2, color_featup, 'FeatUp Module\nMLP (768→3072→768)\n+ Residual'),
        'classifier': (9, 0.5, 1.5, 0.8, color_classifier, 'Classifier\nLinear(768→10)'),
        'output': (11.5, 0.5, 1.5, 0.8, color_input, 'Predictions\n(10 classes)')
    }

    for key, (x, y, w, h, color, label) in components.items():
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                            edgecolor='black', facecolor=color, linewidth=2)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, label, ha='center', va='center',
               fontsize=10, fontweight='bold')

    # Arrows
    arrows = [
        (2, 0.9, 3, 0.9),      # Input → ViT
        (5, 0.9, 6, 0.9),      # ViT → FeatUp
        (8, 0.9, 9, 0.9),      # FeatUp → Classifier
        (10.5, 0.9, 11.5, 0.9) # Classifier → Output
    ]

    for x1, y1, x2, y2 in arrows:
        arrow = FancyArrowPatch((x1, y1), (x2, y2),
                               arrowstyle='->', mutation_scale=30,
                               linewidth=2.5, color='black')
        ax.add_patch(arrow)

    # Training annotations
    ax.text(4, 2.2, 'Stage 1: Clean Training (10 epochs)', fontsize=11,
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
           ha='center', fontweight='bold')
    ax.text(4, -0.5, 'Stage 2: Adversarial Fine-tuning (5 epochs)\nFreeze ViT, Train FeatUp only',
           fontsize=11, bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5),
           ha='center', fontweight='bold')

    # Legend for training stages
    ax.text(10, 2.2, 'Trainable', fontsize=10,
           bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    ax.text(10, 1.8, 'Frozen', fontsize=10,
           bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))

    ax.set_xlim(0, 13.5)
    ax.set_ylim(-1, 2.8)
    ax.set_title('Two-Stage Training Architecture: Clean-then-Adversarial FeatUp',
                fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "architecture_diagram.pdf")
    plt.savefig(OUTPUT_DIR / "architecture_diagram.png")
    print(f"Saved: {OUTPUT_DIR / 'architecture_diagram.pdf'}")
    plt.close()


def main():
    """Generate all figures for the paper."""
    print("Generating figures for NeurIPS paper...")

    plot_comprehensive_bar_chart()
    plot_accuracy_robustness_tradeoff()
    plot_attack_type_comparison()
    plot_training_strategy_heatmap()
    plot_cross_norm_generalization()
    create_architecture_diagram()

    print(f"\nAll figures saved to {OUTPUT_DIR}/")
    print("\nGenerated figures:")
    for fig_file in sorted(OUTPUT_DIR.glob("*.pdf")):
        print(f"  - {fig_file.name}")


if __name__ == '__main__':
    main()
