#!/usr/bin/env python
"""
Visualization script for comprehensive evaluation results.
Generates comparison charts from the evaluation JSON file.
"""

import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)


def load_results(json_path: str) -> dict:
    """Load evaluation results from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def plot_comparison_bars(results: dict, save_dir: Path):
    """Generate bar chart comparing all models across all attacks."""
    # Extract data
    models = []
    clean_accs = []
    fgsm_accs = []
    bim_accs = []
    pgd_accs = []

    for model_name, model_results in results.items():
        models.append(model_name)
        clean_accs.append(model_results['clean']['accuracy'])
        fgsm_accs.append(model_results['attacks']['fgsm']['accuracy'])
        bim_accs.append(model_results['attacks']['bim']['accuracy'])
        pgd_accs.append(model_results['attacks']['pgd']['accuracy'])

    # Create figure
    fig, ax = plt.subplots(figsize=(16, 8))

    x = np.arange(len(models))
    width = 0.2

    bars1 = ax.bar(x - 1.5*width, clean_accs, width, label='Clean', color='#2ecc71', alpha=0.8)
    bars2 = ax.bar(x - 0.5*width, fgsm_accs, width, label='FGSM', color='#3498db', alpha=0.8)
    bars3 = ax.bar(x + 0.5*width, bim_accs, width, label='BIM', color='#f39c12', alpha=0.8)
    bars4 = ax.bar(x + 1.5*width, pgd_accs, width, label='PGD', color='#e74c3c', alpha=0.8)

    ax.set_ylabel('Accuracy', fontsize=14, fontweight='bold')
    ax.set_xlabel('Model', fontsize=14, fontweight='bold')
    ax.set_title('Model Robustness Comparison: Clean vs Adversarial Attacks', fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
    ax.legend(fontsize=12, loc='upper right')
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bars in [bars1, bars2, bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            if height > 0.05:  # Only show label if bar is visible
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}',
                       ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_dir / 'model_comparison_bars.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / 'model_comparison_bars.png'}")


def plot_robustness_heatmap(results: dict, save_dir: Path):
    """Generate heatmap showing accuracy drops."""
    models = []
    data = []

    for model_name, model_results in results.items():
        models.append(model_name)
        clean_acc = model_results['clean']['accuracy']

        row = [
            model_results['attacks']['fgsm']['accuracy'],
            model_results['attacks']['bim']['accuracy'],
            model_results['attacks']['pgd']['accuracy']
        ]
        data.append(row)

    data = np.array(data)

    fig, ax = plt.subplots(figsize=(10, 8))

    # Create heatmap
    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

    # Set ticks
    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels(['FGSM', 'BIM', 'PGD'], fontsize=12)
    ax.set_yticklabels(models, fontsize=10)

    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")

    # Add text annotations
    for i in range(len(models)):
        for j in range(3):
            text = ax.text(j, i, f'{data[i, j]:.3f}',
                          ha="center", va="center", color="black", fontsize=10, fontweight='bold')

    ax.set_title('Model Robustness Heatmap\n(Higher is Better)', fontsize=16, fontweight='bold', pad=20)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Accuracy', rotation=270, labelpad=20, fontsize=12)

    plt.tight_layout()
    plt.savefig(save_dir / 'robustness_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / 'robustness_heatmap.png'}")


def plot_accuracy_drop(results: dict, save_dir: Path):
    """Plot accuracy drop from clean to adversarial."""
    models = []
    fgsm_drops = []
    bim_drops = []
    pgd_drops = []

    for model_name, model_results in results.items():
        models.append(model_name)
        clean_acc = model_results['clean']['accuracy']

        if clean_acc > 0:
            fgsm_drops.append((clean_acc - model_results['attacks']['fgsm']['accuracy']) / clean_acc * 100)
            bim_drops.append((clean_acc - model_results['attacks']['bim']['accuracy']) / clean_acc * 100)
            pgd_drops.append((clean_acc - model_results['attacks']['pgd']['accuracy']) / clean_acc * 100)
        else:
            fgsm_drops.append(0)
            bim_drops.append(0)
            pgd_drops.append(0)

    fig, ax = plt.subplots(figsize=(16, 8))

    x = np.arange(len(models))
    width = 0.25

    bars1 = ax.bar(x - width, fgsm_drops, width, label='FGSM', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x, bim_drops, width, label='BIM', color='#f39c12', alpha=0.8)
    bars3 = ax.bar(x + width, pgd_drops, width, label='PGD', color='#e74c3c', alpha=0.8)

    ax.set_ylabel('Accuracy Drop (%)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Model', fontsize=14, fontweight='bold')
    ax.set_title('Robustness Analysis: Accuracy Drop Under Attacks\n(Lower is Better)', fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
    ax.legend(fontsize=12)
    ax.grid(axis='y', alpha=0.3)

    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 1:  # Only show if drop > 1%
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%',
                       ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_dir / 'accuracy_drop_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / 'accuracy_drop_analysis.png'}")


def plot_clean_vs_robust(results: dict, save_dir: Path):
    """Scatter plot: clean accuracy vs PGD robustness."""
    models = []
    clean_accs = []
    pgd_accs = []

    for model_name, model_results in results.items():
        models.append(model_name)
        clean_accs.append(model_results['clean']['accuracy'])
        pgd_accs.append(model_results['attacks']['pgd']['accuracy'])

    fig, ax = plt.subplots(figsize=(12, 10))

    # Create scatter plot
    scatter = ax.scatter(clean_accs, pgd_accs, s=300, c=range(len(models)),
                        cmap='viridis', alpha=0.7, edgecolors='black', linewidth=2)

    # Add model labels
    for i, model in enumerate(models):
        ax.annotate(model, (clean_accs[i], pgd_accs[i]),
                   textcoords="offset points", xytext=(10, 10),
                   ha='left', fontsize=9, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.3))

    # Add diagonal reference line (perfect robustness)
    max_val = max(max(clean_accs), max(pgd_accs))
    ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, linewidth=2, label='Perfect Robustness')

    ax.set_xlabel('Clean Accuracy', fontsize=14, fontweight='bold')
    ax.set_ylabel('PGD Adversarial Accuracy', fontsize=14, fontweight='bold')
    ax.set_title('Clean Accuracy vs Adversarial Robustness (PGD)\nIdeal: Points near diagonal line',
                fontsize=16, fontweight='bold', pad=20)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    plt.savefig(save_dir / 'clean_vs_robust_scatter.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir / 'clean_vs_robust_scatter.png'}")


def main():
    parser = argparse.ArgumentParser(description="Visualize evaluation results")
    parser.add_argument('--input', type=str, default='comprehensive_evaluation_results.json',
                       help='Path to evaluation results JSON')
    parser.add_argument('--output-dir', type=str, default='evaluation_visualizations',
                       help='Directory to save visualizations')
    args = parser.parse_args()

    # Load results
    print(f"Loading results from: {args.input}")
    results = load_results(args.input)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_comparison_bars(results, output_dir)
    plot_robustness_heatmap(results, output_dir)
    plot_accuracy_drop(results, output_dir)
    plot_clean_vs_robust(results, output_dir)

    print(f"\n✓ All visualizations saved to: {output_dir}")
    print(f"  - model_comparison_bars.png")
    print(f"  - robustness_heatmap.png")
    print(f"  - accuracy_drop_analysis.png")
    print(f"  - clean_vs_robust_scatter.png")


if __name__ == "__main__":
    main()
