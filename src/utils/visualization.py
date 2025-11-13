from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.utils as vutils
from matplotlib.figure import Figure


def save_adversarial_examples(
    clean_images: torch.Tensor,
    adv_images: torch.Tensor,
    labels: torch.Tensor,
    predictions: torch.Tensor,
    adv_predictions: torch.Tensor,
    save_dir: Path,
    attack_name: str,
    num_samples: int = 8,
    class_names: Optional[List[str]] = None,
) -> None:
    """
    Save side-by-side comparison of clean and adversarial images.

    Args:
        clean_images: Original clean images [B, C, H, W]
        adv_images: Adversarial images [B, C, H, W]
        labels: True labels [B]
        predictions: Predictions on clean images [B]
        adv_predictions: Predictions on adversarial images [B]
        save_dir: Directory to save results
        attack_name: Name of the attack
        num_samples: Number of samples to visualize
        class_names: Optional list of class names
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    batch_size = min(num_samples, clean_images.size(0))

    # Unnormalize images (assuming ImageNet normalization)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(clean_images.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(clean_images.device)

    clean_unnorm = clean_images[:batch_size] * std + mean
    adv_unnorm = adv_images[:batch_size] * std + mean

    # Compute perturbation (amplified for visualization)
    perturbation = (adv_unnorm - clean_unnorm).abs()
    perturbation = perturbation / perturbation.max() * 3  # Amplify for visibility

    # Create figure
    fig, axes = plt.subplots(batch_size, 4, figsize=(16, 4 * batch_size))
    if batch_size == 1:
        axes = axes[np.newaxis, :]

    for i in range(batch_size):
        # Clean image
        axes[i, 0].imshow(clean_unnorm[i].cpu().permute(1, 2, 0).clamp(0, 1))
        axes[i, 0].set_title(
            f"Clean\nTrue: {labels[i].item()}" + (f" ({class_names[labels[i]]})" if class_names else ""),
            fontsize=10,
        )
        axes[i, 0].axis("off")

        # Adversarial image
        axes[i, 1].imshow(adv_unnorm[i].cpu().permute(1, 2, 0).clamp(0, 1))
        success = "✓" if adv_predictions[i] != labels[i] else "✗"
        axes[i, 1].set_title(
            f"Adversarial {success}\nPred: {adv_predictions[i].item()}"
            + (f" ({class_names[adv_predictions[i]]})" if class_names else ""),
            fontsize=10,
        )
        axes[i, 1].axis("off")

        # Perturbation
        axes[i, 2].imshow(perturbation[i].cpu().permute(1, 2, 0).clamp(0, 1))
        axes[i, 2].set_title("Perturbation\n(amplified)", fontsize=10)
        axes[i, 2].axis("off")

        # Difference heatmap
        diff = (adv_unnorm[i] - clean_unnorm[i]).abs().mean(dim=0).cpu()
        im = axes[i, 3].imshow(diff, cmap="hot")
        axes[i, 3].set_title("Difference\nHeatmap", fontsize=10)
        axes[i, 3].axis("off")
        plt.colorbar(im, ax=axes[i, 3], fraction=0.046)

    plt.tight_layout()
    plt.savefig(save_dir / f"{attack_name}_examples.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_attack_results(
    results: Dict[str, Dict[str, float]],
    save_dir: Path,
    title: str = "Attack Performance",
) -> Figure:
    """
    Create bar charts comparing attack results.

    Args:
        results: Dictionary mapping attack names to metrics
        save_dir: Directory to save plots
        title: Plot title

    Returns:
        Matplotlib figure
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    # Extract clean accuracy and attack accuracies
    clean_acc = results.get("clean", {}).get("acc", 0.0)
    attack_names = []
    attack_accs = []

    for key, metrics in results.items():
        if key.startswith("attack_"):
            attack_name = key.replace("attack_", "").upper()
            attack_names.append(attack_name)
            attack_accs.append(metrics.get("acc", 0.0))

    if not attack_names:
        return None

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Accuracy comparison
    x = np.arange(len(attack_names) + 1)
    accuracies = [clean_acc] + attack_accs
    labels = ["Clean"] + attack_names
    colors = ["green"] + ["red"] * len(attack_names)

    bars = ax1.bar(x, accuracies, color=colors, alpha=0.7, edgecolor="black")
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.set_xlabel("Evaluation Type", fontsize=12)
    ax1.set_title(f"{title} - Accuracy Comparison", fontsize=14, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right")
    ax1.set_ylim(0, 1.0)
    ax1.grid(axis="y", alpha=0.3)

    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{acc:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    # Plot 2: Robustness (accuracy drop)
    if clean_acc > 0:
        acc_drops = [(clean_acc - acc) / clean_acc * 100 for acc in attack_accs]
        bars2 = ax2.bar(attack_names, acc_drops, color="orange", alpha=0.7, edgecolor="black")
        ax2.set_ylabel("Accuracy Drop (%)", fontsize=12)
        ax2.set_xlabel("Attack Type", fontsize=12)
        ax2.set_title(f"{title} - Robustness Analysis", fontsize=14, fontweight="bold")
        ax2.set_xticklabels(attack_names, rotation=45, ha="right")
        ax2.grid(axis="y", alpha=0.3)

        # Add value labels
        for bar, drop in zip(bars2, acc_drops):
            height = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{drop:.1f}%",
                ha="center",
                va="bottom",
                fontsize=10,
            )

    plt.tight_layout()
    plt.savefig(save_dir / "attack_comparison.png", dpi=150, bbox_inches="tight")
    return fig


def save_results_summary(
    results: Dict[str, Dict[str, float]],
    save_dir: Path,
    config: Dict,
) -> None:
    """
    Save a text summary of results.

    Args:
        results: Dictionary mapping evaluation types to metrics
        save_dir: Directory to save summary
        config: Experiment configuration
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    summary_path = save_dir / "results_summary.txt"

    with open(summary_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("ADVERSARIAL ROBUSTNESS EVALUATION SUMMARY\n")
        f.write("=" * 60 + "\n\n")

        # Model info
        f.write(f"Model: {config['model']['name']}\n")
        f.write(f"Dataset: {config['data']['dataset']}\n")
        featup_enabled = config['model'].get('featup', {}).get('enabled', False)
        f.write(f"FeatUP Enabled: {featup_enabled}\n")
        if featup_enabled:
            checkpoint = config['model']['featup'].get('checkpoint', 'None')
            f.write(f"FeatUP Checkpoint: {checkpoint}\n")
        f.write(f"Seed: {config.get('seed', 'N/A')}\n\n")

        # Clean accuracy
        clean_acc = results.get("clean", {}).get("acc", 0.0)
        f.write(f"Clean Accuracy: {clean_acc:.4f} ({clean_acc * 100:.2f}%)\n\n")

        # Attack results
        f.write("-" * 60 + "\n")
        f.write("ATTACK RESULTS:\n")
        f.write("-" * 60 + "\n")

        for key in sorted(results.keys()):
            if key.startswith("attack_"):
                attack_name = key.replace("attack_", "").upper()
                acc = results[key].get("acc", 0.0)
                drop = (clean_acc - acc) / clean_acc * 100 if clean_acc > 0 else 0
                f.write(f"\n{attack_name}:\n")
                f.write(f"  Robust Accuracy: {acc:.4f} ({acc * 100:.2f}%)\n")
                f.write(f"  Accuracy Drop: {drop:.2f}%\n")

        f.write("\n" + "=" * 60 + "\n")
