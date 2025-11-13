#!/usr/bin/env python
"""
Comprehensive evaluation script to test all trained models against FGSM, BIM, and PGD attacks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from torch.utils.data import DataLoader

from src.attacks.factory import build_attack
from src.data.datamodule import create_dataloaders
from src.models.featup import build_featup
from src.models.vit_wrapper import EnhancedViTClassifier, ViTClassifier, ViTConfig
from src.models import SpatialEnhancedViTClassifier
from src.utils.config import load_config

console = Console()


def load_model_from_config(config_path: str, checkpoint_path: str, device: torch.device) -> nn.Module:
    """Load a model from its configuration and checkpoint."""
    config = load_config(config_path)
    model_cfg = config["model"]

    # Build the base ViT
    vit_config = ViTConfig(
        model_name=model_cfg["name"],
        num_classes=model_cfg["num_classes"],
        pretrained=model_cfg.get("pretrained", True),
        checkpoint=None,  # Don't load checkpoint in ViT constructor
        dropout=model_cfg.get("dropout", 0.0),
    )
    vit = ViTClassifier(vit_config)

    # Build FeatUp-enhanced model if needed
    featup_cfg = model_cfg.get("featup", {})
    if featup_cfg.get("enabled", False):
        featup = build_featup(vit.feature_dim, featup_cfg)
        freeze_vit = featup_cfg.get("freeze_vit", True)
        use_spatial = featup_cfg.get("spatial", False)

        if use_spatial:
            model = SpatialEnhancedViTClassifier(
                vit=vit,
                featup_module=featup,
                num_classes=vit_config.num_classes,
                freeze_vit=freeze_vit,
            )
        else:
            model = EnhancedViTClassifier(
                vit=vit,
                featup_module=featup,
                num_classes=vit_config.num_classes,
                freeze_vit=freeze_vit,
            )
    else:
        model = vit

    # Load checkpoint if it exists
    if Path(checkpoint_path).exists():
        console.print(f"[yellow]Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        console.print(f"[red]Warning: Checkpoint not found at {checkpoint_path}, using untrained model")

    return model.to(device)


def evaluate_model_on_attack(
    model: nn.Module,
    attack,
    test_loader: DataLoader,
    device: torch.device,
    max_batches: int = None,
) -> Dict[str, float]:
    """Evaluate a model against a specific attack."""
    model.eval()
    correct = 0
    total = 0
    batches_processed = 0

    for images, targets in test_loader:
        if max_batches and batches_processed >= max_batches:
            break

        images = images.to(device)
        targets = targets.to(device)

        # Generate adversarial examples
        adv_images = attack(images, targets)

        # Evaluate on adversarial examples
        with torch.no_grad():
            outputs = model(adv_images)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

        batches_processed += 1

    accuracy = correct / total if total > 0 else 0.0
    return {"accuracy": accuracy, "samples": total}


def evaluate_model_clean(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate a model on clean (non-adversarial) data."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

    accuracy = correct / total if total > 0 else 0.0
    return {"accuracy": accuracy, "samples": total}


def main():
    parser = argparse.ArgumentParser(description="Evaluate all trained models against adversarial attacks.")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory containing trained models")
    parser.add_argument("--attacks", nargs="+", default=["fgsm", "bim", "pgd"], help="Attacks to evaluate")
    parser.add_argument("--max-batches", type=int, default=None, help="Max batches to evaluate per attack")
    parser.add_argument("--output", type=str, default="evaluation_results.json", help="Output JSON file")
    args = parser.parse_args()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.print(f"[cyan]Using device: {device}")

    # Define models to evaluate
    models_to_evaluate = [
        {
            "name": "ViT Baseline",
            "config": "configs/experiments/vit_baseline_imagenette.yaml",
            "checkpoint": "results/vit_baseline_imagenette/checkpoints/final_model.pt",
        },
        {
            "name": "ViT + FeatUp (Clean)",
            "config": "configs/experiments/vit_featup_imagenette.yaml",
            "checkpoint": "results/vit_featup_imagenette/checkpoints/final_model.pt",
        },
        {
            "name": "ViT Adversarial Training",
            "config": "configs/experiments/vit_advtrain_imagenette.yaml",
            "checkpoint": "results/vit_advtrain_imagenette/checkpoints/final_model.pt",
        },
        {
            "name": "FeatUp Adv (Pretrained ViT)",
            "config": "configs/experiments/vit_featup_advtrain_imagenette.yaml",
            "checkpoint": "results/vit_featup_advtrain_imagenette/checkpoints/final_model.pt",
        },
        {
            "name": "FeatUp Adv (Finetuned ViT)",
            "config": "configs/experiments/vit_finetuned_featup_advtrain_imagenette.yaml",
            "checkpoint": "results/vit_finetuned_featup_advtrain_imagenette/checkpoints/final_model.pt",
        },
    ]

    # Load attack configurations
    attack_config_path = "configs/attacks/attack_suite.yaml"
    attack_configs = load_config(attack_config_path)["attacks"]

    # Create data loaders (using config from first model)
    base_config = load_config(models_to_evaluate[0]["config"])
    data_loaders = create_dataloaders(base_config["data"])
    test_loader = data_loaders["test"]

    # Results storage
    all_results = {}

    # Evaluate each model
    for model_info in models_to_evaluate:
        model_name = model_info["name"]
        console.print(f"\n[bold green]{'='*60}")
        console.print(f"[bold green]Evaluating: {model_name}")
        console.print(f"[bold green]{'='*60}")

        # Load model
        try:
            model = load_model_from_config(
                model_info["config"],
                model_info["checkpoint"],
                device
            )
        except Exception as e:
            console.print(f"[red]Failed to load model {model_name}: {e}")
            continue

        # Evaluate clean accuracy
        console.print("[cyan]Evaluating clean accuracy...")
        clean_results = evaluate_model_clean(model, test_loader, device)

        # Evaluate against attacks
        attack_results = {}
        for attack_name in args.attacks:
            console.print(f"[cyan]Evaluating against {attack_name.upper()} attack...")

            # Build attack
            attack_cfg = attack_configs.get(attack_name, {})
            attack = build_attack(attack_name, model, attack_cfg)
            if hasattr(attack, "set_device"):
                attack.set_device(device)

            # Evaluate
            results = evaluate_model_on_attack(
                model, attack, test_loader, device, args.max_batches
            )
            attack_results[attack_name] = results

        # Store results
        all_results[model_name] = {
            "clean": clean_results,
            "attacks": attack_results,
        }

    # Print summary table
    console.print("\n[bold green]{'='*80}")
    console.print("[bold green]EVALUATION SUMMARY")
    console.print("[bold green]{'='*80}\n")

    table = Table(title="Model Robustness Comparison")
    table.add_column("Model", style="cyan")
    table.add_column("Clean Acc", justify="right", style="green")
    for attack_name in args.attacks:
        table.add_column(f"{attack_name.upper()} Acc", justify="right", style="yellow")

    for model_name, results in all_results.items():
        row = [
            model_name,
            f"{results['clean']['accuracy']:.4f}",
        ]
        for attack_name in args.attacks:
            acc = results["attacks"][attack_name]["accuracy"]
            row.append(f"{acc:.4f}")
        table.add_row(*row)

    console.print(table)

    # Save results to JSON
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    console.print(f"\n[green]Results saved to {output_path}")


if __name__ == "__main__":
    main()
