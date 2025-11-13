#!/usr/bin/env python
"""
Quick script to evaluate a single model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from rich.console import Console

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
        checkpoint=None,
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

    # Load checkpoint
    if Path(checkpoint_path).exists():
        console.print(f"[yellow]Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        console.print(f"[red]Warning: Checkpoint not found at {checkpoint_path}")

    return model.to(device)


def evaluate_model_on_attack(model, attack, test_loader, device, max_batches=None):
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


def evaluate_model_clean(model, test_loader, device):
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Model config path")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    parser.add_argument("--name", required=True, help="Model name for results")
    parser.add_argument("--attacks", nargs="+", default=["fgsm", "bim", "pgd"])
    parser.add_argument("--max-batches", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.print(f"[cyan]Using device: {device}")

    # Load model
    console.print(f"[bold green]Evaluating: {args.name}")
    model = load_model_from_config(args.config, args.checkpoint, device)

    # Load attack configs
    attack_configs = load_config("configs/attacks/attack_suite.yaml")["attacks"]

    # Create data loaders
    base_config = load_config(args.config)
    data_loaders = create_dataloaders(base_config["data"])
    test_loader = data_loaders["test"]

    # Evaluate clean accuracy
    console.print("[cyan]Evaluating clean accuracy...")
    clean_results = evaluate_model_clean(model, test_loader, device)

    # Evaluate against attacks
    attack_results = {}
    for attack_name in args.attacks:
        console.print(f"[cyan]Evaluating against {attack_name.upper()} attack...")
        attack_cfg = attack_configs.get(attack_name, {})
        attack = build_attack(attack_name, model, attack_cfg)
        if hasattr(attack, "set_device"):
            attack.set_device(device)

        results = evaluate_model_on_attack(
            model, attack, test_loader, device, args.max_batches
        )
        attack_results[attack_name] = results

    # Print results
    results = {"clean": clean_results, "attacks": attack_results}
    console.print(f"\n[bold green]Results for {args.name}:")
    console.print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
