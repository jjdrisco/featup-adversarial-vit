from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from rich.console import Console
from rich.table import Table
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.attacks.factory import build_attack
from src.data.datamodule import create_dataloaders
from src.models.featup import build_featup
from src.models.vit_wrapper import EnhancedViTClassifier, ViTClassifier, ViTConfig
from src.utils.visualization import (
    plot_attack_results,
    save_adversarial_examples,
    save_results_summary,
)


console = Console()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class OptimizerConfig:
    name: str
    lr: float
    weight_decay: float = 0.0
    betas: Optional[Tuple[float, float]] = None
    momentum: Optional[float] = None


class ExperimentRunner:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        set_seed(config.get("seed", 42))
        # Device selection: config override > CUDA > MPS > CPU
        device_override = config.get("device")
        if device_override:
            self.device = torch.device(device_override)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.loaders = create_dataloaders(config["data"])
        self.model = self._build_model().to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.results = {}

        # Setup results directory
        from pathlib import Path
        self.results_dir = Path(config.get("results_dir", "results"))
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def _build_model(self) -> nn.Module:
        model_cfg = self.config["model"]
        checkpoint_path = model_cfg.get("checkpoint")
        featup_cfg = model_cfg.get("featup", {})

        # For FeatUp models, don't load checkpoint in ViTClassifier - load full model later
        vit_checkpoint = None if featup_cfg.get("enabled", False) else checkpoint_path

        vit_config = ViTConfig(
            model_name=model_cfg["name"],
            num_classes=model_cfg["num_classes"],
            pretrained=model_cfg.get("pretrained", True),
            checkpoint=vit_checkpoint,
            dropout=model_cfg.get("dropout", 0.0),
        )
        vit = ViTClassifier(vit_config)

        if featup_cfg.get("enabled", False):
            from src.models import SpatialEnhancedViTClassifier

            featup = build_featup(vit.feature_dim, featup_cfg)
            freeze_vit = featup_cfg.get("freeze_vit", True)
            use_spatial = featup_cfg.get("spatial", False)

            if use_spatial:
                enhanced_model = SpatialEnhancedViTClassifier(
                    vit=vit,
                    featup_module=featup,
                    num_classes=vit_config.num_classes,
                    freeze_vit=freeze_vit,
                )
            else:
                enhanced_model = EnhancedViTClassifier(
                    vit=vit,
                    featup_module=featup,
                    num_classes=vit_config.num_classes,
                    freeze_vit=freeze_vit,
                )

            # Load full EnhancedViTClassifier checkpoint if provided
            if checkpoint_path:
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                else:
                    state_dict = checkpoint

                # Load the state dict into the enhanced model
                missing, unexpected = enhanced_model.load_state_dict(state_dict, strict=False)
                if missing or unexpected:
                    console.print(f"[yellow]Loading checkpoint - Missing: {len(missing)}, Unexpected: {len(unexpected)}")

            return enhanced_model
        return vit

    def _build_optimizer(self) -> optim.Optimizer:
        train_cfg = self.config["train"]
        optim_cfg = train_cfg.get("optimizer", {})
        name = optim_cfg.get("name", "adamw").lower()
        lr = optim_cfg.get("lr", 5e-4)
        weight_decay = optim_cfg.get("weight_decay", 0.0)

        params = [p for p in self.model.parameters() if p.requires_grad]

        if name == "adamw":
            betas = optim_cfg.get("betas", (0.9, 0.999))
            return optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)
        if name == "sgd":
            momentum = optim_cfg.get("momentum", 0.9)
            return optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
        raise ValueError(f"Unsupported optimizer: {name}")

    def _build_scheduler(self, optimizer: optim.Optimizer):
        sched_cfg = self.config["train"].get("scheduler")
        if not sched_cfg:
            return None
        name = sched_cfg.get("name", "cosine").lower()

        if name == "cosine":
            t_max = sched_cfg.get("t_max", self.config["train"].get("epochs", 1))
            eta_min = sched_cfg.get("eta_min", 0.0)
            return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)
        if name == "step":
            step_size = sched_cfg.get("step_size", 30)
            gamma = sched_cfg.get("gamma", 0.1)
            return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        raise ValueError(f"Unsupported scheduler: {name}")

    def _generate_adversarial_batch(self, images, targets, adv_cfg):
        """Generate adversarial examples for a batch using PGD."""
        from src.attacks.factory import build_attack

        # Build PGD attack for adversarial training
        attack_config = {
            "eps": adv_cfg.get("eps", 8/255),
            "alpha": adv_cfg.get("alpha", 2/255),
            "steps": adv_cfg.get("steps", 7),
            "random_start": adv_cfg.get("random_start", True)
        }

        # Temporarily set model to eval for attack generation
        self.model.eval()
        attack = build_attack("pgd", self.model, attack_config)
        adv_images = attack(images, targets)
        self.model.train()

        return adv_images

    def train(self):
        train_cfg = self.config.get("train", {})
        if not train_cfg.get("enabled", True):
            console.print("[bold yellow]Training disabled by config.")
            return

        epochs = train_cfg.get("epochs", 10)
        # Enable AMP for CUDA
        use_amp = train_cfg.get("amp", True) and self.device.type == "cuda"
        device_type = "cuda" if self.device.type == "cuda" else "cpu"
        scaler = torch.amp.GradScaler(device_type, enabled=use_amp)
        optimizer = self._build_optimizer()
        scheduler = self._build_scheduler(optimizer)

        # Adversarial training configuration
        adv_train_cfg = train_cfg.get("adversarial", {})
        use_adv_training = adv_train_cfg.get("enabled", False)
        adv_ratio = adv_train_cfg.get("ratio", 0.5)  # Ratio of adversarial examples (0.5 = 50% adv, 50% clean)

        if use_adv_training:
            console.print(f"[bold cyan]Adversarial training enabled: {adv_ratio*100:.0f}% adversarial examples")

        self.model.train()
        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            correct = 0
            total = 0

            progress = tqdm(self.loaders["train"], desc=f"Epoch {epoch}/{epochs}", leave=False)
            for images, targets in progress:
                images, targets = images.to(self.device), targets.to(self.device)
                optimizer.zero_grad()

                if use_adv_training:
                    # Generate adversarial examples
                    with torch.enable_grad():
                        adv_images = self._generate_adversarial_batch(images, targets, adv_train_cfg)

                    # Mix clean and adversarial based on ratio
                    batch_size = images.size(0)
                    num_adv = int(batch_size * adv_ratio)

                    if num_adv == batch_size:
                        # Train only on adversarial
                        train_images = adv_images
                    elif num_adv == 0:
                        # Train only on clean
                        train_images = images
                    else:
                        # Mix clean and adversarial
                        train_images = torch.cat([images[:batch_size-num_adv], adv_images[batch_size-num_adv:]], dim=0)
                        targets = torch.cat([targets[:batch_size-num_adv], targets[batch_size-num_adv:]], dim=0)
                else:
                    train_images = images

                with torch.amp.autocast(device_type, enabled=scaler.is_enabled()):
                    outputs = self.model(train_images)
                    loss = self.criterion(outputs, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                epoch_loss += loss.item() * train_images.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)

                progress.set_postfix(loss=loss.item(), acc=correct / total if total else 0.0)

            if scheduler:
                scheduler.step()

            avg_loss = epoch_loss / total if total else math.nan
            acc = correct / total if total else math.nan
            console.print(f"[green]Epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}")

        # Save final checkpoint
        self._save_checkpoint()

    def _save_checkpoint(self):
        """Save model checkpoint to disk."""
        checkpoint_dir = self.results_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / "final_model.pt"

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "config": self.config,
        }
        torch.save(checkpoint, checkpoint_path)
        console.print(f"[green]Checkpoint saved to: {checkpoint_path}")

    def _evaluate_loader(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        correct = 0
        total = 0
        loss_sum = 0.0
        with torch.no_grad():
            for images, targets in loader:
                images, targets = images.to(self.device), targets.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)
                loss_sum += loss.item() * images.size(0)
        return {
            "loss": loss_sum / total if total else math.nan,
            "acc": correct / total if total else math.nan,
        }

    def evaluate_clean(self):
        metrics = self._evaluate_loader(self.loaders["test"])
        self.results["clean"] = metrics
        console.print(f"[bold cyan]Clean accuracy: {metrics['acc']:.4f}, loss: {metrics['loss']:.4f}")

    def evaluate_attacks(self):
        attack_cfg = self.config.get("attacks", {})
        eval_cfg = self.config.get("eval", {})
        attacks_to_run = eval_cfg.get("attacks_to_run", list(attack_cfg.keys()))
        limit_batches = eval_cfg.get("max_batches", None)
        save_examples = eval_cfg.get("save_examples", True)
        num_examples = eval_cfg.get("num_examples", 8)
        self.model.eval()

        table = Table(title="Adversarial Evaluation")
        table.add_column("Attack")
        table.add_column("Accuracy", justify="right")

        for attack_name in attacks_to_run:
            cfg = attack_cfg.get(attack_name, {})
            attack = build_attack(attack_name, self.model, cfg)
            if hasattr(attack, "set_device"):
                attack.set_device(self.device)

            correct = 0
            total = 0
            batches_processed = 0
            saved_examples = False

            for images, targets in self.loaders["test"]:
                images = images.to(self.device)
                targets = targets.to(self.device)
                self.model.eval()

                # Get clean predictions
                with torch.no_grad():
                    clean_outputs = self.model(images)
                    clean_preds = clean_outputs.argmax(dim=1)

                if attack.__class__.__name__.lower() == "autoattack":
                    adv_images = attack.run_standard_evaluation(
                        images, targets, bs=cfg.get("batch_size", images.size(0))
                    )
                else:
                    adv_images = attack(images, targets)

                outputs = self.model(adv_images)
                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)
                batches_processed += 1

                # Save examples from first batch
                if save_examples and not saved_examples:
                    save_adversarial_examples(
                        clean_images=images,
                        adv_images=adv_images,
                        labels=targets,
                        predictions=clean_preds,
                        adv_predictions=preds,
                        save_dir=self.results_dir / "adversarial_examples",
                        attack_name=attack_name,
                        num_samples=num_examples,
                    )
                    saved_examples = True

                if limit_batches and batches_processed >= limit_batches:
                    break

            acc = correct / total if total else math.nan
            self.results[f"attack_{attack_name}"] = {"acc": acc}
            table.add_row(attack_name, f"{acc:.4f}")

        console.print(table)

    def run(self):
        self.train()
        self.evaluate_clean()
        if self.config.get("attacks"):
            self.evaluate_attacks()

        # Save results visualization and summary
        plot_attack_results(self.results, self.results_dir)
        save_results_summary(self.results, self.results_dir, self.config)
        console.print(f"[bold green]Results saved to: {self.results_dir}")

        return self.results
