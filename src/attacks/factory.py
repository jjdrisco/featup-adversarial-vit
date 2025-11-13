from __future__ import annotations

from typing import Any, Callable, Dict

import torch.nn as nn


ATTACK_REGISTRY: Dict[str, Callable[[nn.Module, Dict[str, Any]], Any]] = {}


def register_attack(name: str) -> Callable[[Callable], Callable]:
    """Decorator to register attack builders."""

    def decorator(fn: Callable) -> Callable:
        ATTACK_REGISTRY[name.lower()] = fn
        return fn

    return decorator


def build_attack(name: str, model: nn.Module, config: Dict[str, Any]) -> Any:
    """
    Create an attack instance from the registry.

    Args:
        name: Attack identifier (case-insensitive).
        model: The model to attack.
        config: Dictionary of hyperparameters for this attack.
    """
    key = name.lower()
    if key not in ATTACK_REGISTRY:
        raise KeyError(f"Attack '{name}' is not registered. Available: {list(ATTACK_REGISTRY)}")
    return ATTACK_REGISTRY[key](model, config)


@register_attack("fgsm")
def _build_fgsm(model: nn.Module, config: Dict[str, Any]):
    from torchattacks import FGSM

    eps = config.get("eps", 8 / 255)
    return FGSM(model, eps=eps)


@register_attack("pgd")
def _build_pgd(model: nn.Module, config: Dict[str, Any]):
    from torchattacks import PGD

    eps = config.get("eps", 8 / 255)
    alpha = config.get("alpha", 2 / 255)
    steps = config.get("steps", 10)
    rand_init = config.get("random_start", True)
    return PGD(model, eps=eps, alpha=alpha, steps=steps, random_start=rand_init)


@register_attack("bim")
def _build_bim(model: nn.Module, config: Dict[str, Any]):
    from torchattacks import BIM

    eps = config.get("eps", 8 / 255)
    alpha = config.get("alpha", 2 / 255)
    steps = config.get("steps", 10)
    return BIM(model, eps=eps, alpha=alpha, steps=steps)


@register_attack("pim")
def _build_pim(model: nn.Module, config: Dict[str, Any]):
    try:
        from torchattacks import PIFGSM
    except ImportError as exc:  # pragma: no cover - handled at runtime
        raise ImportError("torchattacks>=3.5.1 required for PIM (PIFGSM).") from exc

    eps = config.get("eps", 8 / 255)
    alpha = config.get("alpha", 2 / 255)
    steps = config.get("steps", 10)
    decay = config.get("momentum", 1.0)
    return PIFGSM(model, eps=eps, alpha=alpha, steps=steps, decay=decay)


@register_attack("cw")
def _build_cw(model: nn.Module, config: Dict[str, Any]):
    from torchattacks import CW

    c = config.get("c", 1.0)
    kappa = config.get("kappa", 0)
    steps = config.get("steps", 50)
    lr = config.get("lr", 0.01)
    return CW(model, c=c, kappa=kappa, steps=steps, lr=lr)


@register_attack("autoattack")
def _build_autoattack(model: nn.Module, config: Dict[str, Any]):
    try:
        from autoattack import AutoAttack
    except ImportError as exc:  # pragma: no cover - handled at runtime
        raise ImportError("Install autoattack (`pip install autoattack`) to use this attack.") from exc

    norm = config.get("norm", "Linf")
    eps = config.get("eps", 8 / 255)
    version = config.get("version", "standard")
    return AutoAttack(model, norm=norm, eps=eps, version=version)
