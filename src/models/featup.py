from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


class IdentityFeatUP(nn.Module):
    """Fallback enhancer when no pretrained FeatUP is provided."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class FeatUPEnhancer(nn.Module):
    """
    Lightweight FeatUP-compatible enhancer.

    If a checkpoint path is supplied, the loader attempts:
        1. `torch.jit.load` (scripted module).
        2. `torch.load` expecting a full module.
        3. `torch.load` expecting a `state_dict`.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_multiplier: float = 4.0,
        dropout: float = 0.0,
        residual: bool = True,
        checkpoint: Optional[str] = None,
    ):
        super().__init__()
        hidden_dim = int(hidden_multiplier * feature_dim)
        self.residual = residual
        self.core = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim),
        )

        if checkpoint:
            self._load_checkpoint(checkpoint)

    def _load_checkpoint(self, checkpoint: str):
        path = Path(checkpoint).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"FeatUP checkpoint not found: {checkpoint}")

        try:
            module = torch.jit.load(path, map_location="cpu")
            self.core = module
            return
        except (RuntimeError, ValueError):
            pass  # proceed to next option

        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, nn.Module):
            self.core = obj
            return
        if isinstance(obj, dict):
            state_dict = obj.get("state_dict", obj)
            self.core.load_state_dict(state_dict)
            return
        raise RuntimeError(f"Unsupported checkpoint format for FeatUP: {checkpoint}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enhanced = self.core(x)
        if self.residual:
            return x + enhanced
        return enhanced


def build_featup(feature_dim: int, config: Optional[dict]) -> nn.Module:
    """
    Factory to construct a FeatUP enhancer based on config.

    Config keys:
        enabled (bool)
        checkpoint (str, optional)
        hidden_multiplier (float)
        dropout (float)
        residual (bool)
    """
    if not config or not config.get("enabled", False):
        return IdentityFeatUP()

    trainable = config.get("trainable", False)
    module = FeatUPEnhancer(
        feature_dim=feature_dim,
        hidden_multiplier=config.get("hidden_multiplier", 4.0),
        dropout=config.get("dropout", 0.0),
        residual=config.get("residual", True),
        checkpoint=config.get("checkpoint"),
    )
    if not trainable:
        for param in module.parameters():
            param.requires_grad = False
    return module
