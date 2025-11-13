from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import timm


@dataclass
class ViTConfig:
    model_name: str
    num_classes: int
    pretrained: bool = True
    checkpoint: Optional[str] = None
    dropout: float = 0.0


class ViTClassifier(nn.Module):
    """Minimal ViT wrapper with feature extraction helpers."""

    def __init__(self, config: ViTConfig):
        super().__init__()
        self.config = config
        self.backbone = timm.create_model(
            config.model_name,
            pretrained=config.pretrained,
            num_classes=config.num_classes,
            drop_rate=config.dropout,
        )
        if config.checkpoint:
            checkpoint = torch.load(config.checkpoint, map_location="cpu")

            # Extract state_dict from checkpoint if it's wrapped
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint

            # Filter and strip prefix for ViT backbone keys
            # Keys in EnhancedViTClassifier have format: vit.backbone.<key>
            # Keys in ViTClassifier backbone expect: <key>
            backbone_state_dict = {}
            vit_backbone_prefix = "vit.backbone."

            for key, value in state_dict.items():
                if key.startswith(vit_backbone_prefix):
                    # Strip the prefix
                    new_key = key[len(vit_backbone_prefix):]
                    backbone_state_dict[new_key] = value
                elif not key.startswith("vit.") and not key.startswith("featup.") and not key.startswith("classifier."):
                    # Direct backbone keys (for ViT-only checkpoints)
                    backbone_state_dict[key] = value

            if backbone_state_dict:
                missing, unexpected = self.backbone.load_state_dict(backbone_state_dict, strict=False)
                if missing or unexpected:  # pragma: no cover - informational
                    print(f"[ViTClassifier] Missing keys: {missing}, Unexpected keys: {unexpected}")
            else:
                print(f"[ViTClassifier] No ViT backbone weights found in checkpoint")

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    @property
    def feature_dim(self) -> int:
        return getattr(self.backbone, "num_features", None) or self.backbone.get_classifier().in_features

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.forward_features(x)
        if isinstance(features, (list, tuple)):
            features = features[0]
        # Extract CLS token if we have patch tokens (shape: [B, N+1, D])
        if features.ndim == 3:
            features = features[:, 0]  # CLS token is first token
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.backbone(x)
        # Ensure output is contiguous for CUDA compatibility
        return output.contiguous() if hasattr(output, 'contiguous') else output


class EnhancedViTClassifier(nn.Module):
    """
    ViT classifier variant that routes backbone features through a FeatUP module
    before a (re)trained linear head.
    """

    def __init__(self, vit: ViTClassifier, featup_module: nn.Module, num_classes: int, freeze_vit: bool = True):
        super().__init__()
        self.vit = vit
        self.featup = featup_module
        in_features = vit.feature_dim
        self.classifier = nn.Linear(in_features, num_classes, bias=True)

        if freeze_vit:
            self.vit.freeze_backbone()
        if not any(p.requires_grad for p in self.featup.parameters()):
            self.featup.eval()
            for param in self.featup.parameters():
                param.requires_grad = False

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        base_features = self.vit.forward_features(x)
        enhanced = self.featup(base_features)
        return enhanced

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enriched = self.forward_features(x)
        return self.classifier(enriched)

    def train(self, mode: bool = True):
        super().train(mode)
        if not any(p.requires_grad for p in self.featup.parameters()):
            self.featup.eval()
        return self


class SpatialEnhancedViTClassifier(nn.Module):
    """
    ViT classifier that applies FeatUP enhancement to ALL patch tokens (spatial),
    preserving spatial structure before extracting the CLS token.

    This maintains spatial coherence during enhancement, potentially improving
    robustness against iterative attacks like PGD.
    """

    def __init__(self, vit: ViTClassifier, featup_module: nn.Module, num_classes: int, freeze_vit: bool = True):
        super().__init__()
        self.vit = vit
        self.featup = featup_module
        in_features = vit.feature_dim
        self.classifier = nn.Linear(in_features, num_classes, bias=True)

        if freeze_vit:
            self.vit.freeze_backbone()
        if not any(p.requires_grad for p in self.featup.parameters()):
            self.featup.eval()
            for param in self.featup.parameters():
                param.requires_grad = False

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # Get ALL tokens from ViT backbone (CLS + patches)
        features = self.vit.backbone.forward_features(x)
        if isinstance(features, (list, tuple)):
            features = features[0]

        # features shape: [B, N+1, D] where N is number of patches (e.g., 196 for ViT-Base)
        if features.ndim == 3:
            B, N, D = features.shape
            # Reshape to [B*N, D] to apply FeatUP to each token independently
            features_flat = features.reshape(B * N, D)
            enhanced_flat = self.featup(features_flat)
            # Reshape back to [B, N, D]
            enhanced = enhanced_flat.reshape(B, N, D)
            # NOW extract the CLS token from enhanced representation
            cls_token = enhanced[:, 0]  # [B, D]
            return cls_token
        else:
            # Fallback if already flat (shouldn't happen with ViT)
            return self.featup(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enriched = self.forward_features(x)
        return self.classifier(enriched)

    def train(self, mode: bool = True):
        super().train(mode)
        if not any(p.requires_grad for p in self.featup.parameters()):
            self.featup.eval()
        return self
