"""
Model wrappers for ViT and FeatUP components.
"""

from __future__ import annotations

from .featup import FeatUPEnhancer, IdentityFeatUP, build_featup
from .vit_wrapper import EnhancedViTClassifier, SpatialEnhancedViTClassifier, ViTClassifier, ViTConfig

__all__ = [
    "ViTClassifier",
    "ViTConfig",
    "EnhancedViTClassifier",
    "SpatialEnhancedViTClassifier",
    "FeatUPEnhancer",
    "IdentityFeatUP",
    "build_featup",
]
