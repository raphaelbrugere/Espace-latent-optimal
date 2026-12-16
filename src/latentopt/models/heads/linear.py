"""Tete lineaire : sonde de classification, vecteur (B, D) -> logits (B, K)."""

import torch.nn as nn
from torch import Tensor


class LinearHead(nn.Module):
    """Sonde lineaire : une projection affine du vecteur d'entree."""

    in_kind = "vector"

    def __init__(self, in_dim: int, num_classes: int) -> None:
        """Construit la projection affine de `in_dim` vers `num_classes`."""
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        """Renvoie les logits (B, K) pour un vecteur (B, D)."""
        return self.fc(x)
