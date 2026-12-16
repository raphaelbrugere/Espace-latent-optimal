"""Localisation mono-instance par soft-argmax spatial (regression integrale).

Chaque cellule de la carte emet un logit d'attention, un offset sub-cellule du centre et
une taille de boite normalisee (sigmoides). La boite est l'esperance de ces predictions
sous la softmax spatiale, et la classe est predite depuis les features poolees par la meme
attention. Contrairement au decodage argmax de CenterNet, tout est derivable : la tete
s'entraine directement sous L1 + GIoU, sans heatmap cible (cf. Sun et al., 2018, Integral
Human Pose Regression).

Limites : une seule instance par image, et sous une attention multimodale l'esperance
tombe entre les modes, de meme que la taille moyennee.
"""

import torch
import torch.nn as nn
from torch import Tensor


class SoftArgmaxDecoder(nn.Module):
    """(B, C, H, W) -> {"box": (B, 4) xyxy normalise dans [0, 1], "logits": (B, K)}.

    Convention des boites : docs/DATASETS.md. Par cellule, `dx` et `dy` sont le centre de la
    boite dans la cellule (fraction de cellule, de 0 a 1) ; `width` et `height` sont sa taille
    en fraction de l'image.
    """

    in_kind = "map"

    def __init__(self, in_dim: int, num_classes: int) -> None:
        """Construit l'attention, la geometrie par cellule et le classifieur."""
        super().__init__()
        self.attention = nn.Conv2d(in_dim, 1, kernel_size=1)
        self.geometry = nn.Conv2d(in_dim, 4, kernel_size=1)  # dx, dy, w, h
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Renvoie la boite et les logits, moyennes des predictions de chaque cellule."""
        _, _, H, W = x.shape

        # Attention normalisee sur les H * W cellules : (B, HW)
        weights = self.attention(x).flatten(1).softmax(dim=1)

        # Par cellule : centre (dx, dy) et taille (width, height), tous dans [0, 1]
        dx, dy, width, height = self.geometry(x).flatten(2).sigmoid().unbind(dim=1)  # (B, HW)
        rows, cols = torch.meshgrid(
            torch.arange(H, device=x.device),
            torch.arange(W, device=x.device),
            indexing="ij",
        )
        # Centre en fraction de l'image : indice de la cellule + decalage, divise par la taille
        center_x = (cols.flatten() + dx) / W
        center_y = (rows.flatten() + dy) / H

        # Esperance sous l'attention
        cx, cy, w, h = ((v * weights).sum(dim=1) for v in (center_x, center_y, width, height))
        # Passage en xyxy, borne a l'image
        box = torch.stack(
            [
                cx - w / 2,
                cy - h / 2,
                cx + w / 2,
                cy + h / 2,
            ],
            dim=1,
        ).clamp(0, 1)

        # Features poolees sous la meme attention : (B, C)
        pooled = (x.flatten(2) * weights.unsqueeze(1)).sum(dim=2)
        return {"box": box, "logits": self.classifier(pooled)}
