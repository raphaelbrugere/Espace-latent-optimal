"""ConvNeXt timm au contrat Backbone : une vraie pyramide de cartes (strides 4, 8, 16, 32).

Les quatre cartes sont les sorties des quatre etages du ConvNeXt, nommees `stage{i+1}`, du
plus fin au plus grossier. Contrairement au ViT simple (toutes les cartes au stride du patch),
la segmentation et la detection disposent ainsi de cartes fines (stride 4).

`embed` est la sortie de `forward_head` de timm sans classifieur : moyenne globale de la
derniere carte puis LayerNorm, de la largeur du dernier etage (768 pour convnext_tiny). Pas de
projection lineaire : convnext_tiny fait deja 27,8M parametres, pres de la limite du contrat.

Entree dans [0, 1], normalisee par le backbone (contrat : models/contract.py).

Poids aleatoires uniquement.
"""

import timm
import torch.nn as nn
from torch import Tensor

from latentopt.models.contract import normalize_input, register_input_norm


class TimmConvNeXt(nn.Module):
    """`forward` renvoie les cartes `stage1` a `stage4` (B, C, H/stride, W/stride) plus
    `embed` (B, embed_dim)."""

    def __init__(
        self,
        arch: str = "convnext_tiny",
        drop_path_rate: float = 0.0,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.convnext = timm.create_model(
            arch, pretrained=False, num_classes=0, drop_path_rate=drop_path_rate
        )
        self.convnext.set_grad_checkpointing(grad_checkpointing)
        register_input_norm(self)  # statistiques ImageNet, comme le ViT de la baseline

        self.embed_dim = self.convnext.num_features
        self.feature_info = [
            {"name": f"stage{i + 1}", "channels": f["num_chs"], "stride": f["reduction"]}
            for i, f in enumerate(self.convnext.feature_info)
        ]

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        final, maps = self.convnext.forward_intermediates(
            normalize_input(self, x), indices=len(self.feature_info), intermediates_only=False
        )
        out = {f["name"]: m for f, m in zip(self.feature_info, maps, strict=True)}
        out["embed"] = self.convnext.forward_head(final)
        return out
