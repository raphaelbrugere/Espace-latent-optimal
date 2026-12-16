"""ConvNeXt timm au contrat Backbone : une vraie pyramide de cartes (strides 4, 8, 16, 32).

Les quatre cartes sont les sorties des quatre etages du ConvNeXt, nommees `stage{i+1}`, du
plus fin au plus grossier. La segmentation et la detection disposent ainsi de cartes fines
(stride 4).

`embed` est la sortie de `forward_head` de timm sans classifieur : moyenne globale de la
derniere carte puis LayerNorm. Pas de projection lineaire.

Entree dans [0, 1], normalisee par le backbone (contrat : models/contract.py).

Poids aleatoires uniquement.
"""

import timm
import torch.nn as nn
from torch import Tensor

from latentopt.models.contract import normalize_input, register_input_norm


class TimmConvNeXt(nn.Module):
    """Tronc ConvNeXt de timm : cartes `stage1` a `stage4` et `embed`."""

    def __init__(
        self,
        arch: str = "convnext_tiny",
        drop_path_rate: float = 0.0,
        grad_checkpointing: bool = False,
    ) -> None:
        """Construit ConvNeXt avec timm, sans classifieur, et decrit ses quatre etages."""

        super().__init__()

        # Sans tete de classification (num_classes=0) : seul le tronc nous interesse
        self.convnext = timm.create_model(
            arch, pretrained=False, num_classes=0, drop_path_rate=drop_path_rate
        )
        self.convnext.set_grad_checkpointing(grad_checkpointing)
        register_input_norm(self)  # statistiques ImageNet, comme le ViT de la baseline

        self.embed_dim = self.convnext.num_features

        # Nom, canaux et stride de chaque etage, lus dans timm (rien n'est calcule ici)
        self.feature_info = [
            {
                "name": f"stage{i + 1}",
                "channels": info["num_chs"],
                "stride": info["reduction"],
            }
            for i, info in enumerate(self.convnext.feature_info)
        ]

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Renvoie les cartes stage1 a stage4 et `embed` pour un lot (B, 3, H, W) dans [0, 1]."""

        x = normalize_input(self, x)

        # Les quatre etages sont demandes a timm (un par carte) ; `final` est la sortie du tronc
        final, maps = self.convnext.forward_intermediates(
            x,
            indices=len(self.feature_info),
            intermediates_only=False,
        )

        out = {info["name"]: feat for info, feat in zip(self.feature_info, maps, strict=True)}
        out["embed"] = self.convnext.forward_head(final)
        return out
