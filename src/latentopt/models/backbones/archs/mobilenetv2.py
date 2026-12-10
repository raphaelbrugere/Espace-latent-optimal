"""MobileNetV2 timm au contrat Backbone : `embed` + la carte de sortie de chaque groupe de blocs lu.

Apres le stem, le reseau enchaine 7 groupes de blocs (`blocks.0` a `blocks.6` de
timm). `blocks` choisit les groupes exposes : le groupe i donne la carte `block{i+1}`.

`embed` : convolution 1x1, BatchNorm et ReLU6 sur la sortie du dernier groupe, puis moyenne
globale. 1280 canaux tant que la largeur est <= 1 (1792 pour mobilenetv2_140).

Entree dans [0, 1], normalisee par le backbone avec `mean` et `std`, statistiques ImageNet par
defaut. Poids aleatoires uniquement.

Piege : BatchNorm partout ; ses statistiques dependent de la taille de batch (et donc de
method.batch_size en pre-entrainement).
"""

import math
from collections.abc import Sequence

import timm
import torch.nn as nn
from torch import Tensor

from latentopt.models.contract import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    normalize_input,
    register_input_norm,
)


class TimmMobileNetV2(nn.Module):
    """`blocks` : indices (0-based) des groupes de blocs dont on expose la carte, nommee
    `block{i+1}`.

    `forward` renvoie ces cartes (B, C, H/stride, W/stride) plus `embed` (B, embed_dim).
    """

    def __init__(
        self,
        arch: str = "mobilenetv2_100",
        blocks: Sequence[int] = (1, 2, 4, 6),
        drop_path_rate: float = 0.0,
        grad_checkpointing: bool = False,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        super().__init__()
        self.mobilenet = timm.create_model(
            arch, pretrained=False, num_classes=0, drop_path_rate=drop_path_rate
        )
        self.mobilenet.set_grad_checkpointing(grad_checkpointing)
        register_input_norm(self, tuple(mean), tuple(std))  # tuple : la config donne des listes

        groups = self.mobilenet.blocks
        if not all(0 <= b < len(groups) for b in blocks):
            raise ValueError(f"blocks={list(blocks)} : indices de 0 a {len(groups) - 1}")
        self.blocks = list(blocks)
        self.embed_dim = self.mobilenet.num_features
        self.feature_info = []
        for b in self.blocks:
            # Canaux : derniere BatchNorm du groupe ; stride : produit de ceux des convolutions
            # depuis l'entree (stem compris)
            layers = [self.mobilenet.conv_stem, *groups[: b + 1]]
            convs = [m for layer in layers for m in layer.modules() if isinstance(m, nn.Conv2d)]
            norms = [m for m in groups[b].modules() if isinstance(m, nn.BatchNorm2d)]
            self.feature_info.append(
                {
                    "name": f"block{b + 1}",
                    "channels": norms[-1].num_features,
                    "stride": math.prod(c.stride[0] for c in convs),
                }
            )

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        # Extra_blocks : un indice par groupe de blocs, 0 etant le stem, d'ou b + 1
        final, maps = self.mobilenet.forward_intermediates(
            normalize_input(self, x),
            indices=[b + 1 for b in self.blocks],
            intermediates_only=False,
            extra_blocks=True,
        )
        out = {f["name"]: m for f, m in zip(self.feature_info, maps, strict=True)}
        out["embed"] = self.mobilenet.forward_head(final)
        return out
