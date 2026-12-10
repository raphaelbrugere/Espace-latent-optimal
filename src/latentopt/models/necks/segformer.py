"""Neck SegFormer : decodeur all-MLP (Xie et al., 2021), fusion des cartes par concatenation.

Chaque carte est projetee en 1x1 vers une largeur commune, agrandie directement (bilineaire)
a la grille de la plus fine, puis les cartes sont concatenees et fusionnees par une 1x1 +
BatchNorm + ReLU. Contrairement a la somme du FPN (necks/fpn.py), chaque carte garde ses
propres canaux jusqu'a la fusion, et la fusion apprise est non lineaire. Pense pour les
backbones pyramidaux (ConvNeXt) ; la tete (conv_seg) produit ensuite les logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from latentopt.models.necks.fpn import NORMS


class SegFormerNeck(nn.Module):
    """{name_i: (B, C_i, H_i, W_i)} -> (B, channels, H_0, W_0), niveau 0 = le plus fin."""

    out_kind = "map"

    def __init__(
        self,
        feature_info: list[dict],
        channels: int = 64,
        levels: list[str] | None = None,
        norm: str = "none",
    ) -> None:
        """`channels` : largeur de chaque carte projetee, et de la sortie (la concatenation en
        a `len(levels) * channels`). `levels` : noms des cartes a fusionner, dans l'ordre de
        `feature_info` (defaut : toutes). `norm` : un nom de `NORMS` (necks/fpn.py), applique a
        chaque carte avant sa projection, comme pour le FPN."""
        super().__init__()
        if norm not in NORMS:
            raise ValueError(f"norm inconnue : {norm!r} (choix : {sorted(NORMS)})")
        if levels is not None:
            unknown = set(levels) - {level["name"] for level in feature_info}
            if unknown or not levels:
                raise ValueError(f"niveaux inconnus du backbone : {sorted(unknown)}")
            feature_info = [level for level in feature_info if level["name"] in levels]
        self.names = [level["name"] for level in feature_info]
        self.in_keys = self.names  # entrees lues dans le dict du backbone
        self.out_dim = channels

        self.norms = nn.ModuleList([NORMS[norm](level["channels"]) for level in feature_info])
        self.lateral = nn.ModuleList(
            [nn.Conv2d(level["channels"], channels, kernel_size=1) for level in feature_info]
        )
        # fusion des cartes concatenees ; pas de biais : la BatchNorm qui suit en a un
        self.fuse = nn.Conv2d(len(feature_info) * channels, channels, kernel_size=1, bias=False)
        self.fuse_norm = nn.BatchNorm2d(channels)

    def forward(self, feats: dict[str, Tensor]) -> Tensor:
        maps = [
            conv(norm(feats[name]))
            for norm, conv, name in zip(self.norms, self.lateral, self.names, strict=True)
        ]
        size = maps[0].shape[-2:]  # grille de la carte la plus fine
        maps = [maps[0]] + [
            F.interpolate(m, size=size, mode="bilinear", align_corners=False) for m in maps[1:]
        ]
        return F.relu(self.fuse_norm(self.fuse(torch.cat(maps, dim=1))))
