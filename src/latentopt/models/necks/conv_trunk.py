"""Neck convolutif sur une ou plusieurs cartes du backbone : tronc de la detection."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from latentopt.models.necks.fpn import NORMS


class ConvTrunk(nn.Module):
    """Cartes du backbone -> (B, channels, H, W) : deux conv 3x3 + BN + ReLU.

    `level` : nom de la carte de `feature_info` a lire (meme convention que `levels` de
    FPNNeck), ou liste de noms. Avec plusieurs cartes (issue H1 sur ConvNeXt), chacune est
    projetee en 1x1 vers `channels`, agrandie (bilineaire) a la grille de la plus fine et
    sommee avant le tronc : une carte a la fois fine et profonde. Le defaut est dans
    configs/neck/conv_trunk.yaml.

    `norm` : un nom de `NORMS` (necks/fpn.py), applique a chaque carte lue avant la premiere
    convolution. "none" (defaut) la garde telle quelle ; "batchnorm" ramene les cartes a la
    meme echelle avant la somme (avec une seule carte, `bn1` absorbe deja son echelle).
    """

    out_kind = "map"

    def __init__(
        self,
        feature_info: list[dict],
        level: str | list[str],
        channels: int = 128,
        norm: str = "none",
    ) -> None:
        super().__init__()
        if norm not in NORMS:
            raise ValueError(f"norm inconnue : {norm!r} (choix : {sorted(NORMS)})")
        wanted = [level] if isinstance(level, str) else list(level)
        names = [f["name"] for f in feature_info]
        unknown = [name for name in wanted if name not in names]
        if unknown or not wanted:
            raise ValueError(f"niveaux inconnus du backbone : {unknown} (choix : {names})")
        levels = [f for f in feature_info if f["name"] in wanted]  # du plus fin au plus grossier
        self.names = [f["name"] for f in levels]
        self.in_keys = self.names  # entrees lues dans le dict du backbone
        self.out_dim = channels

        self.norms = nn.ModuleList([NORMS[norm](f["channels"]) for f in levels])
        if len(levels) == 1:  # une seule carte : le tronc la lit directement
            self.lateral = None
            in_channels = levels[0]["channels"]
        else:
            self.lateral = nn.ModuleList(
                [nn.Conv2d(f["channels"], channels, kernel_size=1) for f in levels]
            )
            in_channels = channels
        self.conv1 = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, feats: dict[str, Tensor]) -> Tensor:
        maps = [norm(feats[name]) for norm, name in zip(self.norms, self.names, strict=True)]
        if self.lateral is None:
            x = maps[0]
        else:
            maps = [conv(m) for conv, m in zip(self.lateral, maps, strict=True)]
            size = maps[0].shape[-2:]  # grille de la carte la plus fine
            x = maps[0]
            for m in maps[1:]:
                x = x + F.interpolate(m, size=size, mode="bilinear", align_corners=False)
        x = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(x)))
