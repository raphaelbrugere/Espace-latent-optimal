"""PCA spatiale des cartes de features d'une seule image.

Chaque pixel d'une carte (C, H, W) est un point de dimension C : la PCA de ces H*W points,
gardee sur ses 3 premieres composantes, devient les canaux R, V, B. Deux zones de meme couleur
ont des features proches. La PCA est propre a chaque carte et a cette image : les couleurs ne
sont comparables ni d'une carte a l'autre ni d'une image a l'autre.
"""

import random

import common
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from matplotlib.figure import Figure

from latentopt.evaluation.tasks import Task


def random_index(task: Task, split: str, seed: int | None = None) -> int:
    """Position d'un element tire au hasard dans le split de la tache."""
    return random.Random(seed).randrange(len(task.dataset(split)))


@torch.no_grad()
def feature_maps(
    backbone: nn.Module, task: Task, split: str, index: int, device: torch.device
) -> tuple[torch.Tensor, int, dict[str, torch.Tensor]]:
    """(image (3, H, W) du pipeline d'evaluation, classe, cartes de features (C, H, W) par nom).
    Le vecteur `embed` n'est pas une carte : il est retire."""
    img, label = task.dataset(split)[index]
    out = backbone(img[None].to(device))
    return img, int(label), {k: v[0].float().cpu() for k, v in out.items() if k != "embed"}


def pca_rgb(fmap: torch.Tensor) -> torch.Tensor:
    """Carte (C, H, W) -> image (H, W, 3) dans [0, 1] : PCA des seuls pixels de cette carte."""
    return common.fit_pixel_pca(fmap[None]).rgb(fmap)


def plot(img: torch.Tensor, maps: dict[str, torch.Tensor], title: str) -> Figure:
    """L'image, puis la PCA RGB de chaque carte (du stride le plus fin au plus grossier)."""
    fig, axes = plt.subplots(1, 1 + len(maps), figsize=(3.6 * (1 + len(maps)), 4))
    axes[0].imshow(img.permute(1, 2, 0).clamp(0, 1))
    axes[0].set_title("image")
    for ax, (name, fmap) in zip(axes[1:], maps.items(), strict=True):
        ax.imshow(pca_rgb(fmap), interpolation="nearest")
        ax.set_title(f"{name} {tuple(fmap.shape)}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
