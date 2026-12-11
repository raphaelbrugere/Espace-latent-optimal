"""Briques communes aux notebooks : device, backbone, tache de classification, PCA.

Un notebook choisit un backbone (nom d'un run de results/, telecharge depuis le Hub s'il manque)
et une tache de classification (`imagenette_cls`...), qui fixe le dataset et le pipeline
d'evaluation (taille, crop). Les images sont donc traitees comme a l'evaluation, et les features
d'un lot passent par le cache de `data/features` (`latentopt.evaluation.features`).
"""

from dataclasses import dataclass

import torch
import torch.nn as nn

from latentopt.data.datasets.base import Subset
from latentopt.evaluation.tasks import TASKS, Task, get_task
from latentopt.models.backbones import internal
from latentopt.models.contract import freeze

__all__ = [
    "PixelPCA",
    "class_names",
    "classification_tasks",
    "fit_pixel_pca",
    "get_task",
    "load_backbone",
    "pca",
    "pick_device",
    "sample_indices",
]

CLIP = (2, 98)  # percentiles de l'etirement des couleurs : un pixel extreme n'ecrase pas le reste
MAX_QUANTILE = 1_000_000  # torch.quantile refuse les tenseurs trop gros : on en prend le debut


def pick_device(name: str = "auto") -> torch.device:
    """`auto` : le GPU s'il y en a un, sinon le CPU ; sinon le device demande (`cuda:1`, `cpu`)."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def load_backbone(name: str, device: torch.device) -> nn.Module:
    """Backbone d'un run termine, gele, en mode evaluation, sur `device`."""
    return freeze(internal.load(name)).eval().to(device)


def classification_tasks() -> list[str]:
    """Noms des taches de classification disponibles."""
    return sorted(t for t in TASKS if t.endswith("_cls"))


def class_names(task: Task, split: str) -> list[str] | None:
    """Noms des classes si la source du dataset les expose, sinon None."""
    subset: Subset = task.dataset(split)
    for obj in (subset.source, getattr(subset.source, "ds", None)):
        names = getattr(obj, "classes", None) or getattr(obj, "class_names", None)
        if names is not None:
            return [n if isinstance(n, str) else " / ".join(n) for n in names]
    return None


def sample_indices(n_total: int, n: int, seed: int | None = None) -> torch.Tensor:
    """`n` positions tirees au hasard sans remise parmi `n_total` (toutes si n est plus grand)."""
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    return torch.randperm(n_total, generator=gen)[:n]


def pca(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """PCA de `x` (n, d), centre : (projection (n, k), part de variance de chaque composante
    (min(n, d),)). Calcul en float32 sur le device de `x`."""
    x = x.float() - x.float().mean(0)
    _, s, vt = torch.linalg.svd(x, full_matrices=False)
    variance = s**2 / (s**2).sum()
    return x @ vt[:k].T, variance


@dataclass
class PixelPCA:
    """PCA des pixels d'une carte de features : 3 premieres composantes, etirees en couleurs.
    Calculee sur un lot, une meme couleur veut dire les memes features pour toutes ses images."""

    mean: torch.Tensor  # (C,)
    axes: torch.Tensor  # (C, 3) : les 3 premieres composantes
    lo: torch.Tensor  # (3,) valeur envoyee sur 0 (percentile bas)
    hi: torch.Tensor  # (3,) valeur envoyee sur 1 (percentile haut)

    def rgb(self, fmap: torch.Tensor) -> torch.Tensor:
        """Carte (C, H, W) -> image (H, W, 3) dans [0, 1]."""
        c, h, w = fmap.shape
        proj = (fmap.reshape(c, h * w).T - self.mean) @ self.axes
        rgb = (proj - self.lo) / (self.hi - self.lo).clamp_min(1e-8)
        return rgb.clamp(0, 1).reshape(h, w, 3)


def fit_pixel_pca(maps: torch.Tensor, max_pixels: int = 200_000, seed: int = 0) -> PixelPCA:
    """PCA de tous les pixels des cartes `maps` (N, C, H, W), sous-echantillonnes a `max_pixels`
    pour rester rapide ; les couleurs sont etirees entre les percentiles `CLIP`."""
    # Un point par pixel, tous les pixels de toutes les cartes, sous-echantillonnes
    n, c, h, w = maps.shape
    pixels = maps.permute(0, 2, 3, 1).reshape(n * h * w, c)
    pixels = pixels[sample_indices(len(pixels), max_pixels, seed)]

    # Les 3 premieres composantes principales
    mean = pixels.mean(0)
    _, _, vt = torch.linalg.svd(pixels - mean, full_matrices=False)
    axes = vt[:3].T

    # Bornes des couleurs : les percentiles de la projection
    proj = (pixels - mean) @ axes
    lo = torch.quantile(proj[:MAX_QUANTILE], CLIP[0] / 100, dim=0)
    hi = torch.quantile(proj[:MAX_QUANTILE], CLIP[1] / 100, dim=0)
    return PixelPCA(mean, axes, lo, hi)
