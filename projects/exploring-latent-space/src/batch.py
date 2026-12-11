"""Analyse d'un lot d'images : un point par image (PCA et UMAP de `embed`), et l'image en RGB
par la PCA des pixels d'une carte de features (`common.fit_pixel_pca`).

Les features de tout le split (`embed` et des cartes) passent par le cache de `data/features`
(`FeatureStore`) : elles sont calculees une fois par backbone, puis relues.
"""

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import umap
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from latentopt.evaluation.features import FeatureStore
from latentopt.evaluation.tasks import Task


def features(
    backbone: nn.Module,
    task: Task,
    split: str,
    keys: list[str],
    device: torch.device,
    batch_size: int = 256,
    precision: str = "fp32",
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """({cle: features (N, ...)}, classes (N,)) de tout le split : `embed` (N, D) ou une carte
    (N, C, H, W). Relues du cache ou calculees et mises en cache, toutes les cles en une passe."""
    store = FeatureStore(backbone, device, precision, batch_size=batch_size)
    entry = store.entries(task, split, task.eval_pipeline, list(keys))[0]
    feats = {k: v.float() for k, v in entry["feats"].items()}
    return feats, torch.as_tensor(entry["targets"])


def pooled(x: torch.Tensor) -> torch.Tensor:
    """Un vecteur par image : moyenne spatiale d'une carte (N, C, H, W), comme le fait le
    backbone pour `embed` ; `embed` (N, D) est rendu tel quel."""
    return x.mean((2, 3)) if x.ndim == 4 else x


# --- un point par image ------------------------------------------------------------------


def umap_2d(x: torch.Tensor, seed: int | None = 0) -> torch.Tensor:
    """UMAP de `x` (n, d) en 2D. `seed` fixe le resultat (UMAP devient alors mono-thread)."""
    return torch.from_numpy(umap.UMAP(n_components=2, random_state=seed).fit_transform(x.numpy()))


def scatter(
    ax: Axes, pts: torch.Tensor, y: torch.Tensor, names: list[str] | None, title: str
) -> None:
    """Nuage 2D colore par classe."""
    for k in y.unique().tolist():
        sel = pts[y == k]
        ax.scatter(sel[:, 0], sel[:, 1], s=8, alpha=0.7, label=names[k] if names else k)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_points(
    pca_pts: torch.Tensor,
    umap_pts: torch.Tensor,
    y: torch.Tensor,
    names: list[str] | None,
    title: str,
    highlight: int | None = None,
) -> Figure:
    """PCA et UMAP cote a cote ; `highlight` (position dans le lot) entoure l'image montree."""
    # Un nuage par methode, avec l'image montree entouree
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, pts, name in zip(axes, (pca_pts, umap_pts), ("PCA", "UMAP"), strict=True):
        scatter(ax, pts, y, names, f"{name} de embed ({len(y)} images)")
        if highlight is not None:
            ax.scatter(*pts[highlight], s=160, facecolors="none", edgecolors="k", linewidths=2)
    axes[0].legend(markerscale=2, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# --- l'image en RGB ----------------------------------------------------------------------


def plot_image(img: torch.Tensor, rgb: torch.Tensor, title: str) -> Figure:
    """L'image et sa carte de features en RGB (PCA des pixels du lot) cote a cote."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    ax1.imshow(img.permute(1, 2, 0).clamp(0, 1))
    ax1.set_title("image")
    ax2.imshow(rgb, interpolation="nearest")
    ax2.set_title(f"PCA des pixels {tuple(rgb.shape[:2])}")
    for ax in (ax1, ax2):
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
