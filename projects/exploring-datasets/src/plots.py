"""Trace les augmentations et les vues LeJEPA d'une image, avec les parametres tires dessous.

    plot_augmentations(img, {"crop": v2.RandomResizedCrop(128), ...})   # une colonne chacune
    plot_views(img, num_views=4, crop_scale=(0.2, 1.0), jitter_p=1.0)   # V vues, au choix

Les augmentations sont appliquees une a une pour pouvoir noter ce qui a ete tire : zone du
crop, facteurs du jitter, sigma du flou... Pour les vues, les etapes reproduisent celles de
`MultiViewTransform`, dans le meme ordre et avec les memes parametres, mais pas les memes
tirages. Tout se calcule sur CPU.
`random_image` prend une image brute au hasard dans un dataset du projet.
"""

import random
import textwrap
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PIL import Image
from torch import Tensor
from torchvision.transforms import v2

from latentopt.data.datasets.registry import BY_NAME
from latentopt.methods.views import JITTER, MultiViewTransform

TASKS = ("cls", "seg", "det")  # premiere tache disponible = source de l'image
JITTER_NAMES = ("luminosite", "contraste", "saturation", "teinte")  # ordre de ColorJitter
JITTER_KEYS = ("brightness_factor", "contrast_factor", "saturation_factor", "hue_factor")

# Parametres par defaut des vues : ceux de la baseline, lus dans MultiViewTransform
DEFAULTS: dict[str, Any] = MultiViewTransform().params

# Augmentations demandables par leur nom : size -> transform torchvision (p = 1 pour les voir)
PRESETS: dict[str, Callable[[int], v2.Transform]] = {
    "crop": lambda size: v2.RandomResizedCrop(size, scale=DEFAULTS["crop_scale"]),
    "flip": lambda size: v2.RandomHorizontalFlip(p=1.0),
    "jitter": lambda size: v2.ColorJitter(**JITTER),
    "grayscale": lambda size: v2.RandomGrayscale(p=1.0),
    "blur": lambda size: v2.GaussianBlur(kernel_size=7, sigma=DEFAULTS["blur_sigma"]),
    "solarize": lambda size: v2.RandomSolarize(threshold=128, p=1.0),
}


# --- images --------------------------------------------------------------------------------


def identity(img: Any, target: Any) -> tuple[Any, Any]:
    """Transform neutre : le Subset renvoie l'image PIL brute et sa cible."""
    return img, target


def random_image(
    name: str, split: str = "train", index: int | None = None
) -> tuple[Image.Image, int]:
    """Image brute d'un dataset, tiree au hasard (ou a `index`) ; renvoie (image, index)."""
    tasks = BY_NAME[name].tasks()
    task = next(t for t in TASKS if t in tasks)
    subset = tasks[task](split, identity)
    if index is None:
        index = random.randrange(len(subset))
    img, _ = subset[index]
    return img, index


def to_array(x: Image.Image | Tensor) -> np.ndarray:
    """Image PIL ou tenseur (3, H, W), uint8 ou float dans [0, 1], en tableau (H, W, 3)."""
    if isinstance(x, Image.Image):
        return np.asarray(x.convert("RGB"))
    arr = x.detach().cpu()
    if arr.dtype == torch.uint8:
        arr = arr.float() / 255
    return arr.clamp(0, 1).permute(1, 2, 0).numpy()


def draw_cell(ax: Axes, img: Image.Image | Tensor, title: str | None, note: str) -> None:
    """Une case : l'image, un titre optionnel, et la legende des parametres dessous."""
    ax.imshow(to_array(img))
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    if title:
        ax.set_title(title)
    wrapped = "\n".join(textwrap.fill(line, 34) for line in note.split("\n"))  # reste dans la case
    ax.set_xlabel(wrapped, fontsize=8)


# --- une augmentation, avec ses parametres tires -------------------------------------------


def describe(aug: v2.Transform, params: dict[str, Any]) -> str:
    """Parametres tires par une augmentation, en une ligne lisible."""
    if isinstance(aug, v2.RandomResizedCrop):
        size = f"{params['width']}x{params['height']}"
        return f"crop : zone {size} en ({params['left']}, {params['top']})"
    if isinstance(aug, v2.ColorJitter):
        ordered = [i for i in params["fn_idx"].tolist() if params[JITTER_KEYS[i]] is not None]
        factors = ", ".join(f"{JITTER_NAMES[i]} {params[JITTER_KEYS[i]]:.2f}" for i in ordered)
        return f"jitter : {factors}"
    if isinstance(aug, v2.GaussianBlur):
        return f"flou : sigma {params['sigma'][0]:.2f}"
    if isinstance(aug, v2.RandomHorizontalFlip):
        return "flip : retourne"
    if isinstance(aug, v2.RandomGrayscale):
        return "niveaux de gris"
    if isinstance(aug, v2.RandomSolarize):
        return f"solarisation : seuil {aug.threshold}"
    return type(aug).__name__


def apply_traced(aug: Callable, img: Any) -> tuple[Any, str]:
    """Applique `aug` et renvoie (resultat, parametres tires). Une augmentation torchvision a
    p = 1 passe par ses parametres, pour les noter ; sinon elle est appliquee telle quelle."""
    traceable = isinstance(aug, v2.Transform) and getattr(aug, "p", 1.0) >= 1.0
    if traceable and hasattr(aug, "make_params"):
        params = aug.make_params([img])
        return aug.transform(img, params), describe(aug, params)
    return aug(img), f"{type(aug).__name__} (parametres non traces)"


def resolve(
    augmentations: Sequence[str] | Mapping[str, Callable], size: int
) -> dict[str, Callable]:
    """Noms (de `PRESETS`) ou dict nom -> transform, rendu en dict nom -> transform."""
    if isinstance(augmentations, Mapping):
        return dict(augmentations)
    unknown = [a for a in augmentations if a not in PRESETS]
    if unknown:
        raise KeyError(f"augmentations inconnues {unknown}, disponibles : {sorted(PRESETS)}")
    return {name: PRESETS[name](size) for name in augmentations}


def plot_augmentations(
    img: Image.Image,
    augmentations: Sequence[str] | Mapping[str, Callable],
    n_samples: int = 3,
    size: int = 128,
) -> Figure:
    """Une colonne par augmentation demandee, `n_samples` tirages par ligne, les parametres
    tires sous chaque case ; premiere colonne : l'image d'origine. `augmentations` : noms de
    `PRESETS`, ou dict nom -> transform torchvision (avec les parametres de ton choix)."""
    augs = resolve(augmentations, size)

    # Grille : une ligne par tirage, la colonne 0 est l'original
    n_cols = 1 + len(augs)
    fig, axes = plt.subplots(
        n_samples, n_cols, figsize=(3.2 * n_cols, 3.6 * n_samples), squeeze=False
    )

    # Chaque tirage applique chaque augmentation a l'image d'origine
    for row in range(n_samples):
        draw_cell(axes[row][0], img, "original" if row == 0 else None, "")
        for col, (name, aug) in enumerate(augs.items(), start=1):
            out, note = apply_traced(aug, img)
            draw_cell(axes[row][col], out, name if row == 0 else None, note)

    fig.tight_layout()
    return fig


# --- les vues du pre-entrainement, avec leurs parametres tires -----------------------------


def trace_cpu_steps(img: Image.Image, p: dict[str, Any]) -> tuple[Image.Image, list[str]]:
    """Une vue : les etapes CPU de `MultiViewTransform`, dans l'ordre, avec ce qui est tire.
    Chaque etape probabiliste est tiree comme un `RandomApply`."""
    # Le crop est toujours applique
    out, note = apply_traced(v2.RandomResizedCrop(p["size"], scale=p["crop_scale"]), img)
    notes = [note]

    # Les autres etapes, dans l'ordre de MultiViewTransform : (probabilite, transform force a p = 1)
    steps = [
        (p["jitter_p"], lambda: v2.ColorJitter(**p["jitter"])),
        (p["grayscale_p"], lambda: v2.RandomGrayscale(p=1.0)),
        (p["blur_p"], lambda: v2.GaussianBlur(p["blur_kernel_size"], p["blur_sigma"])),
        (p["solarize_p"], lambda: v2.RandomSolarize(p["solarize_threshold"], p=1.0)),
        (p["hflip_p"], lambda: v2.RandomHorizontalFlip(p=1.0)),
    ]

    # Un tirage par etape : si elle est choisie, on l'applique et on note ses parametres
    for prob, make in steps:
        if torch.rand(1) < prob:
            out, note = apply_traced(make(), out)
            notes.append(note)
    return out, notes


def plot_views(img: Image.Image, num_views: int = 4, **params: Any) -> Figure:
    """L'image d'origine puis ses `num_views` vues, avec sous chaque vue ce qui a ete tire
    (crop, jitter, gris, flou, solarisation, flip). `params` : les arguments de
    `MultiViewTransform` (size, crop_scale, jitter, jitter_p, blur_p, ...), les defauts sont
    ceux de la baseline (`DEFAULTS`)."""
    # Parametres : les defauts, surcharges par ceux demandes ; une faute de frappe est signalee
    p = {**DEFAULTS, **params}
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"parametres inconnus {sorted(unknown)}, disponibles : {sorted(DEFAULTS)}")

    # Les vues, avec ce qui a ete tire pour chacune
    traced = [trace_cpu_steps(img, p) for _ in range(num_views)]

    # Original puis vues, sur une ligne, parametres tires sous chaque vue
    fig, axes = plt.subplots(1, 1 + num_views, figsize=(3.2 * (1 + num_views), 4.6), squeeze=False)
    draw_cell(axes[0][0], img, "original", "")
    for i, (view, notes) in enumerate(traced, start=1):
        draw_cell(axes[0][i], view, f"vue {i}", "\n".join(notes) or "aucune augmentation")
    fig.suptitle("Vues du pre-entrainement (MultiViewTransform)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig
