"""Affiche un element d'un dataset en 4 panneaux : image, classe, boites, segmentation.

Generique : les taches (cls, seg, det) viennent de `DatasetSpec.tasks()`. Une tache absente du
dataset affiche None. Les autres taches cherchent le meme element par identifiant, pour montrer
la meme image quand le dataset le permet ; sinon le panneau affiche None.

    uv run python projects/exploring-datasets/src/dataset_sample.py oxford_pets 42
"""

import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from latentopt.data.datasets.base import Subset
from latentopt.data.datasets.registry import BY_NAME

SPLIT = "train"
TASKS = ("cls", "seg", "det")  # ordre d'affichage et de choix de l'image de reference
PALETTE = plt.get_cmap("tab10")  # une couleur stable par classe de segmentation
MASK_OPACITY = 0.45  # opacite du masque de segmentation sur l'image


# --- lecture des elements ------------------------------------------------------------------


def identity(img: Any, target: Any) -> tuple[Any, Any]:
    """Transform neutre : le Subset renvoie l'image PIL brute et sa cible."""
    return img, target


def build(name: str, task: str, split: str = SPLIT) -> Subset | None:
    """Subset brut (image PIL, cible) de la tache, ou None si le dataset ne l'a pas."""
    tasks = BY_NAME[name].tasks()
    if task not in tasks:
        return None
    return tasks[task](split, identity)


def element(subset: Subset, i: int) -> tuple[Any, Any, str]:
    """(image, cible, identifiant) de l'element i du subset."""
    img, target = subset[i]
    return img, target, subset.source.ids()[subset.indices[i]]


def position(subset: Subset, ident: str) -> int | None:
    """Position dans le subset de l'element d'identifiant `ident`, ou None."""
    ids = subset.source.ids()
    lookup = {ids[idx]: k for k, idx in enumerate(subset.indices)}
    return lookup.get(ident)


def size(name: str, split: str = SPLIT) -> int:
    """Nombre d'elements de la tache de reference (la premiere disponible)."""
    tasks = BY_NAME[name].tasks()
    ref = next(t for t in TASKS if t in tasks)
    return len(build(name, ref, split))


# --- noms de classes -----------------------------------------------------------------------


def class_names(subset: Subset) -> list[str] | None:
    """Noms des classes si la source les expose (torchvision), sinon None."""
    for obj in (subset.source, getattr(subset.source, "ds", None)):
        names = getattr(obj, "classes", None) or getattr(obj, "class_names", None)
        if names is not None:
            return list(names)
    return None


def label_text(names: list[str] | None, label: Any) -> str:
    """Texte d'une classe : `nom (numero)` si les noms sont connus, sinon `classe numero`."""
    k = int(label)
    if not names:
        return f"classe {k}"
    name = names[k]
    if isinstance(name, (tuple, list)):  # torchvision donne parfois plusieurs synonymes
        name = " / ".join(name)
    return f"{name} ({k})"


# --- les 4 panneaux ------------------------------------------------------------------------


def draw_none(ax: Axes) -> None:
    """Panneau d'une tache absente : seulement le texte None, sans image."""
    ax.text(0.5, 0.5, "None", ha="center", va="center", fontsize=18)


def draw_class(ax: Axes, names: list[str] | None, label: Any) -> None:
    """Panneau classe : le texte de la classe, centre."""
    ax.text(0.5, 0.5, label_text(names, label), ha="center", va="center", fontsize=18, wrap=True)


def draw_boxes(ax: Axes, img: Any, target: dict[str, Any], names: list[str] | None) -> None:
    """Panneau boites : l'image, un rectangle rouge par boite et son label au-dessus."""
    ax.imshow(np.asarray(img))
    boxes = target["box"].as_subclass(torch.Tensor).reshape(-1, 4)
    for x1, y1, x2, y2 in boxes.tolist():
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", lw=2))
        text = label_text(names, target["label"])
        ax.text(x1, y1, text, color="red", fontsize=10, va="bottom")


def draw_segmentation(ax: Axes, img: Any, mask: Any) -> None:
    """Panneau segmentation : l'image, puis le masque en couleur par classe, semi-transparent."""
    ax.imshow(np.asarray(img))
    mask = mask.as_subclass(torch.Tensor).numpy()
    overlay = np.zeros((*mask.shape, 4))  # RGBA, transparent la ou rien n'est dessine
    for k in np.unique(mask):
        overlay[mask == k] = (*PALETTE(int(k) % 10)[:3], MASK_OPACITY)
    ax.imshow(overlay)


# --- assemblage ----------------------------------------------------------------------------


def show(name: str, index: int, split: str = SPLIT) -> Figure:
    """Trace les 4 panneaux pour l'element `index` ; renvoie la figure."""
    # Les taches que le dataset propose, et l'element de reference (cls, sinon seg, sinon det)
    subsets = {t: build(name, t, split) for t in TASKS}
    subsets = {t: s for t, s in subsets.items() if s is not None}
    ref = next(iter(subsets))
    img, _, ident = element(subsets[ref], index)

    # (image, cible) de chaque tache pour ce meme identifiant ; None si la tache ou l'element
    # manque. Chaque panneau garde l'image de sa tache : elle peut differer (datasets synthetiques)
    found = {}
    for t, s in subsets.items():
        pos = position(s, ident)
        found[t] = None if pos is None else element(s, pos)[:2]

    # Quatre panneaux sur une ligne
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
    fig.suptitle(f"{name} | {split} | index {index} | id {ident}")

    # Panneau 1 : l'image de reference, avec ses axes en pixels
    axes[0].imshow(np.asarray(img))
    axes[0].set_title("image")

    # Panneaux 2 a 4 : sans axes, avec None quand la tache manque
    for ax, title in zip(axes[1:], ("classe", "boites", "segmentation"), strict=True):
        ax.axis("off")
        ax.set_title(title)

    # Panneau 2 : la classe, en texte
    if found.get("cls") is None:
        draw_none(axes[1])
    else:
        draw_class(axes[1], class_names(subsets["cls"]), found["cls"][1])

    # Panneau 3 : les boites et leur label
    if found.get("det") is None:
        draw_none(axes[2])
    else:
        det_img, det_target = found["det"]
        draw_boxes(axes[2], det_img, det_target, class_names(subsets["det"]))

    # Panneau 4 : le masque de segmentation
    if found.get("seg") is None:
        draw_none(axes[3])
    else:
        seg_img, seg_mask = found["seg"]
        draw_segmentation(axes[3], seg_img, seg_mask)

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    dataset_name, element_index = sys.argv[1], int(sys.argv[2])
    show(dataset_name, element_index)
    plt.show()
