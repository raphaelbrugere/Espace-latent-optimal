"""Traitement des images des taches aval (evaluation et entrainement des tetes).

Regle : `prepare` fait partie du protocole. La modifier change les scores, et invalide le
cache de features, dont la cle contient l'empreinte du pipeline (`fingerprint`).

Un `Pipeline` applique a (image, cible), dans cet ordre :
    augment   aleatoire, entrainement seulement (ex. `hflip()`) ; None a l'evaluation
    prepare   deterministe, toujours : taille et conversion (`center_crop`, `square`)
puis convertit la cible au format du modele. Les etapes sont des transforms torchvision v2 :
la cible (masque `tv_tensors.Mask`, boites `tv_tensors.BoundingBoxes`) suit l'image toute
seule, quelles que soient les augmentations combinees.

Le cache de features calcule toutes les versions d'une augmentation `Enumerate` (voir
`Pipeline.variants`).

Les images sortent en float32 dans [0, 1] : c'est le backbone qui normalise
(models/contract.py). Les vues du pre-entrainement sont ailleurs (methods/views.py).
"""

import hashlib
from dataclasses import dataclass, replace
from typing import Any

import torch
from PIL import Image
from torch import Tensor
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF


class Resize(v2.Resize):
    """`v2.Resize`, sauf pour les masques : plus proche voisin `NEAREST_EXACT`, comme PIL. Le
    mode par defaut de torchvision deplace des pixels de classe, ce qui fausse les masques."""

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Resize, au plus proche voisin pour les masques."""
        if isinstance(inpt, tv_tensors.Mask):
            return TF.resize(inpt, self.size, interpolation=TF.InterpolationMode.NEAREST_EXACT)
        return super().transform(inpt, params)

    def extra_repr(self) -> str:
        """Ajoute le mode d'interpolation des masques au repr."""
        return f"{super().extra_repr()}, masks=nearest_exact"


class ToFloatImage(v2.Transform):
    """Image -> (3, H, W) float32 dans [0, 1] ; la cible n'est pas touchee. Remplace
    `ToImage` + `ToDtype`, dont le repr ne montre pas le type : ici, il apparait dans le repr,
    donc dans l'empreinte du pipeline."""

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Image en float32 dans [0, 1] ; la cible reste inchangee."""
        if isinstance(inpt, (Image.Image, tv_tensors.Image)):
            return TF.to_dtype(TF.to_image(inpt), torch.float32, scale=True)
        return inpt

    def extra_repr(self) -> str:
        """Affiche le type et la plage de sortie."""
        return "float32, [0, 1]"


def center_crop(size: int) -> v2.Compose:
    """Petit cote a `size`, puis crop central carre (classification)."""
    return v2.Compose([Resize(size), v2.CenterCrop(size), ToFloatImage()])


def square(size: int) -> v2.Compose:
    """Resize anisotrope en carre, sans crop : rien n'est coupe (objets centres, masques,
    boites). Les deux axes sont multiplies par des facteurs differents, mais les aires
    d'une intersection et d'une union changent du meme facteur : l'IoU ne bouge pas."""
    return v2.Compose([Resize([size, size]), ToFloatImage()])


def digest(text: str) -> str:
    """Empreinte courte (12 caracteres hexadecimaux) d'un texte : celle des pipelines."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def steps(t: v2.Transform | None) -> str:
    """Etapes d'un transform sur une ligne, `Compose` aplatis : "A > B > C"."""
    if t is None:
        return "aucune"
    if isinstance(t, v2.Compose):
        return " > ".join(steps(c) for c in t.transforms)
    return repr(t)


class Enumerate(v2.Transform):
    """Une augmentation a nombre fini de versions (nom -> transform deterministe) : une
    version tiree au hasard par appel, et le cache de features les calcule toutes."""

    def __init__(self, choices: dict[str, v2.Transform]) -> None:
        super().__init__()
        self.choices = choices

    def extra_repr(self) -> str:
        # Les versions sont dans le repr, donc dans l'empreinte du pipeline
        """Liste les versions, pour l'empreinte du pipeline."""
        return ", ".join(f"{name!r}: {t!r}" for name, t in self.choices.items())

    def forward(self, *inputs: Any) -> Any:
        names = list(self.choices)
        name = names[int(torch.randint(len(names), ()))]
        return self.choices[name](*inputs)


def hflip() -> Enumerate:
    """Retournement horizontal une fois sur deux : versions "" (inchangee) et "flip"."""
    return Enumerate({"": v2.Identity(), "flip": v2.RandomHorizontalFlip(p=1.0)})


def to_model_target(target: Any, size: tuple[int, int]) -> Any:
    """Cible torchvision -> format du modele : label int inchange ; masque -> (H, W) int64 ;
    {"box": BoundingBoxes (1, 4) en pixels, "label"} -> {"box": (4,) xyxy dans [0, 1],
    "label": tenseur int64}. `size` : (H, W) de l'image au moment de la conversion.
    La normalisation des boites suit la convention de docs/DATASETS.md."""
    if isinstance(target, tv_tensors.Mask):
        return target.as_subclass(Tensor).to(torch.int64)
    if isinstance(target, dict):
        if not target["box"].is_floating_point():
            raise TypeError(
                "boites entieres : torchvision les arrondit a chaque transform, perdant de la "
                "precision ; les creer en float32 dans la source"
            )
        h, w = size
        box = target["box"].as_subclass(Tensor)[0] / torch.tensor([w, h, w, h])
        return {"box": box.clamp(0, 1), "label": torch.tensor(target["label"])}
    return target


@dataclass(frozen=True)
class Pipeline:
    """(image PIL, cible torchvision) -> (image (3, size, size) float32 [0, 1], cible du
    modele).

    `native_target=True` : seule l'image est preparee, la cible garde sa resolution d'origine
    (evaluation de la segmentation). La tete produit ses logits a la resolution de l'image
    preparee ; la metrique les remonte a la resolution de la cible. Une tete qui perd en
    resolution est donc penalisee."""

    prepare: v2.Transform
    augment: v2.Transform | None = None
    native_target: bool = False

    def __call__(self, img: Image.Image, target: Any) -> tuple[Tensor, Any]:
        if self.augment is not None:
            img, target = self.augment(img, target)
        if self.native_target:
            img = self.prepare(img)
        else:
            img, target = self.prepare(img, target)
        return img, to_model_target(target, tuple(img.shape[-2:]))

    def variants(self) -> dict[str, "Pipeline"]:
        """Versions deterministes a extraire dans le cache : une par choix d'une
        augmentation `Enumerate`, une seule sans augmentation."""
        if self.augment is None:
            return {"": self}
        if not isinstance(self.augment, Enumerate):
            raise NotImplementedError(
                f"augmentation non enumerable ({type(self.augment).__name__}) : le cache de "
                "features ne sait calculer que les versions d'un `Enumerate`"
            )
        return {name: replace(self, augment=t) for name, t in self.augment.choices.items()}

    def __repr__(self) -> str:
        native = ", cible a sa resolution d'origine" if self.native_target else ""
        return f"Pipeline(augment: {steps(self.augment)} | prepare: {steps(self.prepare)}{native})"

    def fingerprint(self) -> str:
        """Empreinte du repr (chaque etape et ses parametres) : change des que le traitement
        change, donc des que les features ou les scores peuvent changer."""
        return digest(repr(self))


def collate_native(batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, list[Tensor]]:
    """Images de taille commune, masques a leur resolution native : liste, pas de stack."""
    return torch.stack([x for x, _ in batch]), [y for _, y in batch]
