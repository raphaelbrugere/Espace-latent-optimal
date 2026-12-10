"""Vues du pre-entrainement LeJEPA : V vues augmentees i.i.d. de chaque image.

Deux facons de calculer les memes vues :
- par defaut, tout dans les workers du DataLoader (CPU), image par image ;
- `on_gpu=True` (`env.augment_on_gpu`) : les workers ne font que recadrer, retourner et
  passer en uint8, etapes legeres et propres a la taille de chaque image. `GpuAugment` fait
  le reste sur le lot de vues, sur le GPU : couleur, niveaux de gris, flou, solarisation,
  environ 80 % du travail des workers, qui freinent les petits backbones.

Les deux suivent la meme distribution, mais pas les memes tirages : a graine egale, les vues
different. L'empreinte (`fingerprint`) distingue donc les deux modes.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torchvision.transforms import v2

# Fonctions internes de torchvision, celles de F.adjust_hue : un test verifie qu'on retrouve
# le resultat de F.adjust_hue
from torchvision.transforms.v2.functional._color import _hsv_to_rgb, _rgb_to_hsv

from latentopt.data.transforms import digest

# Arguments de ColorJitter, dans l'ordre de sa signature (les tirages en dependent)
JITTER = MappingProxyType({"brightness": 0.8, "contrast": 0.8, "saturation": 0.8, "hue": 0.2})


class MultiViewTransform:
    """(image PIL, label) -> ((V, 3, size, size), label) : V vues i.i.d. sous les
    augmentations LeJEPA. Signature conjointe des transforms de `data/` : s'utilise avec
    `data.datasets.base.Subset`. Le label ne sert qu'a la sonde en ligne.

    Les defauts sont ceux de la baseline ; `configs/method/lejepa.yaml` (cle `augment`) les
    repete et fait foi. L'ordre des transforms et des `RandomApply` est celui des tirages
    aleatoires : le changer change les vues a graine egale.

    `on_gpu=True` : vues uint8 seulement recadrees et retournees ; `gpu` (un `GpuAugment`)
    fait le reste sur le lot. Sinon `gpu` vaut None et les vues sont pretes (float32, [0, 1]).
    """

    def __init__(
        self,
        size: int = 128,
        num_views: int = 4,
        crop_scale: Sequence[float] = (0.08, 1.0),
        jitter: Mapping[str, float] = JITTER,
        jitter_p: float = 0.8,
        grayscale_p: float = 0.2,
        blur_kernel_size: int = 7,
        blur_sigma: Sequence[float] = (0.1, 2.0),
        blur_p: float = 0.5,
        solarize_threshold: int = 128,
        solarize_p: float = 0.1,
        hflip_p: float = 0.5,
        on_gpu: bool = False,
    ) -> None:
        self.num_views = num_views

        # Le repr des RandomApply ne donne pas `p` : les parametres entrent aussi dans l'empreinte
        self.params = {
            "size": size,
            "crop_scale": tuple(crop_scale),
            "jitter": dict(jitter),
            "jitter_p": jitter_p,
            "grayscale_p": grayscale_p,
            "blur_kernel_size": blur_kernel_size,
            "blur_sigma": tuple(blur_sigma),
            "blur_p": blur_p,
            "solarize_threshold": solarize_threshold,
            "solarize_p": solarize_p,
            "hflip_p": hflip_p,
        }

        if on_gpu:
            # Le flip passe avant les etapes du GPU, qu'il ne change pas (operations pixel par
            # pixel, moyenne sur toute l'image, noyau de flou symetrique) : meme distribution.
            self.augment = v2.Compose(
                [
                    v2.RandomResizedCrop(size, scale=tuple(crop_scale)),
                    v2.RandomHorizontalFlip(p=hflip_p),
                    v2.ToImage(),  # uint8 : 4 fois moins a copier vers le GPU que du float32
                ]
            )
            self.gpu = GpuAugment(
                jitter,
                jitter_p,
                grayscale_p,
                blur_kernel_size,
                blur_sigma,
                blur_p,
                solarize_threshold,
                solarize_p,
            )

        else:
            self.gpu = None
            self.augment = v2.Compose(
                [
                    v2.RandomResizedCrop(size, scale=tuple(crop_scale)),
                    v2.RandomApply([v2.ColorJitter(**jitter)], p=jitter_p),
                    v2.RandomGrayscale(p=grayscale_p),
                    v2.RandomApply(
                        [v2.GaussianBlur(kernel_size=blur_kernel_size, sigma=tuple(blur_sigma))],
                        p=blur_p,
                    ),
                    v2.RandomSolarize(threshold=solarize_threshold, p=solarize_p),
                    v2.RandomHorizontalFlip(p=hflip_p),
                    v2.ToImage(),
                    v2.ToDtype(torch.float32, scale=True),  # [0, 1] : le backbone normalise
                ]
            )

    def fingerprint(self) -> str:
        """Empreinte des augmentations (etapes et parametres), comme `Pipeline.fingerprint`."""
        text = f"{self.params} | {self.augment!r}"
        if self.gpu is not None:  # rien d'ajoute sur CPU : l'empreinte des runs passes est gardee
            text += f" | gpu : {self.gpu!r}"
        return digest(text)

    def __call__(self, img: Any, label: int) -> tuple[Tensor, int]:
        return torch.stack([self.augment(img) for _ in range(self.num_views)]), label


class GpuAugment:
    """Vues uint8 (..., 3, H, W) -> float32 dans [0, 1], meme forme : la fin des
    augmentations de `MultiViewTransform`, appliquee au lot entier sur son device.

    Dans l'ordre : ColorJitter (luminosite, contraste, saturation, teinte, dans un ordre tire
    au hasard), niveaux de gris, flou gaussien, solarisation. Chaque vue a ses propres
    tirages, comme sur CPU (un `RandomApply` de torchvision applique a un lot tirerait les
    memes parametres pour toutes les vues). Les etapes sont les fonctions `adjust_*`,
    `grayscale`, `gaussian_blur` et `solarize` ci-dessous : formules de torchvision sur des
    images float, verifiees contre lui par les tests.
    """

    def __init__(
        self,
        jitter: Mapping[str, float],
        jitter_p: float,
        grayscale_p: float,
        blur_kernel_size: int,
        blur_sigma: Sequence[float],
        blur_p: float,
        solarize_threshold: int,
        solarize_p: float,
    ) -> None:

        # Plages des facteurs, calculees et validees par torchvision (None : etape absente)
        ranges = v2.ColorJitter(**jitter)
        self.jitter_steps = [
            (adjust_brightness, ranges.brightness),
            (adjust_contrast, ranges.contrast),
            (adjust_saturation, ranges.saturation),
            (adjust_hue, ranges.hue),
        ]

        self.jitter_p, self.grayscale_p = jitter_p, grayscale_p
        self.blur_kernel_size, self.blur_sigma, self.blur_p = blur_kernel_size, blur_sigma, blur_p
        self.solarize_threshold = solarize_threshold / 255  # seuil uint8 -> image dans [0, 1]
        self.solarize_p = solarize_p

    def __repr__(self) -> str:
        ranges = [r for _, r in self.jitter_steps]
        return (
            f"GpuAugment(jitter={ranges}, jitter_p={self.jitter_p}, "
            f"grayscale_p={self.grayscale_p}, blur_kernel_size={self.blur_kernel_size}, "
            f"blur_sigma={tuple(self.blur_sigma)}, blur_p={self.blur_p}, "
            f"solarize_threshold={self.solarize_threshold}, solarize_p={self.solarize_p})"
        )

    def __call__(self, views: Tensor) -> Tensor:
        shape = views.shape
        x = views.reshape(-1, *shape[-3:]).float().div(255)  # (B, 3, H, W), comme ToDtype
        n, device = len(x), x.device

        # En float32 meme sous bf16-mixed : l'autocast arrondirait le flou (conv2d)
        with torch.autocast(device.type, enabled=False):
            x = self.color_jitter(x)
            x = apply_where(x, draw(n, self.grayscale_p, device), grayscale_rgb)
            sigma = uniform(n, self.blur_sigma, device)
            blurred = draw(n, self.blur_p, device)
            x = apply_where(x, blurred, gaussian_blur, self.blur_kernel_size, sigma)
            solarized = draw(n, self.solarize_p, device)
            x = apply_where(x, solarized, solarize, self.solarize_threshold)

        # Les arrondis float32 (teinte, flou) peuvent sortir de [0, 1] d'un cheveu
        return x.clamp_(0, 1).reshape(shape)

    def color_jitter(self, x: Tensor) -> Tensor:
        """ColorJitter applique a chaque vue avec la probabilite `jitter_p` : un facteur par
        vue et par etape, et un ordre des 4 etapes propre a chaque vue."""
        n, device = len(x), x.device
        jittered = draw(n, self.jitter_p, device)
        factors = [None if r is None else uniform(n, r, device) for _, r in self.jitter_steps]
        order = torch.rand(n, 4, device=device).argsort(dim=1)  # une permutation par vue
        for position in range(4):
            for step, (adjust, bounds) in enumerate(self.jitter_steps):
                if bounds is None:
                    continue
                chosen = jittered & (order[:, position] == step)  # vues ou `step` passe ici
                x = apply_where(x, chosen, adjust, factors[step])
        return x


# --- tirages et application a une partie du lot --------------------------------------------


def draw(n: int, p: float, device: torch.device) -> Tensor:
    """(n,) bool : chaque vue tiree avec la probabilite p (le `RandomApply` de chaque vue)."""
    return torch.rand(n, device=device) < p


def uniform(n: int, bounds: Sequence[float], device: torch.device) -> Tensor:
    """(n,) : un tirage uniforme par vue dans [bounds[0], bounds[1]]."""
    low, high = bounds
    return torch.empty(n, device=device).uniform_(low, high)


def apply_where(x: Tensor, chosen: Tensor, fn: Callable, *args: Any) -> Tensor:
    """Applique `fn` aux seules vues choisies (`chosen` (B,) bool), en place dans `x` (sans
    copie du lot) ; un argument tensoriel de taille B donne une valeur par vue, et est filtre
    comme `x`."""
    if not chosen.any():
        return x
    args = tuple(a[chosen] if isinstance(a, Tensor) and len(a) == len(x) else a for a in args)
    x[chosen] = fn(x[chosen], *args)
    return x


# --- etapes, sur des vues float (B, 3, H, W) dans [0, 1], un facteur (B,) par vue ---------
# Memes formules que torchvision.transforms.v2.functional sur des images float.


def per_view(factor: Tensor) -> Tensor:
    """(B,) -> (B, 1, 1, 1) : un facteur par vue, diffuse sur ses pixels."""
    return factor.view(-1, 1, 1, 1)


def blend(image: Tensor, other: Tensor, ratio: Tensor) -> Tensor:
    """ratio * image + (1 - ratio) * other, borne a [0, 1] (`_blend` de torchvision)."""
    ratio = per_view(ratio)
    return (ratio * image + (1 - ratio) * other).clamp(0, 1)


def grayscale(x: Tensor) -> Tensor:
    """(B, 3, H, W) -> (B, 1, H, W) : luminance, avec les poids de torchvision."""
    r, g, b = x.unbind(dim=-3)
    return (0.2989 * r + 0.587 * g + 0.114 * b).unsqueeze(-3)


def grayscale_rgb(x: Tensor) -> Tensor:
    """Niveaux de gris sur 3 canaux identiques (`RandomGrayscale`)."""
    return grayscale(x).expand_as(x)


def adjust_brightness(x: Tensor, factor: Tensor) -> Tensor:
    """Multiplie la luminosite de chaque vue par son facteur."""
    return (x * per_view(factor)).clamp(0, 1)


def adjust_contrast(x: Tensor, factor: Tensor) -> Tensor:
    """Melange avec le gris moyen de chaque vue."""
    mean = grayscale(x).mean(dim=(-3, -2, -1), keepdim=True)
    return blend(x, mean, factor)


def adjust_saturation(x: Tensor, factor: Tensor) -> Tensor:
    """Melange avec la version en niveaux de gris de chaque vue."""
    return blend(x, grayscale(x), factor)


def adjust_hue(x: Tensor, shift: Tensor) -> Tensor:
    """Tourne la teinte de `shift` (fraction du cercle chromatique) : RGB -> HSV -> RGB."""
    h, s, v = _rgb_to_hsv(x).unbind(dim=-3)
    h = (h + shift.view(-1, 1, 1)).remainder(1.0)
    return _hsv_to_rgb(torch.stack((h, s, v), dim=-3))


def gaussian_blur(x: Tensor, kernel_size: int, sigma: Tensor) -> Tensor:
    """Flou gaussien carre, un sigma par vue : bords en miroir, comme torchvision."""
    n, c, height, width = x.shape

    # Noyau 1D de torchvision (`_get_gaussian_kernel1d`), un par vue : (n, k)
    lim = (kernel_size - 1) / (2.0 * math.sqrt(2.0))
    t = torch.linspace(-lim, lim, steps=kernel_size, device=x.device)
    kernel1d = torch.softmax(-(t / sigma.view(-1, 1)).pow(2), dim=1)
    kernel2d = kernel1d.unsqueeze(-1) * kernel1d.unsqueeze(-2)  # (n, k, k)

    # Une seule convolution groupee : un groupe par canal de chaque vue, chacun son noyau
    weight = kernel2d.repeat_interleave(c, dim=0).unsqueeze(1)  # (n * c, 1, k, k)
    pad = kernel_size // 2
    padded = F.pad(x.reshape(1, n * c, height, width), [pad, pad, pad, pad], mode="reflect")
    return F.conv2d(padded, weight, groups=n * c).reshape(n, c, height, width)


def solarize(x: Tensor, threshold: float) -> Tensor:
    """Inverse les pixels au-dessus du seuil."""
    return torch.where(x >= threshold, 1 - x, x)
