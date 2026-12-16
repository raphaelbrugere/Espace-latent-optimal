"""Configs nommees des necks et des tetes, et leur construction sur un backbone.

    configs/neck/<nom>.yaml   config partielle d'un neck (models/necks/)
    configs/head/<nom>.yaml   config partielle d'une tete (models/heads/)

Leurs noms sont les parties <neck> et <tete> du dossier d'entrainement
(downstream/<tache>-<neck>-<tete>-<date>/, voir docs/HUB.md). Pour essayer
une variante : `neck.channels=128` en ligne de commande (le dossier garde le nom du neck) ;
une variante retenue merite sa propre config, donc son propre nom.
"""

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from latentopt.data.paths import PROJECT_ROOT
from latentopt.models.contract import Downstream, check_pair

CONFIGS = PROJECT_ROOT / "configs"
GROUPS = ("neck", "head")


def path_of(group: str, name: str) -> Path:
    """Chemin du fichier de config `<group>/<name>.yaml`."""

    return CONFIGS / group / f"{name}.yaml"


def load(group: str, name: str) -> DictConfig:
    """Config `name` du groupe `neck` ou `head` ; FileNotFoundError si elle n'existe pas."""

    if group not in GROUPS:
        raise ValueError(f"groupe {group!r} : attendu l'un de {GROUPS}")

    path = path_of(group, name)

    if not path.exists():
        # Les configs existantes, pour que le message d'erreur les montre
        known = sorted(p.stem for p in (CONFIGS / group).glob("*.yaml"))
        raise FileNotFoundError(f"{group} inconnu '{name}', disponibles : {known}")

    return OmegaConf.load(path)


def _call_with(make: Callable[..., nn.Module], available: dict[str, Any]) -> nn.Module:
    """Appelle `make` (classe ou config partielle) avec les seuls arguments qu'il demande."""
    params = inspect.signature(make).parameters

    return make(**{k: v for k, v in available.items() if k in params})


def make_neck(make: Callable[..., nn.Module], backbone: nn.Module) -> nn.Module:
    """Construit un neck depuis sa config partielle (`_partial_: true`) : ne lui passe, parmi
    feature_info / embed_dim, que ce que son constructeur demande."""
    return _call_with(
        make,
        {"feature_info": backbone.feature_info, "embed_dim": backbone.embed_dim},
    )


def make_head(make: Callable[..., nn.Module], neck: nn.Module, num_classes: int) -> nn.Module:
    """Construit une tete depuis sa config partielle : ne lui passe, parmi in_dim (sortie du
    neck) / num_classes, que ce que son constructeur demande."""
    return _call_with(
        make,
        {
            "in_dim": neck.out_dim,
            "num_classes": num_classes,
        },
    )


def build_neck(cfg: DictConfig, backbone: nn.Module) -> nn.Module:
    """Neck de cette config, sur ce backbone."""

    # instantiate rend une config partielle (_partial_: true) ; make_neck y ajoute le backbone
    return make_neck(instantiate(cfg), backbone)


def build_head(cfg: DictConfig, neck: nn.Module, num_classes: int) -> nn.Module:
    """Tete de cette config, sur la sortie de ce neck ; ValueError si les formes different."""
    head = make_head(
        instantiate(cfg),
        neck,
        num_classes,
    )

    # make_head ne verifie pas les formes : check_pair echoue tot si neck et tete ne concordent pas
    check_pair(neck, head)

    return head


def build(neck: DictConfig, head: DictConfig, backbone: nn.Module, num_classes: int) -> Downstream:
    """Neck puis tete, construits dans cet ordre (voir `Downstream`).
    Utilise par lo train et lo eval ; un neck repris se charge ensuite (`checkpoints.load_neck`)."""

    # Le neck d'abord : la tete a besoin de sa sortie (out_dim) pour etre construite
    built = build_neck(neck, backbone)

    return Downstream(
        built,
        build_head(head, built, num_classes),
    )
