"""Sauvegarde et chargement des checkpoints du neck et de la tete.

    neck.pt   poids du neck, empreinte du backbone, empreinte du neck, nombre de parametres
    head.pt   poids de la tete seule, empreintes du backbone et du neck, nombre de parametres

Le backbone est gele pendant l'entrainement des tetes, et le neck aussi quand il est repris
d'un entrainement precedent : chaque fichier enregistre les empreintes (`weights_hash`) des
poids sur lesquels il a ete appris.
"""

import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from latentopt.models.contract import count_params, weights_hash


def _save(module: nn.Module, path: str | Path, seed: int, **fields: Any) -> None:
    """Ecrit le checkpoint : poids, nombre de parametres, graine et ligne de commande."""
    payload = {
        "state_dict": module.state_dict(),
        "params": count_params(module),
        "seed": seed,
    }

    # argv : la commande de lancement, pour retrouver comment ce checkpoint a ete produit
    torch.save(
        payload | {"argv": sys.argv} | fields,
        path,
    )


def save_neck(
    neck: nn.Module, path: str | Path, backbone: nn.Module, seed: int, **extra: Any
) -> str:
    """Ecrit neck.pt et renvoie l'empreinte du neck."""
    sha = weights_hash(neck)

    _save(
        neck,
        path,
        seed,
        backbone_sha256=weights_hash(backbone),
        neck_sha256=sha,
        **extra,
    )

    return sha


def save_head(
    head: nn.Module,
    path: str | Path,
    backbone: nn.Module,
    neck: nn.Module,
    seed: int,
    **extra: Any,
) -> str:
    """Ecrit head.pt et renvoie l'empreinte du backbone."""
    sha = weights_hash(backbone)

    _save(
        head,
        path,
        seed,
        backbone_sha256=sha,
        neck_sha256=weights_hash(neck),
        **extra,
    )

    return sha


def load_neck(neck: nn.Module, path: str | Path, backbone: nn.Module) -> dict[str, Any]:
    """Charge les poids d'un neck ; ValueError (poids charges quand meme) s'ils ne
    correspondent pas a leur empreinte ou ont ete appris sur un autre backbone."""

    # weights_only=False : le checkpoint contient aussi la config du neck (OmegaConf)
    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )
    # L'empreinte se calcule sur les poids charges : on charge d'abord, on verifie ensuite
    neck.load_state_dict(ckpt["state_dict"])

    if ckpt.get("neck_sha256") != weights_hash(neck):
        raise ValueError(f"{path} : poids differents de l'empreinte enregistree")

    if ckpt.get("backbone_sha256") != weights_hash(backbone):
        raise ValueError(f"{path} : neck entraine sur un autre backbone que celui charge")

    return ckpt


def load_head(
    head: nn.Module, path: str | Path, backbone: nn.Module, neck: nn.Module
) -> dict[str, Any]:
    """Charge les poids d'une tete ; ValueError (poids charges quand meme) si elle a ete
    entrainee sur un autre backbone ou un autre neck que ceux donnes."""

    # weights_only=False : le checkpoint contient aussi la config du neck (OmegaConf)
    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )
    # L'empreinte se calcule sur les poids charges : on charge d'abord, on verifie ensuite
    head.load_state_dict(ckpt["state_dict"])

    if ckpt.get("backbone_sha256") != weights_hash(backbone):
        raise ValueError(f"{path} : tete entrainee sur un autre backbone que celui charge")

    if ckpt.get("neck_sha256") != weights_hash(neck):
        raise ValueError(f"{path} : tete entrainee sur un autre neck que celui charge")

    return ckpt
