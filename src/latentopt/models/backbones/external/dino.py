"""Poids DINO (Caron et al., 2021) du ViT-S/8, auto-supervises sur ImageNet-1k.

Ce module ne definit aucun reseau : il telecharge les poids (`download`, appele par
`lo data prepare`) et les charge dans un `TimmViT` (`archs/vit.py`).

Les poids sont ceux de la revision `REVISION` du depot HF : le commit est epingle, un push sur
le depot ne change pas silencieusement le backbone de reference.
"""

from pathlib import Path

import torch.nn as nn
from safetensors.torch import load_file
from timm.models.vision_transformer import checkpoint_filter_fn

from latentopt.data.paths import models_root
from latentopt.models.backbones.archs.vit import TimmViT

NAME = "dino_vits8"
REPO, FILE = "timm/vit_small_patch8_224.dino", "model.safetensors"
REVISION = "35030b73013bb9fcbf66a5b542b96a7e2fd9ec9e"


def local_path() -> Path:
    """Chemin local du fichier de poids, sous `models_root()`."""
    return models_root() / NAME / FILE


def download() -> Path:
    """Telecharge les poids depuis Hugging Face et renvoie leur chemin local."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, FILE, revision=REVISION, local_dir=models_root() / NAME))


def load_into(model: TimmViT, path: Path) -> None:
    """Charge strictement le safetensors timm (cles remappees par `checkpoint_filter_fn`).

    Seul `model.vit` est charge : les buffers `mean` / `std` (statistiques ImageNet, celles de
    DINO) restent ceux du TimmViT."""
    if not path.exists():
        raise FileNotFoundError(f"{path} absent : lance `uv run lo data prepare {NAME}`")

    state_dict = checkpoint_filter_fn(load_file(str(path)), model.vit)
    # strict : une cle manquante ou en trop signale un mauvais fichier, on ne charge pas a moitie
    model.vit.load_state_dict(state_dict, strict=True)


def dino_vits8(
    img_size: int = 128,
    blocks: tuple[int, ...] = (2, 5, 8, 11),
    drop_path_rate: float = 0.0,
    grad_checkpointing: bool = False,
) -> nn.Module:
    """Construit le ViT-S/8 DINO avec ses poids locaux ; FileNotFoundError s'ils manquent."""

    # Pas de projection : `embed` est le token CLS, comme dans l'evaluation DINO
    model = TimmViT(
        "vit_small_patch8_224",
        img_size=img_size,
        embed_dim=None,
        blocks=blocks,
        drop_path_rate=drop_path_rate,
        grad_checkpointing=grad_checkpointing,
    )

    load_into(model, local_path())
    return model
