"""Contrat Backbone / Neck / Head.

Backbone
    attributs  embed_dim: int
               feature_info: list[{"name": str, "channels": int, "stride": int}],
                             du stride le plus fin au plus grossier
    buffers    mean, std: (1, 3, 1, 1), la normalisation d'entree que le backbone attend
               (voir `register_input_norm`)
    forward    x (B, 3, H, W) float32 dans [0, 1], H et W multiples du plus grand stride ;
               le backbone le normalise lui-meme (`normalize_input`) avant tout calcul
               -> {"embed": (B, embed_dim),
                   f["name"]: (B, f["channels"], H / f["stride"], W / f["stride"]) pour f}
    regles     <= BACKBONE_MAX_PARAMS parametres, deterministe en eval(), reconstructible
               depuis sa config puis son state_dict

Les transforms et les vues renvoient donc des images dans [0, 1] : la normalisation est une
propriete du backbone (un backbone externe peut en attendre une autre), pas des donnees.
`mean` et `std` sont des buffers persistants : ils entrent dans le state_dict, donc dans
`weights_hash` et dans la cle du cache de features.

Neck
    construit avec (feature_info, embed_dim) + ses hyperparametres
    attributs  in_keys: list[str], les entrees du dict du backbone qu'il lit (cache de
               features : seules celles-ci sont calculees et stockees)
               out_kind: "vector" (B, out_dim) ou "map" (B, out_dim, H, W) ; out_dim: int
    forward    le dict du backbone -> sa sortie

Head
    construite avec (in_dim, num_classes) + ses hyperparametres
    attribut   in_kind: "vector" | "map", la forme de sortie de neck qu'elle accepte
    forward    la sortie du neck -> sortie de la tache (voir evaluation/tasks.py)

Downstream(neck, head) est ce qu'on entraine : memes `in_keys` que son neck,
forward = head(neck(feats)). Neck et tete sont sauvegardes separement (voir checkpoints.py).
"""

import hashlib
from typing import Any

import torch
import torch.nn as nn

BACKBONE_MAX_PARAMS = 30_000_000

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def register_input_norm(
    backbone: nn.Module,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> None:
    """Enregistre les buffers persistants `mean` et `std` (1, 3, 1, 1) du backbone."""

    # persistent=True : mean et std entrent dans le state_dict, donc dans weights_hash
    backbone.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=True)
    backbone.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=True)


def normalize_input(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """x (B, 3, H, W) dans [0, 1] -> centre-reduit avec les buffers du backbone."""

    return (x - backbone.mean) / backbone.std


def count_params(module: nn.Module) -> int:
    """Nombre de parametres du module."""

    return sum(p.numel() for p in module.parameters())


def weights_hash(module: nn.Module) -> str:
    """SHA-256 des parametres et buffers, dans l'ordre des cles : empreinte des poids."""
    h = hashlib.sha256()

    # Nom puis octets bruts de chaque tenseur, dans l'ordre des cles : deux modeles ne
    # partagent une empreinte que si noms et valeurs sont identiques
    for k, t in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())

    return h.hexdigest()


def freeze(backbone: nn.Module) -> nn.Module:
    """Gele tous les parametres (en place) et passe en eval() ; renvoie le meme module."""

    for p in backbone.parameters():
        p.requires_grad_(False)

    return backbone.eval()


def check_pair(neck: nn.Module, head: nn.Module) -> None:
    """Echoue tot, avec un message clair, si la sortie du neck n'est pas ce que la tete lit."""

    for module, attr in ((neck, "out_kind"), (neck, "out_dim"), (head, "in_kind")):
        if not hasattr(module, attr):
            raise AttributeError(f"{type(module).__name__} doit definir `{attr}`")

    if neck.out_kind != head.in_kind:
        raise ValueError(
            f"{type(neck).__name__} produit un '{neck.out_kind}', "
            f"{type(head).__name__} attend un '{head.in_kind}'"
        )


class Downstream(nn.Module):
    """Neck puis tete, entraines ensemble sur un backbone gele : l'unite que le pipeline
    budgete, optimise et sauvegarde (un seul `state_dict`, cles `neck.*` et `head.*`).

    Le neck est construit avant la tete par l'appelant : l'ordre des couches fixe l'init
    sous une graine donnee."""

    def __init__(self, neck: nn.Module, head: nn.Module) -> None:
        """Verifie que le neck et la tete s'accordent, puis les range."""
        check_pair(neck, head)

        super().__init__()
        self.neck, self.head = neck, head

        # Memes cles que le neck : ce sont les seules lues dans le dict du backbone
        self.in_keys = neck.in_keys

    def forward(self, feats: dict[str, torch.Tensor]) -> Any:
        """Renvoie la sortie de la tete sur la sortie du neck."""
        return self.head(self.neck(feats))


@torch.no_grad()
def check_backbone(backbone: nn.Module, size: int = 64) -> None:
    """Echoue tot, avec un message clair, si le backbone ne respecte pas le contrat.
    Verifiee par les tests de conformite, jamais appelee pendant un run."""

    for attr in ("feature_info", "embed_dim", "mean", "std"):
        if not hasattr(backbone, attr):
            raise AttributeError(f"le backbone doit definir `{attr}` (voir models/contract.py)")

    for attr in ("mean", "std"):
        if tuple(getattr(backbone, attr).shape) != (1, 3, 1, 1):
            raise ValueError(f"`{attr}` doit avoir la forme (1, 3, 1, 1)")

    strides = [f["stride"] for f in backbone.feature_info]
    if strides != sorted(strides):
        raise ValueError(
            f"feature_info doit aller du stride le plus fin au plus grossier : {strides}"
        )

    if count_params(backbone) > BACKBONE_MAX_PARAMS:
        raise ValueError(f"{count_params(backbone):,} parametres > {BACKBONE_MAX_PARAMS:,}")

    # La verification ne doit pas changer le mode du backbone : on le restaure ensuite
    was_training = backbone.training
    backbone.eval()
    device = next(backbone.parameters()).device
    # Une entree carree de taille `size` ; les formes attendues ci-dessous s'en deduisent
    out = backbone(torch.zeros(1, 3, size, size, device=device))
    backbone.train(was_training)

    if out.get("embed") is None or tuple(out["embed"].shape) != (1, backbone.embed_dim):
        raise ValueError(f"'embed' doit avoir la forme (B, {backbone.embed_dim})")

    for f in backbone.feature_info:
        t = out.get(f["name"])
        # Division entiere : size doit etre un multiple du stride, sinon la forme ne tombe pas juste
        expected = (1, f["channels"], size // f["stride"], size // f["stride"])

        if t is None or tuple(t.shape) != expected:
            got = None if t is None else tuple(t.shape)
            raise ValueError(f"carte '{f['name']}' : forme attendue {expected}, obtenue {got}")
