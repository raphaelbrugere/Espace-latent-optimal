"""LeJEPA (Balestriero & LeCun, 2025) : pre-entrainement joint-embedding sans heuristique.

    L = lambda * SIGReg(z) + (1 - lambda) * E_v ||z_v - z_bar||^2

ou z = g(f(x_v)) est la projection des V vues d'une image et z_bar leur centroide. SIGReg
remplace a lui seul les mecanismes anti-collapse habituels (EMA teacher, stop-gradient,
centrage, negatifs) : la cible N(0, I) minimise le risque downstream dans le pire cas.

Les losses portent sur le projecteur g ; c'est `embed` = f(x) qui sert en aval. La sonde
en ligne lit des embeddings detaches : elle suit l'entrainement sans fuite de labels
vers le backbone.

Valeurs par defaut : celles de l'exemple minimal de LeJEPA, utilisees par la baseline
(ViT-S/8 sur Imagenette, 128px).

`LeJEPA` est un nn.Module pur (testable sans Lightning) ; `LeJEPAModule` l'enveloppe
pour le Trainer de Lightning, sans changer le calcul.
"""

from collections.abc import Callable, Sequence
from typing import Any

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchvision.ops import MLP

from latentopt.losses import SIGReg
from latentopt.models.contract import Downstream
from latentopt.models.heads import LinearHead
from latentopt.models.necks import EmbedNorm

# nom de la normalisation du projecteur -> `norm_layer` de MLP (None : sans normalisation)
PROJECTOR_NORMS = {"batchnorm": nn.BatchNorm1d, "layernorm": nn.LayerNorm, "none": None}


class LeJEPA(nn.Module):
    """Backbone + projecteur + SIGReg, et sonde en ligne optionnelle.

    `backbone` respecte le contrat Backbone (models/contract.py) : `forward(x)["embed"]` de
    forme (B, D) et un attribut `embed_dim` = D. Le projecteur a `hidden_layers` couches
    cachees de `hidden_dim` unites, chacune suivie de la normalisation `proj_norm`
    (`PROJECTOR_NORMS`).
    """

    def __init__(
        self,
        backbone: nn.Module,
        proj_dim: int = 16,
        hidden_dim: int = 2048,
        lamb: float = 0.02,
        num_probe_classes: int | None = None,
        sigreg: SIGReg | None = None,
        hidden_layers: int = 2,
        proj_norm: str = "batchnorm",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        if proj_norm not in PROJECTOR_NORMS:
            raise ValueError(
                f"proj_norm inconnue : {proj_norm!r} (choix : {sorted(PROJECTOR_NORMS)})"
            )
        self.projector = MLP(
            backbone.embed_dim,
            [*[hidden_dim] * hidden_layers, proj_dim],
            norm_layer=PROJECTOR_NORMS[proj_norm],
        )
        self.sigreg = sigreg if sigreg is not None else SIGReg()
        self.lamb = lamb
        dim = backbone.embed_dim
        self.probe = (  # sonde : neck embed_norm (LayerNorm sur embed) puis tete linear
            Downstream(EmbedNorm(dim), LinearHead(dim, num_probe_classes))
            if num_probe_classes
            else None
        )

    def forward(self, views: Tensor, labels: Tensor | None = None) -> dict[str, Tensor]:
        """views (N, V, 3, H, W), labels (N,) pour la sonde -> dict des losses.

        `loss` est la quantite a retropropager ; elle inclut la loss de la sonde, qui ne
        recoit que des embeddings detaches.
        """
        N, V = views.shape[:2]
        emb = self.backbone(views.flatten(0, 1))["embed"]  # (N*V, D)
        z = self.projector(emb).reshape(N, V, -1).transpose(0, 1)  # (V, N, d)

        inv_loss = (z.mean(0) - z).square().mean()
        sigreg_loss = self.sigreg(z)
        out = {
            "loss": self.lamb * sigreg_loss + (1 - self.lamb) * inv_loss,
            "inv_loss": inv_loss,
            "sigreg_loss": sigreg_loss,
        }
        if self.probe is not None and labels is not None:
            logits = self.probe({"embed": emb.detach()})
            out["probe_loss"] = F.cross_entropy(logits, labels.repeat_interleave(V))
            out["loss"] = out["loss"] + out["probe_loss"]
        return out

    def trained_backbones(self) -> list[nn.Module]:
        """Backbones appeles a l'entrainement, a compiler."""
        return [self.backbone]

    def ssl_parameters(self) -> list[nn.Parameter]:
        """Parametres optimises par les losses SSL (hors sonde)."""
        return [*self.backbone.parameters(), *self.projector.parameters()]


def build_optimizer(
    model: LeJEPA,
    total_steps: int,
    warmup_steps: int,
    lr: float = 2e-3,
    weight_decay: float = 5e-2,
    eta_min: float = 1e-3,
    probe_lr: float = 1e-3,
    probe_weight_decay: float = 1e-7,
    betas: Sequence[float] = (0.9, 0.999),
    warmup_start_factor: float = 0.01,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """AdamW, warmup lineaire depuis `warmup_start_factor` x lr puis decroissance cosinus, par step.

    `eta_min` est un lr absolu, commun a tous les groupes (semantique de
    CosineAnnealingLR), pas une fraction de `lr`.
    """
    groups = [{"params": model.ssl_parameters(), "lr": lr, "weight_decay": weight_decay}]
    if model.probe is not None:
        groups.append(
            {"params": model.probe.parameters(), "lr": probe_lr, "weight_decay": probe_weight_decay}
        )
    # fused : toute la mise a jour en un seul noyau (meme formule, moins de passes en memoire)
    opt = torch.optim.AdamW(groups, betas=tuple(betas), fused=True)
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [
            torch.optim.lr_scheduler.LinearLR(
                opt, start_factor=warmup_start_factor, total_iters=warmup_steps
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, total_steps - warmup_steps), eta_min=eta_min
            ),
        ],
        milestones=[warmup_steps],
    )
    return opt, sched


class LeJEPAModule(L.LightningModule):
    """Enveloppe Lightning de `LeJEPA`.

    Entrainement : batches (views (N, V, 3, H, W), labels (N,)) ; les labels ne servent
    qu'a la sonde en ligne. Validation : batches (x (B, 3, H, W), y (B,)) ; precision de
    la sonde, ponderee par la taille des batches (= correct / total sur l'epoch).

    `augment` (`env.augment_on_gpu`, voir methods/views.py) : appele sur les vues avant le
    modele, une fois le batch sur le GPU ; les vues arrivent alors en uint8, seulement
    recadrees et retournees par les workers.

    Le scheduler avance a chaque pas d'optimisation (interval="step"), warmup et cosinus
    etant definis en pas : le defaut de Lightning (une fois par epoch) etirerait le
    warmup d'un facteur egal au nombre de pas par epoch.
    """

    def __init__(
        self,
        model: LeJEPA,
        make_optimizer: Callable,
        warmup_epochs: int = 1,
        augment: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.make_optimizer = make_optimizer
        self.warmup_epochs = warmup_epochs
        self.augment = augment

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        views, labels = batch
        if self.augment is not None:
            views = self.augment(views)
        out = self.model(views, labels)
        self.log_dict({f"train/{k}": v.detach() for k, v in out.items()}, batch_size=len(views))
        return out["loss"]

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> None:
        if self.model.probe is None:
            return
        x, y = batch
        logits = self.model.probe({"embed": self.model.backbone(x)["embed"]})
        acc = (logits.argmax(1) == y).float().mean()
        self.log("val/probe_acc", acc, batch_size=len(y), prog_bar=True)

    def configure_optimizers(self) -> dict[str, Any]:
        total = self.trainer.estimated_stepping_batches  # tient compte de limit_train_batches
        warmup = total // self.trainer.max_epochs * self.warmup_epochs
        opt, sched = self.make_optimizer(self.model, total_steps=total, warmup_steps=warmup)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
