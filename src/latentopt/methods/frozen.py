"""Entrainement d'un neck et d'une tete sur un backbone gele.

Le backbone reste en eval() et sans gradient pendant tout l'entrainement : Lightning
appelle train() sur le module entier a chaque epoch, `train` est donc redefini pour ne
remettre que la tete en mode entrainement (sinon le drop-path du backbone se reactive).
Avec `freeze_neck` (neck repris d'un entrainement precedent), le neck est traite comme le
backbone : eval(), sans gradient, hors de l'optimiseur.

Optimisation de la baseline : `RECIPE` (AdamW, decroissance cosinus sans warmup, par pas).

Les batches sont soit des images (le backbone est applique a la volee), soit des features
deja calculees (dict, voir evaluation/features.py) : meme calcul pour la tete.
"""

import math
from collections.abc import Sequence
from typing import Any

import lightning as L
import torch
import torch.nn as nn
from torch import Tensor

from latentopt.evaluation.tasks import Task, to_float
from latentopt.models.contract import freeze

# Enregistree dans le results.json des entrainements ; `configure_optimizers` l'applique
RECIPE = {"optimizer": "adamw", "schedule": "cosine", "warmup": False, "interval": "step"}


class FrozenBackboneModule(L.LightningModule):
    """Entraine `downstream` (neck + tete) sur un backbone gele (sondage lineaire, FPN,
    detection), ou la tete seule sur un neck gele (`freeze_neck`).

    Le backbone reste en mode eval meme sous `train()` ; seuls neck et tete recoivent des
    gradients, ou la tete seule."""

    def __init__(
        self,
        backbone: nn.Module,
        downstream: nn.Module,
        task: Task,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        betas: Sequence[float] = (0.9, 0.999),
        freeze_neck: bool = False,
    ) -> None:
        super().__init__()

        # Backbone toujours gele (eval, sans gradient) ; le neck ne l'est que si `freeze_neck`
        self.backbone = freeze(backbone)
        self.downstream = downstream
        self.freeze_neck = freeze_neck
        if freeze_neck:
            freeze(downstream.neck)

        # Hyperparametres d'optimisation, et metrique (recreee a chaque validation)
        self.task = task
        self.lr, self.weight_decay, self.betas = lr, weight_decay, tuple(betas)
        self.metric = task.metric()

    def train(self, mode: bool = True) -> "FrozenBackboneModule":
        # Lightning rappelle train() a chaque epoch : on remet le gele en eval apres coup
        """Garde le backbone (et le neck s'il est gele) en eval, meme sous train()."""
        super().train(mode)
        self.backbone.eval()
        if self.freeze_neck:
            self.downstream.neck.eval()
        return self

    def features(self, x: Tensor | dict[str, Tensor]) -> dict[str, Tensor]:
        """Features du backbone gele, sans gradient ; un dict (cache) est rendu tel quel."""
        if isinstance(x, dict):  # cache de features
            return x
        with torch.no_grad():
            return self.backbone(x)

    def training_step(self, batch: tuple[Any, Any], batch_idx: int) -> Tensor:
        # Features (gelees), puis passage dans neck et tete, puis perte de la tache
        x, y = batch
        feats = self.features(x)
        out = self.downstream({k: v.float() for k, v in feats.items()})
        loss = self.task.loss(to_float(out), y)
        self.log("train/loss", loss.detach(), batch_size=len(next(iter(feats.values()))))
        return loss

    def on_validation_epoch_start(self) -> None:
        # Metrique neuve a chaque validation, pour que les scores ne se melangent pas
        self.metric = self.task.metric()

    def validation_step(self, batch: tuple[Any, Any], batch_idx: int) -> None:
        x, y = batch
        self.metric.update(to_float(self.downstream(self.features(x))), y)

    def on_validation_epoch_end(self) -> None:
        scores = self.metric.compute()
        self.log_dict({f"val/{k}": v for k, v in scores.items()})

    def configure_optimizers(self) -> dict[str, Any]:
        # Seuls les parametres entrainables : le neck gele n'entre pas dans l'optimiseur
        params = [p for p in self.downstream.parameters() if p.requires_grad]  # sans le neck gele
        opt = torch.optim.AdamW(
            params, lr=self.lr, betas=self.betas, weight_decay=self.weight_decay
        )

        # Decroissance cosinus, par pas (RECIPE), sur le nombre total de pas estime
        total = self.trainer.estimated_stepping_batches
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total))
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": RECIPE["interval"]},
        }
