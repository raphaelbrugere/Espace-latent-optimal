"""DINO (Caron et al., 2021) : pre-entrainement par auto-distillation, sans labels.

Deux copies du backbone, chacune suivie d'une tete de projection :
- le student voit toutes les vues et apprend par descente de gradient ;
- le teacher n'en voit que les premieres et ne recoit aucun gradient : ses poids sont une
  moyenne glissante (EMA) de ceux du student.
Le student predit la sortie du teacher sur une autre vue de la meme image (losses/dino.py).

C'est le teacher qui est exporte et evalue (`backbone`), comme dans l'article.

Ecarts avec la recette d'origine, pour ne changer que la methode face a LeJEPA : memes vues
i.i.d. de meme taille (pas de petites vues locales), meme backbone (`embed` projete).

Tete, EMA, decoupage et calendriers adaptes de https://github.com/facebookresearch/dino
(main_dino.py, vision_transformer.py, utils.py), Copyright (c) Facebook, Inc. and its
affiliates, licence Apache 2.0. Modifications : un seul GPU, format de ce depot, derniere couche
toujours normalisee (`norm_last_layer=True`).
"""

import copy
import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from latentopt.losses import DINOLoss
from latentopt.methods.lejepa import LeJEPAModule
from latentopt.models.contract import Downstream
from latentopt.models.heads import LinearHead
from latentopt.models.necks import EmbedNorm


class DINOHead(nn.Module):
    """(B, in_dim) -> (B, out_dim) : MLP a 3 couches, normalisation L2, puis produit scalaire
    avec `out_dim` prototypes eux aussi de norme 1 (`last_layer`)."""

    def __init__(
        self, in_dim: int, out_dim: int, hidden_dim: int = 2048, bottleneck_dim: int = 256
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self.last_layer = nn.Linear(bottleneck_dim, out_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x = F.normalize(self.mlp(x), dim=-1)
        return F.linear(x, F.normalize(self.last_layer.weight, dim=-1))


class DINO(nn.Module):
    """Student, teacher et sonde en ligne optionnelle.

    Le `backbone` recu (contrat Backbone, models/contract.py) devient `student` ; l'attribut
    `backbone` est sa copie teacher, celle qu'exporte `lo pretrain`. Le teacher reste toujours
    en mode eval : pas de drop path dans les cibles. `update_teacher` est a appeler apres
    chaque pas d'optimisation (`DINOModule` s'en charge).
    """

    def __init__(
        self,
        backbone: nn.Module,
        out_dim: int = 4096,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        teacher_views: int = 2,
        num_probe_classes: int | None = None,
        criterion: Callable[[int], DINOLoss] = DINOLoss,
    ) -> None:
        super().__init__()
        dim = backbone.embed_dim
        self.student = backbone
        self.student_head = DINOHead(dim, out_dim, hidden_dim, bottleneck_dim)
        self.backbone = copy.deepcopy(self.student).requires_grad_(False)
        self.teacher_head = copy.deepcopy(self.student_head).requires_grad_(False)
        self.teacher_views = teacher_views
        self.criterion = criterion(out_dim)
        self.probe = (  # meme sonde que LeJEPA, lue sur le teacher
            Downstream(EmbedNorm(dim), LinearHead(dim, num_probe_classes))
            if num_probe_classes
            else None
        )
        self.train()

    def train(self, mode: bool = True) -> "DINO":
        super().train(mode)
        self.backbone.eval()
        self.teacher_head.eval()
        return self

    def trained_backbones(self) -> list[nn.Module]:
        """Backbones appeles a l'entrainement, a compiler."""
        return [self.student, self.backbone]

    def forward(self, views: Tensor, labels: Tensor | None = None) -> dict[str, Tensor]:
        """views (N, V, 3, H, W), labels (N,) pour la sonde -> dict des losses et du suivi.

        `loss` est la quantite a retropropager. `teacher_entropy` (losses/dino.py) et
        `embed_std` detectent un collapse : `embed_std` est l'ecart-type entre images des
        embeddings normalises du teacher, proche de 1 s'ils sont bien repartis, 0 s'ils sont
        tous egaux.
        """
        N, V = views.shape[:2]
        T = min(self.teacher_views, V)
        with torch.no_grad():
            emb = self.backbone(views[:, :T].flatten(0, 1))["embed"]  # (N*T, D)
            target = self.teacher_head(emb).reshape(N, T, -1).transpose(0, 1)  # (T, N, K)
            unit = F.normalize(emb.float(), dim=-1)
            embed_std = unit.std(0).mean() * math.sqrt(unit.shape[1])
        student = self.student_head(self.student(views.flatten(0, 1))["embed"])
        dino_loss, entropy = self.criterion(student.reshape(N, V, -1).transpose(0, 1), target)

        out = {
            "loss": dino_loss,
            "dino_loss": dino_loss,
            "teacher_entropy": entropy,
            "embed_std": embed_std,
        }
        if self.probe is not None and labels is not None:
            logits = self.probe({"embed": emb.detach()})
            out["probe_loss"] = F.cross_entropy(logits, labels.repeat_interleave(T))
            out["loss"] = out["loss"] + out["probe_loss"]
        return out

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        """teacher = momentum * teacher + (1 - momentum) * student ; buffers recopies."""
        for teacher, student in (
            (self.backbone, self.student),
            (self.teacher_head, self.student_head),
        ):
            for t, s in zip(teacher.parameters(), student.parameters(), strict=True):
                t.lerp_(s, 1 - momentum)
            for t, s in zip(teacher.buffers(), student.buffers(), strict=True):
                t.copy_(s)

    def ssl_parameters(self) -> list[nn.Parameter]:
        """Parametres optimises par la loss DINO : le student seul."""
        return [*self.student.parameters(), *self.student_head.parameters()]


def cosine(start: float, end: float, step: int, total: int) -> float:
    """Valeur au pas `step` d'un demi-cosinus de `start` (pas 0) a `end` (pas `total`)."""
    progress = min(1.0, step / max(1, total))
    return end + 0.5 * (start - end) * (1 + math.cos(math.pi * progress))


def build_dino_optimizer(
    model: DINO,
    total_steps: int,
    warmup_steps: int,
    lr: float = 2.5e-4,
    weight_decay: float = 0.04,
    weight_decay_end: float = 0.4,
    eta_min: float = 1e-6,
    probe_lr: float = 1e-3,
    probe_weight_decay: float = 1e-7,
    betas: Sequence[float] = (0.9, 0.999),
    warmup_start_factor: float = 0.01,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """AdamW ; warmup lineaire puis cosinus du lr jusqu'a `eta_min`, par step.

    Biais et normalisations (parametres 1D) sans weight decay. Celui des autres monte de
    `weight_decay` a `weight_decay_end` : `DINOModule` l'applique a chaque pas, d'apres les cles
    `weight_decay_start` et `weight_decay_end` du groupe. Le lr de la sonde reste constant apres
    le warmup, comme dans la baseline LeJEPA (ou `eta_min` = `probe_lr`).
    """
    params = model.ssl_parameters()
    groups = [
        {
            "params": [p for p in params if p.ndim > 1],
            "lr": lr,
            "weight_decay": weight_decay,
            "weight_decay_start": weight_decay,
            "weight_decay_end": weight_decay_end,
        },
        {"params": [p for p in params if p.ndim <= 1], "lr": lr, "weight_decay": 0.0},
    ]

    def warmup(step: int) -> float:
        done = min(1.0, step / max(1, warmup_steps))
        return warmup_start_factor + (1 - warmup_start_factor) * done

    def student_factor(step: int) -> float:
        if step < warmup_steps:
            return warmup(step)
        return cosine(1.0, eta_min / lr, step - warmup_steps, total_steps - warmup_steps)

    factors = [student_factor, student_factor]
    if model.probe is not None:
        groups.append(
            {"params": model.probe.parameters(), "lr": probe_lr, "weight_decay": probe_weight_decay}
        )
        factors.append(warmup)
    opt = torch.optim.AdamW(groups, betas=tuple(betas), fused=True)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factors)


class DINOModule(LeJEPAModule):
    """Enveloppe Lightning de `DINO` : celle de LeJEPA (batches, journaux, sonde, scheduler),
    plus ce qui depend du pas d'optimisation.

    - weight decay croissant ;
    - norme du gradient de chaque parametre limitee a `clip_grad` (0 : desactive) ;
    - derniere couche de la tete figee pendant `freeze_last_layer` epochs ;
    - EMA du teacher, de momentum croissant de `momentum_teacher` a 1.
    """

    def __init__(
        self,
        model: DINO,
        make_optimizer: Callable,
        warmup_epochs: int = 10,
        augment: Callable[[Tensor], Tensor] | None = None,
        momentum_teacher: float = 0.9995,
        clip_grad: float = 3.0,
        freeze_last_layer: int = 1,
    ) -> None:
        super().__init__(model, make_optimizer, warmup_epochs, augment)
        self.momentum_teacher = momentum_teacher
        self.clip_grad = clip_grad
        self.freeze_last_layer = freeze_last_layer

    def on_train_batch_start(self, batch: Any, batch_idx: int) -> None:
        total = self.trainer.estimated_stepping_batches
        for group in self.trainer.optimizers[0].param_groups:
            if "weight_decay_end" in group:
                group["weight_decay"] = cosine(
                    group["weight_decay_start"],
                    group["weight_decay_end"],
                    self.trainer.global_step,
                    total,
                )

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        if self.clip_grad:
            for p in self.model.ssl_parameters():
                if p.grad is not None:
                    p.grad.mul_((self.clip_grad / (p.grad.norm() + 1e-6)).clamp(max=1.0))
        if self.trainer.current_epoch < self.freeze_last_layer:
            self.model.student_head.last_layer.weight.grad = None

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        step = self.trainer.global_step - 1  # global_step compte deja le pas qui vient de finir
        total = self.trainer.estimated_stepping_batches
        self.model.update_teacher(cosine(self.momentum_teacher, 1.0, step, total))
