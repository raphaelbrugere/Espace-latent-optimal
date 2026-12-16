"""Loss DINO (Caron et al., 2021) : cross-entropy entre les sorties du teacher et du student.

    L = moyenne, sur les paires (t, v) de vues differentes, de  H(q_t, p_v)
    q_t = softmax((teacher(x_t) - c) / teacher_temp),   p_v = softmax(student(x_v) / student_temp)

Deux mecanismes opposes evitent le collapse : le centrage (`c`, moyenne glissante des sorties
du teacher) empeche une dimension de dominer mais pousse vers l'uniforme ; la temperature basse
du teacher fait l'inverse. L'un sans l'autre s'effondre.

Adapte de `DINOLoss` (https://github.com/facebookresearch/dino, main_dino.py), Copyright (c)
Facebook, Inc. and its affiliates, licence Apache 2.0. Modifications : un seul GPU, calcul
vectorise sur les vues, temperature du teacher constante (defaut des auteurs).
"""

import torch
import torch.nn as nn
from torch import Tensor


class DINOLoss(nn.Module):
    """(student (V, N, K), teacher (T, N, K)) -> (loss, entropie du teacher), scalaires.

    Les T vues du teacher sont les T premieres du student : les paires de meme vue sont
    ignorees. Aucun gradient vers le teacher. En mode train, chaque appel met a jour le centre,
    apres le calcul de la loss.

    L'entropie de q sert au suivi : 0 (toujours la meme dimension) ou ln K (uniforme) signalent
    un collapse.
    """

    def __init__(
        self,
        out_dim: int,
        student_temp: float = 0.1,
        teacher_temp: float = 0.04,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(out_dim))

    def forward(self, student: Tensor, teacher: Tensor) -> tuple[Tensor, Tensor]:
        V, T = len(student), len(teacher)
        if V < 2:
            raise ValueError("DINO compare des vues differentes : il en faut au moins 2")
        # float32 : sous autocast, les logits arrivent en demi-precision
        student, teacher = student.float(), teacher.detach().float()
        logp = (student / self.student_temp).log_softmax(-1)
        logq = ((teacher - self.center) / self.teacher_temp).log_softmax(-1)
        q = logq.exp()

        pairs = -(q[:, None] * logp[None]).sum(-1).mean(-1)  # (T, V) : H(q_t, p_v)
        other = ~torch.eye(T, V, dtype=torch.bool, device=pairs.device)
        loss = pairs[other].mean()
        entropy = -(q * logq).sum(-1).mean()
        if self.training:
            self.update_center(teacher)
        return loss, entropy

    @torch.no_grad()
    def update_center(self, teacher: Tensor) -> None:
        """Moyenne glissante des sorties du teacher, sur les vues et les images du batch."""
        self.center.lerp_(teacher.flatten(0, 1).mean(0), 1 - self.center_momentum)
