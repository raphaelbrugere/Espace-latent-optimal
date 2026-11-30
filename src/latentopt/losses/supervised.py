"""Losses supervisees des tetes downstream (baselines ; libres d'etre remplacees)."""

from collections.abc import Callable

import torch.nn.functional as F
from torch import Tensor
from torchvision.ops import generalized_box_iou_loss

L1_WEIGHT = 5  # ponderations DETR de la loss de detection
GIOU_WEIGHT = 2


def resize_logits(logits: Tensor, size: tuple[int, int]) -> Tensor:
    """Remonte des logits denses a `size` (bilineaire, fp32) ; no-op si deja a la taille."""
    if logits.shape[-2:] != tuple(size):
        logits = F.interpolate(
            logits.float(), size=tuple(size), mode="bilinear", align_corners=False
        )
    return logits


def segmentation_loss(logits: Tensor, target: Tensor) -> Tensor:
    """CE pixel a la resolution du masque : la tete peut sortir a n'importe quel stride."""
    return F.cross_entropy(resize_logits(logits, target.shape[-2:]), target)


def detection_loss(out: dict[str, Tensor], target: dict[str, Tensor]) -> Tensor:
    """CE (classe) + L1_WEIGHT*L1 + GIOU_WEIGHT*GIoU (boite), ponderations DETR."""
    box = out["box"].float()
    return (
        F.cross_entropy(out["logits"].float(), target["label"])
        + L1_WEIGHT * F.l1_loss(box, target["box"])
        + GIOU_WEIGHT * generalized_box_iou_loss(box, target["box"], reduction="mean")
    )


_DEFINITIONS = {
    F.cross_entropy: {"name": "cross_entropy"},
    segmentation_loss: {"name": "cross_entropy", "resize": "bilinear"},
    detection_loss: {
        "name": "cross_entropy + l1 + giou",
        "weights": {"cross_entropy": 1, "l1": L1_WEIGHT, "giou": GIOU_WEIGHT},
    },
}


def describe_loss(loss: Callable) -> dict:
    """Definition d'une loss pour results.json (comme `evaluation.metrics.describe`)."""
    return _DEFINITIONS.get(loss, {"name": getattr(loss, "__name__", type(loss).__name__)})
