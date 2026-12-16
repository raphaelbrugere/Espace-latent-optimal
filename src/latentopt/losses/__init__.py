"""Losses : SIGReg et DINO (pre-entrainement) et pertes supervisees des taches."""

from latentopt.losses.dino import DINOLoss
from latentopt.losses.sigreg import SIGReg
from latentopt.losses.supervised import (
    describe_loss,
    detection_loss,
    resize_logits,
    segmentation_loss,
)

__all__ = [
    "DINOLoss",
    "SIGReg",
    "describe_loss",
    "detection_loss",
    "resize_logits",
    "segmentation_loss",
]
