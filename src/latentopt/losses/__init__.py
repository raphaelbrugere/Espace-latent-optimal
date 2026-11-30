"""Losses : SIGReg (pre-entrainement) et pertes supervisees des taches."""

from latentopt.losses.sigreg import SIGReg
from latentopt.losses.supervised import (
    describe_loss,
    detection_loss,
    resize_logits,
    segmentation_loss,
)

__all__ = ["SIGReg", "describe_loss", "detection_loss", "resize_logits", "segmentation_loss"]
