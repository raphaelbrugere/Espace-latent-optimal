"""Methodes d'entrainement : LeJEPA et DINO (auto-supervises) et sondage sur backbone gele."""

from latentopt.methods.dino import DINO, DINOModule, build_dino_optimizer
from latentopt.methods.frozen import FrozenBackboneModule
from latentopt.methods.lejepa import LeJEPA, LeJEPAModule, build_optimizer
from latentopt.methods.views import MultiViewTransform

__all__ = [
    "DINO",
    "DINOModule",
    "FrozenBackboneModule",
    "LeJEPA",
    "LeJEPAModule",
    "MultiViewTransform",
    "build_dino_optimizer",
    "build_optimizer",
]
