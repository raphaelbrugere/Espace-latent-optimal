"""Materiel d'un run : device, precision, torch.compile et gradient checkpointing.

Chaque choix se fait une fois, au lancement, a partir de la config (env.*, precision) et du GPU
present. Les fonctions `*_problem` renvoient None si tout va bien, sinon la raison.
"""

import logging
import os
import shutil
import sys
from functools import cache

log = logging.getLogger(__name__)

# Valeurs acceptees par les options de la config (les noms sont ceux du YAML)
DEVICES = ("auto", "cpu", "cuda")  # env.device
COMPILE_MODES = ("auto", True, False)  # env.compile (auto, true, false en YAML)
GRAD_CHECKPOINTING_MODES = ("auto", True, False)  # env.grad_checkpointing
SMALL_GPU_GB = 20  # grad_checkpointing=auto : active en dessous (slurm/README.md)
ACCELERATORS = {"cpu": "cpu", "cuda": "gpu"}  # device resolu -> accelerator de Lightning
PRECISIONS = {"fp32": "32-true", "fp16": "16-mixed", "bf16": "bf16-mixed"}


# Diagnostics du GPU : None si tout va bien, sinon la raison. Mis en cache : le materiel ne
# change pas pendant un processus, et l'appel touche le GPU.
@cache
def cuda_problem() -> str | None:
    """None si torch calcule sur le GPU 0, sinon la raison : pas de GPU, pilote trop ancien
    pour le CUDA de torch, ou carte que ses wheels ne prennent plus en charge (INSTALL.md)."""
    import torch

    if not torch.cuda.is_available():
        return (
            f"torch {torch.__version__} ne voit aucun GPU (pas de GPU NVIDIA, ou pilote trop "
            f"ancien pour CUDA {torch.version.cuda})"
        )

    try:  # une vraie operation : une carte trop ancienne passe is_available() puis echoue ici
        (torch.ones(1, device="cuda") + 1).item()
    except RuntimeError as e:
        return f"{torch.cuda.get_device_name(0)} : {e}"
    return None


def bf16_problem() -> str | None:
    """None si le GPU 0 a le bf16 materiel (Ampere ou plus recent), sinon la raison.

    Pas torch.cuda.is_bf16_supported() : il accepte aussi un bf16 emule, des dizaines de fois
    plus lent, et un job de plusieurs heures deviendrait un job de plusieurs jours sans le dire.
    """
    import torch

    major, minor = torch.cuda.get_device_capability(0)
    if major >= 8:
        return None
    name = torch.cuda.get_device_name(0)
    return f"{name} (sm_{major}{minor}) sans bf16 materiel (il faut une Ampere ou plus recente)"


# Choix a partir de la config : chaque fonction renvoie le reglage a appliquer
def resolve_device(device: str) -> str:
    """env.device (auto, cpu, cuda) -> cpu ou cuda, le GPU seulement s'il est utilisable.

    auto : cuda si cuda_problem() ne trouve rien, sinon cpu (avertissement si un GPU NVIDIA est
    present mais inutilisable). cuda : erreur si le GPU est inutilisable, plutot qu'un job long
    sur CPU.
    """
    if device not in DEVICES:
        raise ValueError(f"env.device : auto, cpu ou cuda, recu {device!r}")
    if device == "cpu":
        return "cpu"

    problem = cuda_problem()
    if problem is None:
        return "cuda"
    if device == "cuda":
        raise RuntimeError(f"device=cuda, mais le GPU est inutilisable : {problem}")
    if shutil.which("nvidia-smi"):
        log.warning("GPU NVIDIA present mais inutilisable, run sur CPU : %s", problem)
    return "cpu"


def lightning_settings(device: str, precision: str) -> dict[str, str]:
    """device (env) et precision (methode) de la config -> arguments du Trainer."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision : fp32, fp16 ou bf16, recu {precision!r}")
    accelerator = ACCELERATORS[resolve_device(device)]

    if accelerator == "cpu" and precision == "fp16":
        raise ValueError("fp16 n'est pas disponible sur CPU : precision=fp32 (ou bf16)")

    if accelerator == "gpu" and precision == "bf16":
        problem = bf16_problem()
        if problem is not None:
            raise RuntimeError(f"precision=bf16 : {problem}. precision=fp16, ou un autre GPU")
    return {"accelerator": accelerator, "precision": PRECISIONS[precision]}


def compile_problem(accelerator: str) -> str | None:
    """None si torch.compile peut generer ses noyaux GPU, sinon la raison."""
    if accelerator != "gpu":
        return "run sur CPU"
    from torch.utils._triton import has_triton

    if not has_triton():
        return "Triton absent ou GPU non pris en charge"

    # Triton compile ses lanceurs en C au premier usage (triton-windows embarque son compilateur)
    has_cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
    if sys.platform != "win32" and not has_cc:
        return "aucun compilateur C pour Triton (gcc, clang ou variable CC)"
    return None


def resolve_compile(mode: bool | str, accelerator: str) -> bool:
    """env.compile (auto, true, false) -> compiler le backbone ou non (`lo pretrain`).

    torch.compile genere ses noyaux GPU avec Triton (installe par uv sync, INSTALL.md), qui
    demande un GPU pris en charge et un compilateur C. auto : compile si le run est sur GPU et
    que Triton y est utilisable, sinon eager. true : erreur dans ce cas, plutot qu'un job long
    plus lent sans le savoir.
    """
    if mode not in COMPILE_MODES:
        raise ValueError(f"env.compile : auto, true ou false, recu {mode!r}")
    if mode is False:
        return False

    problem = compile_problem(accelerator)
    if problem is None:
        return True

    if mode is True:
        raise RuntimeError(f"compile=true, mais torch.compile est inutilisable : {problem}")
    if accelerator == "gpu":  # sur CPU, l'eager va de soi : rien a signaler
        log.warning("compile=auto : backbone non compile, %s", problem)
    return False


def gpu_memory_gb() -> float:
    """Memoire du GPU 0, en Go."""
    import torch

    return torch.cuda.get_device_properties(0).total_memory / 1e9


def resolve_grad_checkpointing(mode: bool | str, accelerator: str) -> bool:
    """env.grad_checkpointing (auto, true, false) -> recalculer les activations du backbone au
    backward ou non (`lo pretrain`). Moins de memoire GPU, plus lent, meme resultat.

    auto : seulement sur un GPU de moins de SMALL_GPU_GB (sans lui, la baseline manque de
    memoire sur une RTX 3080 ; il ralentit pour rien une RTX 3090). Seuil calibre sur la
    baseline : un modele ou un batch plus gros peut demander true.
    """
    if mode not in GRAD_CHECKPOINTING_MODES:
        raise ValueError(f"env.grad_checkpointing : auto, true ou false, recu {mode!r}")
    if mode != "auto":
        return mode

    if accelerator != "gpu":
        return False
    return gpu_memory_gb() < SMALL_GPU_GB
