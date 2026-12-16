"""Evaluation des tetes entrainees par `lo train`, sur le split demande.

Chaque tete est reconstruite avec son neck et son backbone, puis scoree. Le resultat est
ecrit dans <entrainement>/eval/<split>-<date>/ (voir cli/run/eval.py).

Les violations (backbone trop gros, poids differents de ceux enregistres) sont notees dans
le resultat sans bloquer l'evaluation.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from latentopt import hub, run
from latentopt.data.datasets.base import abbrev
from latentopt.evaluation.features import AUTOCAST, FeatureStore, collate
from latentopt.evaluation.metrics import describe
from latentopt.evaluation.tasks import Task, get_task, to_device, to_float
from latentopt.losses import describe_loss
from latentopt.models import recipe
from latentopt.models.backbones.internal import TARGET as INTERNAL_TARGET
from latentopt.models.backbones.internal import resolve
from latentopt.models.checkpoints import load_head, load_neck
from latentopt.models.contract import BACKBONE_MAX_PARAMS, Downstream, count_params, weights_hash

log = logging.getLogger(__name__)


@torch.no_grad()
def score(
    backbone: nn.Module,
    head: nn.Module,
    task: Task,
    loader: DataLoader,
    device: torch.device,
    precision: str = "fp32",
) -> dict[str, float]:
    """Metriques de la tache sur `loader` (images, ou features en cache)."""
    dtype = AUTOCAST[precision]
    backbone, head = backbone.to(device).eval(), head.to(device).eval()
    metric = task.metric()
    for x, y in loader:
        # Cache : x est deja un dict de features, le backbone n'est pas rejoue
        # Tete en float32 meme si le backbone tourne en fp16/bf16
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            feats = to_device(x, device) if isinstance(x, dict) else backbone(x.to(device))
            out = head({k: v.float() for k, v in feats.items()})
        metric.update(to_float(out), to_device(y, device))
    return metric.compute()


def backbone_info(run_cfg: Any) -> dict[str, Any]:
    """Origine du backbone : nos runs (temps GPU, donnees), poids externes (reference)
    ou poids aleatoires."""
    target = run_cfg.backbone._target_
    if target == INTERNAL_TARGET:
        pre_dir = resolve(run_cfg.backbone.name)
        pre = json.loads((pre_dir / "results.json").read_text(encoding="utf-8"))
        pre_cfg = OmegaConf.load(pre_dir / "config.yaml")
        # Nom court (ABBREV, docs/DATASETS.md), le meme que dans les noms de runs
        data = abbrev(pre_cfg.data.source._target_)
        return {"reference": False, "gpu_hours": pre.get("gpu_hours"), "pretraining_data": data}
    if ".external." in target:
        return {"reference": True, "gpu_hours": None, "pretraining_data": target.split(".")[-1]}
    return {"reference": False, "gpu_hours": None, "pretraining_data": "aucun (poids aleatoires)"}


def neck_folder(head_dir: Path, ref: str) -> Path:
    """Dossier du neck d'une tete : `ref` (neck_dir de head.pt), relatif au dossier du backbone
    (downstream/<...> : le sien, ou celui du neck repris)."""
    path = Path(ref)
    return path if path.is_absolute() else hub.run_root(head_dir) / path


def load_trained(
    head_dir: Path, cfg: DictConfig, backbone: nn.Module
) -> tuple[Downstream, dict[str, Any], list[str]]:
    """Neck + tete d'un dossier d'entrainement, poids charges ; renvoie aussi le checkpoint de la
    tete et les violations de provenance (empreintes du backbone et du neck)."""
    task = get_task(cfg.task)
    ckpt = torch.load(head_dir / "head.pt", map_location="cpu", weights_only=False)
    neck_pt = neck_folder(head_dir, ckpt["neck_dir"]) / "neck.pt"
    neck_ckpt = torch.load(neck_pt, map_location="cpu", weights_only=False)

    # Architecture du neck : celle de son neck.pt, pas cfg.neck, car un neck repris peut
    # venir d'un autre run. La tete, elle, suit cfg.head
    model = recipe.build(
        OmegaConf.create(neck_ckpt["config"]), cfg.head, backbone, task.num_classes
    )

    # Une incoherence de poids n'arrete pas l'evaluation : elle est notee comme violation
    issues = []
    try:
        load_neck(model.neck, neck_pt, backbone)
    except ValueError as e:
        issues.append(str(e))
    try:
        load_head(model.head, head_dir / "head.pt", backbone, model.neck)
    except ValueError as e:
        issues.append(str(e))
    return model, ckpt, issues


def pipeline_issues(head_dir: Path, task: Task) -> list[str]:
    """Traitement des images de l'entrainement different de celui du code actuel : la tete a
    ete apprise avec un autre protocole, ses scores ne sont pas comparables."""
    path = head_dir / "results.json"
    trained = (
        json.loads(path.read_text(encoding="utf-8")).get("pipelines") if path.exists() else None
    )
    if trained is None:
        return []  # entrainement anterieur a l'enregistrement des empreintes
    current = {
        "train": task.train_pipeline.fingerprint(),
        "eval": task.eval_pipeline.fingerprint(),
    }
    return [
        f"pipeline {kind} : entraine avec {trained[kind]}, code actuel {current[kind]}"
        for kind in current
        if trained.get(kind) != current[kind]
    ]


def evaluate_downstream(
    trained: list[str | Path],
    split: str,
    device: torch.device,
    precision: str = "fp32",
    cache_features: bool = True,
    num_workers: int = 0,
    batch_size: int = 64,
) -> dict[Path, dict[str, Any]]:
    """Evalue chaque entrainement sur `split` ; renvoie, par dossier, son entree d'evaluation.

    Un backbone partage par plusieurs tetes n'est construit qu'une fois. Avec
    `cache_features`, les features sont extraites une fois (cache de features.py, batch 256).
    """
    backbones: dict[str, tuple[nn.Module, str, int, dict]] = {}
    out = {}
    for head_dir in (hub.locate(t) for t in trained):
        cfg = OmegaConf.load(head_dir / "config.yaml")

        # Un backbone par couple (config, graine) : deux tetes du meme backbone le partagent
        key = json.dumps([OmegaConf.to_container(cfg.backbone, resolve=True), cfg.seed])
        if key not in backbones:
            # Meme graine que `lo train` : un backbone a poids aleatoires doit avoir les memes poids
            torch.manual_seed(cfg.seed)
            backbone = instantiate(cfg.backbone).eval()
            backbones[key] = (
                backbone,
                weights_hash(backbone),
                count_params(backbone),
                backbone_info(cfg),
            )

        # Tete et neck reconstruits sur le backbone partage, avec leurs violations eventuelles
        backbone, sha, n_params, info = backbones[key]
        task = get_task(cfg.task)
        model, ckpt, issues = load_trained(head_dir, cfg, backbone)
        if n_params > BACKBONE_MAX_PARAMS:
            issues.append(f"backbone : {n_params:,} parametres > {BACKBONE_MAX_PARAMS:,}")
        issues += pipeline_issues(head_dir, task)

        # Donnees : features du cache (extraites une fois par backbone) ou images a chaque fois
        # `info` ecrit info.json du cache, pas le bloc backbone du resultat
        if cache_features:
            cache_info = {"backbone": OmegaConf.to_container(cfg.backbone, resolve=True)}
            store = FeatureStore(backbone, device, precision, num_workers, info=cache_info)
            dataset = store.dataset(task, split, task.eval_pipeline, model.in_keys)
            native = task.collate_fn is not None  # cibles de segmentation gardees a leur taille
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                collate_fn=collate(native_targets=native),
            )
        else:
            loader = DataLoader(
                task.dataset(split),
                batch_size=batch_size,
                num_workers=num_workers,
                collate_fn=task.collate_fn,
            )

        # Resultat de cet entrainement
        metrics = score(backbone, model, task, loader, device, precision)
        out[head_dir] = {
            "split": split,
            "score": metrics[task.primary_metric],
            "num_classes": task.num_classes,
            "metric": task.primary_metric,
            "metric_definition": describe(task.metric()),
            "loss_definition": describe_loss(task.loss),
            "metrics": metrics,
            "time": time.strftime("%Y-%m-%d %H:%M"),
            "params": {
                "backbone": n_params,
                "neck": count_params(model.neck),
                "head": count_params(model.head),
            },
            "backbone": {"sha256": sha, **info},
            "seed": ckpt.get("seed"),
            "pipeline": task.eval_pipeline.fingerprint(),
            "violations": issues,
        }
        flag = "" if not issues else "   VIOLATION : " + "; ".join(issues)
        log.info(
            "%s : %s %s = %.4f%s",
            head_dir.name,
            split,
            task.primary_metric,
            metrics[task.primary_metric],
            flag,
        )
    return out


def write(eval_dir: Path, entry: dict[str, Any]) -> None:
    """results.json d'une evaluation, dans son propre dossier eval/<split>-<date>/ : le
    dossier d'entrainement n'est jamais modifie."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    run.write_results(eval_dir, entry)
