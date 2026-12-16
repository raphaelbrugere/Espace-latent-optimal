"""Suivi MLflow d'un run : tags, parametres et resultats finaux.

Une base SQLite par dossier de run (`mlflow_uri`), ou le serveur MLFLOW_TRACKING_URI s'il est
defini. Les noms partages (fichier de base, fichiers joints) sont dans `mlflow_names`, qui reste
importable sans charger MLflow.
"""

import logging
import os
import platform
from pathlib import Path
from typing import Any

from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf

from latentopt import hub
from latentopt.mlflow_names import MLFLOW_DB

log = logging.getLogger(__name__)


# --- Ou ecrire le suivi : serveur MLflow, base du run, ou nulle part ---
def mlflow_uri(cfg: DictConfig, run_dir: Path) -> str | None:
    """MLFLOW_TRACKING_URI (serveur) s'il est defini, sinon la base du run ; None : desactive.

    La variable passe avant env.mlflow : avec env.mlflow=false, le suivi va quand meme au
    serveur, avec un avertissement."""
    enabled = cfg.env.get("mlflow", False)

    if uri := os.environ.get("MLFLOW_TRACKING_URI"):
        if not enabled:
            log.warning(
                "env.mlflow=false ignore : MLFLOW_TRACKING_URI est defini, suivi envoye vers %s",
                uri,
            )
        return uri

    if not enabled:
        return None

    return "sqlite:///" + (run_dir.resolve() / MLFLOW_DB).as_posix()


# --- Nom et tags du run : ce qui permet de le retrouver et de le filtrer ---
def mlflow_run_name(cfg: DictConfig, run_dir: Path) -> str:
    """Chemin du dossier sous results/ : `<run>/backbone` (pretrain),
    `<run>/downstream/<tache>-<neck>-<tete>-<date>` (train), le meme suivi de
    `/eval/<split>-<date>` (eval). Hors de results_root : son nom."""
    try:
        root = Path(cfg.env.results_root).resolve()
        return run_dir.resolve().relative_to(root).as_posix()
    except ValueError:  # dossier de run hors de results_root (override de hydra.run.dir)
        return run_dir.name


def name_tags(run_dir: Path) -> dict[str, str]:
    """Parties des noms (docs/HUB.md) en tags filtrables, et depot Hugging Face de destination :
    celles du backbone, plus, pour un entrainement downstream/<...> ou l'une de ses
    evaluations, la tache, le neck, la tete et le nom du dossier d'entrainement (`downstream`,
    commun a l'entrainement et a ses evaluations)."""
    try:
        root = hub.run_root(run_dir)
    except ValueError:  # dossier hors convention
        return {}
    name = hub.parse(root.name)
    tags = {
        "data": name.data,
        "arch": name.arch,
        "method": name.method,
        "backbone_date": name.date,
        "backbone_run": root.name,
        "hub_repo": hub.repo_id(root.name),
    }

    trained = run_dir.parent.parent if run_dir.parent.name == hub.EVAL else run_dir

    if trained.parent.name == hub.DOWNSTREAM:
        ds = hub.parse_downstream(trained.name)
        tags |= {"task": ds.task, "neck": ds.neck, "head": ds.head, "downstream": trained.name}
    return tags


def env_tags() -> dict[str, str]:
    """Machine et versions : expliquent un ecart de vitesse ou de resultat entre deux runs."""
    import torch

    tags = {
        "host": platform.node(),
        "env/python": platform.python_version(),
        "env/torch": torch.__version__,
        "env/cuda": str(torch.version.cuda),
    }

    if torch.cuda.is_available():
        tags["env/gpu"] = torch.cuda.get_device_name(0)
    return tags


# --- Creation du run MLflow ---
def mlflow_logger(
    cfg: DictConfig, stage: str, run_dir: Path, git: dict[str, Any]
) -> MLFlowLogger | None:
    """Run MLflow du run : experience `<stage>/<experiment_name>`, nom = chemin du dossier de
    run, parametres = config resolue complete (aplatie), tags = parties du nom, depot Hugging
    Face, auteur, etat git, lignee, machine et versions. None si le suivi est desactive.

    N'y entrent jamais : les poids (dossier de run, Hub) ni les variables d'environnement."""
    uri = mlflow_uri(cfg, run_dir)
    if uri is None:
        return None

    tags = {
        # Identite : etape, parties du nom du dossier, auteur
        "stage": stage,
        **name_tags(run_dir),
        "author": str(git.get("author")),
        # Etat du code, tel que le run l'a vu
        "git_commit": str(git["commit"]),
        "git_branch": str(git["branch"]),
        "git_dirty": str(git["dirty"]),
        "run_dir": run_dir.resolve().as_posix(),
        "env": cfg.env.name,
        # Machine et versions
        **env_tags(),
    }
    if "SLURM_JOB_ID" in os.environ:
        tags["slurm_job_id"] = os.environ["SLURM_JOB_ID"]
    if stage == "eval" and cfg.get("split"):
        tags["eval_split"] = str(cfg.split)

    # Empreintes de l'environnement (uv.lock) et des donnees (splits), si le run les a calculees
    lin = git.get("lineage", {})
    if lin.get("uv_lock_sha256"):
        tags["uv_lock_sha256"] = lin["uv_lock_sha256"]
    for dataset, sha in lin.get("splits_sha256", {}).items():
        tags[f"splits/{dataset}_sha256"] = sha

    logger = MLFlowLogger(
        experiment_name=f"{stage}/{cfg.experiment_name}",
        run_name=mlflow_run_name(cfg, run_dir),
        tracking_uri=uri,
        tags=tags,
        # Base du run : aucun artefact n'y est ecrit, ses fichiers sont deja a cote ;
        # serveur (MLFLOW_TRACKING_URI) : son propre emplacement
        artifact_location=(run_dir.resolve() / "mlartifacts").as_uri()
        if uri.startswith("sqlite:")
        else None,
    )

    # La creation du run (premier acces a logger.experiment) appelle mlflow.set_tracking_uri,
    # qui ecrit MLFLOW_TRACKING_URI dans l'environnement : sans restauration, le run suivant
    # du meme processus (balayage -m local) ecrirait dans la base de celui-ci, et les
    # sous-processus en heriteraient.
    before = os.environ.get("MLFLOW_TRACKING_URI")
    try:
        logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
    finally:
        if before is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = before

    return logger


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Aplatit un dict imbrique en cles `a/b/c`."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        out.update(_flatten(v, key) if isinstance(v, dict) else {key: v})
    return out


# --- Resultats finaux ---
def mlflow_finish(logger: MLFlowLogger | None, results: dict[str, Any]) -> None:
    """Resultats finaux : nombres -> metriques `results/...`, textes et booleens -> tags."""
    if logger is None:
        return
    client, run_id = logger.experiment, logger.run_id
    metrics, tags = {}, {}
    for k, v in _flatten(results).items():
        # Ce test passe avant celui des nombres : un bool est aussi un int en Python
        if isinstance(v, bool) or isinstance(v, str):
            tags[f"results/{k}"] = str(v)[:500]
        elif isinstance(v, int | float):
            metrics[f"results/{k}"] = float(v)

    logger.log_metrics(metrics)
    for k, v in tags.items():
        client.set_tag(run_id, k, v)
