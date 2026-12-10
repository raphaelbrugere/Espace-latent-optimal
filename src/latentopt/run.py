"""Dossier de run, commun a `lo pretrain` (results/<run>/backbone/), `lo train`
(results/<run>/downstream/<tache>-<neck>-<tete>-<date>/) et `lo eval`
(<dossier downstream>/eval/<split>-<date>/), voir latentopt/hub.py.

    <run_dir>/
    |-- config.yaml     config complete resolue (se suffit a elle-meme)
    |-- git.txt         commit, branche, fichiers non commites
    |-- lineage.json    empreintes de uv.lock (environnement) et des splits figes (donnees)
    |-- run.log         avancement (handler fichier de Hydra + LogProgress) ; pas pour eval
    |-- metrics.csv     metriques par pas et par epoch (CSVLogger de Lightning) ; pas pour eval
    |-- checkpoints/    last.ckpt : reprise d'un run interrompu
    |-- backbone.pt     state_dict du backbone (save_backbone) ; neck.pt et head.pt pour `lo train`
    |-- README.md       fiche du dossier (hub.write_card), pour backbone/ et downstream/<...>
    |-- results.json    empreintes, parametres, resultats finaux ; ecrit en dernier
    `-- mlflow.db       suivi MLflow du run : config, courbes, resultats, tags (mlflow_logger)

`backbone.pt` et `results.json` forment le format relu par
`models/backbones/internal.py` : le modifier casse le rechargement des runs existants. Un
dossier de run n'est ecrit que par son run, puis plus jamais modifie : c'est ce qui permet de
publier sans rien ecraser (hub.plan).

MLflow : une base SQLite par dossier de run (`mlflow_logger`, `mlflow_finish`). Un seul
programme y ecrit, donc aucun conflit de verrou, meme sur le disque reseau du DCE ou
tournent des jobs simultanes. La base est publiee sur le Hub avec le run, et `lo mlflow sync`
(commande manuelle) fusionne ensuite les runs termines (Hub et results/ locaux) dans la base
d'equipe data/mlflow.db. Le dossier de run reste la reference (poids,
checkpoints) : MLflow l'indexe, il ne le remplace pas.
"""

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import lightning as L
import torch.nn as nn
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf, open_dict

from latentopt import hub
from latentopt.data.paths import PROJECT_ROOT
from latentopt.data.splits import SPLITS_DIR
from latentopt.mlflow_names import MLFLOW_ARTIFACTS, MLFLOW_DB, quiet_mlflow_env  # noqa: F401
from latentopt.models.contract import count_params, weights_hash

log = logging.getLogger(__name__)

DEVICES = ("auto", "cpu", "cuda")  # env.device
COMPILE_MODES = ("auto", True, False)  # env.compile (auto, true, false en YAML)
GRAD_CHECKPOINTING_MODES = ("auto", True, False)  # env.grad_checkpointing
SMALL_GPU_GB = 20  # grad_checkpointing=auto : active en dessous (slurm/README.md)
ACCELERATORS = {"cpu": "cpu", "cuda": "gpu"}  # device resolu -> accelerator de Lightning
PRECISIONS = {"fp32": "32-true", "fp16": "16-mixed", "bf16": "bf16-mixed"}
RESULTS_FORMAT = 1  # cle `format` des results.json (docs/HUB.md)


def _git(*args: str) -> str | None:
    """Sortie d'une commande git dans le depot ; None si git est absent ou echoue."""
    try:
        out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info() -> dict[str, Any]:
    # Git absent ou hors depot : les champs valent None, le run ne plante pas
    """Commit, branche et fichiers modifies du depot ; champs None hors depot."""
    changed = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(changed),
        "changed": changed.splitlines() if changed else [],
        "author": _git("config", "user.name"),
    }


def unpushed_commit() -> str | None:
    """HEAD s'il n'est sur aucune branche distante connue (`git push` pas fait), sinon None."""
    head = _git("rev-parse", "HEAD")
    if head is None:
        return None
    return head if _git("rev-list", "-n1", "HEAD", "--not", "--remotes") else None


def confirm_pushed(ask: Callable[[str], str] = input) -> bool:
    """Avant un run (`lo pretrain|train|eval`) : le commit doit etre sur GitHub.

    git.txt et MLflow enregistrent le commit du run ; s'il n'est pas pousse, personne d'autre
    ne peut retrouver le code du run. En terminal, demande s'il faut continuer (y/n, non par
    defaut) ; sans terminal (job Slurm, CI, tests), avertit seulement.
    """
    commit = unpushed_commit()
    if commit is None:
        return True
    warning = (
        f"Le commit {commit[:7]} n'est pas pousse sur GitHub : le run l'enregistrera, mais "
        "personne d'autre ne pourra retrouver son code. Sans `git push`, la tracabilite du run "
        "est cassee."
    )
    if sys.stdin.isatty():
        try:
            answer = ask(f"{warning}\nPousser d'abord (git push). Continuer quand meme ? [y/n] ")
            return answer.strip().lower() in ("y", "yes")
        except EOFError:
            pass  # Windows : NUL (stdin=DEVNULL) passe pour un terminal, mais rien n'y repond
    print(f"ATTENTION : {warning}", file=sys.stderr)
    return True


def _sha256_text(path: Path) -> str:
    """Empreinte d'un fichier texte, fins de ligne normalisees : meme valeur sous Windows
    (CRLF apres ecriture locale) et sous Linux."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def lineage() -> dict[str, Any]:
    """Environnement et donnees du run : empreinte de uv.lock et de chaque split fige.

    Le commit les fixe deja quand l'arbre est propre ; les empreintes restent justes avec un
    arbre modifie et permettent de comparer deux runs sans remonter l'historique git.
    """
    lock = PROJECT_ROOT / "uv.lock"
    return {
        "uv_lock_sha256": _sha256_text(lock) if lock.exists() else None,
        "splits_sha256": {p.stem: _sha256_text(p) for p in sorted(SPLITS_DIR.glob("*.json"))},
    }


def check_launch(cfg: DictConfig, git: dict[str, Any], check_dirty: bool = True) -> None:
    """Garde-fous avant tout calcul (CONTRIBUTING.md, slurm/README.md). check_dirty=False :
    sans le garde-fou de l'arbre git (`lo eval`, qui n'entraine rien)."""
    if cfg.env.name == "dce" and "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError(
            "env=dce hors d'un job Slurm : le run tournerait sur la passerelle. Soumettre "
            "avec launcher=long (ou short) et -m, ou lancer depuis une session srun."
        )
    # Tout run sur le DCE (job Slurm ou srun) ; les configs smoke mettent env.allow_dirty: true
    if check_dirty and cfg.env.name == "dce" and git["dirty"] and not cfg.env.allow_dirty:
        raise RuntimeError(
            "run sur le DCE avec un arbre git non commite (CONTRIBUTING.md) : commiter, ou "
            "env.allow_dirty=true en connaissance de cause. Fichiers : "
            + ", ".join(git["changed"][:5])
        )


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


def quiet_libraries() -> None:
    """Messages d'information de Lightning et MLflow masques : GPU detecte, graine, resume du
    modele, creation de la base MLflow... redisent la config ou nos propres lignes. Leurs
    avertissements et erreurs restent affiches."""
    quiet_mlflow_env()  # si mlflow est importe apres
    for name in ("lightning.pytorch", "lightning.fabric", "mlflow"):
        logging.getLogger(name).setLevel(logging.WARNING)


def apply_grad_checkpointing(cfg: DictConfig, accelerator: str) -> None:
    """Ecrit env.grad_checkpointing, resolu (auto -> bool), dans cfg.backbone.grad_checkpointing :
    le yaml du backbone n'a pas cette cle, config.yaml garde la valeur utilisee."""
    gc = resolve_grad_checkpointing(cfg.env.grad_checkpointing, accelerator)
    with open_dict(cfg):
        cfg.backbone.grad_checkpointing = gc


def write_config(cfg: DictConfig, run_dir: Path) -> None:
    """config.yaml : config complete resolue. A reecrire si le run complete sa config apres
    prepare() (valeur resolue sur le noeud, ex. grad_checkpointing=auto)."""
    (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def prepare(cfg: DictConfig, run_dir: Path, check_dirty: bool = True) -> dict[str, Any]:
    """Verifie le lancement (check_launch), ecrit config.yaml (resolue), git.txt et
    lineage.json. Renvoie l'etat git, avec la lignee sous la cle `lineage`."""
    quiet_libraries()
    git = git_info()
    check_launch(cfg, git, check_dirty)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_config(cfg, run_dir)
    lines = [f"commit: {git['commit']}", f"branch: {git['branch']}", f"dirty: {git['dirty']}"]
    (run_dir / "git.txt").write_text("\n".join(lines + git["changed"]) + "\n", encoding="utf-8")
    git = {**git, "lineage": lineage()}
    (run_dir / "lineage.json").write_text(
        json.dumps(git["lineage"], indent=2) + "\n", encoding="utf-8"
    )
    log.info(
        "run dir %s | commit %s%s",
        run_dir,
        git["commit"],
        " (dirty)" if git["dirty"] else "",
    )
    return git


def resume_checkpoint(resume: str | None) -> Path | None:
    """last.ckpt a reprendre (`resume=`), comme hub.locate : chemin absolu, relatif a la racine
    du projet, ou commencant par un nom de run (`<run>/backbone/checkpoints/last.ckpt`), quel
    que soit le dossier de lancement. Jamais telecharge. None : pas de reprise.

    Le run repris ecrit dans un nouveau dossier date ; celui du checkpoint n'est pas modifie."""
    if not resume:
        return None
    path = hub.locate(resume, pull=False)
    if not path.is_file():
        what = "n'est pas un fichier" if path.exists() else "absent"
        raise FileNotFoundError(f"resume={resume} : checkpoint {path} {what}")
    return path


def resumed_from(cfg: DictConfig, ckpt: Path | None) -> str | None:
    """Checkpoint repris, pour results.json : relatif a results_root (`<run>/.../last.ckpt`),
    sinon absolu ; None sans reprise."""
    if ckpt is None:
        return None
    try:
        return ckpt.resolve().relative_to(Path(cfg.env.results_root).resolve()).as_posix()
    except ValueError:
        return ckpt.resolve().as_posix()


def write_results(run_dir: Path, results: dict[str, Any]) -> None:
    """results.json du dossier, precede de la cle `format` (RESULTS_FORMAT)."""
    payload = {"format": RESULTS_FORMAT, **results}
    (run_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def save_backbone(run_dir: Path, backbone: nn.Module, **results: Any) -> dict[str, Any]:
    """backbone.pt, README.md puis results.json (qui marque le run termine), avec
    l'empreinte des poids enregistres."""
    import torch

    backbone = backbone.cpu().eval()
    torch.save(backbone.state_dict(), run_dir / "backbone.pt")
    payload = {
        "backbone_sha256": weights_hash(backbone),
        "backbone_params": count_params(backbone),
        **results,
    }
    hub.write_card(run_dir, payload)
    write_results(run_dir, payload)
    log.info(
        "backbone.pt sauvegarde, sha256 %s",
        payload["backbone_sha256"][:12],
    )
    return payload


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
        "stage": stage,
        **name_tags(run_dir),
        "author": str(git.get("author")),
        "git_commit": str(git["commit"]),
        "git_branch": str(git["branch"]),
        "git_dirty": str(git["dirty"]),
        "run_dir": run_dir.resolve().as_posix(),
        "env": cfg.env.name,
        **env_tags(),
    }
    if "SLURM_JOB_ID" in os.environ:
        tags["slurm_job_id"] = os.environ["SLURM_JOB_ID"]
    if stage == "eval" and cfg.get("split"):
        tags["eval_split"] = str(cfg.split)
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


def mlflow_finish(logger: MLFlowLogger | None, results: dict[str, Any]) -> None:
    """Resultats finaux : nombres -> metriques `results/...`, textes et booleens -> tags."""
    if logger is None:
        return
    client, run_id = logger.experiment, logger.run_id
    metrics, tags = {}, {}
    for k, v in _flatten(results).items():
        if isinstance(v, bool) or isinstance(v, str):
            tags[f"results/{k}"] = str(v)[:500]
        elif isinstance(v, int | float):
            metrics[f"results/{k}"] = float(v)
    logger.log_metrics(metrics)
    for k, v in tags.items():
        client.set_tag(run_id, k, v)


class LogProgress(L.Callback):
    """Une ligne par epoch dans run.log : metriques d'epoch, lr, temps ecoule."""

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.t0 = time.time()

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        metrics = {k: round(float(v), 4) for k, v in trainer.callback_metrics.items()}
        lr = trainer.optimizers[0].param_groups[0]["lr"]
        elapsed = (time.time() - self.t0) / 60
        log.info(
            "epoch %d/%d | %s | lr %.2e | %.1f min",
            trainer.current_epoch + 1,
            trainer.max_epochs,
            metrics,
            lr,
            elapsed,
        )
