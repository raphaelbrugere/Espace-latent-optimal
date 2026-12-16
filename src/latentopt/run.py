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
    `-- mlflow.db       suivi MLflow du run : config, courbes, resultats, tags (mlflow_tracking)

`backbone.pt` et `results.json` forment le format relu par
`models/backbones/internal.py` : le modifier casse le rechargement des runs existants. Un
dossier de run n'est ecrit que par son run, puis plus jamais modifie : c'est ce qui permet de
publier sans rien ecraser (hub.plan).

MLflow : une base SQLite par dossier de run (`mlflow_tracking`, `mlflow_logger` et
`mlflow_finish`). Un seul programme y ecrit, donc aucun conflit de verrou, meme sur le disque
reseau du DCE ou tournent des jobs simultanes. La base est publiee sur le Hub avec le run,
et `lo mlflow sync` (commande manuelle) fusionne ensuite les runs termines (Hub et results/
locaux) dans la base d'equipe data/mlflow.db. Le dossier de run reste la reference (poids,
checkpoints) : MLflow l'indexe, il ne le remplace pas.
"""

import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightning as L
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf, open_dict

from latentopt import hardware, hub
from latentopt.data.paths import PROJECT_ROOT
from latentopt.data.splits import SPLITS_DIR
from latentopt.mlflow_names import quiet_mlflow_env
from latentopt.models.contract import count_params, weights_hash

log = logging.getLogger(__name__)

RESULTS_FORMAT = 1  # cle `format` des results.json (docs/HUB.md)


# --- Git et lignee : ce qui fixe le code et les donnees d'un run ---
def _git(*args: str) -> str | None:
    """Sortie d'une commande git dans le depot ; None si git est absent ou echoue."""
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info() -> dict[str, Any]:
    """Commit, branche et fichiers modifies du depot ; champs None hors depot."""
    # Git absent ou hors depot : les champs valent None, le run ne plante pas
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


# --- Garde-fous et preparation d'un run ---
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
    gc = hardware.resolve_grad_checkpointing(cfg.env.grad_checkpointing, accelerator)

    with open_dict(cfg):
        cfg.backbone.grad_checkpointing = gc


# --- Dossier du run : config, resultats et sauvegarde du backbone ---
def write_config(cfg: DictConfig, run_dir: Path) -> None:
    """config.yaml : config complete resolue.

    A rappeler si le run complete sa config apres prepare() (valeur resolue sur le noeud,
    ex. grad_checkpointing=auto)."""
    (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")


def prepare(cfg: DictConfig, run_dir: Path, check_dirty: bool = True) -> dict[str, Any]:
    """Verifie le lancement (check_launch), ecrit config.yaml (resolue), git.txt et
    lineage.json. Renvoie l'etat git, avec la lignee sous la cle `lineage`."""
    # Masque les messages bavards avant de creer le logger MLflow
    quiet_libraries()
    git = git_info()

    # Garde-fous d'abord : si on refuse, rien n'est ecrit dans le dossier
    check_launch(cfg, git, check_dirty)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_config(cfg, run_dir)

    lines = [
        f"commit: {git['commit']}",
        f"branch: {git['branch']}",
        f"dirty: {git['dirty']}",
    ]

    (run_dir / "git.txt").write_text(
        "\n".join(lines + git["changed"]) + "\n",
        encoding="utf-8",
    )

    git = {**git, "lineage": lineage()}

    (run_dir / "lineage.json").write_text(
        json.dumps(git["lineage"], indent=2) + "\n",
        encoding="utf-8",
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
    # En dernier : results.json marque le dossier comme partie terminee (hub.parts)
    write_results(run_dir, payload)

    log.info(
        "backbone.pt sauvegarde, sha256 %s",
        payload["backbone_sha256"][:12],
    )
    return payload


# --- Suivi pendant l'entrainement ---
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
