"""Pre-entrainement d'un backbone (configs/pretrain.yaml).

    lo pretrain experiment=smoke                     # smoke run, CPU
    lo pretrain backbone=vit_s8                      # local
    lo pretrain experiment=<nom> launcher=long -m    # job Slurm (slurm/README.md)

Le run ecrit dans results/<donnees>-<archi>-<methode>-<date>/backbone/ et est suivi dans MLflow
(pretrain/<experiment_name>). Les downstream de ce backbone vont dans results/<run>/.
"""

import logging
import os
import time
from pathlib import Path

import hydra
import lightning as L
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from latentopt import hardware, mlflow_tracking, run
from latentopt.config import CONFIGS_DIR, register_resolvers
from latentopt.data.datasets.base import Subset
from latentopt.evaluation.tasks import get_task
from latentopt.methods import LeJEPAModule, MultiViewTransform

register_resolvers()
log = logging.getLogger("pretrain")


def views_transform(cfg: DictConfig) -> MultiViewTransform:
    """Vues du pre-entrainement : taille du pool, `method.num_views`, `method.augment` ;
    `env.augment_on_gpu` choisit ou elles sont calculees (methods/views.py)."""
    augment = OmegaConf.to_container(cfg.method.augment, resolve=True)
    return MultiViewTransform(
        cfg.data.img_size,
        cfg.method.num_views,
        **augment,
        on_gpu=cfg.env.augment_on_gpu,
    )


def build(cfg: DictConfig) -> tuple[LeJEPAModule, DataLoader, DataLoader | None]:
    """Config -> module Lightning et DataLoaders ; aucun entrainement (le sondage du GPU de
    hardware.resolve_device est mis en cache)."""
    m = cfg.method
    workers = cfg.env.num_workers

    # Donnees d'entrainement : chaque image donne V vues augmentees
    source = instantiate(cfg.data.source)
    views = views_transform(cfg)
    train = DataLoader(
        Subset(source, range(len(source)), views),
        batch_size=m.batch_size,
        shuffle=m.shuffle,
        drop_last=m.drop_last,
        num_workers=workers,
        persistent_workers=workers > 0,
        # Copie vers le GPU asynchrone ; ~100 Mo par pas (25 en uint8, env.augment_on_gpu),
        # seul DataLoader ou cela compte
        pin_memory=hardware.resolve_device(cfg.env.device) == "cuda",
    )
    # Validation : sonde en ligne, absente si le pool n'a pas de tache de classification.
    # Non persistant, a garder : recreer les workers a chaque epoch tire un nombre aleatoire
    probe_task = cfg.data.get("probe_task")
    val = (
        DataLoader(get_task(probe_task).dataset("val"), batch_size=256, num_workers=workers)
        if probe_task is not None
        else None
    )

    # Modele et optimiseur, augmentations GPU si elles sont calculees sur le GPU
    model = instantiate(m.model)(backbone=instantiate(cfg.backbone))
    module = LeJEPAModule(
        model,
        instantiate(m.optimizer),
        warmup_epochs=m.warmup_epochs,
        augment=views.gpu,
    )
    return module, train, val


@hydra.main(version_base="1.3", config_path=CONFIGS_DIR, config_name="pretrain")
def main(cfg: DictConfig) -> None:
    """Pre-entraine le backbone de la config, de la preparation du dossier a l'export."""
    # Chemins passes par variables d'environnement, lues par le reste du code
    os.environ["DATA_ROOT"] = cfg.env.data_root
    os.environ["OUTPUT_ROOT"] = cfg.env.results_root  # designes par nom (hub.locate)

    # Preparation : reprise eventuelle, dossier du run, verifications et journaux
    ckpt = run.resume_checkpoint(cfg.resume)  # avant tout calcul : chemin faux = arret
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    git = run.prepare(cfg, run_dir)
    settings = hardware.lightning_settings(cfg.env.device, cfg.method.precision)
    run.apply_grad_checkpointing(cfg, settings["accelerator"])  # auto : resolu sur le noeud
    run.write_config(cfg, run_dir)  # config.yaml : la valeur utilisee, lue par internal.load
    mlflow = mlflow_tracking.mlflow_logger(cfg, "pretrain", run_dir, git)
    L.seed_everything(cfg.seed, workers=False)  # torch, random, numpy ; workers seedes par torch

    # Modele, donnees et compilation
    module, train, val = build(cfg)
    compiled = hardware.resolve_compile(cfg.env.compile, settings["accelerator"])
    if compiled:
        os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # defaut actuel, sans avertissement
        module.model.backbone.compile()  # en place : state_dict inchange (backbone.pt, last.ckpt)

    # Entrainement
    trainer = L.Trainer(
        max_epochs=cfg.method.epochs,
        limit_train_batches=cfg.method.max_steps_per_epoch,
        limit_val_batches=cfg.trainer.limit_val_batches,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        default_root_dir=run_dir,
        logger=[CSVLogger(save_dir=run_dir, name="", version=""), *filter(None, [mlflow])],
        callbacks=[
            ModelCheckpoint(dirpath=run_dir / "checkpoints", save_last=True, save_top_k=0),
            run.LogProgress(),
        ],
        enable_progress_bar=cfg.env.progress_bar,
        devices=1,
        **settings,
    )
    log.info(
        "Trainer %s | compile %s | grad_checkpointing %s | %d images de pre-entrainement",
        settings,
        compiled,
        cfg.backbone.get("grad_checkpointing"),
        len(train.dataset),
    )

    # Pre-entrainement, puis duree en heures
    t0 = time.time()
    trainer.fit(module, train, val, ckpt_path=ckpt)
    hours = (time.time() - t0) / 3600

    # Export du backbone et de ses metriques finales
    final = {k: float(v) for k, v in trainer.callback_metrics.items()}
    payload = run.save_backbone(
        run_dir,
        module.model.backbone,
        method=cfg.method.name,
        epochs=trainer.current_epoch,
        steps=trainer.global_step,
        precision=settings["precision"],
        compiled=compiled,
        gpu_hours=round(hours, 3)
        if trainer.accelerator.__class__.__name__ == "CUDAAccelerator"
        else 0.0,
        final_metrics=final,
        git_commit=git["commit"],
        git_dirty=git["dirty"],
        resumed_from=run.resumed_from(cfg, ckpt),
        # Empreinte des augmentations (data/transforms.py), comme `pipelines` de lo train
        pipelines={"pretrain": views_transform(cfg).fingerprint()},
    )
    mlflow_tracking.mlflow_finish(mlflow, payload)


if __name__ == "__main__":
    main()
