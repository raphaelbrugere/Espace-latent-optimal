"""Evalue les entrainements de `lo train` : neck et tete sur leur backbone (configs/eval.yaml).

    lo eval downstream='[<run>/downstream/pets_seg-fpn-conv_seg-<date>,<run>/downstream/<...>]'
    lo eval downstream=... split=test

Chaque evaluation ecrit dans <run>/eval/<split>-<date>/ : results.json, config.yaml, git.txt,
lineage.json, et un run MLflow dans son mlflow.db. Le dossier d'entrainement n'est pas modifie ;
seul run.log va dans results/.eval/<date>/.
"""

import logging
import os

import hydra
import torch
from omegaconf import DictConfig

from latentopt import hardware, hub, mlflow_tracking, run
from latentopt.config import CONFIGS_DIR, register_resolvers
from latentopt.evaluation.evaluate import evaluate_downstream, write

register_resolvers()
log = logging.getLogger("eval")


@hydra.main(version_base="1.3", config_path=CONFIGS_DIR, config_name="eval")
def main(cfg: DictConfig) -> None:
    """Evalue les downstream de la config et ecrit un dossier eval/ par entrainement."""
    # Chemins passes par variables d'environnement, lues par le reste du code
    os.environ["DATA_ROOT"] = cfg.env.data_root
    os.environ["OUTPUT_ROOT"] = cfg.env.results_root  # designes par nom (hub.locate)

    # Garde-fous ici et aussi dans run.prepare() : echec avant le calcul, sans rien ecrire
    run.quiet_libraries()
    run.check_launch(cfg, run.git_info(), check_dirty=False)
    # Validation seule : le resultat est ignore, pas de Trainer ici
    hardware.lightning_settings(cfg.env.device, cfg.precision)

    # Calcul des scores de chaque downstream
    use_cuda = hardware.resolve_device(cfg.env.device) == "cuda"
    results = evaluate_downstream(
        list(cfg.downstream),
        split=cfg.split,
        device=torch.device("cuda" if use_cuda else "cpu"),
        precision=cfg.precision,
        cache_features=cfg.cache_features,
        num_workers=cfg.env.num_workers,
        batch_size=cfg.batch_size,
    )

    # Ecriture par entrainement : dossier eval/, run MLflow, puis resultats
    for trained, entry in results.items():
        eval_dir = trained / hub.EVAL / hub.eval_name(cfg.split, hub.stamp())
        git = run.prepare(cfg, eval_dir, check_dirty=False)
        mlflow = mlflow_tracking.mlflow_logger(cfg, "eval", eval_dir, git)
        mlflow_tracking.mlflow_finish(mlflow, entry)
        if mlflow is not None:
            mlflow.finalize("success")  # pas de Trainer pour le faire

        # En dernier : marque l'evaluation terminee (hub.parts)
        write(eval_dir, entry)
        log.info(
            "%s -> %s",
            trained.name,
            eval_dir / "results.json",
        )


if __name__ == "__main__":
    main()
