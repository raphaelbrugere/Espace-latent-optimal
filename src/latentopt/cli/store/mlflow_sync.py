"""Fusionne les bases MLflow des runs dans la base d'equipe `data/mlflow.db`, pour comparer
tous les modeles dans une seule interface.

    lo mlflow sync                       # Hub + results/ -> data/mlflow.db
    lo mlflow sync --no-hub              # results/ locaux seulement (hors ligne)
    lo mlflow sync --include-running     # aussi les runs non termines

Deux sources : le Hub (une `mlflow.db` par run dans chaque depot, telechargee dans
data/mlflow_hub/ sans les poids) et results/ local pour les runs pas encore publies.

Idempotent : un run est reconnu par son identifiant d'origine (tag `source_run_id`). Relancer
n'importe que les nouveaux runs, et remplace une copie RUNNING dont la source s'est terminee.
La copie contient parametres, metriques avec leur historique, tags, dates, statut, et les
fichiers legers du dossier de run (config.yaml, git.txt, lineage.json, results.json, run.log).

Les runs RUNNING sont ignores par defaut : un job tue par Slurm peut rester RUNNING.
`--include-running` les importe tels quels ; le sync suivant remplace la copie une fois la
source terminee (compteur `updated`).

Commande manuelle, lancee par une seule personne a la fois : les jobs n'ecrivent jamais dans la
base d'equipe. Depots prives : `hf auth login` avant, sinon seuls les depots publics sont vus.

Interface :
    MLFLOW_DISABLE_AGENT_HINT=1 uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db
"""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import reel dans fetch_hub : seulement si le Hub est interroge
    from huggingface_hub import HfApi

from latentopt.mlflow_names import MLFLOW_ARTIFACTS, MLFLOW_DB, quiet_mlflow_env  # noqa: E402

quiet_mlflow_env()  # avant l'import de mlflow

import mlflow  # noqa: E402
from mlflow.entities import Metric, Param, ViewType  # noqa: E402

from latentopt import hub  # noqa: E402
from latentopt.data.paths import data_root  # noqa: E402

TERMINATED = {"FINISHED", "FAILED", "KILLED"}
PARAMS_PER_BATCH, METRICS_PER_BATCH = 100, 1000  # limites de l'API MLflow


def sqlite_uri(path: Path) -> str:
    """URI SQLAlchemy d'une base SQLite, chemin absolu."""
    return "sqlite:///" + path.resolve().as_posix()


def fetch_hub(dest: Path, org: str = hub.ORG, api: "HfApi | None" = None) -> list[str]:
    """Telecharge la `mlflow.db` et les fichiers legers de chaque depot de `org` dans
    dest/<depot>/ (a jour : rien n'est retelecharge) ; renvoie les depots parcourus."""
    from huggingface_hub import HfApi, snapshot_download

    api = api or HfApi()
    patterns = [f"*{name}" for name in (MLFLOW_DB, *MLFLOW_ARTIFACTS)]  # a toute profondeur
    repos = sorted(m.id for m in api.list_models(author=org))
    for repo in repos:
        snapshot_download(repo, local_dir=dest / repo.split("/", 1)[1], allow_patterns=patterns)
    return repos


def source_dbs(dirs: list[Path], central: Path) -> list[Path]:
    """Bases `mlflow.db` trouvees sous ces dossiers, hors la base centrale."""
    found = {p.resolve() for d in dirs for p in d.rglob(MLFLOW_DB)}
    return sorted(found - {central.resolve()})


def imported(client: mlflow.MlflowClient) -> dict[str, tuple[str, str | None]]:
    """source_run_id -> (identifiant central, statut) des runs deja presents dans la base
    centrale. Un run supprime compte comme present (jamais reimporte), avec le statut None ;
    s'il a aussi une copie active, c'est elle qui figure."""
    done, token = {}, None
    exps = [e.experiment_id for e in client.search_experiments(view_type=ViewType.ALL)]
    while exps:
        page = client.search_runs(exps, run_view_type=ViewType.ALL, max_results=1000,
                                  page_token=token)  # fmt: skip
        for r in page:
            source = r.data.tags.get("source_run_id")
            if source is None:
                continue
            if r.info.lifecycle_stage == "active":
                done[source] = (r.info.run_id, r.info.status)
            else:
                done.setdefault(source, (r.info.run_id, None))
        token = page.token
        if not token:
            break
    return done


def target_experiment(client: mlflow.MlflowClient, name: str, artifacts: Path) -> str:
    """Identifiant de l'experience `name` dans la base centrale, creee au besoin."""
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    return client.create_experiment(name, artifact_location=(artifacts / name).resolve().as_uri())


def copy_run(
    src: mlflow.MlflowClient,
    dst: mlflow.MlflowClient,
    run: mlflow.entities.Run,
    exp_name: str,
    db: Path,
    artifacts: Path,
) -> str:
    """Recopie un run de `src` dans `dst` ; renvoie le nouvel identifiant. Les fichiers
    legers sont lus a cote de la base (dossier de run, ou sa copie telechargee du Hub)."""
    info, data = run.info, run.data

    # Run cree dans la base centrale, avec ses tags et l'identifiant d'origine
    tags = {k: v for k, v in data.tags.items() if k != "mlflow.runName"}
    tags |= {"source_db": db.as_posix(), "source_run_id": info.run_id}
    new = dst.create_run(
        target_experiment(dst, exp_name, artifacts),
        start_time=info.start_time,
        tags=tags,
        run_name=info.run_name,
    )
    rid = new.info.run_id

    # Parametres, puis historique complet des metriques, par lots (limites de l'API)
    params = [Param(k, v) for k, v in data.params.items()]
    for i in range(0, len(params), PARAMS_PER_BATCH):
        dst.log_batch(rid, params=params[i : i + PARAMS_PER_BATCH])
    metrics = [
        Metric(m.key, m.value, m.timestamp, m.step)
        for key in data.metrics
        for m in src.get_metric_history(info.run_id, key)
    ]
    for i in range(0, len(metrics), METRICS_PER_BATCH):
        dst.log_batch(rid, metrics=metrics[i : i + METRICS_PER_BATCH])

    # Fichiers legers du dossier de run, puis fermeture avec le statut d'origine
    for name in MLFLOW_ARTIFACTS:
        if (db.parent / name).exists():
            dst.log_artifact(rid, str(db.parent / name))
    dst.set_terminated(rid, status=info.status, end_time=info.end_time)
    return rid


def sync(dirs: list[Path], central: Path, include_running: bool = False) -> dict:
    """Importe les nouveaux runs des bases trouvees sous `dirs` ; renvoie les compteurs
    (imported, updated, present, running). Un run present dans plusieurs bases n'est importe
    qu'une fois. updated : copie centrale RUNNING dont la source est terminee, mise a la
    corbeille MLflow et remplacee par une copie complete."""
    # Base centrale et runs deja presents, avant toute copie
    central.parent.mkdir(parents=True, exist_ok=True)
    artifacts = central.with_name(central.stem + "_artifacts")
    counts = {"imported": 0, "updated": 0, "present": 0, "running": 0}
    dst = mlflow.MlflowClient(sqlite_uri(central))
    done = imported(dst)

    # Parcours des bases sources, experience par experience, run par run
    for db in source_dbs(dirs, central):
        src = mlflow.MlflowClient(sqlite_uri(db))
        for exp in src.search_experiments(view_type=ViewType.ALL):
            for run in src.search_runs([exp.experiment_id], run_view_type=ViewType.ALL):
                copy, status = done.get(run.info.run_id, (None, None))

                # Copie RUNNING dont la source est maintenant terminee : remplacee par une complete
                if copy and status == "RUNNING" and run.info.status in TERMINATED:
                    dst.delete_run(copy)
                    new = copy_run(src, dst, run, exp.name, db, artifacts)
                    done[run.info.run_id] = (new, run.info.status)
                    counts["updated"] += 1

                # Deja importe : rien a faire
                elif copy:
                    counts["present"] += 1

                # Encore en cours et non demande : on le signale et on le saute
                elif run.info.status not in TERMINATED and not include_running:
                    counts["running"] += 1
                    print(f"en cours, ignore : {exp.name} - {run.info.run_name} ({db})")

                # Nouveau run : copie complete
                else:
                    new = copy_run(src, dst, run, exp.name, db, artifacts)
                    done[run.info.run_id] = (new, run.info.status)
                    counts["imported"] += 1
    return counts


def main(argv: list[str] | None = None) -> None:
    """Point d'entree `lo mlflow sync` : telecharge le Hub (sauf --no-hub), puis fusionne."""
    # Arguments ; la base d'equipe par defaut est dans DATA_ROOT
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--no-hub", action="store_true", help="ne lit pas les depots du Hub")
    p.add_argument("--db", type=Path, default=None,
                   help="base d'equipe (defaut : <DATA_ROOT>/mlflow.db)")  # fmt: skip
    p.add_argument("--include-running", action="store_true")
    args = p.parse_args(argv)
    args.db = args.db or data_root() / MLFLOW_DB

    # Sources : results/ local, et le cache du Hub s'il n'est pas desactive
    dirs = [hub.results_root()]
    if not args.no_hub:
        cache = data_root() / "mlflow_hub"
        repos = fetch_hub(cache)
        print(f"Hub : {len(repos)} depots de {hub.ORG} -> {cache}")
        dirs.append(cache)

    # Fusion, puis bilan
    counts = sync(dirs, args.db, args.include_running)
    print(f"{counts['imported']} importes, {counts['present']} deja presents, "
          f"{counts['running']} en cours ignores, {counts['updated']} mis a jour "
          f"-> {args.db}")  # fmt: skip


if __name__ == "__main__":
    main()
