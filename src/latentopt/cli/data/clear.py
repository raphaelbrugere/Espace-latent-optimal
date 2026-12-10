"""Vide les dossiers generes par le projet (donnees, resultats, caches), apres confirmation.

    lo clear --all                     # toutes les cibles
    lo clear --target features mlflow  # une partie

Cibles, emplacements resolus comme ailleurs dans le code (variables d'environnement comprises) :
    results   runs (OUTPUT_ROOT) : poids perdus s'ils ne sont pas publies (`lo hub push`)
    datasets  DATA_ROOT/datasets : re-telecharges par `lo data prepare`
    features  features en cache (FEATURES_ROOT) : recalculees
    models    poids externes (MODELS_ROOT) : re-telecharges par `lo data prepare`
    mlflow    DATA_ROOT/mlflow.db, mlflow_hub/, mlflow_artifacts/ (`lo mlflow sync`), et
              mlflow.db, mlruns/, mlartifacts/ a la racine (`mlflow ui`)
    cache     caches Python et outils, sorties Hydra/Lightning a la racine

Seuls les fichiers non suivis par git sont supprimes. Les dossiers de data/ sont vides, jamais
supprimes. La liste et la taille sont affichees, puis une confirmation y/n est demandee :
sans `y`, rien n'est supprime.
"""

import argparse
import shutil
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path

from latentopt.data.paths import PROJECT_ROOT, data_root, datasets_root, features_root, models_root
from latentopt.hub import results_root

KEEP = {".gitkeep"}
# Crees a la racine du projet par les outils (pytest, ruff, mypy, Hydra, Lightning), pas par le code
ROOT_CACHES = [
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "outputs",
    "multirun",
    "lightning_logs",
]
# Crees a la racine par `mlflow ui` lance sans argument
ROOT_MLFLOW = ["mlflow.db", "mlruns", "mlartifacts"]
# Pas de recherche de __pycache__ ici : .venv est gere par uv, data/ et results/ sont trop gros
# pour etre parcourus en entier
SKIP = {".venv", ".git", "data", "results"}


def existing(paths: Iterable[Path]) -> list[Path]:
    """Les chemins de `paths` qui existent sur le disque."""
    return [p for p in paths if p.exists()]


def contents(folder: Path) -> list[Path]:
    """Contenu de `folder`, sans les .gitkeep (le dossier lui-meme reste)."""
    return sorted(p for p in folder.iterdir() if p.name not in KEEP) if folder.is_dir() else []


def mlflow_paths() -> list[Path]:
    """Fichiers et dossiers MLflow : ceux de DATA_ROOT, puis ceux laisses a la racine."""
    team = (data_root() / n for n in ("mlflow.db", "mlflow_hub", "mlflow_artifacts"))
    return existing(team) + existing(PROJECT_ROOT / n for n in ROOT_MLFLOW)


def cache_paths() -> list[Path]:
    """Caches a la racine, et tous les __pycache__ des dossiers du projet hors SKIP."""
    found = existing(PROJECT_ROOT / n for n in ROOT_CACHES)
    tops = [d for d in PROJECT_ROOT.iterdir() if d.is_dir() and d.name not in SKIP]
    found += [d for top in tops for d in top.rglob("__pycache__")]
    return sorted(set(found))


TARGETS: dict[str, Callable[[], list[Path]]] = {
    "results": lambda: contents(results_root()),
    "datasets": lambda: contents(datasets_root()),
    "features": lambda: contents(features_root()),
    "models": lambda: contents(models_root()),
    "mlflow": mlflow_paths,
    "cache": cache_paths,
}


def tracked() -> set[Path]:
    """Fichiers suivis par git et leurs dossiers parents ; vide hors d'un depot git."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return set()
    files = [(PROJECT_ROOT / f).resolve() for f in out.split("\0") if f]
    return {*files, *(parent for f in files for parent in f.parents)}


def size(path: Path) -> int:
    """Taille en octets d'un fichier, ou de tout son contenu pour un dossier."""
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    return sum(f.lstat().st_size for f in path.rglob("*") if f.is_file() or f.is_symlink())


def human(n: float) -> str:
    """Taille lisible (o, Ko, Mo, Go, To) avec une decimale au-dela des octets."""
    for unit in ("o", "Ko", "Mo", "Go"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "o" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} To"


def remove(path: Path) -> None:
    """Supprime un dossier et son contenu, ou un fichier ; un lien est seulement retire."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def confirm(question: str) -> bool:
    """Vrai seulement sur une reponse `y` ; une entree fermee (EOF) vaut non."""
    try:
        return input(f"{question} [y/n] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def main(argv: list[str] | None = None) -> int:
    """Point d'entree `lo clear` ; renvoie 0 si rien a faire ou supprime, 1 si annule."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "-a",
        "--all",
        action="store_true",
        help="toutes les cibles",
    )
    which.add_argument(
        "-t",
        "--target",
        nargs="+",
        choices=list(TARGETS),
        metavar="CIBLE",
        help=f"parmi {', '.join(TARGETS)}",
    )
    args = p.parse_args(argv)

    # Sans doublon, dans l'ordre saisi
    names = list(TARGETS) if args.all else list(dict.fromkeys(args.target))

    # Plan calcule avant toute suppression
    protected = tracked()
    plan = {name: [p for p in TARGETS[name]() if p.resolve() not in protected] for name in names}

    # Affichage du plan
    total = 0
    for name, paths in plan.items():
        sizes = [size(path) for path in paths]
        total += sum(sizes)
        print(f"[{name}] {len(paths)} element(s), {human(sum(sizes))}")
        for path, s in zip(paths, sizes, strict=True):
            print(f"  {path}  ({human(s)})")
    if not any(plan.values()):
        print("Rien a supprimer.")
        return 0

    # Rien n'est supprime sans `y`
    if not confirm(f"Supprimer definitivement {human(total)} ({', '.join(names)}) ?"):
        print("Annule, rien n'a ete supprime.")
        return 1

    for paths in plan.values():
        for path in paths:
            remove(path)
    print("Supprime.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
