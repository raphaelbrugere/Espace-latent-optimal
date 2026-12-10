"""Telecharge les datasets dans DATA_ROOT/datasets et les poids externes dans DATA_ROOT/models.
Seul point du code qui accede au reseau.

    lo data prepare                              # tout
    lo data prepare imagenette oxford_pets       # une partie
    lo data prepare dino_vits8                   # poids DINO du ViT-S/8
    lo data prepare oxford_pets --force-download # supprime et re-telecharge ce dataset
    lo data prepare --force-splits               # reecrit aussi les splits figes

Splits figes (src/latentopt/data/splits/*.json) : crees s'ils manquent, jamais reecrits sans
`--force-splits`, qui change les ensembles et rend les scores incomparables aux anciens.
Sur une installation a jour, le diff git doit rester vide.

`--force-download` supprime le dossier du dataset (et son archive) avant de le telecharger,
utile si le telechargement est interrompu ou corrompu. Il ne concerne pas les poids.

`--verbose` affiche les barres de progression et la duree des telechargements. Sans lui, les
barres sont masquees (elles rempliraient les logs Slurm).
"""

import argparse
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial

from latentopt.data.datasets.registry import DOWNLOADABLE as DATASETS
from latentopt.data.paths import datasets_root
from latentopt.models.backbones.external import DOWNLOADS as WEIGHTS


@contextmanager
def progress_bars(verbose: bool) -> Iterator[None]:
    """Masque les barres de telechargement sans `--verbose`, puis retablit l'etat d'origine."""
    if verbose:
        # Barres deja visibles par defaut : rien a faire
        yield
    else:
        import datasets.utils.logging as datasets_logging
        import huggingface_hub.utils as hub_utils
        from torchvision.datasets import utils as tv_utils

        # Etats d'origine, restaures a la sortie pour ne pas changer un reglage pose ailleurs
        tqdm = tv_utils.tqdm
        datasets_was_on = datasets_logging.is_progress_bar_enabled()
        hub_was_off = hub_utils.are_progress_bars_disabled()

        # `_urlretrieve` lit le nom `tqdm` a chaque appel, d'ou le remplacement
        tv_utils.tqdm = partial(tqdm, disable=True)
        datasets_logging.disable_progress_bar()
        hub_utils.disable_progress_bars()
        try:
            yield
        finally:
            tv_utils.tqdm = tqdm
            if datasets_was_on:
                datasets_logging.enable_progress_bar()
            if not hub_was_off:
                hub_utils.enable_progress_bars()


@contextmanager
def console_log() -> Iterator[None]:
    """Affiche les messages `info` du paquet (ex. creation des splits) pendant le bloc."""
    logger = logging.getLogger("latentopt")

    # Handler qui ecrit sur la sortie standard, indente de deux espaces
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("  %(message)s"))

    # Etat d'origine, restaure a la sortie
    level_before = logger.level

    # Activation : le logger filtre les `info` par defaut, il faut baisser le niveau pour les voir
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        # Restauration : le logger redevient comme avant le bloc
        logger.removeHandler(handler)
        logger.setLevel(level_before)


def main(argv: list[str] | None = None) -> None:
    # Tous les datasets et poids connus
    """Point d'entree de `lo data prepare` : telecharge les datasets et poids demandes."""
    names = [*DATASETS, *WEIGHTS]

    # Lecture des arguments de la ligne de commande
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "names",
        nargs="*",
        help=f"parmi {', '.join(names)} (defaut : tous)",
    )
    p.add_argument(
        "--force-splits",
        action="store_true",
        help="reecrit les JSON de splits",
    )
    p.add_argument(
        "--force-download",
        action="store_true",
        help="supprime et re-telecharge les datasets",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="affiche les barres de progression",
    )
    args = p.parse_args(argv)

    # Verification des noms demandes, puis creation du dossier racine
    unknown = set(args.names) - set(names)
    if unknown:
        p.error(f"inconnus : {sorted(unknown)}")
    root = datasets_root()
    root.mkdir(parents=True, exist_ok=True)

    # Traitement de chaque nom ; barres et logs geres par les deux `with`
    with progress_bars(args.verbose), console_log():
        for name in args.names or names:
            # Poids : seulement telecharges, pas de splits
            if name in WEIGHTS:
                print(f"[{name}] poids -> {WEIGHTS[name]()}", flush=True)
                continue

            # Dataset : telecharge si --force-download ou s'il n'est pas deja present
            dataset = DATASETS[name]
            if not args.force_download and dataset.present(root):
                print(f"[{name}] deja present dans {root}, utilise tel quel", flush=True)
            else:
                print(f"[{name}] telechargement dans {root}", flush=True)
                start = time.perf_counter()
                dataset.download(root, force=args.force_download)
                if args.verbose:
                    print(f"[{name}] telecharge en {time.perf_counter() - start:.0f} s", flush=True)

            # Splits figes : crees s'ils manquent, reecrits seulement avec --force-splits
            dataset.freeze_splits(root, force=args.force_splits)


if __name__ == "__main__":
    main()
