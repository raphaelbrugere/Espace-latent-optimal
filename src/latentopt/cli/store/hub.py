"""Publie et telecharge des backbones sur le Hub Hugging Face (organisation du projet, docs/HUB.md).
Un depot par backbone : copie du dossier results/<run>/ (backbone/ et downstream/ avec leurs eval/).

    lo hub push <run>                        # parties terminees (depot prive)
    lo hub push <run> --dry-run              # affiche sans publier
    lo hub pull <run>                        # -> results/<run>/ (tout le depot)
    lo hub pull <run> --only "downstream/pets_seg-*"

Un dossier de run n'est jamais modifie une fois ecrit : le push n'envoie que les fichiers absents
du depot, et n'ecrase jamais ce que d'autres ont publie. Si quelqu'un publie pendant le push, le
Hub refuse le commit : relancer le push.

Prerequis : `hf auth login` (token Write pour publier). `pull` est rarement necessaire : un nom
passe a la place d'un chemin est telecharge automatiquement s'il manque en local.
"""

import argparse
import json
from pathlib import Path

from latentopt import hub


def push(argv: list[str] | None = None) -> int:
    """Publie un backbone et ses parties sur le Hub ; renvoie 1 si la publication est refusee."""
    # Arguments de la ligne de commande
    p = argparse.ArgumentParser(prog="lo hub push", description="Publie un backbone sur le Hub.")
    p.add_argument("run", type=Path, help="nom ou dossier d'un backbone (ou d'une de ses parties)")
    p.add_argument("--public", action="store_true", help="depot public (defaut : prive)")
    p.add_argument(
        "--allow-dirty",
        action="store_true",
        help="publie des runs lances avec un arbre git non commite",
    )
    p.add_argument("--dry-run", action="store_true", help="affiche ce qui serait publie")
    args = p.parse_args(argv)

    # Client Hub, absent en --dry-run pour ne rien toucher sur le reseau
    api = None
    if not args.dry_run:
        from huggingface_hub import HfApi

        api = HfApi()

    # Dossier du run, puis plan : fichiers absents du depot (tout, en --dry-run)
    run = hub.locate(args.run, pull=False)  # chemin, ou nom du backbone dans results/
    try:
        repo = hub.repo_id(hub.run_root(run).name)
        parent, published = hub.remote(repo, api) if api else (None, set())
        upload = hub.plan(run, published)
    except (ValueError, FileNotFoundError) as e:
        print(e)
        return 1

    # Refus des runs lances avec un arbre git non commite, sauf --allow-dirty
    dirty = [
        f
        for f in upload.files
        if f.endswith("results.json")
        and json.loads((upload.folder / f).read_text(encoding="utf-8")).get("git_dirty")
    ]
    if dirty and not args.allow_dirty:
        print("runs lances avec un arbre git non commite (--allow-dirty pour publier quand meme) :")
        print("\n".join(f"  {upload.folder / d}" for d in dirty))
        return 1

    # Affichage du plan ; rien a publier ou --dry-run : arret ici
    print(f"{upload.repo_id}\n  {upload.folder}")
    print(f"  {len(upload.present)} fichiers deja publies, {len(upload.files)} nouveaux :")
    print("\n".join(f"    {f}" for f in upload.files))
    if args.dry_run or not upload.files:
        return 0

    # Publication, puis lien vers le depot
    hub.push(upload, parent=parent, private=not args.public, api=api)
    print(f"publie : https://huggingface.co/{upload.repo_id}")
    return 0


def pull(argv: list[str] | None = None) -> int:
    """Telecharge les depots demandes dans leur dossier local results/<run>/."""
    p = argparse.ArgumentParser(
        prog="lo hub pull", description="Telecharge des backbones dans leur dossier local."
    )
    p.add_argument("names", nargs="+", help="noms de backbones (depots)")
    p.add_argument(
        "--only",
        nargs="+",
        default=None,
        help='motifs des fichiers a prendre, ex. "downstream/pets_seg-*"',
    )
    args = p.parse_args(argv)
    for name in args.names:
        print(f"{hub.repo_id(name)} -> {hub.fetch(name, only=args.only)}")
    return 0
