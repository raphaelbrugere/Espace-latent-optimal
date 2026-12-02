#!/bin/bash
# ↑ 1re ligne obligatoire : dit au système d'exécuter le fichier avec bash.

# ---------- Partie 1 : la demande à Slurm ----------
# Les lignes #SBATCH doivent être AVANT toute commande.
# Pour bash ce sont des commentaires ; seul sbatch les lit.
#SBATCH --job-name=ref_dino          # nom affiché dans squeue
#SBATCH --partition=gpu_prod_long    # file longue (2 jours max), nœuds sh = RTX 3080
#SBATCH --time=10:00:00              # durée max demandée ; au-delà, Slurm tue le job
#SBATCH --cpus-per-task=8            # 8 cœurs, car train_head.py lance 8 workers
#SBATCH --output=logs/%x_%j.out      # fichier où va tout ce qui s'affiche
                                     # %x = nom du job, %j = numéro du job

# ---------- Partie 2 : préparer l'environnement ----------
set -e            # arrêter le script dès qu'une commande échoue
set -o pipefail   # ... y compris si elle est suivie d'un pipe |

cd /usr/users/3a_cs_ia_n40_safran/bitton_eth/Espace-latent-optimal/projects/lejepa_arena
source ../../.venv/bin/activate      # le Python avec torch et timm

hostname                                             # sur quelle machine je tourne
nvidia-smi --query-gpu=name --format=csv,noheader    # quel GPU j'ai reçu

# ---------- Partie 3 : le travail ----------
# Pas d'export ici : backbone.pt est déjà fait.
# Pas d'ARENA_SYNTHETIC : on veut les vraies données.
SUB=submissions/ref_dino_vits8       # variable pour éviter de répéter le chemin

for t in imagenette_cls flowers102_cls galaxy10_cls pets_seg pets_det; do
  echo "===== $t ====="                # repère dans le log
  python $SUB/train/train_head.py --task $t   # epochs par défaut (20 à 30 selon la tâche)
done

python -m arena.evaluate $SUB --out results_ref_dino
echo "FINI"
