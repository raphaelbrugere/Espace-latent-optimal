set -e
cd /usr/users/3a_cs_ia_n40_safran/bitton_eth/Espace-latent-optimal/projects/lejepa_arena
source ../../.venv/bin/activate
export ARENA_SYNTHETIC=1
hostname; nvidia-smi --query-gpu=name --format=csv,noheader
python submissions/smoke/train/pretrain_lejepa.py --epochs 2 --bs 32 --workers 4
for t in imagenette_cls flowers102_cls galaxy10_cls pets_seg pets_det; do
  python submissions/smoke/train/train_head.py --task $t --epochs 1 --workers 4 | tail -2
done
python -m arena.evaluate submissions/smoke --workers 4 --out results_smoke
