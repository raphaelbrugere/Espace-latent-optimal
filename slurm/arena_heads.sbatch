#!/bin/bash
# Entraîne des têtes de l'arène sur le backbone gelé d'une soumission, puis l'évalue sur val.
#
# À lancer depuis la racine du dépôt, sur le frontal, une fois backbone.pt écrit :
#   sbatch slurm/arena_heads.sbatch flavien pets_seg pets_det     # quelques têtes
#   sbatch slurm/arena_heads.sbatch flavien                       # les 5 têtes
#   sbatch --export=ALL,TAG=100ep slurm/arena_heads.sbatch flavien pets_seg pets_det
#   SEEDS="0 1 2" TAG=h1 sbatch slurm/arena_heads.sbatch flavien pets_seg pets_det
#
# Le 1er argument est le dossier de la soumission, les suivants les tâches (toutes par défaut).
# Chaque tête est sauvée dans submissions/<soumission>/heads/<tâche>.pt (l'ancienne est écrasée).
# evaluate note TOUTES les têtes présentes dans heads/, pas seulement celles de ce job.
# Résultats : projects/lejepa_arena/results/<TAG>/val/<soumission>.json (TAG par défaut : latest).
# SEEDS (par défaut "0") : avec plusieurs seeds, chaque seed réentraîne les tâches puis évalue,
# dans results/<TAG>/seed<s>/val/ ; un résumé moyenne ± écart-type est écrit dans
# results/<TAG>/summary_<soumission>.json. Les têtes laissées dans heads/ sont celles du dernier seed.
#
#SBATCH --job-name=arena-heads
#SBATCH --nodes=1
#SBATCH --partition=gpu_prod_long
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
# bf16 obligatoire (voir arena_pretrain.sbatch) : pas de GTX 1080 Ti ni de RTX 2080 Ti.
#SBATCH --exclude=sh[10-16],tx[00-16]
#SBATCH --output=logslurms/%x-%j.out
#SBATCH --error=logslurms/%x-%j.err

set -euo pipefail

SUB=${1:?usage: sbatch slurm/arena_heads.sbatch <soumission> [tâches...]}
shift
TASKS=("$@")
if [ ${#TASKS[@]} -eq 0 ]; then
    TASKS=(imagenette_cls flowers102_cls galaxy10_cls pets_seg pets_det)
fi
TAG=${TAG:-latest}
read -r -a SEED_LIST <<< "${SEEDS:-0}"

REPO=$SLURM_SUBMIT_DIR
cd "$REPO/projects/lejepa_arena"
source "$REPO/.venv/bin/activate"
export ARENA_DATA=${ARENA_DATA:-$PWD/data}
WORKERS=${SLURM_CPUS_PER_TASK:-8}

echo "job $SLURM_JOB_ID sur $(hostname), soumission $SUB, tâches: ${TASKS[*]}, tag $TAG, seeds: ${SEED_LIST[*]}"
python -c "
import torch
assert torch.cuda.is_available(), 'pas de GPU visible'
name, cc = torch.cuda.get_device_name(), torch.cuda.get_device_capability()
print('torch', torch.__version__, name, 'compute capability', cc)
assert cc >= (8, 0), f'{name} ne gère pas le bf16 (il faut Ampere ou plus récent)'
"

if [ ${#SEED_LIST[@]} -eq 1 ]; then
    OUTS=("results/$TAG")
else
    OUTS=()
    for seed in "${SEED_LIST[@]}"; do OUTS+=("results/$TAG/seed$seed"); done
fi

for i in "${!SEED_LIST[@]}"; do
    seed=${SEED_LIST[$i]}
    for task in "${TASKS[@]}"; do
        echo "=== $task, seed $seed ==="
        python "submissions/$SUB/train/train_head.py" --task "$task" --seed "$seed" --workers "$WORKERS"
    done
    echo "=== evaluate (val), seed $seed ==="
    python -m arena.evaluate "submissions/$SUB" --out "${OUTS[$i]}" --workers "$WORKERS"
done

if [ ${#SEED_LIST[@]} -gt 1 ]; then
    echo "=== résumé sur ${#SEED_LIST[@]} seeds ==="
    python - "$SUB" "results/$TAG" "${OUTS[@]}" <<'EOF'
import json, pathlib, statistics, sys
sub, out_dir, runs = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3:]
results = [json.loads((pathlib.Path(r) / "val" / f"{sub}.json").read_text()) for r in runs]
summary = {}
for task in results[0]["tasks"]:
    scores = [r["tasks"][task]["score"] for r in results]
    summary[task] = {"metric": results[0]["tasks"][task]["metric"], "mean": statistics.mean(scores),
                     "std": statistics.stdev(scores), "scores": scores}
    print(f"[{sub}] {task}: {summary[task]['metric']} = {summary[task]['mean']:.4f} ± {summary[task]['std']:.4f}  {scores}")
(out_dir / f"summary_{sub}.json").write_text(json.dumps(summary, indent=2))
EOF
fi
