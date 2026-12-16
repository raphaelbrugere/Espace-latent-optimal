# Configs

Les configs Hydra sont dans [`configs/`](../configs/). Un dossier est un **groupe** : on choisit un fichier
avec `groupe=fichier`, et on surcharge une clé avec `groupe.clé=valeur`.

```bash
lo pretrain backbone=vit_s8 data=imagenette method.epochs=100
lo train backbone=internal backbone.name=<run> task=pets_seg neck=fpn neck.channels=128 head=conv_seg
```

Règle, vérifiée par `tests/test_configs.py` :
- ce qui change le résultat d'un run est dans `method/`, `data/`, `backbone/`, `neck/`, `head/` ou `experiment/`,
  et n'y lit jamais `env.*` ;
- la machine (chemins, workers, device) est dans `env/`, qui ne change pas le résultat ;
- les ressources demandées à Slurm (partition, durée, nœuds) sont hors de `configs/`, dans
  [`slurm/launcher/`](../slurm/launcher/) : aucun réglage Slurm (launcher, partition, sbatch/srun)
  dans `configs/`.

## Premier niveau : un fichier par commande

| Fichier | Commande | Groupes choisis | Clés propres |
|---|---|---|---|
| `pretrain.yaml` | `lo pretrain` | `backbone` (obligatoire), `method` (`lejepa`, `dino`), `data` (`imagenette`), `env` (`local`), `launcher`, `experiment` | `seed`, `experiment_name`, `resume`, `trainer.*` |
| `train.yaml` | `lo train` | `backbone` et `task` (obligatoires), `neck` et `head` (ceux de la tâche, écrits par `task/`), `env`, `launcher`, `experiment` | `experiment_name`, `neck_from`, `seed`, `epochs`, `max_steps_per_epoch`, `batch_size`, `precision`, `optimizer.*`, `cache_features`, `backbone_run`, `backbone_data`, `backbone_method`, `resume`, `trainer.*` |
| `eval.yaml` | `lo eval` | `env`, `launcher` | `downstream` (obligatoire), `split`, `cache_features`, `precision`, `batch_size`, `experiment_name` |

## `backbone/` : l'extracteur de features

Exemple, `vit_s8.yaml` :

```yaml
_target_: latentopt.models.backbones.archs.vit.TimmViT
arch: vit_small_patch8_224 # architecture timm
img_size: ${oc.select:data.img_size,128} # celle du pool en pré-entraînement, 128 sinon
embed_dim: 512 # projection après le pooling ; null = token CLS
blocks: [2, 5, 8, 11] # blocs exposés comme cartes de features
drop_path_rate: 0.1
```

| Fichier | Rôle | Clés |
|---|---|---|
| `vit_s8.yaml` | ViT-S/8 à poids aléatoires, baseline | celles ci-dessus |
| `vit_s8_dino.yaml` | ViT-S/8 aux poids DINO (référence externe) | `img_size`, `blocks`, `drop_path_rate` |
| `convnext_t.yaml` | ConvNeXt-Tiny à poids aléatoires (27,8M) : cartes `stage1` à `stage4` aux strides 4, 8, 16, 32. En détection, `conv_trunk` lit `block12` par défaut, absent ici : passer `neck.level=stage2` | `arch`, `drop_path_rate` |
| `mobilenetv2.yaml` | MobileNetV2 à poids aléatoires (2,2M pour `mobilenetv2_100`). `blocks` choisit les groupes de blocs exposés (0 à 6), cartes `block{i+1}` ; défaut `[1, 2, 4, 6]` : `block2`, `block3`, `block5`, `block7` aux strides 4, 8, 16, 32. En détection, passer `neck.level=block3` (stride 8) | `arch`, `blocks`, `drop_path_rate`, `mean`, `std` |
| `internal.yaml` | backbone d'un de nos pré-entraînements | `name` : nom du backbone, ou son dossier `results/<nom>` (absolu, ou relatif à la racine) (obligatoire) |

## `method/` : la méthode de pré-entraînement

| Clé (`lejepa.yaml`) | Rôle |
|---|---|
| `model.proj_dim`, `model.hidden_dim` | projecteur MLP (dimension de sortie, largeur des couches cachées) |
| `model.hidden_layers`, `model.proj_norm` | nombre de couches cachées du projecteur ; normalisation du projecteur après chacune (`batchnorm`, `layernorm` ou `none`) |
| `model.lamb` | poids de SIGReg ; `1 - lamb` pour l'invariance |
| `model.sigreg` | `SIGReg` : `knots`, `num_slices`, `domain` |
| `num_views` | vues augmentées par image |
| `augment.*` | paramètres des augmentations des vues (recadrage, `jitter` de couleur à clés nommées, niveaux de gris, flou dont `blur_kernel_size`, solarisation, flip) ; l'ordre des étapes est fixé dans `MultiViewTransform` |
| `epochs`, `batch_size`, `warmup_epochs`, `max_steps_per_epoch` | durée et taille des pas |
| `precision` | `fp16`, `bf16` ou `fp32` |
| `optimizer.*` | `lr`, `weight_decay`, `betas`, `warmup_start_factor`, `eta_min`, et ceux de la sonde (`probe_lr`, `probe_weight_decay`) |
| `module` | enveloppe Lightning de la méthode (`LeJEPAModule`, `DINOModule`) |

`dino.yaml` (`method=dino`) garde les mêmes vues, `batch_size` et `epochs`. Ses clés propres :

| Clé (`dino.yaml`) | Rôle |
|---|---|
| `model.out_dim`, `model.hidden_dim`, `model.bottleneck_dim` | tête de projection : nombre de prototypes, largeur des couches cachées, dimension avant les prototypes |
| `model.teacher_views` | nombre de vues données au teacher (les premières) ; le student les voit toutes |
| `model.criterion` | `DINOLoss` : `student_temp`, `teacher_temp`, `center_momentum` |
| `module.momentum_teacher` | momentum de l'EMA du teacher au premier pas, croissant jusqu'à 1 |
| `module.clip_grad`, `module.freeze_last_layer` | norme maximale du gradient de chaque paramètre ; nombre d'epochs où les prototypes sont figés |
| `optimizer.weight_decay_end` | `weight_decay` en fin d'entraînement |

Suivi d'un collapse (`metrics.csv`, MLflow) : `train/teacher_entropy` proche de 0 ou de ln(`out_dim`), ou
`train/embed_std` proche de 0.

## `data/` : le pool de pré-entraînement

Un fichier par dataset ; `pretrain.yaml` en choisit un (`data=…`, défaut `imagenette`). Les datasets des tâches
aval ne passent pas par ce groupe : ils sont choisis par `task=`.

| Clé | Rôle |
|---|---|
| `source._target_` | `<module>.DATASET.pretraining_images` : les images du pool ([DATASETS.md](DATASETS.md)) |
| `img_size` | résolution du pré-entraînement |
| `num_probe_classes` | classes de la sonde en ligne ; `null` = pas de sonde |
| `probe_task` | tâche de **classification** dont le val sert à la sonde linéaire (précision) ; `null` = pas de validation. Segmentation et détection ne sont pas supportées ici : leur évaluation se fait après, par `lo train` et `lo eval` |

| Fichier | Pool | Sonde |
|---|---|---|
| `imagenette.yaml` | train officiel (pool du protocole) | `imagenette_cls` |
| `flowers102.yaml` | train officiel | `flowers102_cls` |
| `galaxy10.yaml` | split train figé (80 %) | `galaxy10_cls` |
| `oxford_pets.yaml` | trainval sans le test de `pets_det` | aucune |
| `synthetic.yaml` | images générées (smoke run, CI) | `synthetic_cls` |

Seul `imagenette` suit le protocole ; aucun pool ne contient de test (voir [DATASETS.md](DATASETS.md)).

## `task/` : la baseline de chaque tâche

Un fichier par tâche du registre, `task=pets_seg` le choisit : il écrit le neck, la tête et les epochs de la
baseline. Le nom du fichier est celui de la tâche, écrit aussi dans la clé `task` de la config sauvegardée.

```yaml
# task/pets_seg.yaml
# @package _global_
defaults:
  - override /neck: fpn
  - override /head: conv_seg
epochs: 30
task: pets_seg
```

`neck=…`, `head=…` et `epochs=…` en ligne de commande l'emportent. Le protocole (taille, pipelines d'images, loss,
métrique, nombre de classes) n'est pas ici : il est fixe, dans `evaluation/tasks.py`.

## `neck/` et `head/` : ce qu'on entraîne sur le backbone gelé

Un neck adapte les features du backbone (vecteur ou carte), une tête produit la sortie de la tâche. Chaque
config porte un nom : c'est la partie `<neck>` ou `<tête>` du dossier `downstream/<tâche>-<neck>-<tête>-<date>/`
([HUB.md](HUB.md)). Sans `neck=` ni `head=`, `lo train` prend ceux de la baseline de la tâche (voir `task/`) ;
`neck_from=<tâche>-<neck>-<tête>-<date>` reprend le neck d'un entraînement précédent, gelé, et seule la tête apprend.

```yaml
# neck/fpn.yaml
_target_: latentopt.models.necks.FPNNeck
_partial_: true
channels: 64
levels: null
upsample: nearest
norm: none
```

| Neck | Classe (clés) | Sortie |
|---|---|---|
| `embed_norm` | `EmbedNorm` (`norm: layernorm` ou `none` (embed tel quel)) | vecteur |
| `fpn` | `FPNNeck` (`channels`, `levels`, `upsample`, `norm`) | carte |
| `conv_trunk` | `ConvTrunk` (`level` : une carte ou une liste, `channels`, `norm`) | carte |

Note sur `fpn` : sur des cartes iso-stride (ViT simple), la pyramide dégénère en une somme de features de profondeurs différentes, sans gain de résolution ; cf. le simple feature pyramid de ViTDet (Li et al., 2022) pour en reconstruire une.

| Tête | Classe | Entrée |
|---|---|---|
| `linear` | `LinearHead` | vecteur |
| `conv_seg` | `ConvSegHead` | carte |
| `soft_argmax` | `SoftArgmaxDecoder` | carte |

Les dimensions (`feature_info`, `embed_dim`, `in_dim`, `num_classes`) sont fournies à l'exécution. Une variante
(`neck.channels=128`) garde le nom de sa config ; une variante retenue mérite son propre fichier. Les paramètres
du neck et de la tête sont comptés séparément dans `results.json`.

## `env/` : la machine

| Clé | Rôle |
|---|---|
| `data_root`, `results_root` | emplacement des données et des résultats |
| `mlflow` | base MLflow par run ; `false` = désactivé ([MLFLOW.md](MLFLOW.md#limites) pour `MLFLOW_TRACKING_URI`) |
| `num_workers`, `device`, `progress_bar` | DataLoader, matériel, affichage |
| `grad_checkpointing` | recalcule les activations du backbone au backward dans `lo pretrain` : moins de mémoire GPU, plus lent, même résultat. `false` par défaut ; `auto` sur `dce` : activé sur un GPU de moins de 20 Go (pourquoi ce seuil : [slurm/README.md](../slurm/README.md#nœuds-gpu), Mémoire GPU). `lo pretrain` écrit la valeur résolue dans `backbone.grad_checkpointing` de `config.yaml` (les yaml de backbone n'ont pas cette clé) |
| `augment_on_gpu` | `lo pretrain` : couleur, niveaux de gris, flou et solarisation des vues sont calculés sur le GPU, par lot, au lieu des workers ; les workers ne font plus que recadrer et retourner (`methods/views.py`). `false` par défaut. Même distribution de vues, pas les mêmes tirages : à graine égale, les vues diffèrent, et l'empreinte du pipeline aussi. À activer quand le CPU freine l'entraînement ([slurm/README.md](../slurm/README.md#réglages-de-env-et-ressources)) |
| `allow_dirty` | `true` : autorise un run sur le DCE avec un arbre git non commité (garde-fou de CONTRIBUTING.md). `false` par défaut ; les configs smoke la surchargent à `true` ; `lo eval` n'a pas ce garde-fou |
| `compile` | `torch.compile` du backbone dans `lo pretrain` : `auto` (défaut) s'il tourne sur GPU avec Triton et un compilateur C, `true` l'exige (erreur au démarrage sinon ; défaut de `dce`), `false` jamais. Au bruit numérique près, sans effet sur le résultat ; l'état réel est noté dans `results.json` (`compiled`) |

Fichiers : `local.yaml` (machine personnelle), `ci.yaml` (GitHub Actions, CPU), `dce.yaml` (nœud du DCE).

## `launcher` : le job Slurm (hors de `configs/`)

`launcher=long` ou `launcher=short`, avec `-m`, soumet le run comme job Slurm. Les profils sont dans
[`slurm/launcher/`](../slurm/launcher/), que les trois configs de premier niveau ajoutent au chemin de recherche
de Hydra (`hydra.searchpath`). Un profil ne contient que `hydra.launcher.*` (partition, durée, CPU, mémoire,
nœuds exclus) et choisit `env=dce`. Mode d'emploi : [slurm/README.md](../slurm/README.md#lancer-un-job).

## `experiment/` : une expérience complète

Un fichier qui fixe les groupes (`override /data: …`) et surcharge les clés d'une expérience, choisi par
`experiment=…`. Il définit aussi `experiment_name`, le nom de l'expérience dans MLflow.

| Fichier | Rôle |
|---|---|
| `vit_lejepa_imagenette.yaml` | baseline, référence de toutes les expériences (800 epochs, bf16) |
| `mobilenetv2_lejepa_imagenette.yaml` | la baseline avec MobileNetV2 pour backbone (issue #22) |
| `vit_dino_imagenette.yaml` | la baseline avec DINO pour méthode : mêmes backbone, données, vues et durée |
| `smoke.yaml` | `lo pretrain` minuscule, données synthétiques, avant un job long |
| `smoke_train.yaml` | `lo train` minuscule sur une tâche synthétique (`task=` en choisit une autre) |
