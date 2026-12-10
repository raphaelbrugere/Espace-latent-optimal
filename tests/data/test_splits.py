"""Splits figes : partitions exactes, deterministes, stockees par identifiant."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from latentopt.data import splits


@pytest.mark.parametrize("n", [1, 7, 20, 1000, 9469])
def test_holdout_is_a_partition(n):
    s = splits.holdout(n)
    train, val = s["train"], s["val"]
    assert not set(train) & set(val)
    assert sorted(train + val) == list(range(n))
    assert len(val) == max(1, int(n * 0.05))


def test_holdout_is_deterministic_and_depends_on_seed():
    assert splits.holdout(500, seed=0) == splits.holdout(500, seed=0)
    assert splits.holdout(500, seed=0) != splits.holdout(500, seed=1)


def test_holdout_frac():
    assert len(splits.holdout(1000, frac=0.2)["val"]) == 200


def labels_fixture():
    rng = np.random.RandomState(3)
    return rng.randint(0, 5, size=503).tolist()


def test_stratified_is_a_sorted_partition():
    labels = labels_fixture()
    s = splits.stratified(labels)
    all_idx = s["train"] + s["val"] + s["test"]
    assert sorted(all_idx) == list(range(len(labels)))
    assert len(set(all_idx)) == len(labels)
    for part in s.values():
        assert part == sorted(part)


def test_stratified_respects_proportions_per_class():
    labels = labels_fixture()
    s = splits.stratified(labels, fracs=(0.8, 0.1, 0.1))
    per_class = Counter(labels)
    for c, n in per_class.items():
        train_c = sum(labels[i] == c for i in s["train"])
        val_c = sum(labels[i] == c for i in s["val"])
        assert train_c == int(n * 0.8)
        assert val_c == int(n * (0.8 + 0.1)) - int(n * 0.8)


def test_stratified_is_deterministic():
    labels = labels_fixture()
    assert splits.stratified(labels) == splits.stratified(labels)
    assert splits.stratified(labels, seed=0) != splits.stratified(labels, seed=1)


@pytest.fixture
def splits_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "SPLITS_DIR", tmp_path / "splits")
    return tmp_path / "splits"


def freeze_toy(ids, parts, **meta):
    return splits.freeze("toy", lambda: splits.Computed(indices=parts, ids=ids, meta=meta))


def test_freeze_load_indices_roundtrip(splits_dir):
    ids = [f"img_{i:03d}.jpg" for i in range(40)]
    s = splits.holdout(len(ids), frac=0.25)
    path = freeze_toy(ids, s, seed=0, frac=0.25)
    assert path == splits_dir / "toy.json"

    payload = splits.load("toy")
    assert payload["dataset"] == "toy" and payload["seed"] == 0 and payload["frac"] == 0.25
    # Stocke par identifiant, trie
    assert payload["splits"]["val"] == sorted(ids[i] for i in s["val"])

    # Robuste a un changement d'ordre de listage de la source
    shuffled = list(reversed(ids))
    for split in ("train", "val"):
        got = [shuffled[i] for i in splits.indices("toy", split, shuffled)]
        assert sorted(got) == sorted(ids[i] for i in s[split])


def test_indices_missing_ids_raise(splits_dir):
    ids = [str(i) for i in range(10)]
    freeze_toy(ids, splits.holdout(10))
    with pytest.raises(KeyError, match="introuvables"):
        splits.indices("toy", "train", ids[:3])


def test_freeze_keeps_an_existing_file_unless_forced(splits_dir):
    calls = []

    def compute(seed):
        def inner():
            calls.append(seed)
            ids = [str(i) for i in range(20)]
            return splits.Computed(splits.holdout(20, seed=seed), ids, {"seed": seed})

        return inner

    path = splits.freeze("toy", compute(0))
    first = path.read_text(encoding="utf-8")
    # Existant : rien n'est recalcule ni reecrit, meme si le calcul donnerait autre chose
    assert splits.freeze("toy", compute(1)) == path
    assert path.read_text(encoding="utf-8") == first and calls == [0]
    # Force : reecrit
    splits.freeze("toy", compute(1), force=True)
    assert path.read_text(encoding="utf-8") != first and calls == [0, 1]


def test_load_missing_split_file_explains_command(splits_dir):
    with pytest.raises(FileNotFoundError, match="lo data prepare"):
        splits.load("absent")


# Splits commites : un changement involontaire casse la comparabilite avec les scores existants.


def committed():
    return sorted(splits.SPLITS_DIR.glob("*.json"))


@pytest.mark.parametrize("path", committed(), ids=lambda p: p.stem)
def test_committed_splits_are_disjoint_sorted_and_unique(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["dataset"] == path.stem
    parts = payload["splits"]
    seen = set()
    for name, ids in parts.items():
        assert ids == sorted(ids), f"{name} non trie"
        assert len(ids) == len(set(ids)), f"{name} contient des doublons"
        assert not seen & set(ids), f"{name} recouvre un autre split"
        seen |= set(ids)


def test_committed_imagenette_holdout_matches_its_metadata():
    payload = splits.load("imagenette")
    assert payload["pool"] == "train" and payload["seed"] == 0 and payload["frac"] == 0.05
    n_train, n_val = len(payload["splits"]["train"]), len(payload["splits"]["val"])
    assert n_val == max(1, int((n_train + n_val) * payload["frac"]))
    # Imagenette 160px : 9469 images dans le train officiel
    assert n_train + n_val == 9469


def test_stratified_meta_written_by_code_matches_committed_file(splits_dir, monkeypatch):
    from latentopt.data.datasets import galaxy10

    class FakeSource:
        def __init__(self, root=None):
            pass

        def ids(self):
            return [str(i) for i in range(20)]

        def labels(self):
            return [i % 2 for i in range(20)]

    committed_meta = json.loads(
        (Path(__file__).parents[2] / "src/latentopt/data/splits/galaxy10.json").read_text("utf-8")
    )
    monkeypatch.setattr(galaxy10, "Galaxy10Source", FakeSource)
    galaxy10.DATASET.freeze_splits()
    written = splits.load("galaxy10")
    for payload in (written, committed_meta):
        payload.pop("splits")
    assert written == committed_meta
    assert list(written) == list(committed_meta)  # meme ordre des cles
