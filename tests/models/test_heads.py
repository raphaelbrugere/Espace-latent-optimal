"""Neck + tete par defaut : formes, cles lues, gradients."""

import pytest
import torch


def feats_of(backbone, size=64, batch=2):
    with torch.no_grad():
        return backbone(torch.randn(batch, 3, size, size))


# --- linear -------------------------------------------------------------------------------


@pytest.mark.parametrize("norm", ["layernorm", "none"])
def test_linear_shapes(pyramid, recipe_head, norm):
    head = recipe_head("linear", pyramid, 7, norm=norm)
    assert head.in_keys == ["embed"]
    assert head({"embed": torch.randn(5, pyramid.embed_dim)}).shape == (5, 7)
    assert isinstance(head.neck.norm, torch.nn.LayerNorm) is (norm == "layernorm")


def test_linear_with_norm_is_scale_invariant(pyramid, recipe_head):
    head = recipe_head("linear", pyramid, 3).eval()
    x = torch.randn(4, pyramid.embed_dim)
    assert torch.allclose(head({"embed": x}), head({"embed": 100 * x}), atol=1e-4)


def test_linear_ignores_other_keys(pyramid, recipe_head):
    head = recipe_head("linear", pyramid, 2)
    out = head({"embed": torch.randn(1, pyramid.embed_dim), "c4": torch.randn(1, 8, 2, 2)})
    assert out.shape == (1, 2)


# --- fpn ----------------------------------------------------------------------------------


def test_fpn_outputs_at_finest_stride(pyramid, recipe_head):
    head = recipe_head("fpn", pyramid, 3)
    assert head.in_keys == ["c4", "c8"]
    out = head(feats_of(pyramid, 64))
    assert out.shape == (2, 3, 16, 16)  # stride 4


def test_fpn_level_selection(pyramid, recipe_head):
    head = recipe_head("fpn", pyramid, 3, levels=["c8"])
    assert head.in_keys == ["c8"]
    assert head({"c8": torch.randn(1, 12, 8, 8)}).shape == (1, 3, 8, 8)


def test_fpn_rejects_unknown_level(pyramid, recipe_head):
    with pytest.raises(ValueError, match="block99"):
        recipe_head("fpn", pyramid, 3, levels=["block99"])


@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
def test_fpn_upsample_modes_and_non_square_inputs(pyramid, recipe_head, mode):
    head = recipe_head("fpn", pyramid, 2, upsample=mode)
    with torch.no_grad():
        feats = pyramid(torch.randn(1, 3, 64, 96))
    assert head(feats).shape == (1, 2, 16, 24)


def test_fpn_on_iso_stride_vit(tiny_vit, recipe_head):
    head = recipe_head("fpn", tiny_vit, 3)
    assert head(feats_of(tiny_vit, 64)).shape == (2, 3, 4, 4)


@pytest.mark.parametrize("norm", ["none", "batchnorm"])
def test_fpn_norm_per_level(pyramid, recipe_head, norm):
    head = recipe_head("fpn", pyramid, 3, norm=norm)
    norms = head.neck.norms
    assert len(norms) == len(head.neck.names)
    expected = torch.nn.BatchNorm2d if norm == "batchnorm" else torch.nn.Identity
    assert all(isinstance(n, expected) for n in norms)
    assert head(feats_of(pyramid, 64)).shape == (2, 3, 16, 16)


def test_fpn_without_norm_keeps_baseline_weights(pyramid, recipe_head):
    # norm=none (defaut) n'ajoute aucun poids : les necks fpn deja entraines se rechargent
    head = recipe_head("fpn", pyramid, 3)
    assert not any(key.startswith("neck.norms") for key in head.state_dict())


def test_fpn_batchnorm_absorbs_the_scale_of_each_level(pyramid, recipe_head):
    # sans norm, une carte 100x plus forte change la sortie ; avec batchnorm (statistiques du
    # batch, mode train), elle est ramenee a la meme echelle que les autres
    torch.manual_seed(0)
    feats = {"c4": torch.randn(4, 8, 16, 16), "c8": torch.randn(4, 12, 8, 8)}
    louder = {**feats, "c8": 100 * feats["c8"]}
    for norm, invariant in [("none", False), ("batchnorm", True)]:
        torch.manual_seed(0)
        neck = recipe_head("fpn", pyramid, 3, norm=norm).neck.train()
        same = torch.allclose(neck(feats), neck(louder), atol=1e-4)
        assert same is invariant, norm


def test_fpn_rejects_unknown_norm(pyramid, recipe_head):
    with pytest.raises(ValueError, match="norm inconnue"):
        recipe_head("fpn", pyramid, 3, norm="groupnorm")


# --- segformer ----------------------------------------------------------------------------


def test_segformer_outputs_at_finest_stride(pyramid, recipe_head):
    head = recipe_head("segformer", pyramid, 3)
    assert head.in_keys == ["c4", "c8"]
    assert head(feats_of(pyramid, 64)).shape == (2, 3, 16, 16)  # stride 4
    with torch.no_grad():
        feats = pyramid(torch.randn(1, 3, 64, 96))
    assert head(feats).shape == (1, 3, 16, 24)  # entree non carree


def test_segformer_concatenates_one_projection_per_level(pyramid, recipe_head):
    # chaque carte garde ses `channels` canaux jusqu'a la fusion (pas de somme)
    neck = recipe_head("segformer", pyramid, 3, channels=8).neck
    assert [conv.out_channels for conv in neck.lateral] == [8, 8]
    assert neck.fuse.in_channels == 2 * 8 and neck.out_dim == 8


def test_segformer_level_selection(pyramid, recipe_head):
    head = recipe_head("segformer", pyramid, 3, levels=["c8"])
    assert head.in_keys == ["c8"]
    assert head({"c8": torch.randn(2, 12, 8, 8)}).shape == (2, 3, 8, 8)


def test_segformer_on_iso_stride_vit(tiny_vit, recipe_head):
    head = recipe_head("segformer", tiny_vit, 3)
    assert head(feats_of(tiny_vit, 64)).shape == (2, 3, 4, 4)


def test_segformer_batchnorm_absorbs_the_scale_of_each_level(pyramid, recipe_head):
    # meme propriete que le FPN : avec batchnorm, une carte 100x plus forte ne change rien
    torch.manual_seed(0)
    feats = {"c4": torch.randn(4, 8, 16, 16), "c8": torch.randn(4, 12, 8, 8)}
    louder = {**feats, "c8": 100 * feats["c8"]}
    for norm, invariant in [("none", False), ("batchnorm", True)]:
        torch.manual_seed(0)
        neck = recipe_head("segformer", pyramid, 3, norm=norm).neck.train()
        same = torch.allclose(neck(feats), neck(louder), atol=1e-4)
        assert same is invariant, norm


def test_segformer_is_differentiable_end_to_end(pyramid, recipe_head):
    head = recipe_head("segformer", pyramid, 3, norm="batchnorm").train()
    head(feats_of(pyramid, 64)).sum().backward()
    for name, p in head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_segformer_rejects_bad_settings(pyramid, recipe_head):
    with pytest.raises(ValueError, match="block99"):
        recipe_head("segformer", pyramid, 3, levels=["block99"])
    with pytest.raises(ValueError, match="niveaux inconnus"):
        recipe_head("segformer", pyramid, 3, levels=[])
    with pytest.raises(ValueError, match="norm inconnue"):
        recipe_head("segformer", pyramid, 3, norm="groupnorm")


# --- soft_argmax --------------------------------------------------------------------------


def test_soft_argmax_reads_the_map_named_by_level(pyramid, recipe_head):
    assert recipe_head("soft_argmax", pyramid, 2, level="c8").in_keys == ["c8"]
    assert recipe_head("soft_argmax", pyramid, 2, level="c4").in_keys == ["c4"]


def test_soft_argmax_rejects_unknown_level(pyramid, recipe_head):
    with pytest.raises(ValueError, match="niveaux inconnus du backbone"):
        recipe_head("soft_argmax", pyramid, 2, level="c16")


def test_conv_trunk_reads_several_maps_at_the_finest_grid(pyramid, recipe_head):
    head = recipe_head("soft_argmax", pyramid, 2, level=["c8", "c4"], channels=8)
    assert head.in_keys == ["c4", "c8"]  # ordre de feature_info, du plus fin au plus grossier
    feats = feats_of(pyramid, 64)
    assert head.neck(feats).shape == (2, 8, 16, 16)  # grille de c4
    assert head(feats)["box"].shape == (2, 4)


def test_conv_trunk_single_level_keeps_baseline_weights(pyramid, recipe_head):
    # une seule carte, norm=none (defaut) : memes poids qu'avant, les necks entraines se rechargent
    for level in ("c8", ["c8"]):
        neck = recipe_head("soft_argmax", pyramid, 2, level=level).neck
        assert {key.split(".")[0] for key in neck.state_dict()} == {"conv1", "bn1", "conv2", "bn2"}
        assert neck.conv1.in_channels == 12


def test_conv_trunk_batchnorm_absorbs_the_scale_of_each_level(pyramid, recipe_head):
    # avec une seule carte, bn1 absorbe deja son echelle ; norm compte quand on en somme plusieurs
    level = ["c4", "c8"]
    torch.manual_seed(0)
    feats = {"c4": torch.randn(4, 8, 16, 16), "c8": torch.randn(4, 12, 8, 8)}
    louder = {**feats, "c8": 100 * feats["c8"]}
    for norm, invariant in [("none", False), ("batchnorm", True)]:
        torch.manual_seed(0)
        neck = recipe_head("soft_argmax", pyramid, 2, level=level, norm=norm).neck.train()
        assert all(isinstance(n, torch.nn.BatchNorm2d) is invariant for n in neck.norms)
        same = torch.allclose(neck(feats), neck(louder), atol=1e-4)
        assert same is invariant, norm


def test_conv_trunk_rejects_bad_settings(pyramid, recipe_head):
    with pytest.raises(ValueError, match="niveaux inconnus du backbone"):
        recipe_head("soft_argmax", pyramid, 2, level=[])
    with pytest.raises(ValueError, match="niveaux inconnus du backbone"):
        recipe_head("soft_argmax", pyramid, 2, level=["c4", "c16"])
    with pytest.raises(ValueError, match="norm inconnue"):
        recipe_head("soft_argmax", pyramid, 2, level="c8", norm="groupnorm")


def test_conv_trunk_default_level_is_the_deepest_map_of_the_project_vit():
    """Le defaut de configs/neck/conv_trunk.yaml : derniere carte de vit_s8 / DINO."""
    from omegaconf import OmegaConf

    from latentopt.models import recipe

    level = OmegaConf.to_container(recipe.load("neck", "conv_trunk"))["level"]
    for name in ("vit_s8", "vit_s8_dino"):
        blocks = OmegaConf.load(f"configs/backbone/{name}.yaml").blocks
        assert level == f"block{blocks[-1] + 1}", name


def test_soft_argmax_output_is_valid_box(pyramid, recipe_head):
    head = recipe_head("soft_argmax", pyramid, 2)
    out = head(feats_of(pyramid, 64, batch=4))
    assert out["box"].shape == (4, 4) and out["logits"].shape == (4, 2)
    box = out["box"]
    assert ((box >= 0) & (box <= 1)).all()
    assert (box[:, 0] <= box[:, 2]).all() and (box[:, 1] <= box[:, 3]).all()


def test_soft_argmax_is_differentiable_end_to_end(pyramid, recipe_head):
    head = recipe_head("soft_argmax", pyramid, 2)
    out = head(feats_of(pyramid, 64))
    (out["box"].sum() + out["logits"].sum()).backward()
    for name, p in head.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
