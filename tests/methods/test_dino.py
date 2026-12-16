"""DINO : loss identique a celle des auteurs, teacher sans gradient mis a jour par EMA,
calendriers, et recette comparable a celle de LeJEPA."""

import math

import lightning as L
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from latentopt.config import CONFIGS_DIR, register_resolvers
from latentopt.losses import DINOLoss
from latentopt.methods import DINO, DINOModule, build_dino_optimizer
from latentopt.methods.dino import DINOHead, cosine
from latentopt.models.contract import weights_hash

# --- reference : code des auteurs ----------------------------------------------------------
# github.com/facebookresearch/dino, Copyright (c) Facebook, Inc. and its affiliates, Apache 2.0.
# Sans l'entrainement distribue ; temperature du teacher constante.


class OfficialLoss:
    def __init__(self, out_dim, ncrops, teacher_temp=0.04, student_temp=0.1, center_momentum=0.9):
        self.student_temp, self.teacher_temp = student_temp, teacher_temp
        self.center_momentum, self.ncrops = center_momentum, ncrops
        self.center = torch.zeros(1, out_dim)

    def __call__(self, student_output, teacher_output):
        student_out = (student_output / self.student_temp).chunk(self.ncrops)
        teacher_out = F.softmax((teacher_output - self.center) / self.teacher_temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)
        total_loss, n_loss_terms = 0, 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True) / len(teacher_output)
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)
        return total_loss / n_loss_terms


def official_cosine_scheduler(base_value, final_value, iters):
    it = np.arange(iters)
    return final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * it / iters))


# --- loss ----------------------------------------------------------------------------------


def test_loss_and_center_match_the_official_code_over_several_steps():
    torch.manual_seed(0)
    ours, official = DINOLoss(32), OfficialLoss(32, ncrops=4)
    for _ in range(5):  # le centre change a chaque pas
        s, t = torch.randn(4, 6, 32, requires_grad=True), torch.randn(2, 6, 32)
        s_ref = s.detach().flatten(0, 1).requires_grad_()
        loss, _ = ours(s, t)
        expected = official(s_ref, t.flatten(0, 1))
        assert torch.allclose(loss, expected, atol=1e-5)
        loss.backward()
        expected.backward()
        assert torch.allclose(s.grad.flatten(0, 1), s_ref.grad, atol=1e-6)
        assert torch.allclose(ours.center, official.center[0], atol=1e-6)


def test_loss_ignores_pairs_of_the_same_view():
    torch.manual_seed(0)
    s, t = torch.randn(2, 4, 8, requires_grad=True), torch.randn(1, 4, 8)
    DINOLoss(8)(s, t)[0].backward()
    assert s.grad[0].abs().sum() == 0 and s.grad[1].abs().sum() > 0


def test_entropy_tells_both_collapses():
    constant = torch.zeros(2, 4, 16)
    assert DINOLoss(16)(constant, constant)[1].item() == pytest.approx(math.log(16))  # uniforme
    peaked = constant.clone()
    peaked[..., 3] = 10
    assert DINOLoss(16)(peaked, peaked)[1].item() == pytest.approx(0, abs=1e-4)


def test_center_only_moves_in_training():
    loss = DINOLoss(8).eval()
    loss(torch.randn(2, 4, 8), torch.randn(2, 4, 8))
    assert loss.center.abs().sum() == 0


def test_loss_needs_two_views():
    with pytest.raises(ValueError, match="au moins 2"):
        DINOLoss(8)(torch.randn(1, 4, 8), torch.randn(1, 4, 8))


# --- modele --------------------------------------------------------------------------------


@pytest.fixture
def dino(pyramid):
    torch.manual_seed(0)
    return DINO(pyramid, out_dim=16, hidden_dim=32, bottleneck_dim=8, num_probe_classes=3)


def batch(n=6, v=4, size=32):
    torch.manual_seed(1)
    return torch.rand(n, v, 3, size, size), torch.arange(n) % 3


def test_head_outputs_are_cosines():
    out = DINOHead(8, 16, hidden_dim=32, bottleneck_dim=4)(torch.randn(5, 8))
    assert out.shape == (5, 16) and out.abs().max() <= 1 + 1e-6


def test_teacher_starts_as_the_student_and_stays_in_eval(dino):
    assert weights_hash(dino.backbone) == weights_hash(dino.student)
    assert weights_hash(dino.teacher_head) == weights_hash(dino.student_head)
    dino.train()
    assert dino.student.training and dino.student_head.training
    assert not any(m.training for m in dino.backbone.modules())


def test_only_the_student_and_the_probe_get_gradients(dino):
    out = dino(*batch())
    assert torch.allclose(out["loss"], out["dino_loss"] + out["probe_loss"])
    out["loss"].backward()
    assert all(p.grad is None for p in dino.backbone.parameters())
    assert all(p.grad is None for p in dino.teacher_head.parameters())
    assert all(p.grad is not None for p in dino.student_head.parameters())
    assert any(p.grad is not None for p in dino.student.parameters())


def test_probe_does_not_leak_labels_into_the_student(dino):
    dino(*batch())["probe_loss"].backward()
    assert all(p.grad is None for p in dino.ssl_parameters())
    assert all(p.grad is not None for p in dino.probe.parameters())


def test_update_teacher_is_an_ema(dino):
    before = [p.clone() for p in dino.backbone.parameters()]
    with torch.no_grad():
        for p in dino.student.parameters():
            p.add_(1.0)
    dino.update_teacher(0.9)
    for old, new in zip(before, dino.backbone.parameters(), strict=True):
        assert torch.allclose(new, old + 0.1, atol=1e-5)
    dino.update_teacher(0.0)
    assert weights_hash(dino.backbone) == weights_hash(dino.student)


# --- optimiseur et calendriers ---------------------------------------------------------------


def test_cosine_matches_the_official_scheduler():
    expected = official_cosine_scheduler(0.04, 0.4, 50)
    assert [cosine(0.04, 0.4, i, 50) for i in range(50)] == pytest.approx(expected)


def test_optimizer_groups_cover_each_parameter_once(dino):
    opt, _ = build_dino_optimizer(dino, 100, 10)
    decayed, free, probe = opt.param_groups
    assert all(p.ndim > 1 for p in decayed["params"]) and decayed["weight_decay"] == 0.04
    assert all(p.ndim <= 1 for p in free["params"]) and free["weight_decay"] == 0
    ids = [id(p) for p in (*decayed["params"], *free["params"])]
    assert sorted(ids) == sorted(id(p) for p in dino.ssl_parameters())
    assert {id(p) for p in probe["params"]} == {id(p) for p in dino.probe.parameters()}


def test_lr_warmup_then_cosine_and_constant_probe_lr(dino):
    opt, sched = build_dino_optimizer(dino, 100, 10, lr=1e-3, eta_min=1e-5, probe_lr=2e-3)
    student, probe = [], []
    for _ in range(101):
        student.append(opt.param_groups[0]["lr"])
        probe.append(opt.param_groups[2]["lr"])
        opt.step()
        sched.step()
    assert student[0] == pytest.approx(1e-5) and student[10] == pytest.approx(1e-3)
    assert student[100] == pytest.approx(1e-5)
    assert probe[10:] == pytest.approx([2e-3] * 91)


class Recorder(L.Callback):
    """Etat apres chaque pas : weight decay, derniere couche, ecart teacher - student."""

    def __init__(self):
        self.decay, self.last_layer = [], []

    def on_train_batch_end(self, trainer, module, *args):
        self.decay.append(trainer.optimizers[0].param_groups[0]["weight_decay"])
        self.last_layer.append(module.model.student_head.last_layer.weight.detach().clone())


def fit(model, tmp_path, epochs=3, **kwargs):
    x, y = batch(n=8)
    module = DINOModule(model, build_dino_optimizer, warmup_epochs=1, **kwargs)
    recorder = Recorder()
    trainer = L.Trainer(
        max_epochs=epochs, accelerator="cpu", logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, callbacks=[recorder],
        default_root_dir=tmp_path,
    )  # fmt: skip
    trainer.fit(module, DataLoader(TensorDataset(x, y), batch_size=4))
    return trainer, recorder


def test_module_applies_the_step_schedules(dino, tmp_path):
    start = dino.student_head.last_layer.weight.detach().clone()
    teacher = weights_hash(dino.backbone)
    _, rec = fit(dino, tmp_path, momentum_teacher=0.5, freeze_last_layer=1)
    assert rec.decay == pytest.approx(official_cosine_scheduler(0.04, 0.4, 6))
    assert torch.equal(rec.last_layer[1], start)  # figee pendant la 1re epoch (2 pas)
    assert not torch.equal(rec.last_layer[2], start)
    assert weights_hash(dino.backbone) != teacher


def test_module_clips_each_gradient(dino):
    module = DINOModule(dino, build_dino_optimizer, clip_grad=0.5, freeze_last_layer=0)
    module._trainer = type("T", (), {"current_epoch": 0})()
    params = dino.ssl_parameters()
    for p in params:
        p.grad = torch.ones_like(p)
    params[0].grad = torch.full_like(params[0], 1e-6)
    module.on_before_optimizer_step(None)
    assert all(p.grad.norm() <= 0.5 + 1e-5 for p in params)
    assert torch.allclose(params[0].grad, torch.full_like(params[0], 1e-6))  # deja petit


# --- configuration ---------------------------------------------------------------------------


def load(*overrides):
    register_resolvers()
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base="1.3"):
        cfg = compose(config_name="pretrain", overrides=list(overrides))
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))


def test_dino_experiment_only_changes_the_method():
    dino_cfg = load("experiment=vit_dino_imagenette")
    lejepa_cfg = load("experiment=vit_lejepa_imagenette")
    assert dino_cfg.backbone == lejepa_cfg.backbone and dino_cfg.data == lejepa_cfg.data
    assert dino_cfg.seed == lejepa_cfg.seed
    same = ("num_views", "augment", "epochs", "batch_size", "shuffle", "drop_last", "precision")
    assert {k: dino_cfg.method[k] for k in same} == {k: lejepa_cfg.method[k] for k in same}


def test_dino_config_instantiates(pyramid):
    cfg = load("backbone=vit_s8", "data=synthetic", "method=dino")
    model = instantiate(cfg.method.model)(backbone=pyramid)
    module = instantiate(cfg.method.module)(model, instantiate(cfg.method.optimizer))
    assert isinstance(module, DINOModule) and module.momentum_teacher == 0.9995
    assert model.criterion.center.shape == (4096,)
