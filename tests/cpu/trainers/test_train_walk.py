"""``HALO_SKIP_TRAIN_WALK``: on a tiny Inkling-2-Mini with LoRA, the inherited step's ``model.train()`` walks no module
while every module is in train mode, and walks as before after ``eval()``, after a module is set to eval by hand, and
where a module overrides ``train``; ``train(False)`` inside the block still reaches every module."""

import pytest
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo.models.families.inkling2 import apply_inkling2_patches
import halo.trainers.train_walk as train_walk
from halo.trainers.train_walk import TrainWalk
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

pytestmark = pytest.mark.cpu


def _model():
    apply_inkling2_patches()
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    target = r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
    return get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=target)).train()


@pytest.fixture
def walks(monkeypatch):
    """Modules ``nn.Module.train`` ran on; the counting method stands in for it as a plain ``train``."""
    seen = []
    train = nn.Module.train

    def counting(self, mode=True):
        seen.append(self)
        return train(self, mode)

    monkeypatch.setattr(nn.Module, "train", counting)
    monkeypatch.setattr(train_walk, "_PLAIN_TRAINS", train_walk._PLAIN_TRAINS | {counting})
    return seen


def _step(walk, model):
    with walk.skipped(model):
        model.train()


def test_no_walk_when_every_module_trains(walks):
    model, walk = _model(), TrainWalk()
    _step(walk, model)  # the first step caches
    walks.clear()
    _step(walk, model)
    assert walks == []
    assert "train" not in vars(model)
    assert all(m.training for m in model.modules())


def test_walks_after_eval_and_a_hand_set_module(walks):
    model, walk = _model(), TrainWalk()
    _step(walk, model)
    model.eval()
    walks.clear()
    _step(walk, model)
    assert len(walks) == len(list(model.modules()))
    assert all(m.training for m in model.modules())

    lora = next(m for n, m in model.named_modules() if n.endswith("lora_A.default"))
    lora.training = False
    walks.clear()
    _step(walk, model)
    assert walks and lora.training


def test_eval_inside_the_block_reaches_every_module(walks):
    model, walk = _model(), TrainWalk()
    _step(walk, model)
    with walk.skipped(model):
        model.train(False)
    assert not any(m.training for m in model.modules())


def test_a_train_override_keeps_the_walk(walks):
    class Hooked(nn.Linear):
        def train(self, mode=True):
            self.flipped = True
            return super().train(mode)

    model, walk = _model(), TrainWalk()
    model.base_model.model.extra = Hooked(2, 2)
    _step(walk, model)
    walks.clear()
    _step(walk, model)
    assert walks and model.base_model.model.extra.flipped


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
