"""``HALO_SKIP_TRAIN_WALK`` (off by default, ``1`` on): HF's ``Trainer.training_step`` calls ``model.train()`` every
step, a walk that sets ``.training`` on every module (2,704 on Inkling-2-Mini with LoRA, 5-7 ms on the judge host, with
nothing queued on the GPU). With the switch on, a step whose model is already wholly in train mode skips that walk: the
model's ``train`` is shadowed by a no-op for the inherited step only. The check reads ``.training`` off a module list
cached per model, which is exact for those modules, and the walk runs as before whenever any of them is out of train
mode (after ``eval()``, an evaluation, or a module set to eval by hand). It also runs when a module overrides ``train``
beyond ``nn.Module``'s, except transformers' ``PreTrainedModel.train``, which acts only on a mode change."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch.nn as nn
from transformers import PreTrainedModel

from halo.env import env_flag

# ``train`` overrides whose only effect beyond ``nn.Module.train`` is on a mode change, so a no-op is exact in train mode.
_PLAIN_TRAINS = frozenset({nn.Module.train, PreTrainedModel.train})


def skips_train_walk() -> bool:
    return env_flag("HALO_SKIP_TRAIN_WALK", False)


class TrainWalk:
    """Per-trainer cache of the model's modules, refreshed whenever the walk runs."""

    def __init__(self) -> None:
        self._model_id: int | None = None
        self._modules: tuple[nn.Module, ...] = ()
        self._plain = False

    def _cache(self, model: nn.Module) -> None:
        self._model_id = id(model)
        self._modules = tuple(model.modules())
        self._plain = all(type(m).train in _PLAIN_TRAINS for m in self._modules)

    def redundant(self, model: nn.Module) -> bool:
        """``model.train()`` would change nothing: every cached module is in train mode."""
        if self._model_id != id(model):
            self._cache(model)
        return self._plain and all(m.training for m in self._modules)

    @contextmanager
    def skipped(self, model: nn.Module) -> Iterator[None]:
        """Over the block, ``model.train()`` is a no-op when it would change nothing; otherwise it walks as before."""
        if not self.redundant(model):
            yield
            self._cache(model)  # the walk ran: re-read the modules, which may have changed since the last cache
            return
        model.train = _no_walk(model)
        try:
            yield
        finally:
            del model.train


def _no_walk(model: nn.Module):
    def train(mode: bool = True) -> nn.Module:
        if not mode:
            return type(model).train(model, mode)
        return model

    return train
