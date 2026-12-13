"""PEFT adapter parameters a tuner layer holds beside the module it wraps, the adapters that split a tied embedding
pair, the LoRA merge reproduced out of place, and the fused scaled add of a LoRA linear's forward
(``HALO_FEWER_KERNELS``). Rank-local; a sharded fold lives in ``halo.distributed.lora_fold``."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from math import frexp

import torch
from peft.tuners.lora.layer import (
    VARIANT_KWARG_KEYS,
    Conv1d,
    Conv2d,
    Conv3d,
    Embedding,
    Linear,
    LoraLayer,
    ParamWrapper,
)
from peft.tuners.lora.variants import (
    DoraConv1dVariant,
    DoraConv2dVariant,
    DoraConv3dVariant,
    DoraEmbeddingVariant,
    DoraLinearVariant,
)
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import ModulesToSaveWrapper

from halo.env import env_flag
from halo.kernels.fused_flag import uses_fewer_kernels
from halo.models.introspection.module_tree import embedding_module, find_module_path

# Exact types, as a subclass (torchao, Intel Neural Compressor) overrides the merge.
_FOLDABLE_LORA_LAYERS = (Linear, Embedding, Conv1d, Conv2d, Conv3d, ParamWrapper)

_CONV_LORA_LAYERS = (Conv1d, Conv2d, Conv3d)

# ``id`` of each base tensor a LoRA merge rewrites → the layers folding into it (:func:`lora_fold_targets`).
LoraFolds = dict[int, list[LoraLayer]]

_peft_linear_forward = Linear.forward


def has_adapter_layers(model: torch.nn.Module) -> bool:
    """Detect injected PEFT layers without mistaking a backbone's own ``lora_`` weights for adapters."""
    return any(isinstance(module, BaseTunerLayer) for module in model.modules())


def tuner_adapter_param_ids(model: torch.nn.Module) -> set[int]:
    """Structural, so a backbone's own ``lora_A`` stays base."""
    adapters: set[int] = set()
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            base = {id(param) for param in module.get_base_layer().parameters()}
            adapters.update(id(param) for param in module.parameters() if id(param) not in base)
    return adapters


def _lora_weight(layer: LoraLayer) -> torch.nn.Parameter:
    return layer.get_param() if isinstance(layer, ParamWrapper) else layer.get_base_layer().weight


def _adapters_to_fold(layer: LoraLayer) -> list[str]:
    """Active ones not merged already (PEFT's ``check_adapters_to_merge``), that this layer carries."""
    merged = set(layer.merged_adapters)
    return [
        adapter
        for adapter in layer.active_adapters
        if adapter not in merged and (adapter in layer.lora_A or adapter in layer.lora_embedding_A)
    ]


def _unfoldable(layer: BaseTunerLayer) -> str | None:
    if type(layer) not in _FOLDABLE_LORA_LAYERS:
        return f"tuner layer {type(layer).__name__}"
    if isinstance(layer, _CONV_LORA_LAYERS) and layer.get_base_layer().groups > 1:
        return f"grouped {type(layer).__name__}"
    variants = [layer.lora_variant[adapter] for adapter in _adapters_to_fold(layer) if adapter in layer.lora_variant]
    foldable = (DoraLinearVariant, DoraEmbeddingVariant, DoraConv1dVariant, DoraConv2dVariant, DoraConv3dVariant)
    unknown = [variant for variant in variants if not isinstance(variant, foldable)]
    return f"{type(unknown[0]).__name__} adapter" if unknown else None


def adapter_base_module(module: torch.nn.Module) -> torch.nn.Module:
    """The module holding the weight ``module`` computes from with its adapters off: a tuner layer's base layer, a
    ``modules_to_save`` wrapper's original, else ``module`` itself."""
    if isinstance(module, BaseTunerLayer):
        return module.get_base_layer()
    if isinstance(module, ModulesToSaveWrapper):
        return module.original_module
    return module


def _computed_weight(module: torch.nn.Module) -> object:
    """What ``module`` computes with: the LoRA layer itself where it folds a delta into its base weight, the active
    ``modules_to_save`` copy's weight, else its base weight."""
    if isinstance(module, LoraLayer) and _adapters_to_fold(module):
        return module
    if isinstance(module, ModulesToSaveWrapper):
        copies = [module.modules_to_save[name] for name in module.active_adapters if name in module.modules_to_save]
        if copies:
            return copies[0].weight
    return adapter_base_module(module).weight


def adapted_tied_embeddings(model: torch.nn.Module) -> dict[str, str]:
    """Module path → role (``input embedding``, ``output head``) of each half of ``model``'s tied embedding pair that an
    adapter makes compute with a weight the other half does not: a LoRA layer adds its delta to one half's weight, a
    ``modules_to_save`` copy replaces it. Empty when the model has no output head, the pair is untied, no adapter
    touches it, or both halves compute with one copy."""
    # The head first: transformers answers None for it where get_input_embeddings raises (CLIPModel, Wav2Vec2Model).
    head = embedding_module(model, "output")
    if head is None:
        return {}
    halves = {"input embedding": embedding_module(model, "input"), "output head": head}
    if halves["input embedding"] is None:
        return {}
    bases = {role: getattr(adapter_base_module(module), "weight", None) for role, module in halves.items()}
    if bases["input embedding"] is None or bases["input embedding"] is not bases["output head"]:
        return {}
    computed = {role: _computed_weight(module) for role, module in halves.items()}
    if computed["input embedding"] is computed["output head"]:
        return {}
    return {find_module_path(model, halves[role]): role for role in halves if computed[role] is not bases[role]}


def lora_adapted_tied_embeddings(model: torch.nn.Module) -> dict[str, str]:
    """The halves :func:`adapted_tied_embeddings` names that a LoRA layer adapts, module path → role; a
    ``modules_to_save`` copy is left out."""
    return {
        path: role
        for path, role in adapted_tied_embeddings(model).items()
        if isinstance(model.get_submodule(path), LoraLayer)
    }


def _reject_lora_on_tied_embeddings(model: torch.nn.Module) -> None:
    lora = lora_adapted_tied_embeddings(model)
    if lora:
        leaves = ", ".join(sorted({path.rpartition(".")[2] for path in lora}))
        raise ValueError(
            f"LoRA adapts the {' and '.join(lora.values())} ({', '.join(lora)}) of a tied embedding pair "
            f"(tie_word_embeddings): training computes the two halves with different weights, but they share one "
            f"base tensor, and the out-of-place fold writes that tensor once, so the folded weights would carry the "
            f"delta in both halves. Remove {leaves} from lora_target_modules. For a merged save "
            f"(merge_expert_lora_on_save), list {leaves} in lora_modules_to_save instead: that save writes the full "
            f"copy and the other half under their own keys and the config untied."
        )


def lora_fold_targets(model: torch.nn.Module) -> LoraFolds:
    """In merge order, keyed by identity, so a weight two modules share gets every delta whichever name lists it. Raises
    for a layer the fold cannot reproduce, and for a LoRA layer on either half of a tied embedding pair, whose delta the
    shared tensor would give the other half too."""
    _reject_lora_on_tied_embeddings(model)
    targets: LoraFolds = {}
    for name, module in model.named_modules():
        if not isinstance(module, BaseTunerLayer):
            continue
        unfoldable = _unfoldable(module)
        if unfoldable:
            raise ValueError(
                f"{name}: {unfoldable} cannot be folded out of place, which is implemented for plain and DoRA "
                f"adapters on {[cls.__name__ for cls in _FOLDABLE_LORA_LAYERS]} only, so its delta would not reach "
                f"the merged weights. Use a plain LoraConfig (use_dora allowed) on unquantized linear, "
                f"embedding or ungrouped conv modules in lora_target_modules."
            )
        adapters = _adapters_to_fold(module)
        if not adapters:
            continue
        if len(adapters) > 1 and any(adapter in module.lora_variant for adapter in adapters):
            raise ValueError(
                f"{name}: folds {len(adapters)} active adapters {adapters}, one with a LoRA variant (DoRA). PEFT's "
                f"merge computes a variant against the layer's base weight with the adapters merged before it taken "
                f"out, where an out-of-place fold hands it the running sum, so the folded weights would differ from "
                f"the merge. Keep one adapter active on the layer (set_adapter), or merge the others into the base "
                f"first."
            )
        targets.setdefault(id(_lora_weight(module)), []).append(module)
        bias = getattr(module.get_base_layer(), "bias", None)
        if bias is not None and any(module.lora_bias.get(adapter) for adapter in adapters):
            targets.setdefault(id(bias), []).append(module)
    return targets


@contextmanager
def adapter_tensors_replaced(
    layer: LoraLayer, adapter: str, replace: Callable[[torch.Tensor], torch.Tensor]
) -> Iterator[None]:
    """``adapter``'s B bias, A and B weights and DoRA magnitude seen through ``replace`` inside the block, as PEFT's
    delta and merge read them."""
    holders = [(layer.lora_A[adapter], "weight"), (layer.lora_B[adapter], "weight"), (layer.lora_B[adapter], "bias")]
    if adapter in layer.lora_variant:
        holders.append((layer.lora_magnitude_vector[adapter], "weight"))
    originals = [(module, name, getattr(module, name)) for module, name in holders]
    for module, name, original in originals:
        if original is not None:
            setattr(module, name, torch.nn.Parameter(replace(original.detach()), requires_grad=False))
    try:
        yield
    finally:
        for module, name, original in originals:
            setattr(module, name, original)


@contextmanager
def _base_weight_replaced(layer: LoraLayer, weight: torch.Tensor) -> Iterator[None]:
    base = layer.get_base_layer()
    original = base.weight
    base.weight = torch.nn.Parameter(weight, requires_grad=False)
    try:
        yield
    finally:
        base.weight = original


@torch.no_grad()
def lora_folded(
    param: torch.nn.Parameter,
    layers: list[LoraLayer],
    *,
    base: torch.Tensor | None = None,
    adapter_scope: Callable[[LoraLayer, str], AbstractContextManager[None]] | None = None,
) -> torch.Tensor:
    """A new tensor holding what PEFT's merge would write into ``param``, starting from ``base`` when given. Every
    adapter's delta is computed inside ``adapter_scope(layer, adapter)``."""
    folded = (param if base is None else base).detach().clone()
    for layer in layers:
        folds_weight = param is _lora_weight(layer)
        for adapter in _adapters_to_fold(layer):
            with adapter_scope(layer, adapter) if adapter_scope else nullcontext():
                if not folds_weight:
                    if layer.lora_bias.get(adapter):
                        folded += layer.lora_B[adapter].bias * layer.scaling[adapter]
                elif adapter in layer.lora_variant:
                    # A variant merges from the layer's own base weight, so the running fold stands in for it. Its
                    # merge caches what an unmerge needs, re-caching the adapters merged before it as it merges them
                    # again, and there is no unmerge here.
                    cached = dict(layer._caches)
                    with _base_weight_replaced(layer, folded):
                        folded = layer.lora_variant[adapter].merge_safe(layer, adapter, folded)
                    layer._caches.clear()
                    layer._caches.update(cached)
                else:
                    delta = layer.get_delta_weight(adapter)
                    # Embedding casts the delta first, as its merge does; the other layers add it in its own dtype.
                    folded += delta.to(folded.dtype) if isinstance(layer, Embedding) else delta
    return folded


def is_conv_lora_layer(layer: LoraLayer) -> bool:
    return isinstance(layer, _CONV_LORA_LAYERS)


def _exact_scaled_add(scaling: float) -> bool:
    """``a + 2**k * b`` in one rounding equals ``a + (b * 2**k rounded)`` for ``k >= 0`` in bf16 and fp32: the product
    is exact there, an overflow to inf included, as bf16 shares fp32's exponent range. A scale below one can round a
    subnormal product, and fp16 overflows where fp32 math does not, so both keep PEFT's multiply."""
    mantissa, exponent = frexp(scaling)
    return mantissa == 0.5 and exponent >= 1


def uses_fused_lora() -> bool:
    """``HALO_LORA_FUSED`` (on by default, ``0`` off): a vanilla LoRA linear over a frozen bias-free base runs as one
    autograd Function (:class:`_FusedLoraLinear`) that, in backward, adds the adapter's input gradient in the base
    input-gradient GEMM's epilogue; its forward is PEFT's bits unless ``HALO_LORA_FUSED_FWD=1`` also adds the adapter's
    product in the base GEMM's epilogue. Not bit-equal: each fused sum is rounded to the output dtype once instead of
    twice."""
    return env_flag("HALO_LORA_FUSED", True)


class _FusedLoraLinear(torch.autograd.Function):
    """``x @ W.T + scaling * (x @ A.T) @ B.T`` with ``W`` frozen. Forward: ``u = x A^T``, ``l = u B^T``, then PEFT's
    ``y = x W^T + scaling * l``, or under ``HALO_LORA_FUSED_FWD=1`` ``y = addmm(l, x, W^T, beta=scaling)``: the base
    GEMM reads ``l`` in its epilogue, so there is no separate add.
    Backward: ``gu = scaling * g B`` (the scale as the GEMM's alpha, no multiply over ``g``), ``dB = scaling * g^T u``,
    ``dA = gu^T x``, ``dx = addmm(gu A, g, W)``: the adapter's input gradient is the base GEMM's C input, so autograd
    adds no second input gradient. Saves ``x`` and ``u``, as PEFT's two linears do."""

    @staticmethod
    def forward(ctx, x, weight, lora_A, lora_B, scaling):
        x2 = x.reshape(-1, x.shape[-1])
        u = torch.mm(x2, lora_A.t())
        lora = torch.mm(u, lora_B.t())
        if env_flag("HALO_LORA_FUSED_FWD", False):  # ``1``: the adapter product in the base GEMM's epilogue too
            y = torch.addmm(lora, x2, weight.t(), beta=scaling)
        else:  # PEFT's forward bit for bit (the default, ``HALO_LORA_FUSED_FWD=0``): only the backward is fused
            y = torch.add(torch.mm(x2, weight.t()), lora, alpha=scaling)
        ctx.save_for_backward(x, u, weight, lora_A, lora_B)
        ctx.scaling = scaling
        return y.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        x, u, weight, lora_A, lora_B = ctx.saved_tensors
        scaling = ctx.scaling
        g = grad.reshape(-1, grad.shape[-1])
        x2 = x.reshape(-1, x.shape[-1])
        gu = torch.addmm(u, g, lora_B, beta=0, alpha=scaling)
        d_B = torch.addmm(lora_B, g.t(), u, beta=0, alpha=scaling) if ctx.needs_input_grad[3] else None
        d_A = torch.mm(gu.t(), x2) if ctx.needs_input_grad[2] else None
        d_x = None
        if ctx.needs_input_grad[0]:
            d_x = torch.addmm(torch.mm(gu, lora_A), g, weight).view_as(x)
        return d_x, None, d_A, d_B, None


def _fusable_lora(self: Linear, x: torch.Tensor, active: list[str]) -> bool:
    if len(active) != 1 or torch.is_autocast_enabled():
        return False
    adapter = active[0]
    base = self.get_base_layer()
    if type(base) is not torch.nn.Linear or base.bias is not None or base.weight.requires_grad:
        return False
    if not isinstance(self.lora_dropout[adapter], torch.nn.Identity):
        return False
    lora_A, lora_B = self.lora_A[adapter], self.lora_B[adapter]
    if lora_A.bias is not None or lora_B.bias is not None:
        return False
    tensors = (x, base.weight, lora_A.weight, lora_B.weight)
    return (
        x.dtype in (torch.bfloat16, torch.float32)
        and all(type(t) is torch.Tensor or type(t) is torch.nn.Parameter for t in tensors)
        and all(t.dtype == x.dtype and t.device == x.device for t in tensors)
        and x.is_cuda
    )


def _scaled_add_forward(self: Linear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """PEFT's ``Linear.forward``, with a vanilla adapter's ``result + lora_B(lora_A(x)) * scaling`` as one
    ``torch.add(result, lora, alpha=scaling)`` where :func:`_exact_scaled_add` holds and both share a bf16 or fp32
    dtype."""
    active = [adapter for adapter in self.active_adapters if adapter in self.lora_A]
    if not (
        uses_fewer_kernels()
        and type(self) is Linear
        and not (self.disable_adapters or self.merged or kwargs.get("adapter_names") is not None)
        and not any(kwargs.get(key) is not None for key in VARIANT_KWARG_KEYS)
        and all(adapter not in self.lora_variant and _exact_scaled_add(self.scaling[adapter]) for adapter in active)
    ):
        return _peft_linear_forward(self, x, *args, **kwargs)
    self._check_forward_args(x, *args, **kwargs)
    if uses_fused_lora() and not args and not kwargs and _fusable_lora(self, x, active):
        adapter = active[0]
        return _FusedLoraLinear.apply(
            x,
            self.get_base_layer().weight,
            self.lora_A[adapter].weight,
            self.lora_B[adapter].weight,
            self.scaling[adapter],
        )
    kwargs.pop("adapter_names", None)
    for key in VARIANT_KWARG_KEYS:
        kwargs.pop(key, None)
    result = self.base_layer(x, *args, **kwargs)
    result_dtype = result.dtype
    for adapter in active:
        lora_A = self.lora_A[adapter]
        x = self._cast_input_dtype(x, lora_A.weight.dtype)
        lora = self.lora_B[adapter](lora_A(self.lora_dropout[adapter](x)))
        scaling = self.scaling[adapter]
        if lora.dtype == result.dtype and lora.dtype in (torch.bfloat16, torch.float32):
            result = torch.add(result, lora, alpha=scaling)
        else:
            result = result + lora * scaling
    return result.to(result_dtype)


def patch_lora_scaled_add() -> None:
    """Swap PEFT's LoRA ``Linear.forward`` for :func:`_scaled_add_forward`, which runs PEFT's own unless
    ``HALO_FEWER_KERNELS`` is on. Idempotent."""
    Linear.forward = _scaled_add_forward
