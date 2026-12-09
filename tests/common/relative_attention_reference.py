"""``inkling2_relative_flex_attention`` on its Triton kernels, as Triton's interpreter runs them on CPU, against the dense
eager computation it stands for: outputs and the gradients of the queries, keys, values, relative logits and sinks, on
packed, windowed and left-padded rows. Imported only by a process that set ``TRITON_INTERPRET=1`` before Triton loaded."""

import os
from collections import Counter
from contextlib import contextmanager

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from triton.runtime.interpreter import InterpretedFunction

import halo.kernels.relative_attention as relative_attention
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# (batch, heads, kv heads, length, head_dim, extent, window, document lengths, left padding on the last row)
_CASES = (
    (1, 2, 2, 40, 16, 16, None, (40,), 0),
    (2, 4, 2, 45, 16, 12, 20, (45,), 0),
    (2, 4, 2, 45, 16, 40, None, (17, 28), 0),
    (2, 2, 1, 37, 16, 8, 9, (20, 17), 11),
)
_TILES = (
    {"fwd": (16, 16, 4, 1), "fwd_v2": (16, 16, 4, 1), "dq": (16, 16, 4, 1), "dkv": (16, 16, 4, 1)},
    {"fwd": (32, 16, 4, 1), "fwd_v2": (32, 16, 4, 1), "dq": (16, 32, 4, 1), "dkv": (32, 16, 4, 1)},
    # a key-gradient key tile wider than its query tile, as WIDE_TILES runs it
    {"fwd": (16, 16, 4, 1), "fwd_v2": (16, 16, 4, 1), "dq": (32, 16, 4, 1), "dkv": (16, 32, 4, 1)},
)


def _dense(q, k, v, bias, sinks, position_ids, padding, window, scale):
    batch, heads, length, _ = q.shape
    index = torch.arange(length)
    documents = (position_ids.expand(batch, -1) == 0).cumsum(-1)
    keep = (index[:, None] >= index[None, :]) & (documents[:, :, None] == documents[:, None, :])
    if window is not None:
        keep = keep & (index[:, None] - index[None, :] < window)
    if padding is not None:
        keep = keep & padding.bool()[:, None, :]
    distance = index[:, None] - index[None, :]
    extent = bias.shape[-1]
    gathered = bias.gather(-1, distance.clamp(0, extent - 1).expand(batch, heads, -1, -1))
    gathered = gathered.masked_fill((distance < 0) | (distance >= extent), 0.0)
    keys, values = (t.repeat_interleave(heads // t.shape[1], dim=1) for t in (k, v))
    scores = (q @ keys.transpose(-1, -2) * scale + gathered).masked_fill(~keep[:, None], float("-inf"))
    logits = torch.cat([scores, sinks], dim=-1)
    weights = torch.softmax(logits, dim=-1)[..., :-1]
    return (weights @ values).transpose(1, 2)


def _attention_case(case, skewed=None):
    """``(got, want)``, each ``(out, dq, dk, dv, dbias, dsinks)``: the kernels' and the dense computation's. With
    ``skewed`` ``"kept"`` or ``"rebuilt"`` the logits are the product of states and a fixed ``proj``, made in the
    skewed layout (the kernel keeping them for backward, or making them again), and ``dbias`` is the states' gradient."""
    batch, heads, kv_heads, length, dim, extent, window, documents, left_pad = case
    generator = torch.Generator().manual_seed(7)

    def draw(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32).requires_grad_()

    q, k, v = draw(batch, heads, length, dim), draw(batch, kv_heads, length, dim), draw(batch, kv_heads, length, dim)
    sinks = draw(batch, heads, length, 1)
    if skewed is None:
        bias = draw(batch, heads, length, extent)
    else:
        bias = draw(batch, length, heads, 16)  # the states
        proj = torch.randn(16, extent, generator=generator)
    position_ids = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)
    padding = None
    if left_pad:
        padding = torch.ones(batch, length, dtype=torch.long)
        padding[-1, :left_pad] = 0
    cotangent = torch.randn(batch, length, heads, dim, generator=generator)
    scale = dim**-0.5
    os.environ["HALO_INKLING2_FUSED"] = "1"
    position_bias = bias
    if skewed is not None:
        position_bias = relative_attention.skewed_relative_logits(bias, proj)
        position_bias.relative_logits_source = (bias.detach(), proj) if skewed == "rebuilt" else None
    out, _ = inkling2_relative_flex_attention(
        None, q, k, v, padding, scale, sliding_window=window, position_bias=position_bias, sinks=sinks,
        position_ids=position_ids,
    )  # fmt: skip
    got = (out, *torch.autograd.grad((out * cotangent).sum(), (q, k, v, bias, sinks)))
    dense_bias = bias if skewed is None else (bias @ proj).transpose(1, 2)
    expected_out = _dense(q, k, v, dense_bias, sinks, position_ids, padding, window, scale)
    want = (expected_out, *torch.autograd.grad((expected_out * cotangent).sum(), (q, k, v, bias, sinks)))
    return got, want


_GRADIENTS = ("out", "dq", "dk", "dv", "dbias", "dsinks")


def _gaps(got, want, limit, label) -> list[str]:
    findings = []
    for name, a, b in zip(_GRADIENTS, got, want, strict=True):
        gap = ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()
        if gap > limit:
            findings.append(f"{name} off by {gap:.2e} {label}")
    return findings


def interpreted_attention_findings() -> list[str]:
    findings = []
    for tiles in _TILES:
        relative_attention.DEFAULT_TILES = tiles
        for case in _CASES:
            got, want = _attention_case(case)
            findings += _gaps(got, want, 2e-4, f"at {case}, tiles {tiles}")
    return findings


def interpreted_skewed_logits_findings() -> list[str]:
    """The relative logits made in the skewed layout (kept for backward, or made again there) against the matmul and
    the dense computation, in the outputs and every gradient, the states' included; extents under and at the ring."""
    findings = []
    relative_attention.DEFAULT_TILES = _TILES[2]
    for case in (*_CASES, (1, 2, 2, 40, 16, 128, None, (40,), 0)):
        for skewed in ("kept", "rebuilt"):
            got, want = _attention_case(case, skewed)
            findings += _gaps(got, want, 2e-4, f"at {case}, skewed logits {skewed}")
    return findings


def interpreted_fwd_v2_findings() -> list[str]:
    """The forward with branch-free logits loads (``HALO_ATTN_FWD_V2``) against the dense computation, and its output
    and every gradient bit for bit against the old forward (``HALO_ATTN_FWD_V2=0``) on the same tiles."""
    findings = []
    for tiles in _TILES:
        relative_attention.DEFAULT_TILES = {**tiles, "fwd_v2": tiles["fwd"]}
        for case in (*_CASES, (1, 2, 2, 70, 16, 8, None, (70,), 0)):
            try:
                os.environ["HALO_ATTN_FWD_V2"] = "1"
                got, want = _attention_case(case)
                os.environ["HALO_ATTN_FWD_V2"] = "0"
                old, _ = _attention_case(case)
            finally:
                os.environ.pop("HALO_ATTN_FWD_V2", None)
            findings += _gaps(got, want, 2e-4, f"at {case}, tiles {tiles}")
            findings += [f"{name} differs from the old forward at {case}, tiles {tiles}"
                         for name, a, b in zip(_GRADIENTS, got, old, strict=True) if not torch.equal(a, b)]  # fmt: skip
    return findings


def interpreted_split_findings() -> list[str]:
    """The key-gradient kernel with each key tile's query range split over 2, 3 and 8 programs (8 is capped at the query
    tiles a row has) against the dense computation, and against the unsplit kernel, whose partial sums only differ in order."""
    findings = []
    relative_attention.DEFAULT_TILES = _TILES[2]
    for case in _CASES:
        os.environ["HALO_ATTN_DKV_SPLIT"] = "1"
        whole, want = _attention_case(case)
        for split in (2, 3, 8):
            os.environ["HALO_ATTN_DKV_SPLIT"] = str(split)
            got, _ = _attention_case(case)
            findings += _gaps(got, want, 2e-4, f"at {case}, split {split}")
            findings += _gaps(got, whole, 1e-5, f"against the unsplit kernel at {case}, split {split}")
    os.environ.pop("HALO_ATTN_DKV_SPLIT", None)
    return findings


def interpreted_unfilled_findings() -> list[str]:
    """The key-gradient kernel writing the logits' gradient into an unfilled buffer (``HALO_ATTN_NO_DKV_ZERO``, every
    fresh buffer here full of NaN) against a zero-filled one: the outputs and every gradient bit for bit, on packed,
    windowed and left-padded rows, a window shorter than the extent, an extent past the row, split and unsplit, and the
    logits plain or made skewed."""
    findings, empty_like = [], torch.empty_like
    cases = (*_CASES, (2, 4, 2, 45, 16, 40, 20, (17, 28), 5), (1, 2, 2, 40, 16, 128, 9, (25, 15), 0))
    for tiles in _TILES[1:]:
        relative_attention.DEFAULT_TILES = tiles
        for case in cases:
            for split in ("1", "2"):
                os.environ["HALO_ATTN_DKV_SPLIT"] = split
                for skewed in (None, "kept"):
                    os.environ["HALO_ATTN_NO_DKV_ZERO"] = "0"
                    filled, _ = _attention_case(case, skewed)
                    os.environ["HALO_ATTN_NO_DKV_ZERO"] = "1"
                    torch.empty_like = lambda *args, **kwargs: empty_like(*args, **kwargs).fill_(float("nan"))
                    try:
                        unfilled, _ = _attention_case(case, skewed)
                    finally:
                        torch.empty_like = empty_like
                    for name, a, b in zip(_GRADIENTS, unfilled, filled, strict=True):
                        if not torch.equal(a, b):
                            findings.append(f"{name} differs unfilled at {case}, {tiles}, split {split}, {skewed}")
    os.environ.pop("HALO_ATTN_DKV_SPLIT", None)
    os.environ.pop("HALO_ATTN_NO_DKV_ZERO", None)
    return findings


@contextmanager
def fixed_order_dots():
    """The interpreter's ``tl.dot`` summing each entry over the shared dimension in one fixed order, as a GPU's
    matrix instructions do whatever the tile: numpy's matmul rounds an entry differently with the matrices' shapes."""
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    original = InterpreterBuilder.create_dot

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        if a.dtype.primitive_bitwidth == 8 or b.dtype.primitive_bitwidth == 8:
            return original(self, a, b, d, input_precision, max_num_imprecise_acc)
        dtype = d.data.dtype
        total = np.zeros(d.data.shape, dtype)
        for i in range(a.data.shape[-1]):
            total += a.data[..., :, i : i + 1].astype(dtype) * b.data[..., i : i + 1, :].astype(dtype)
        return TensorHandle(total + d.data, d.dtype.scalar)

    InterpreterBuilder.create_dot = create_dot
    try:
        yield
    finally:
        InterpreterBuilder.create_dot = original


def interpreted_small_tile_findings() -> list[str]:
    """The key-gradient kernel on a narrower key tile (``HALO_ATTN_DKV_SMALL_TILE``, as short rows run it) against the
    card's tile: the outputs and every gradient bit for bit, on packed, windowed and left-padded rows, an extent past
    the row, split and unsplit, and the logits plain or made skewed; dots summed in a fixed order (fixed_order_dots)."""
    with fixed_order_dots():
        return _small_tile_findings()


def _small_tile_findings() -> list[str]:
    findings = []
    cases = (*_CASES, (1, 2, 2, 40, 16, 128, 9, (25, 15), 0))
    for tiles in ({**_TILES[2], "dkv": (16, 64, 4, 1)}, {**_TILES[2], "dkv": (32, 64, 4, 1)}):
        relative_attention.DEFAULT_TILES = tiles
        for case in cases:
            for split in ("1", "2"):
                os.environ["HALO_ATTN_DKV_SPLIT"] = split
                for skewed in (None, "kept"):
                    os.environ["HALO_ATTN_DKV_SMALL_TILE"] = "0"
                    wide, _ = _attention_case(case, skewed)
                    for narrow in ("32", "16"):
                        os.environ["HALO_ATTN_DKV_SMALL_TILE"] = narrow
                        got, _ = _attention_case(case, skewed)
                        for name, a, b in zip(_GRADIENTS, got, wide, strict=True):
                            if not torch.equal(a, b):
                                findings.append(f"{name} differs on key tile {narrow} at {case}, {tiles}, split "
                                                f"{split}, {skewed}")  # fmt: skip
    os.environ.pop("HALO_ATTN_DKV_SPLIT", None)
    os.environ.pop("HALO_ATTN_DKV_SMALL_TILE", None)
    return findings


def interpreted_dq_from_ds_findings() -> list[str]:
    """The query gradient reading ``ds`` from the logits' gradient (``HALO_ATTN_DQ_FROM_DS``) against computing it: the
    outputs and every gradient bit for bit, on packed, windowed and left-padded rows, extents under, past and beyond a
    window, split and unsplit, the logits plain or made skewed, the logits' gradient unfilled (NaN where unwritten);
    dots summed in a fixed order (fixed_order_dots)."""
    with fixed_order_dots():
        return _dq_from_ds_findings()


def _dq_from_ds_findings() -> list[str]:
    findings, empty_like = [], torch.empty_like
    cases = (*_CASES, (2, 4, 2, 45, 16, 40, 20, (17, 28), 5), (1, 2, 2, 40, 16, 128, 9, (25, 15), 0))
    torch.empty_like = lambda *args, **kwargs: empty_like(*args, **kwargs).fill_(float("nan"))
    try:
        for tiles in _TILES[1:]:
            relative_attention.DEFAULT_TILES = tiles
            for case in cases:
                for split in ("1", "2"):
                    os.environ["HALO_ATTN_DKV_SPLIT"] = split
                    for skewed in (None, "kept"):
                        os.environ["HALO_ATTN_DQ_FROM_DS"] = "0"
                        computed, _ = _attention_case(case, skewed)
                        os.environ["HALO_ATTN_DQ_FROM_DS"] = "1"
                        read, _ = _attention_case(case, skewed)
                        for name, a, b in zip(_GRADIENTS, read, computed, strict=True):
                            if not torch.equal(a, b):
                                findings.append(f"{name} differs read from ds at {case}, {tiles}, split {split}, "
                                                f"{skewed}")  # fmt: skip
    finally:
        torch.empty_like = empty_like
        os.environ.pop("HALO_ATTN_DKV_SPLIT", None)
        os.environ.pop("HALO_ATTN_DQ_FROM_DS", None)
    return findings


KERNEL_MODULES = (
    "relative_attention",
    "softcapped_swiglu",
    "l2_clip",
    "short_conv",
    "inkling2_residual_read",
    "inkling2_message_gate",
)
# Three of the tiny model's two-layer blocks, the middle one looped: the interpreter's cost is its kernel launches.
_SMALL_MODEL = {"num_hidden_layers": 6, "loop_layer_index_start": 2, "loop_layer_index_end": 4}


@contextmanager
def launches():
    """The kernel modules launched from, counted over the block."""
    launched, run = Counter(), InterpretedFunction.run

    def counting(self, *args, **kwargs):
        launched[self.fn.__module__.rsplit(".", 1)[-1]] += 1
        return run(self, *args, **kwargs)

    InterpretedFunction.run = counting
    try:
        yield launched
    finally:
        InterpretedFunction.run = run


def interpreted_model_findings() -> list[str]:
    """Inkling-2-Mini's tiny model with LoRA on its attention (the relative logits included), reentrant checkpointing, three
    passes of its looped layers and a packed row: the logits and every adapter gradient with the switch on (every fused
    kernel run, the attention's among them) against off (eager attention, no kernel)."""
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=_SMALL_MODEL)
    excite_messages(model)
    target = r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=target, init_lora_weights=False))
    model.train().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    documents = (20, 33, 11)
    position_ids = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)
    ids = torch.randint(3, 500, (1, sum(documents)), generator=torch.Generator().manual_seed(1))

    def run(implementation: str, flag: str):
        os.environ["HALO_INKLING2_FUSED"] = flag
        model.config._attn_implementation = implementation
        model.zero_grad(set_to_none=True)
        with launches() as launched:
            logits = model(input_ids=ids, position_ids=position_ids, use_cache=False).logits
            logits.float().square().mean(-1).sum().backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return launched, logits.detach(), grads

    ran_off, want_logits, want = run("eager", "0")
    ran_on, got_logits, got = run(INKLING2_RELATIVE_FLEX, "1")
    findings = []
    if any(ran_off.get(name) for name in KERNEL_MODULES) or not all(ran_on.get(name) for name in KERNEL_MODULES):
        findings.append(f"kernel launches {dict(ran_off)} with the switch off, {dict(ran_on)} on")
    if want.keys() != got.keys() or not any("relative_position_bias" in n for n in got):
        findings.append(f"gradient sets differ: {sorted(want.keys() ^ got.keys())}")
    gap = ((got_logits - want_logits).abs().max() / want_logits.abs().max()).item()
    if gap > 2e-4:
        findings.append(f"logits off by {gap:.2e}")
    for name in want.keys() & got.keys():
        gap = ((got[name] - want[name]).abs().max() / want[name].abs().max().clamp_min(1e-6)).item()
        if gap > 2e-3:
            findings.append(f"{name} off by {gap:.2e}")
    return findings
