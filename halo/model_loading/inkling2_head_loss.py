"""Inkling-2-Mini's training forward scores its head through Liger's fused linear cross-entropy, so no
``[tokens, 200058]`` fp32 logits plane, softcap output or loss copy exists. It lives above ``halo.models`` because the
fused loss is Liger's."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag, env_non_negative_int
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.graded_head import head_loss
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import resolve_head_transform
from halo.models.padded_head import fused_head_chunk_loss, install_padded_head, softcapped_head_logits
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# Rows per chunk of the head when HALO_HEAD_CHUNK_ROWS is unset (the B300's measured setting).
DEFAULT_HEAD_CHUNK_ROWS = 2048

_HEAD_FORWARD_PARAMETERS = (
    "self",
    "input_ids",
    "pixel_values",
    "image_grid_thw",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "mm_encoder_outputs",
    "kwargs",
)


def _fused_head_loss_forward(upstream, output_class):
    """The loss is upstream's: the shifted next-token sum over the supervised positions, divided by
    ``num_items_in_batch`` where the trainer hands one, else by their count. The output carries no logits but the batch's
    ``token_accuracy``, which the trainer's metrics read. Off (``HALO_FUSED_HEAD_LOSS`` unset), upstream's forward."""

    @functools.wraps(upstream)
    def forward(self, *args, labels=None, logits_to_keep=0, **kwargs):
        install_padded_head(self.lm_head)
        fused = env_flag("HALO_FUSED_HEAD_LOSS")
        # On by default; an explicit HALO_FUSED_HEAD_LOSS takes the head instead unless HALO_GRADED_HEAD is set too.
        graded_only = env_flag("HALO_GRADED_HEAD", not fused)
        frozen_head = not any(parameter.requires_grad for parameter in self.lm_head.parameters())
        # On by default where it can serve: a frozen head and no HALO_FUSED_HEAD_LOSS.
        default_rows = DEFAULT_HEAD_CHUNK_ROWS if frozen_head and not fused else 0
        chunk_rows = env_non_negative_int("HALO_HEAD_CHUNK_ROWS", default_rows)
        if fused and (graded_only or chunk_rows):
            raise ValueError(
                "HALO_FUSED_HEAD_LOSS replaces HALO_GRADED_HEAD and HALO_HEAD_CHUNK_ROWS: set one of them."
            )
        if chunk_rows and not frozen_head:
            raise ValueError("HALO_HEAD_CHUNK_ROWS needs a frozen output head: its chunks give no weight gradient.")
        scored_here = graded_only or chunk_rows
        if not (fused or scored_here) or labels is None or logits_to_keep or not torch.is_grad_enabled():
            return upstream(self, *args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)
        outputs = self.model(*args, **kwargs)
        shift_labels = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].reshape(-1).to(labels.device)
        hidden = outputs.last_hidden_state.reshape(-1, outputs.last_hidden_state.shape[-1])
        head = self.lm_head
        supervised = shift_labels != LABEL_IGNORE_INDEX
        denominator = kwargs.get("num_items_in_batch")
        if denominator is None:
            denominator = supervised.sum().clamp_min(1)
        if scored_here:
            loss, correct = head_loss(
                lambda rows: softcapped_head_logits(head, rows, self.logit_softcap),
                hidden,
                shift_labels,
                denominator,
                graded_only=graded_only,
                chunk_rows=chunk_rows,
                score_chunk=fused_head_chunk_loss(head, self.logit_softcap),
            )
            accuracy = correct / supervised.sum().clamp_min(1)
        else:
            total, predicted = fused_head_ce_sum(
                head, resolve_head_transform(self), hidden, shift_labels, frozen_head=not head.weight.requires_grad
            )
            loss = total / denominator
            accuracy = ((predicted == shift_labels) & supervised).sum() / supervised.sum().clamp_min(1)
        output = output_class(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            router_logits=outputs.router_logits,
        )
        output.token_accuracy = accuracy
        return output

    forward._fused_head_loss = True
    return forward


def apply_inkling2_fused_head_loss() -> None:
    head_class = inkling2_loop_modeling.Inkling2LoopForConditionalGeneration
    if getattr(head_class.forward, "_fused_head_loss", False):
        return
    verify_upstream_parameters(head_class.forward, _HEAD_FORWARD_PARAMETERS, "_fused_head_loss_forward")
    patch_layer_forward(
        head_class,
        _fused_head_loss_forward(head_class.forward, inkling2_loop_modeling.Inkling2LoopCausalLMOutputWithPast),
    )
