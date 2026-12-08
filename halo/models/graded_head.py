"""The output head's loss over the supervised positions only (``HALO_GRADED_HEAD``) and in row chunks that each give
their hidden-state gradient at once (``HALO_HEAD_CHUNK_ROWS``), so the ``[tokens, vocabulary]`` planes of an unlabelled
position, or of the whole batch, never exist. Same loss and gradient as the full head: an unsupervised row adds 0."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX


def _correct_count(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return _correct_predictions(logits.argmax(dim=-1), targets)


def _correct_predictions(predicted: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return ((predicted == targets) & (targets != LABEL_IGNORE_INDEX)).sum().float()


class _ChunkedHeadLoss(torch.autograd.Function):
    """Scores ``hidden`` ``chunk_rows`` rows at a time. Each chunk's head, cross-entropy and backward run in the forward,
    which keeps that chunk's hidden-state gradient and drops its planes; the Function's backward scales the kept
    gradient by the incoming one. For a head whose weights take no gradient. ``score_chunk``, if given, scores a
    chunk as ``(loss, grad_hidden, argmax)`` without autograd (``None`` hands it to ``project``)."""

    @staticmethod
    def forward(ctx, hidden, targets, denominator, project, chunk_rows, score_chunk=None):
        loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
        correct = torch.zeros((), dtype=torch.float32, device=hidden.device)
        grad_hidden = torch.empty_like(hidden)
        with torch.enable_grad():
            for start in range(0, hidden.shape[0], chunk_rows):
                rows = slice(start, start + chunk_rows)
                fused = None if score_chunk is None else score_chunk(hidden[rows].detach(), targets[rows], denominator)
                if fused is not None:
                    chunk_loss, grad_hidden[rows], predicted = fused
                    loss += chunk_loss
                    correct += _correct_predictions(predicted, targets[rows])
                    continue
                part = hidden[rows].detach().requires_grad_()
                logits = project(part)
                chunk_loss = F.cross_entropy(logits, targets[rows], ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
                chunk_loss = chunk_loss / denominator
                (grad_hidden[rows],) = torch.autograd.grad(chunk_loss, part)
                loss += chunk_loss.detach()
                correct += _correct_count(logits.detach(), targets[rows])
        ctx.save_for_backward(grad_hidden)
        ctx.mark_non_differentiable(correct)
        return loss, correct

    @staticmethod
    def backward(ctx, grad_loss, _grad_correct):
        (grad_hidden,) = ctx.saved_tensors
        return grad_hidden * grad_loss, None, None, None, None, None


def head_loss(
    project: Callable[[torch.Tensor], torch.Tensor],
    hidden: torch.Tensor,
    targets: torch.Tensor,
    denominator: torch.Tensor | float,
    *,
    graded_only: bool,
    chunk_rows: int,
    score_chunk: Callable | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(sum of the rows' cross-entropy / denominator, count of rows whose argmax is the target)`` for ``hidden``
    ``[N, H]`` against ``targets`` ``[N]``, ``project`` mapping rows to fp32 logits. ``graded_only`` scores the rows with
    a target alone, which reads the targets on the host (one sync); ``chunk_rows > 0`` scores in chunks of that many
    rows through :class:`_ChunkedHeadLoss`, which needs a head with no trainable weight (``score_chunk``, a fused
    scorer of a chunk, may replace ``project`` there)."""
    if graded_only:
        graded = torch.nonzero(targets != LABEL_IGNORE_INDEX).squeeze(-1)
        if graded.numel() == 0:
            return (hidden * 0).sum().float(), torch.zeros((), dtype=torch.float32, device=hidden.device)
        hidden, targets = hidden.index_select(0, graded), targets.index_select(0, graded)
    if chunk_rows > 0:
        return _ChunkedHeadLoss.apply(hidden, targets, denominator, project, chunk_rows, score_chunk)
    logits = project(hidden)
    loss = F.cross_entropy(logits, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / denominator
    return loss, _correct_count(logits.detach(), targets)
