# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @KrxGu
- Branch of the public fork that holds the final code: submit/final (pushed Dec 14, 2026, under the organizers' allowance; all code was committed before the cutoff, last code commit cd825856)

## What changed and why

Inkling-2-Mini's LoRA SFT step ran most of each layer as eager PyTorch ops and its attention on torch flex_attention. This branch runs them on Triton kernels and stops recomputing what fits in memory.

- **Attention** runs on Triton (`halo/kernels/relative_attention.py`). On Blackwell, `relative_attention_v2.py` adds TMA descriptors, 128-row tiles and warp specialization for the forward, key/value gradient and query gradient.
- **Layers:** the message gate, norms, casts, convolutions, residual sums, attention-residual read, softcapped SwiGLU and L2 clip each run as one kernel per direction (`halo/kernels/inkling2_*.py`, `softcapped_swiglu.py`, `short_conv.py`, `l2_clip.py`, `unweighted_rms_norm.py`).
- **MoE:** the router runs on the tensor cores (`router_tc.py`). The expert sort and permute are one kernel (`moe_glue_fused.py`). The expert GEMMs run on QuACK's grouped GEMM on B200/B300 (`grouped_mm_quack.py`).
- **LoRA's backward** adds the adapter term in the base GEMM's epilogue (`halo/models/peft_adapters.py`).
- **Head:** the softcap and cross-entropy are fused (`head_softcap.py`, `fused_ce_head.py`), over a vocabulary padded to a multiple of 64 (`padded_head.py`).
- **Step:** on one GPU, a layer whose saved activations fit in the measured free memory skips its recompute (`halo/models/skip_recompute.py`). Kept attention outputs replace the recompute's attention forward. Layers can run as CUDA graphs (`layer_cuda_graphs.py`). A step that runs out of memory is redone fully checkpointed.

Everything is on by default. Each piece has a switch to turn it off, listed in `agent-docs/reference/configuration-reference.md`, and falls back to the old path where unsupported.

**Not bit-equal to the base.** The new kernels change the order of floating-point sums, at the same precision: bf16 values, fp32 accumulation and no quantization. `notes` in the manifest lists which pieces are tolerance-tested and which are bit-equal to their switch-off path. It also lists which choices depend on the card's memory and timing. The kit's loss checks passed at every point.

**A second optimization, in another category (CPU):** raw-text parquet bakes decode and tokenize in a prebuilt Rust extension with gigatoken. That code is in `halo/data/pipeline/fused_text.py` and `native/fused_tokenize`. Its ids are checked exact against HF, with an HF fallback. The numbers are in Result.

## Result

**Main row:** inkling2-mini-sft-lora-1gpu on one B300, base db5cca3f2 against commit b183d313, measured in one job.

- 3 interleaved repeats per side after one discarded warm-up launch each, at all 12 points (1k to 32k tokens, batch 1 and the largest batch that fits).
- Geometric mean 3,523.6 to 15,848.8 tokens/s/GPU: **4.498x**.
- Per point, 3.663x (2k x1) to 5.917x (1k x32).
- Every check passed on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean.
- `result.json`: `competition/artifacts/sft-step-time/result.json`.
- Peak memory at batch 1 rises because activations are kept, for example 16k x1 from 119.1 to 211.9 GiB.

**Second optimization:** 16 pinned CPUs on a Google Cloud n4-standard-32, 5 repeats per side, digests equal to the base's.

- Tokenization row inkling2-small-tokenization-cpu16: 4,071,262.0 to 56,308,882.5 text-tokens/s (13.831x). Its `result.json` is `competition/artifacts/text-tokenize-batch/result-tokenization.json`.
- Data-processing row inkling2-small-data-processing-cpu16: 3,441.9 to 36,710.7 rows/s (10.666x).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

The command runs on one B300 in the Halo 1.3.0 image.

To measure the whole row against the base:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
```

Then run `compare.py report <dir>`.

The CPU rows: `compare.py measure inkling2-small-tokenization-cpu16`. Rebuilding the native extension: `bash native/build.sh` in the image.

## What it builds on

- **QuACK** 0.6.4 (Apache-2.0) for the grouped expert GEMM, with **NVIDIA CUTLASS DSL** 4.6.2 as its backend.
- **Triton** (MIT) for every kernel, including its TMA descriptors and warp specialization.
- **FlashAttention**'s tiled online-softmax algorithm (BSD-3-Clause). No code is copied.
- **gigatoken** 0.9.0 (MIT) for exact-id encoding.
- **Rust crates** pinned in `native/fused_tokenize/Cargo.lock`.

All of these except the crates come from the Halo 1.3.0 image. The kernels, the dispatch and fallbacks, the recompute planner and the measurements are ours.

## Limits

- **Step time:** measured only on this row on a B300. The skipped recompute, kept attention and layer graphs act only on one process. The v2 attention and QuACK need sm_100 or sm_103, bf16 and head dim 128, with v1 Triton kernels and torch's grouped GEMM elsewhere. Batch-1 memory rises up to about 1.8x. Not tested on other GPUs or other Inkling-2 sizes.
- **Tokenization:** text mode only, and the fused path only on the shapes it can prove id-exact. Otherwise the batched map runs.
- **Trajectories:** not attached.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KrxGu, 2026-12-02
- Rules read and accepted by: @Prabal-Singh, 2026-12-02
