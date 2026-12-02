<!-- Team working notes. Not part of the submission: delete this file before the final commit. -->

# Inkling-2-Mini optimization plan

Dec 2, 2026 · Prabal (with Claude)

Our best GPU idea is a fused kernel for Inkling's expert activation. Today it runs as about 8 separate GPU steps in fp32, and Halo's own notes say long Mini rows run out of memory inside it. Nothing here is measured yet: step one is a profile on one B200 (about $1–2).

| | |
| --- | --- |
| Track | `opt-inkling` |
| Model | `thinkingmachines/Inkling-2-Mini` (in `competition/submission.yaml` and `SUBMISSION.md`) |
| GPU row | `inkling2-mini-sft-lora-1gpu` (category `sft-step-time`), 1 GPU |
| CPU rows | `inkling2-small-data-processing-cpu16`, `inkling2-small-tokenization-cpu16` |
| Branch | `work` in `KrxGu/halo-private`, `base_commit` 6fe2d75d |

**Verified by reading code:** the activation's implementation, that the default expert path calls it, and that Halo has no fused version for this family. **Not verified:** how much step time or memory it costs. That is what the first experiment answers.

## GPU idea 1: fused softcapped SwiGLU for the experts

Add Inkling's expert activation as a new mode of Halo's existing fused GLU kernel, and latch it in Inkling's EP layer. The change is small and follows the pattern four other families already use.

**What runs today.** Upstream `Inkling2LoopSoftcappedSwiGLU.forward` (transformers 5.24.1, `models/inkling2_loop/modeling_inkling2_loop.py:760-771`; Small's `Inkling2SoftcappedSwiGLU` is the same):

```python
gate, up = gate.float(), up.float()
out = softcap(gate, 4) * sigmoid(gate) * softcap(up, 25)   # softcap(x, c) = tanh(x / c) * c
return out.to(input_dtype)
```

That is about 10 elementwise kernels per expert call, each reading and writing a `[routed tokens, intermediate]` tensor, with fp32 copies kept for the backward. Mini makes 48 layer calls per forward (layers 6–17 loop 3 times), and gradient checkpointing runs each forward twice.

**Where it is wired.**

- One-GPU runs still build Halo's grouped-GEMM EP layer (`use_grouped_gemm` defaults true; `agent-docs/parallelism/expert-parallelism.md:217, 634`), so the Mini row goes through it.
- `halo/distributed/expert_parallel/families/inkling2.py:44` latches the eager module: `self._fused_glu_mul = experts.act_fn.forward`.
- `halo/kernels/fused_glu.py` already fuses SiLU, tanh-GELU and the clamped SwiGLU family (DeepSeek-V4, GLM-5 Next, Step-3.7, gpt-oss) as one Triton forward/backward pair. It reads `[gate | up]` in place with no copies. Step-3.7 latches it the same way (`families/step3p7.py:35`).
- Halo's Liger spec for Inkling 2 covers only the RMSNorm (`halo/model_loading/liger/family_specs.py:280-296`).

**Why it should pay.** Halo's notes on Mini (`agent-docs/models/inkling2.md`, Inkling-2-Mini) say a row costs about 4.4 GiB per 1,000 tokens past the 49 GiB of weights, and both out-of-memory runs "failed inside the expert GLU". So the gain is twofold:

- **Memory:** fewer saved fp32 intermediates, so longer rows and bigger batches fit. That moves the "largest batch that fits" points.
- **Time:** about 10 launches and their memory traffic collapse into 1 forward and 1 backward kernel.

The size of either gain is unknown until the profile below.

**Plan.**

1. In `fused_glu.py`, add a `_SOFTCAPPED_SILU` mode: `GluCombine.softcapped_silu(gate_cap, up_cap)`, a forward computed in fp32 and written in the input dtype, and an analytic backward:
   - d/dg of softcap(g)·σ(g) = (1 − tanh²(g/c₁))·σ(g) + softcap(g)·σ(g)(1 − σ(g))
   - d/du of softcap(u) = 1 − tanh²(u/c₂)
2. Add the eager reference and a behavioural check of `act_fn` against it (as `_computes_exactly` does), so the kernel is used only when it matches. Read the caps from the config (`mlp_gate_softcap` 4, `mlp_up_softcap` 25).
3. In `families/inkling2.py` `_adopt_expert_compute`, latch the combine when it matches, else keep the eager forward. This covers both Small and Mini, since Mini's EP layer subclasses Small's.
4. Tests, following the existing GLU tests: a GPU test of the forward and both input gradients against the eager module, in bf16, across the saturating tails; a CPU test of the eager fallback.

**Risk to "training must not change".** The SFT checks are a step-1 loss, a per-step loss band and a mean-loss band, not bitwise (`scripts/benchmarks/reference/judging.py`). A Triton tanh or sigmoid can differ from torch's by an ulp, so losses may move at the 1e-6 level, which is well inside the band. Check that Halo's existing tanh-GELU mode makes the same trade.

**How to measure.** `compare.py run inkling2-mini-sft-lora-1gpu --base <base_commit> --points <one>` on one B200, then the full row at `--repeats 5`. Memory peaks come from the same run (`enable_efficiency_metrics: true`).

## First GPU experiment: profile before building

Run the Mini row once on one B200 with the torch profiler on, at 1k and 4k tokens, batch 1. It costs about $1–2 and decides whether idea 1 is worth building.

It answers three questions:

1. What share of a step goes to the expert activation's kernels (`tanh`, `sigmoid`, `mul`, `to`) against the grouped GEMMs, attention and the rest?
2. How much memory do the saved fp32 activation tensors hold at the peak?
3. Is anything else bigger? A host sync, the attention-residual matmuls, the per-pass message reads, or the optimizer step.

How:

- Modal B200 with the image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, launched as in `human-docs/modal.md`.
- `enable_torch_profiler: true` gives a per-rank trace; `halo run trace-report` turns it into a TraceLens workbook (`agent-docs/reference/debugging.md`).
- Use the row's own config (`scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml`) with a few steps, so the numbers match what the kit times.

Decision rule: if the activation is a few percent of the step or less, and its tensors are not near the memory peak, drop idea 1 and look at what the profile shows instead.

Open question: the `--points` single-point A/B is about 6 launches plus 2 warm-ups. At about 2 minutes a launch (113–118 s on B300, per `rows.yaml`), that is roughly $2–3 on B200, assuming about $6.25/h, which is not verified.

## Other GPU leads (unverified)

Check each against the profile; none has been read deeply yet.

| Lead | Where | Why it might pay | Confidence |
| --- | --- | --- | --- |
| Head logits plane | Mini's head softcaps the logits at 30 and cuts 201,024 padded columns to 200,058 (`agent-docs/models/inkling2.md`, Architecture) | If the multimodal wrapper turns off the fused head loss, as it does for Gemma 4, a `[tokens, ~200k]` logits tensor materializes. That is about 3 GiB in bf16 at 8k tokens, more in fp32. A chunked head would cut memory at long rows | Low until checked |
| Attention-residual calls in backward | `halo/models/families/inkling2.py`; the docs say every decoder layer's backward runs two of these calls "one at a time" | Batching the two calls could save launches on 48 layer calls | Low |
| Message reads in looped layers | `_message_attention_residual_forward` in the same file: 4 messages per looped layer, fp32 gate projections | Runs on 36 of the 48 layer calls | Low |

Already handled, so not leads: the relative-logits attention (a compiled FlexAttention kernel), the frozen-bank dequantization (a fused Triton kernel), and `gradient_checkpointing_plan: auto` (refused for Mini).

## CPU rows: faster tokenizing

Tokenize a batch of documents in one direct call to the Rust tokenizer, instead of one wrapper call per document. On Inkling's tokenizer this produced identical token IDs and was 27% faster on a Mac, single process.

**The rows.** `inkling2-small-tokenization-cpu16` and `inkling2-small-data-processing-cpu16` (`rows.yaml:1558` and nearby):

- The workload is the first 100,000 rows of one FineWeb-Edu parquet, raw text, packed with bfd at 4,096 tokens, on 16 pinned CPUs. No GPU.
- Tokenization times `tokenize_dataset` (tokens/s). Data-processing times the whole preparation (input rows/s).
- A full run is about 5–6 minutes.
- The checks compare token digests bit for bit, so the ids must not change.

**What runs today.** `halo/data/pipeline/text_rows.py:171` calls `tokenizer(text, add_special_tokens=False, truncation=False)` once per row, inside a non-batched `datasets.map`. Each call builds Python `Encoding` and `BatchEncoding` objects.

**Measured** (Mac, 1 process, 4,000 FineWeb-Edu docs, 4.4M tokens, best of 3; `thinkingmachines/Inkling-2-Small` tokenizer at the row's revision, not gated):

| Call | Time | Same ids as today |
| --- | --- | --- |
| `tokenizer(text)` per row (today) | 3.02 s | — |
| `backend_tokenizer.encode` per row | 2.77 s | yes |
| `backend_tokenizer.encode_batch_fast`, 1,000 per call | 2.20 s | yes |

The backend has no truncation or padding set, so the direct call needs no extra state. An earlier test on Qwen3's tokenizer showed a similar gain (-29% through `datasets.map`).

**Second idea (same change).** A whole second 16-worker `filter` pass exists only to drop empty texts (`halo/data/preprocessed/tokenization.py:234-252`). Folding it into the tokenize map saves an estimated 3–8%.

**Caveats.**

- The batch call needs a batched map, so the change sits in the row processor and its map call. Keep the typed rejection row for empty text and the "all rows dropped" error.
- The real 16-worker stage takes 17–24 s, versus a few seconds of pure tokenizing. Part of the time is pool and Arrow overhead, which the first Linux run's `stage_seconds` will show.
- The rows need Linux, the Halo image and at least 16 CPUs. That means a Modal CPU container or Aquila, if it has 16 cores.
- It is unclear which hardware a CPU-only result is ranked under (ask the organizers).

## Who does what, and how we work

Krish builds the GPU side, starting with the profile. Prabal (with Claude) builds the CPU rows.

- [ ] Krish: run the profile on one B200 and share the trace summary
- [ ] Krish: if the profile supports it, build idea 1 on a branch off `work`
- [ ] Prabal: tokenizer change and empty-row fold for the CPU rows, measured on Linux
- [ ] Either: ask the organizers the three questions below

**Rules that bite** (`AGENTS.md`):

- Work only in `KrxGu/halo-private`, on `work` or a branch made from it. Never branch from `main`, and never push to the public fork until the final submission.
- Push often. The halo-competition app copies pushed branches about every 30 minutes, and that record shows who had an idea first. Unpushed work is not recorded.
- Never edit the kit: `scripts/benchmarks/reference/`, `rows.yaml`, a row's config or its data. `compare.py report` prints no result block if one changed.
- Measure base and change in the same job, at least 3 repeats (5 for gains under 5%). Report every point, slowdowns included. Never write a number we did not measure.
- No secrets in git: keys go in `.env`, which is never committed.

**Questions for the organizers** (Discord or halo@whitecircle.ai):

1. In `opt-inkling`, are Mini and Small results ranked separately or together?
2. How is a CPU-only row (data-processing, tokenization) ranked, given results are compared per GPU type?
3. For `sft-step-time` on Mini, many points do not fit one GPU today. Is a point that fits neither side acceptable, and does a point the change newly fits count in its favour?
