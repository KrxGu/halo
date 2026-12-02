# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): inkling2-small-tokenization-cpu16 (Inkling-2-Mini shares Small's tokenizer)
- Best-use tracks: none
- Team lead: TODO (humans)
- Branch of the public fork that holds the final code: TODO (humans; private branch is submit/text-tokenize-batch)

## What changed and why

Text-mode tokenization is now a batched map through the fast tokenizer's Rust `encode_batch_fast`, instead of one Python tokenizer call per document. `resolve_text_ids_encoder` (`halo/model_loading/tokenizer_backend.py`) picks the encoder, `build_text_batch_processor` (`halo/data/pipeline/text_rows.py`) builds the batch map, and `_tokenize_text` (`halo/data/preprocessed/tokenization.py`) uses it. Empty documents are dropped inside the same map, so there is no second filter pass over the dataset. The cost of the Python-to-Rust call per document goes away. A test (`tests/cpu/data/test_text_batch_tokenization.py`) pins the batch output to the per-document encoder.

## Result

Row `inkling2-small-tokenization-cpu16` (CPU only, 16 pinned CPUs, Modal), base 6fe2d75d vs this branch in one job, 5 interleaved repeats per side, 1 warm-up launch each:

- Tokenization: 3,518,508.1 to 5,842,094.4 text-tokens/s, 1.660x, noise margin 6.05%, checks ok (inputs, batch_digests, cold_launches).
- Data-processing row (not the submitted category): 2,828.7 to 3,727.6 rows/s, 1.318x, noise margin 7.05%, checks ok. Held in `notes` and `artifacts`.

Logs and `result.json` are under `competition/artifacts/text-tokenize-batch/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16 --root /tmp/halo-ref
```

CPU only, no GPU. Runs on 16 CPUs. Minutes and hardware: TODO (not yet measured from a clean checkout).

## What it builds on

Nothing.

## Limits

Text mode only; chat-formatted rows are unchanged. Needs a fast tokenizer with `encode_batch_fast`. Not measured on a GPU row. Trajectories: TODO (humans).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KrxGu, 2026-12-02
- Rules read and accepted by: @Prabal-Singh, 2026-12-02
