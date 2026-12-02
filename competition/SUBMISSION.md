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

PROVISIONAL: these are from a first 3-repeat run on Modal (16 pinned CPUs, base 6fe2d75d in the same job), not the submission-grade 5-repeat run. The numbers must be replaced by the `compare.py report` block, and the manifest holds the same values.

- Tokenization row: 3.37M to 5.17M tokens/s, 1.533x, noise margin 10.9%, checks ok.
- Data-processing row (not the submitted category): 3,091 to 4,633 rows/s, 1.499x, checks ok.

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
