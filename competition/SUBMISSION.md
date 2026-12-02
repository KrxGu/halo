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

Text-mode tokenization is a batched map: one call per batch through the fast tokenizer's Rust `encode_batch_fast`, or, behind an exact-id probe, through gigatoken (`resolve_text_ids_encoder` in `halo/model_loading/tokenizer_backend.py`). The probe compares ids with the HF tokenizer on test texts and falls back to HF on any mismatch or error. Empty documents are dropped inside the same map (`build_text_batch_processor`, `halo/data/pipeline/text_rows.py`), so there is no second filter pass.

Two changes cut the fixed costs around the map. Under the fork start method, `_PickledOnceCallable` (`halo/data/pipeline/coordinated_map.py`) registers the callable before the pool forks and tasks carry its sha256 digest, so no worker unpickles an 11 MB tokenizer or rebuilds the gigatoken encoder; other start methods send the bytes as before. The text batch is returned as Arrow `list<int64>` columns built from one flat values array and offsets, so the writer casts no Python lists. Tests: `tests/cpu/data/test_text_batch_tokenization.py`, `tests/cpu/data/test_fork_inherited_map_callable.py`.

## Result

Both reference rows (CPU only, 16 pinned CPUs, Modal), base db5cca3f2 vs this branch (bc697720) in one job each, 5 interleaved repeats per side, 1 warm-up launch each, checks ok on every repeat (inputs, batch_digests, cold_launches, whole_launch):

- Tokenization (submitted category): 3,323,020.7 to 11,951,298.2 text-tokens/s, 3.597x, noise margin 21.24%.
- Data-processing row (not the submitted category): 2,527.4 to 6,837.6 rows/s, 2.705x, noise margin 14.06%. Held in `notes` and `artifacts`.

Logs and `result.json` are under `competition/artifacts/text-tokenize-batch/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16 --root /tmp/halo-ref
```

CPU only, no GPU. Runs on 16 CPUs. Minutes and hardware: TODO (not yet measured from a clean checkout).

## What it builds on

gigatoken 0.9.0 (MIT, github.com/marcelroed/gigatoken) for the encoding itself. The probe with HF fallback, the batch map, the fork-inherited callable, the Arrow columns and the measurements are ours.

## Limits

Text mode only; chat-formatted rows are unchanged. Needs a fast tokenizer with `encode_batch_fast`, and gigatoken (optional extra) in the image, else it runs on HF. Not measured on a GPU row. Trajectories: TODO (humans).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KrxGu, 2026-12-02
- Rules read and accepted by: @Prabal-Singh, 2026-12-02
