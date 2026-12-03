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

A raw-text bake of a local parquet file is fused. `halo/data/pipeline/fused_text.py` decodes the text column on Rust threads (`native/fused_tokenize`, committed prebuilt as `halo/_native/fused_tokenize.so`) while the gigatoken encoder is built and probed, encodes the whole column from one buffer, and assembles the truncated ids with their EOS in Rust. It declines, and the ordinary path runs, for any file shape or tokenizer it cannot prove id-exact.

The ordinary path is batched too: whole batches go through gigatoken (`resolve_text_ids_encoder`, `halo/model_loading/tokenizer_backend.py`; a probe compares ids with the HF tokenizer and falls back to HF on any mismatch) or the fast tokenizer's `encode_batch_fast`, and empty documents are dropped in the same map (`build_text_batch_processor`, `halo/data/pipeline/text_rows.py`). Under the fork start method, `_PickledOnceCallable` (`halo/data/pipeline/coordinated_map.py`) hands workers the parent's callable by sha256 digest. Packing runs on threads in memory when the documents fit, with a bitset best-fit-decreasing search that gives TRL's bins. A local data file is decoded in a forked child while the tokenizer loads (`prefetching_data_file`, `halo/data/sources/loading.py`). Tests: `tests/cpu/data/` (`test_fused_text.py`, `test_text_batch_tokenization.py`, `test_fork_inherited_map_callable.py`, `test_prefetch_data_file.py`, `test_pack_dataset_coordinated.py`).

## Result

TODO (humans): the numbers below are from an earlier head and are replaced by the final measurement of the submitted commit.

Both reference rows (CPU only, 16 pinned CPUs, Modal), base db5cca3f2 vs this branch (bc697720) in one job each, 5 interleaved repeats per side, 1 warm-up launch each, checks ok on every repeat (inputs, batch_digests, cold_launches, whole_launch):

- Tokenization (submitted category): 3,323,020.7 to 11,951,298.2 text-tokens/s, 3.597x, noise margin 21.24%.
- Data-processing row (not the submitted category): 2,527.4 to 6,837.6 rows/s, 2.705x, noise margin 14.06%. Held in `notes` and `artifacts`.

Logs and `result.json` are under `competition/artifacts/text-tokenize-batch/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16 --root /tmp/halo-ref
```

CPU only, no GPU. Runs on 16 CPUs. Minutes and hardware: TODO (not yet measured from a clean checkout). The command needs no build: the extension is committed. To rebuild it from `native/fused_tokenize/` after a source change, run `bash native/build.sh` in the Halo image (it installs a minimal Rust toolchain, builds generic x86_64 with `--locked`, strips, and writes `halo/_native/BUILD` with the rustc version, source commit and sha256).

## What it builds on

gigatoken 0.9.0 (MIT, github.com/marcelroed/gigatoken) for the encoding itself. The prebuilt library compiles in these Rust crates from crates.io, at the versions in `native/fused_tokenize/Cargo.lock`: pyo3 and rayon (MIT OR Apache-2.0), numpy (rust-numpy, BSD-2-Clause), snap (BSD-3-Clause), memmap2 (MIT OR Apache-2.0), memchr (Unlicense OR MIT) and their dependencies, each MIT or Apache-2.0 or both (target-lexicon: Apache-2.0 with the LLVM exception). The probe with HF fallback, the fused decode, the batch map, the fork-inherited callable, the in-memory pack and the measurements are ours.

## Limits

Text mode only; chat-formatted rows are unchanged. The fused path needs one process, no test split, a local one-row-group parquet file with a snappy or uncompressed string column, a tokenizer gigatoken encodes exactly, and the prebuilt library (x86_64 Linux, built against the Halo 1.3.0 image's Python); otherwise the batched map runs, on HF when gigatoken is absent or a probe differs. If the library cannot load, a warning is logged and the Python path runs, several times slower. Not measured on a GPU row. Trajectories: TODO (humans).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KrxGu, 2026-12-02
- Rules read and accepted by: @Prabal-Singh, 2026-12-02
