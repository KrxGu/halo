# Native text tokenization

A raw-text bake of a local parquet file (`prepare_dataset.py`, text mode) decodes the text column and encodes it on Rust threads instead of calling the tokenizer once per document. On the Inkling-2-Small tokenization reference row (16 pinned CPUs) this took 4.07 million to 56.3 million text-tokens/s. The batch map, the fork-inherited map callable and the in-memory packing run for every input, and `HALO_FUSED_TEXT=0` skips only the fused route.

The extension is `halo/_native/fused_tokenize.so`, committed prebuilt for x86_64 Linux in the Halo image. Its source is `native/fused_tokenize/`, and `halo/_native/BUILD` records the rustc version, the source commit and the library's sha256. It decodes the column while the gigatoken encoder builds, encodes it from one buffer, and assembles the truncated ids with their EOS. `input_ids` are int32 when every id fits, else int64, and `attention_mask` is int64. Packing with `bfd` also runs in it when one process holds the whole table.

## Rebuild

Run `bash native/build.sh` in the Halo image. It installs a minimal Rust toolchain, fetches the gigatoken 0.9.0 sdist and checks its sha256, builds with `--locked`, strips the library and rewrites `halo/_native/BUILD`. Commit both files.

## When it falls back

Each step is checked for exact ids. When one fails, the ordinary load and batch map run with the same ids and the log says why. The fused route is not used when:

- the extension is missing or does not load (a warning is logged; the Python path is several times slower)
- `HALO_FUSED_TEXT=0`, `WORLD_SIZE` is above 1, or the config sets a test split
- the input is not a local parquet file, the mode is not text or `tokenizer_backend` is not `hf`
- the text column is not a plain string column, its codec is not snappy, zstd or uncompressed, or its pages are data page v2 or an unsupported encoding
- a document holds a NUL byte
- gigatoken is missing, or its ids differ from the Hugging Face tokenizer's on the probe texts, or the loaded tokenizer is not the `tokenizer.json` the encoder was built from
