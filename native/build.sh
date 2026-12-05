#!/usr/bin/env bash
# Rebuilds the committed prebuilt extension halo/_native/fused_tokenize.so. Run it in the public Halo image
# (public.ecr.aws/whitecircle/halo:blackwell-1.3.0), which has no Rust: a minimal toolchain is installed into
# $HALO_RUST_HOME on first use. Generic x86_64 (no target-cpu), crates from crates.io at the versions in Cargo.lock,
# stripped. Writes halo/_native/BUILD (rustc, source commit, sha256); commit both files.
set -euo pipefail
cd "$(dirname "$0")/.."
RH=${HALO_RUST_HOME:-/var/tmp/halo-rust}
export CARGO_HOME=${CARGO_HOME:-$RH/cargo} RUSTUP_HOME=${RUSTUP_HOME:-$RH/rustup} PATH=$CARGO_HOME/bin:$PATH
command -v cargo >/dev/null || curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$PWD/native/target} PYO3_PYTHON=$(command -v python3)
# The extension links gigatoken's Rust crate (nightly Rust): the sdist, checked against its published sha256, is unpacked
# beside it (git-ignored) and compiled in. Cargo.lock starts from the one inside that sdist, so every crate has the
# version of the published wheel (the ICU crate's Unicode tables decide how gigatoken splits text).
GT=native/gigatoken GT_SHA=5053ab0f5dcb03430d41951c120bf6a96531048741ff611f3e265ac4ac1aa52f
if [ ! -f $GT/Cargo.toml ]; then
  curl -fsSL https://files.pythonhosted.org/packages/64/f6/ba85ab3fb76d27b8e9babf0244617ca3d4de331d5c0eabe413f1e297d278/gigatoken-0.9.0.tar.gz -o "$GT.tgz"
  echo "$GT_SHA  $GT.tgz" | sha256sum -c - && mkdir -p $GT && tar xzf "$GT.tgz" --strip-components=1 -C $GT
  sed -i '1i cargo-features = ["profile-rustflags"]' $GT/Cargo.toml  # its profiling profile needs the unstable feature
  sed -i 's/^icu = { version = "2.2"/icu = { version = "~2.0"/' $GT/Cargo.toml  # Unicode 16 data, the version of the regex engine of tokenizers
  # Hugging Face's NFC is the unicode-normalization-alignments crate, whose tables are Unicode 9.0: it neither reorders nor
  # composes the marks added since (U+0C3C, U+0D3B and the like). gigatoken's ICU NFC does, and ids differ on those texts.
  sed -i '/^icu = {/i unicode-normalization-alignments = "=0.1.12"' $GT/Cargo.toml
  sed -i '/let nfc = icu::normalizer::ComposingNormalizer::new_nfc();/,/\.expect("writing to a String cannot fail");/c\
    use unicode_normalization_alignments::UnicodeNormalization;\
    buf.clear();\
    buf.extend(s.nfc().map(|c| c.0));\
    if buf.as_bytes() == seg {\
        return seg;\
    }' $GT/src/bpe/tiktoken.rs
  # The merge list of a ByteLevel BPE is turned into token-id triples one merge at a time (two decodes, a concatenation and three
  # lookups each, about 0.15 s for 200k merges): the same filter-and-map on rayon, collected in the same order (the lookups only
  # read the vocabulary built before them), so the merge table and every id are the same.
  sed -i '/let mut entries: Vec<(TokenId, TokenId, TokenId)> = Vec::with_capacity(tj.model.merges.len());/,/^    }$/c\
    let entries: Vec<(TokenId, TokenId, TokenId)> = {\
        use rayon::prelude::*;\
        tj.model.merges\
            .par_iter()\
            .filter_map(|[str_a, str_b]| {\
                let bytes_a = unicode_to_bytes(str_a, \&u2b);\
                let bytes_b = unicode_to_bytes(str_b, \&u2b);\
                let id_a = *vocab_inv.get(bytes_a.as_slice())?;\
                let id_b = *vocab_inv.get(bytes_b.as_slice())?;\
                let mut merged_bytes = bytes_a;\
                merged_bytes.extend_from_slice(\&bytes_b);\
                let id_merged = *vocab_inv.get(merged_bytes.as_slice())?;\
                Some((id_a, id_b, id_merged))\
            })\
            .collect()\
    };' $GT/src/load_tokenizer/hf.rs
  sed -i 's/^#\[pymodule\]$//' $GT/src/lib.rs  # no Python module of its own: the linker then drops its bindings
  find $GT/src -name '*.rs' | xargs sed -i 's/pub(crate) \(mod\|fn\|enum\|struct\)/pub \1/'  # the batch encode its Python bindings call
fi
rustup toolchain install nightly-2026-12-04 --profile minimal --no-self-update
export RUSTUP_TOOLCHAIN=nightly-2026-12-04
(cd native/fused_tokenize && cargo build --release ${HALO_CARGO_FLAGS---locked})
cp "$CARGO_TARGET_DIR/release/libfused_tokenize.so" halo/_native/fused_tokenize.so
{
  echo "rustc    $(rustc --version)"
  echo "source   $(git rev-parse HEAD)$(git diff --quiet HEAD -- native/fused_tokenize || echo " plus uncommitted edits")"
  echo "sha256   $(sha256sum halo/_native/fused_tokenize.so)"
} | tee halo/_native/BUILD
