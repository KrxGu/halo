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
(cd native/fused_tokenize && cargo build --release --locked)
cp "$CARGO_TARGET_DIR/release/libfused_tokenize.so" halo/_native/fused_tokenize.so
{
  echo "rustc    $(rustc --version)"
  echo "source   $(git rev-parse HEAD)$(git diff --quiet HEAD -- native/fused_tokenize || echo " plus uncommitted edits")"
  echo "sha256   $(sha256sum halo/_native/fused_tokenize.so)"
} | tee halo/_native/BUILD
