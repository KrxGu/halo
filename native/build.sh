#!/usr/bin/env bash
# Build every Rust crate under native/*/ and copy its cdylib to halo/_native/<crate>.so.
# Never fails the caller: on any problem it warns and exits 0 so Python fallbacks run.
cd "$(dirname "$0")/.." || exit 0
RH=${HALO_RUST_HOME:-/var/tmp/halo-rust}   # not $HOME: the kit launches with an empty HOME
build() {
  set -e
  if [ -x "$RH/cargo/bin/cargo" ]; then export CARGO_HOME=$RH/cargo RUSTUP_HOME=$RH/rustup PATH=$RH/cargo/bin:$PATH; fi
  if ! command -v cargo >/dev/null 2>&1; then
    echo "native: installing minimal Rust toolchain into $RH"
    export CARGO_HOME=$RH/cargo RUSTUP_HOME=$RH/rustup
    mkdir -p "$RH"
    curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable --no-modify-path >&2
    export PATH=$CARGO_HOME/bin:$PATH
  fi
  export CARGO_TARGET_DIR=$PWD/native/target PYO3_PYTHON=${PYO3_PYTHON:-$(command -v python || command -v python3)}
  for d in native/*/; do
    [ -f "$d/Cargo.toml" ] || continue
    n=$(basename "$d")
    ( cd "$d" && cargo build --release --quiet $([ -d vendor ] && echo --offline) )
    lib=$(ls "$CARGO_TARGET_DIR"/release/lib"${n//-/_}".so "$CARGO_TARGET_DIR"/release/lib"${n//-/_}".dylib 2>/dev/null | head -1)
    [ -n "$lib" ] || { echo "native: no cdylib for $n" >&2; continue; }
    mkdir -p halo/_native
    cmp -s "$lib" "halo/_native/$n.so" || cp "$lib" "halo/_native/$n.so"
  done
}
( build ) || echo "native: WARNING build failed, using Python fallbacks" >&2
exit 0
