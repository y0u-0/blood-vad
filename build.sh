#!/bin/sh
# Builds build/vad.wasm, and on macOS and Linux the native library with its header build/vad.h.
#
# Needs Blood 0.0.24, and for WebAssembly a clang with the wasm32 target and wasm-ld, from LLVM or the WASI SDK.
# Set BLOOD, BLOOD_WASM_CC and BLOOD_WASM_LD if they are not on PATH. NATIVE_TARGET cross-compiles the library.
set -eu
cd "$(dirname "$0")"
blood="${BLOOD:-blood}"
version=$("$blood" --version | cut -d' ' -f2)
[ "$version" = 0.0.24 ] || { echo "Expected Blood 0.0.24, got ${version:-none}. Set BLOOD to its path." >&2; exit 1; }
mkdir -p build
"$blood" check --all-errors
BLOOD_CC="${BLOOD_WASM_CC:-clang}" BLOOD_WASM_LD="${BLOOD_WASM_LD:-wasm-ld}" \
  "$blood" build vad.run --target wasm32-unknown-unknown --emit cdylib -o build/vad.wasm
case "${NATIVE_TARGET:-$(uname -s)}" in Darwin | *macos* | *apple*) library=libvad.dylib ;; *) library=libvad.so ;; esac
"$blood" build vad.run_parallel ${NATIVE_TARGET:+--target "$NATIVE_TARGET"} --emit cdylib --emit-header build/vad.h -o "build/$library"
