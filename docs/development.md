# Build and test

You need Blood 0.0.24, Node 20 or newer, [uv](https://docs.astral.sh/uv/), and LLVM's `clang` and `wasm-ld`. On macOS,
run `brew install llvm lld`, then set `BLOOD_WASM_CC` and `BLOOD_WASM_LD` to the paths of the two programs.

1. Get Silero's models:

   ```sh
   git clone https://github.com/snakers4/silero-vad vendor/silero-vad
   git -C vendor/silero-vad checkout 446da2a
   ```

2. Convert the models and build:

   ```sh
   uv run --no-project --with onnx python -I convert.py vendor/silero-vad/src/silero_vad/data/silero_vad.onnx build
   sh build.sh
   ```

3. Run the tests:

   ```sh
   npm ci
   npm test
   ```

## Compare with ONNX Runtime

Each command checks the results against Silero's models. With `--time`, it also measures the speed.

| Where | Command |
|---|---|
| Node | `npm run compare -- --time` |
| Chrome | `node bench/browser/run.mjs chrome --time` |
| Safari's engine | `swiftc -O bench/browser/webkit.swift -o build/webkit`, then `node bench/browser/run.mjs webkit --time` |
| Native | `uv run --no-project --python 3.13 --with onnxruntime --with numpy python -I bench/native.py vendor/silero-vad --time` |

To check your own recordings, add `--audio` and a folder of mono 16-bit WAV files at 8 kHz or 16 kHz.

The charts in the README come from `scripts/charts.mjs`. The Linux numbers are from the timings that CI prints on GitHub's
servers. To redraw the charts after you change a number, run `node scripts/charts.mjs`.
