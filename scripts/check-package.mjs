// Runs before `npm pack` and `npm publish`: build/ is not in Git, so a clean checkout would pack without it.
import { readFileSync } from "node:fs";
import { Vad } from "../js/index.js";
const read = (name) => readFileSync(new URL(`../build/${name}`, import.meta.url));
try {
  const module = await WebAssembly.compile(read("vad.wasm"));
  if (WebAssembly.Module.imports(module).length) throw new Error("vad.wasm has imports.");
  for (const rate of [16000, 8000]) {
    const vad = await Vad.load(module, read(`vad-${rate / 1000}k.f32`));
    if (vad.sampleRate !== rate) throw new Error(`vad-${rate / 1000}k.f32 is a ${vad.sampleRate} Hz model.`);
  }
} catch (error) {
  console.error(`Not ready to pack: ${error.message}\nRun convert.py and build.sh first.`);
  process.exit(1);
}
