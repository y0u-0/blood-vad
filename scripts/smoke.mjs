// Uses the package installed in the folder given, as someone else's project would.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { readWav } from "../test/audio.js";
const require = createRequire(join(process.argv[2], "package.json"));
const { Vad } = await import(pathToFileURL(require.resolve("blood-vad")));
const asset = (name) => readFileSync(require.resolve(`blood-vad/${name}`));
const test = (name) => readFileSync(new URL(`../test/${name}`, import.meta.url));
for (const { file, rate, segments } of JSON.parse(test("fixtures.json")).recordings) {
  const vad = await Vad.load(asset("vad.wasm"), asset(`vad-${rate / 1000}k.f32`));
  for (const { options, segments: expected } of segments) assert.deepEqual(vad.segments(readWav(test(file)).samples, options), expected);
}
console.log("The installed package finds the expected speech at both sample rates.");
