import { Vad } from "../js/index.js";
import { hardSignals, readWav } from "../test/audio.js";
import { originals } from "./original.mjs";
/** Silero's own PyTorch and ONNX builds differ by up to 0.0001 on ordinary speech. */
const TOLERANCE = 2e-4;
const THRESHOLDS = Array.from({ length: 19 }, (_, i) => (i + 1) / 20);
const median = (v) => { const s = v.toSorted((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const show = (v) => `${median(v).toFixed(1)} us (${Math.min(...v).toFixed(1)}-${Math.max(...v).toFixed(1)})`;

/** Checks Blood against silero's ONNX models and optionally times both. Runs in Node, Bun and browsers. */
export async function suite({ ort, model, build, recordings, log, timed }) {
  const original = await originals(ort, model);
  const module = await WebAssembly.compile(await build("vad.wasm"));
  const vads = { 16000: await Vad.load(module, await build("vad-16k.f32")), 8000: await Vad.load(module, await build("vad-8k.f32")) };
  const total = {}, speech = {};
  for (const [name, bytes] of recordings) {
    const { rate, samples } = readWav(bytes), vad = vads[rate];
    const clean = samples.slice(0, samples.length - (samples.length % vad.chunk));
    if (!clean.length) throw new Error(`${name} is shorter than one chunk.`);
    const own = /^speech-/.test(name);
    if (own) speech[rate] = clean;
    for (const [kind, x] of Object.entries(own ? { clean, ...hardSignals(clean) } : { clean })) {
      const want = await original.live(x, rate);
      vad.reset();
      const got = vad.run(x);
      for (const [who, p] of [["ONNX Runtime", want], ["This port", got]]) {
        if (p.length !== x.length / vad.chunk || !p.every((v) => v >= 0 && v <= 1)) throw new Error(`${who} gave unusable probabilities for ${name}, ${kind}.`);
      }
      const t = (total[`${rate} Hz ${kind === "clean" ? "recordings" : "hard signals"}`] ??= { signals: 0, chunks: 0, worst: 0, flips: 0 });
      t.signals++;
      want.forEach((p, i) => {
        t.chunks++;
        t.worst = Math.max(t.worst, Math.abs(p - got[i]));
        t.flips += THRESHOLDS.filter((limit) => p >= limit !== got[i] >= limit).length;
      });
    }
  }
  for (const rate of [8000, 16000]) if (!speech[rate]) throw new Error(`No ${rate} Hz test recording was found.`);
  let ok = true;
  for (const [name, t] of Object.entries(total)) {
    ok &&= t.worst <= TOLERANCE && t.flips === 0;
    log(`${name}: ${t.signals} signals, ${t.chunks} chunks | worst difference ${t.worst.toExponential(1)} | changed decisions at 19 thresholds: ${t.flips}`);
  }
  log(ok ? "PASS" : "FAIL");
  if (!ok || !timed) return ok;
  for (const rate of [16000, 8000]) {
    const vad = vads[rate], x = speech[rate], chunks = x.length / vad.chunk, t = { ort: [], ortFile: [], live: [], file: [] };
    const time = async (into, repeat, f) => {
      const s = performance.now();
      for (let k = 0; k < repeat; k++) { vad.reset(); await f(); }
      into.push(((performance.now() - s) / repeat / chunks) * 1000);
    };
    for (let r = 0; r < 11; r++) {
      await time(t.ort, 1, () => original.live(x, rate));
      if (rate === 16000) await time(t.ortFile, 1, () => original.file(x));
      await time(t.live, 5, () => { for (let i = 0; i < chunks; i++) vad.run(x.subarray(i * vad.chunk, (i + 1) * vad.chunk)); });
      await time(t.file, 5, () => vad.run(x));
    }
    for (const k in t) t[k] = t[k].slice(2);
    log(`${rate} Hz, one chunk per call: ort ${show(t.ort)} | blood ${show(t.live)} | ${(median(t.ort) / median(t.live)).toFixed(1)}x`);
    if (rate === 16000) log(`${rate} Hz, whole recording: ort ${show(t.ortFile)} | blood ${show(t.file)} | ${(median(t.ortFile) / median(t.file)).toFixed(1)}x`);
  }
  return ok;
}
