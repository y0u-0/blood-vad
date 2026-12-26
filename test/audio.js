/** Reads a mono 16-bit WAV file as `{ rate, samples }`, with samples in [-1, 1). */
export function readWav(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (at) => String.fromCharCode(...bytes.subarray(at, at + 4));
  let rate = 0;
  for (let at = 12, size; at + 8 <= bytes.length; at += 8 + size + (size % 2)) {
    size = view.getUint32(at + 4, true);
    if (tag(at) === "fmt ") {
      rate = view.getUint32(at + 12, true);
      const isSupported = view.getUint16(at + 8, true) === 1 && view.getUint16(at + 10, true) === 1 && view.getUint16(at + 22, true) === 16 && [8000, 16000].includes(rate);
      if (!isSupported) throw new Error("Expected mono 16-bit PCM at 8 or 16 kHz.");
    } else if (tag(at) === "data") {
      const samples = Float32Array.from({ length: size >> 1 }, (_, i) => view.getInt16(at + 8 + i * 2, true) / 32768);
      return { rate, samples };
    }
  }
  throw new Error("No audio data found.");
}
/** Signals that push the model to its edges, made from one recording. */
export function hardSignals(speech) {
  let seed = 7;
  const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296) * 2 - 1;
  const make = (f) => Float32Array.from(speech, (x, i) => f(x, i));
  return {
    "speech + noise": make((x) => 0.7 * x + 0.1 * random()), "quiet speech": make((x) => x * 0.01),
    "clipped speech": make((x) => Math.max(-1, Math.min(1, x * 20))), "noise": make(random), "silence": make(() => 0),
    "tone": make((_, i) => 0.5 * Math.sin(i * 0.17)), "full-scale clicks": make((_, i) => (i % 4001 === 0 ? 1 : i % 5003 === 0 ? -1 : 0)),
  };
}
