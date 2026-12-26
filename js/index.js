import { checkSegmentOptions, segmentsFromProbabilities } from "./segments.js";

export { VadIterator, segmentsFromProbabilities } from "./segments.js";

/** Floats the kernel keeps per stream, as `STREAM` in vad.blood. */
const STREAM = 320;
/** Where convert.py writes the weight layout's version and the sample rate. */
const LAYOUT = 20262;
const LAYOUT_AT = 508;
const RATE_AT = 509;
/** Chunks passed to the kernel at a time, about a minute, so a long recording needs little extra memory. */
const TILE = 2048;
const BAD_SAMPLE = 3;
const NOT_A_MODEL = "Expected vad-16k.f32 or vad-8k.f32 from this version of the package.";

export class Vad {
  #exports;
  #model;
  #modelLength;
  #stream;
  #buffer = 0;
  #capacity = 0;
  #failure = null;

  static async load(wasm, model) {
    const weights = readModel(model);
    const module = wasm instanceof WebAssembly.Module ? wasm : await WebAssembly.compile(wasm);
    return new Vad((await WebAssembly.instantiate(module, {})).exports, weights);
  }

  /** Use `Vad.load`. */
  constructor(exports, weights) {
    this.#exports = exports;
    this.sampleRate = weights[RATE_AT];
    this.chunk = (this.sampleRate * 32) / 1000;
    if (exports.__wasm_call_ctors) this.#call("__wasm_call_ctors");
    this.#modelLength = weights.length;
    this.#model = this.#allocate(weights.length);
    this.#floats(this.#model, weights.length).set(weights);
    this.#stream = this.#allocate(STREAM);
    this.reset();
    if (this.#score(0, 0) !== 0) throw new RangeError(NOT_A_MODEL);
  }

  reset() {
    this.#assertUsable();
    this.#floats(this.#stream, STREAM).fill(0);
  }

  run(samples) {
    requireSamples(samples);
    if (samples.length % this.chunk) throw new RangeError(`Expected a multiple of ${this.chunk} samples, got ${samples.length}.`);
    return this.#scoreAll(samples, 1, samples.length);
  }

  probabilities(audio) {
    requireSamples(audio);
    return this.#fromStart(() => this.#scoreAll(audio, 1, audio.length));
  }

  segments(audio, { sampleRate = this.sampleRate, ...options } = {}) {
    requireSamples(audio);
    checkSegmentOptions(options);
    if (typeof sampleRate !== "number") throw new TypeError(`sampleRate must be a number, got ${typeof sampleRate}.`);
    const step = sampleRate / this.sampleRate;
    const isMultiple = this.sampleRate === 16000 && Number.isSafeInteger(sampleRate) && Number.isInteger(step) && step > 0;
    if (step !== 1 && !isMultiple) {
      throw new RangeError(`This model takes ${this.sampleRate} Hz audio, not ${sampleRate} Hz.`);
    }
    const audioLength = Math.ceil(audio.length / step);
    const probabilities = this.#fromStart(() => this.#scoreAll(audio, step, audioLength));
    return segmentsFromProbabilities(probabilities, { ...options, sampleRate: this.sampleRate, audioLength, step });
  }

  /** Runs `work` on a fresh stream. If it is refused, the stream is as it was before. */
  #fromStart(work) {
    return this.#undoIfRefused(() => {
      this.reset();
      return work();
    });
  }

  #undoIfRefused(work) {
    this.#assertUsable();
    const before = this.#floats(this.#stream, STREAM).slice();
    try {
      return work();
    } catch (error) {
      if (!this.#failure) this.#floats(this.#stream, STREAM).set(before);
      throw error;
    }
  }

  /** Scores `length` samples, every `step`-th of `audio`, with silence after the last if it ends inside a chunk. */
  #scoreAll(audio, step, length) {
    this.#assertUsable();
    const chunks = Math.ceil(length / this.chunk);
    const probabilities = new Float32Array(chunks);
    this.#reserve(Math.min(chunks, TILE));
    const scoreTiles = () => {
      for (let from = 0; from < chunks; from += TILE) {
        const count = Math.min(TILE, chunks - from);
        const first = from * this.chunk;
        const input = this.#floats(this.#buffer, count * this.chunk);
        const available = Math.min(input.length, length - first);
        if (step === 1) input.set(audio.subarray(first, first + available));
        else for (let i = 0; i < available; i++) input[i] = audio[(first + i) * step];
        input.fill(0, available);
        const status = this.#score(input.length, count);
        if (status === BAD_SAMPLE) throw new RangeError("The audio has a sample that is not a number or is far outside -1 to 1.");
        if (status !== 0) throw new Error(`The VAD kernel refused the call (status ${status}).`);
        probabilities.set(this.#floats(this.#buffer + input.length * 4, count), from);
      }
    };
    // The kernel checks each tile before it starts, so only a call with several can be refused halfway.
    if (chunks > TILE) this.#undoIfRefused(scoreTiles);
    else scoreTiles();
    return probabilities;
  }

  /** Scores what is in the buffer and writes the probabilities after it. */
  #score(samples, chunks) {
    return this.#call("vad_run", this.#model, this.#modelLength, this.#stream, STREAM, this.#buffer, samples, this.#buffer + samples * 4, chunks);
  }

  #reserve(chunks) {
    if (chunks <= this.#capacity) return;
    const old = { buffer: this.#buffer, bytes: this.#capacity * (this.chunk + 1) * 4 };
    this.#buffer = this.#allocate(chunks * (this.chunk + 1));
    this.#capacity = chunks;
    if (old.bytes) this.#call("blood_free", old.buffer, old.bytes);
  }

  #allocate(floats) {
    const at = this.#call("blood_alloc", floats * 4, 128) >>> 0;
    if (at === 0) throw new RangeError(`Out of memory allocating ${floats * 4} bytes.`);
    return at;
  }

  /** A trap can leave the module's memory half changed, so nothing may use this instance afterwards. */
  #call(name, ...args) {
    try {
      return this.#exports[name](...args);
    } catch (error) {
      this.#failure = error;
      throw error;
    }
  }

  #assertUsable() {
    if (this.#failure) throw new Error("This Vad failed earlier. Load a new one.", { cause: this.#failure });
  }

  #floats(at, count) {
    return new Float32Array(this.#exports.memory.buffer, at, count);
  }
}

function requireSamples(samples) {
  if (Object.prototype.toString.call(samples) !== "[object Float32Array]") {
    throw new TypeError("Expected a Float32Array of samples from -1 to 1.");
  }
}

function readModel(model) {
  const bytes = ArrayBuffer.isView(model) ? new Uint8Array(model.buffer, model.byteOffset, model.byteLength) : new Uint8Array(model);
  if (bytes.length % 4) throw new RangeError(NOT_A_MODEL);
  const weights = new Float32Array(bytes.slice().buffer);
  if (weights[LAYOUT_AT] !== LAYOUT || ![8000, 16000].includes(weights[RATE_AT])) throw new RangeError(NOT_A_MODEL);
  return weights;
}
