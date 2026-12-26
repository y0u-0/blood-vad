import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { Vad, VadIterator, segmentsFromProbabilities } from "../js/index.js";
import { pythonRound } from "../js/segments.js";
import { readWav } from "./audio.js";

const read = (path) => readFileSync(new URL(path, import.meta.url));
const { scripted, recordings, rounding } = JSON.parse(read("fixtures.json"));
const wasm = new WebAssembly.Module(read("../build/vad.wasm"));
const open = (rate) => Vad.load(wasm, read(`../build/vad-${rate / 1000}k.f32`));
const audioOf = (recording) => readWav(read(recording.file)).samples;

test("rounds like Python", () => {
  for (const [value, digits, expected] of rounding) assert.equal(pythonRound(value, digits), expected, `round(${value}, ${digits})`);
});

test("builds the same segments as silero-vad from scripted probabilities", () => {
  for (const { probabilities, options, segments } of scripted) {
    assert.deepEqual(segmentsFromProbabilities(probabilities, options), segments, JSON.stringify({ options, probabilities }));
  }
});

for (const recording of recordings) {
  const { rate, probabilities, segments, live } = recording;
  test(`matches silero-vad on speech at ${rate} Hz`, async () => {
    const vad = await open(rate);
    const audio = audioOf(recording);
    const scores = vad.probabilities(audio);
    assert.equal(scores.length, probabilities.length);
    scores.forEach((p, i) => assert.ok(Math.abs(p - probabilities[i]) < 2e-4, `chunk ${i}: ${p} instead of ${probabilities[i]}`));
    for (const { options, segments: expected } of segments) assert.deepEqual(vad.segments(audio, options), expected, JSON.stringify(options));
  });

  test(`reports the same live events as silero-vad at ${rate} Hz`, async () => {
    const vad = await open(rate);
    const audio = audioOf(recording);
    for (const { options, returnSeconds, events } of live) {
      const iterator = new VadIterator(vad, options);
      const seen = [];
      for (let i = 0; (i + 1) * vad.chunk <= audio.length; i++) {
        const event = iterator.process(audio.subarray(i * vad.chunk, (i + 1) * vad.chunk), { returnSeconds, timeResolution: 2 });
        if (event) seen.push({ chunk: i, ...event });
      }
      assert.deepEqual(seen, events, JSON.stringify(options));
    }
  });
}

test("gives the same scores however the audio is split", async () => {
  const vad = await open(16000);
  const audio = audioOf(recordings[0]).subarray(0, 512 * 60);
  const whole = vad.run(audio);
  for (const size of [1, 7, 59]) {
    vad.reset();
    const parts = [];
    for (let i = 0; i < 60; i += size) parts.push(...vad.run(audio.subarray(i * 512, Math.min(60, i + size) * 512)));
    assert.deepEqual(Float32Array.from(parts), whole, `${size} chunks per call`);
  }
});

test("keeps streams apart", async () => {
  const audio = audioOf(recordings[0]).subarray(0, 512 * 40);
  const [a, b] = await Promise.all([open(16000), open(16000)]);
  const alone = a.run(audio);
  a.reset();
  const mixed = [];
  for (let i = 0; i < 40; i++) {
    b.run(new Float32Array(512).fill(i % 2 ? 0.5 : -0.5));
    mixed.push(...a.run(audio.subarray(i * 512, (i + 1) * 512)));
  }
  assert.deepEqual(Float32Array.from(mixed), alone);
});

test("skips samples from multiples of 16 kHz, as silero-vad does", async () => {
  const vad = await open(16000);
  const audio = audioOf(recordings[0]);
  const triple = Float32Array.from({ length: audio.length * 3 }, (_, i) => (i % 3 ? 9 : audio[i / 3]));
  const expected = vad.segments(audio).map(({ start, end }) => ({ start: start * 3, end: end * 3 }));
  assert.deepEqual(vad.segments(triple, { sampleRate: 48000 }), expected);
});

test("rejects wrong input", async () => {
  const vad = await open(16000);
  assert.throws(() => vad.run(new Float32Array(100)), /multiple of 512/);
  assert.throws(() => new VadIterator(vad).process(new Float32Array(1024)), /Expected 512/);
  for (const sampleRate of [44100, 8000, 0, -16000, NaN, Infinity]) assert.throws(() => vad.segments(new Float32Array(512), { sampleRate }), /This model takes/);
  for (const call of ["run", "probabilities", "segments"]) for (const audio of [new Int16Array(1), new Int16Array(512), [0], undefined]) assert.throws(() => vad[call](audio), TypeError);
  assert.throws(() => vad.run(new Int16Array(512)), TypeError);
  assert.throws(() => vad.run(new ArrayBuffer(2048)), TypeError);
  assert.deepEqual(vad.segments(new Float32Array(0)), []);
});

test("refuses anything but its own models", async () => {
  const model = read("../build/vad-16k.f32");
  await assert.rejects(Vad.load(wasm, new Uint8Array(16)), /Expected vad-16k/);
  await assert.rejects(Vad.load(wasm, new Uint8Array(model.length)), /Expected vad-16k/);
  for (const length of [model.length - 4, model.length - 1]) await assert.rejects(Vad.load(wasm, model.subarray(0, length)), /Expected vad-16k/);
  await assert.rejects(Vad.load(wasm, Buffer.concat([model, Buffer.alloc(2)])), /Expected vad-16k/);
});

for (const rate of [16000, 8000]) {
  test(`refused calls change nothing at ${rate} Hz, wherever the bad sample is`, async () => {
    const vad = await open(rate);
    const { chunk } = vad;
    const audio = audioOf(recordings.find((r) => r.rate === rate)).subarray(0, chunk * 20);
    const expected = vad.run(audio);
    vad.reset();
    const before = vad.run(audio.subarray(0, chunk * 10));
    const tile = 2048 * chunk;
    for (const [length, at] of [[chunk, 0], [chunk, chunk - 1], [tile, tile - 1], [tile + chunk, tile - 1], [tile + chunk, tile], [2 * tile + chunk, 2 * tile + chunk - 1]]) {
      for (const value of [NaN, Infinity, -1e30, 32769]) {
        const broken = new Float32Array(length).fill(0.01);
        broken[at] = value;
        for (const call of [() => vad.run(broken), () => vad.probabilities(broken), () => vad.segments(broken)]) assert.throws(call, /not a number/);
      }
    }
    assert.deepEqual(Float32Array.from([...before, ...vad.run(audio.subarray(chunk * 10))]), expected);
  });
}

test("live events match Python when the thresholds overlap", () => {
  const scores = [0.75, 0.375];
  const vad = { sampleRate: 16000, chunk: 512, reset() {}, run: () => [scores.shift()] };
  const iterator = new VadIterator(vad, { threshold: 0.25, negThreshold: 0.5, speechPadMs: 0, minSilenceDurationMs: 0 });
  assert.deepEqual([iterator.process(new Float32Array(512)), iterator.process(new Float32Array(512))], [{ start: 0 }, { end: 512 }]);
});

test("rejects options that make no sense before using any audio", async () => {
  const vad = await open(16000);
  const before = vad.run(audioOf(recordings[0]).subarray(0, 512 * 10));
  const wrongValues = [{ sampleRate: Number.MAX_VALUE }, { threshold: NaN }, { minSpeechDurationMs: -1 }, { speechPadMs: Infinity }, { timeResolution: 101 }, { timeResolution: 1.5 }];
  const wrongTypes = [{ sampleRate: "48000" }, { sampleRate: null }, { speechPadMs: "30" }, { threshold: null }, { returnSeconds: "false" }, { useLongestSilenceAtMaxSpeech: 1 }];
  for (const [error, all] of [[RangeError, wrongValues], [TypeError, wrongTypes]]) {
    for (const options of all) assert.throws(() => vad.segments(new Float32Array(512), options), error, JSON.stringify(options));
  }
  const after = vad.run(audioOf(recordings[0]).subarray(512 * 10, 512 * 20));
  vad.reset();
  assert.deepEqual(vad.run(audioOf(recordings[0]).subarray(0, 512 * 20)), Float32Array.from([...before, ...after]));
  for (const options of [{ step: Infinity }, { step: 0 }, { audioLength: -1 }, { sampleRate: 44100 }]) assert.throws(() => segmentsFromProbabilities([1], options), RangeError);
  for (const options of [{ step: Number.MAX_VALUE }, { speechPadMs: Number.MAX_VALUE }, { audioLength: 2 ** 60 }]) assert.throws(() => segmentsFromProbabilities([1], options), RangeError);
  for (const list of [1, "1", null, undefined, { length: 1 }]) assert.throws(() => segmentsFromProbabilities(list), TypeError);
  for (const probability of [null, "0.9", true]) assert.throws(() => segmentsFromProbabilities([probability]), TypeError);
  assert.throws(() => segmentsFromProbabilities([0.9, NaN]), /Probability 1/);
  assert.throws(() => new VadIterator(vad).process(new Float32Array(512), { timeResolution: 101 }), RangeError);
  assert.throws(() => new VadIterator(vad, { speechPadMs: Infinity }), RangeError);
  assert.deepEqual(vad.segments(new Float32Array(512), { maxSpeechDurationS: Infinity }), []);
});

/** A module instance whose allocations can be watched and made to fail. */
async function instrumented() {
  const { exports } = await WebAssembly.instantiate(wasm, {});
  const log = { live: new Map(), fail: false };
  const weights = new Float32Array(new Uint8Array(read("../build/vad-16k.f32")).buffer);
  const vad = new Vad({
    ...exports,
    blood_alloc(size, alignment) {
      const at = log.fail ? 0 : exports.blood_alloc(size, alignment);
      if (at) log.live.set(at, size);
      return at;
    },
    blood_free(at, size) {
      assert.equal(log.live.get(at), size, "frees only what is allocated");
      log.live.delete(at);
      exports.blood_free(at, size);
    },
  }, weights);
  return { vad, log, memory: exports.memory };
}

test("stays usable after running out of memory", async () => {
  const { vad, log } = await instrumented();
  const audio = audioOf(recordings[0]).subarray(0, 512 * 8);
  vad.run(audio.subarray(0, 512));
  log.fail = true;
  assert.throws(() => vad.run(audio), /Out of memory/);
  log.fail = false;
  vad.reset();
  assert.deepEqual(vad.run(audio), (await open(16000)).run(audio));
  assert.equal(log.live.size, 3, "model, stream and one buffer");
});

test("scores long audio in bounded memory", async () => {
  const { vad, memory } = await instrumented();
  const speech = audioOf(recordings[0]);
  const long = Float32Array.from({ length: 512 * 5000 }, (_, i) => speech[i % speech.length]);
  const whole = vad.run(long);
  const size = memory.buffer.byteLength;
  assert.ok(size < 8 * 2 ** 20, `${size} bytes`);
  vad.reset();
  for (let i = 0; i < 5000; i++) assert.equal(vad.run(long.subarray(i * 512, (i + 1) * 512))[0], whole[i]);
  assert.equal(memory.buffer.byteLength, size);
});

test("refuses to continue after the module fails, whichever call it was", async () => {
  const weights = new Float32Array(new Uint8Array(read("../build/vad-16k.f32")).buffer);
  for (const name of ["vad_run", "blood_alloc", "blood_free"]) {
    const { exports } = await WebAssembly.instantiate(wasm, {});
    let broken = false;
    const vad = new Vad({ ...exports, [name](...args) {
      if (broken) throw new WebAssembly.RuntimeError("unreachable");
      return exports[name](...args);
    } }, weights);
    vad.run(new Float32Array(512));
    broken = true;
    assert.throws(() => vad.run(new Float32Array(1024)), WebAssembly.RuntimeError);
    broken = false;
    assert.throws(() => vad.run(new Float32Array(512)), /Load a new one/, name);
    assert.throws(() => vad.reset(), /Load a new one/, name);
  }
});

test("the WAV reader skips padding and refuses other formats", () => {
  const wav = ({ format = 1, rate = 16000, junk = 0 }) => {
    const chunk = (tag, body) => Buffer.concat([Buffer.from(tag), Buffer.from(Uint32Array.of(body.length).buffer), body, Buffer.alloc(body.length % 2)]);
    const header = Buffer.alloc(16);
    header.writeUInt16LE(format, 0); header.writeUInt16LE(1, 2); header.writeUInt32LE(rate, 4); header.writeUInt16LE(16, 14);
    return new Uint8Array(Buffer.concat([Buffer.from("RIFF0000WAVE"), chunk("JUNK", Buffer.alloc(junk)), chunk("fmt ", header), chunk("data", Buffer.from(Int16Array.of(16384, -32768).buffer))]));
  };
  assert.deepEqual(readWav(wav({ junk: 3 })), { rate: 16000, samples: Float32Array.of(0.5, -1) });
  for (const wrong of [{ format: 17 }, { rate: 44100 }]) assert.throws(() => readWav(wav(wrong)), /mono 16-bit PCM/);
});
