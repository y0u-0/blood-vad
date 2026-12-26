/** Silero's own models on ONNX Runtime, called the way silero's Python wrappers call them. */
export async function originals(ort, read) {
  ort.env.wasm.numThreads = 1;
  const open = async (name) => ort.InferenceSession.create(await read(name));
  const live = { 16000: await open("silero_vad_16k_op15.onnx"), 8000: await open("silero_vad.onnx") };
  const file = await open("silero_vad_16k_sequence.onnx");
  const tensor = (data, dims) => new ort.Tensor("float32", data, dims);
  return {
    async live(samples, rate) {
      const chunk = (rate * 32) / 1000, context = chunk / 8, sr = new ort.Tensor("int64", BigInt64Array.of(BigInt(rate)), []);
      const input = new Float32Array(context + chunk), out = new Float32Array(samples.length / chunk);
      let state = tensor(new Float32Array(256), [2, 1, 128]);
      for (let i = 0; i < out.length; i++) {
        input.copyWithin(0, chunk);
        input.set(samples.subarray(i * chunk, (i + 1) * chunk), context);
        const r = await live[rate].run({ input: tensor(input, [1, input.length]), state, sr });
        state = r.stateN;
        out[i] = r.output.data[0];
      }
      return out;
    },
    /** The whole-file model (16 kHz only), up to 512 chunks at a time. */
    async file(samples) {
      const chunks = samples.length / 512, out = new Float32Array(chunks), padded = new Float32Array(samples.length + 64);
      padded.set(samples, 64);
      let h = tensor(new Float32Array(128), [1, 1, 128]), c = h;
      for (let at = 0; at < chunks; at += 512) {
        const n = Math.min(512, chunks - at), input = new Float32Array(n * 576);
        for (let i = 0; i < n; i++) input.set(padded.subarray((at + i) * 512, (at + i) * 512 + 576), i * 576);
        const r = await file.run({ input: tensor(input, [n, 576]), h, c });
        out.set(r.speech_probs.data, at);
        h = r.hn;
        c = r.cn;
      }
      return out;
    },
  };
}
