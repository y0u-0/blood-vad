import { loadavg } from "node:os";
import { join } from "node:path";
import * as ort from "onnxruntime-web/wasm";
import { models, read, recordings, root, timed } from "./files.mjs";
import { suite } from "./suite.mjs";
const ok = await suite({
  ort, timed, log: console.log,
  model: async (name) => read(join(models, name)), build: async (name) => read(join(root, "build", name)),
  recordings: [...recordings].map(([name, path]) => [name, read(path)]),
});
console.log(`${process.versions.bun ? `Bun ${process.versions.bun}` : `Node ${process.versions.node}`} ${process.arch} | load average ${loadavg()[0].toFixed(0)}`);
process.exit(ok ? 0 : 1);
