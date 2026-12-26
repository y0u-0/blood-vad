import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

export const root = fileURLToPath(new URL("../", import.meta.url));
const { values, positionals } = parseArgs({ allowPositionals: true, options: { silero: { type: "string", default: join(root, "vendor/silero-vad") }, audio: { type: "string" }, time: { type: "boolean", default: false } } });
export { positionals };
export const timed = values.time;
export const models = join(resolve(values.silero), "src/silero_vad/data");
if (!existsSync(join(models, "silero_vad.onnx"))) throw new Error(`No silero-vad checkout at ${values.silero}. Clone it there or pass --silero.`);

const list = (folder, prefix) => {
  const names = readdirSync(folder).filter((name) => name.endsWith(".wav"));
  if (!names.length) throw new Error(`No WAV files in ${folder}.`);
  return names.map((name) => [`${prefix}${name}`, join(folder, name)]);
};
/** Every WAV file by name: the two in test/, and any in --audio, whose names start with "audio/". */
export const recordings = new Map([...list(join(root, "test"), ""), ...(values.audio ? list(resolve(values.audio), "audio/") : [])]);
export const read = (path) => new Uint8Array(readFileSync(path));
