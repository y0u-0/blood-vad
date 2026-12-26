// Runs bench/suite.mjs in a real browser engine: node bench/browser/run.mjs chrome|webkit [--time]
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join } from "node:path";
import { models, positionals, read, recordings, root, timed } from "../files.mjs";
const [engine] = positionals;
if (!["chrome", "webkit"].includes(engine)) throw new Error("Pass chrome or webkit.");
const types = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm" };
/** Everything the page may read. */
const files = new Map([
  ["/", join(root, "bench/browser/index.html")],
  ...["bench/suite.mjs", "bench/original.mjs", "js/index.js", "js/segments.js", "test/audio.js", "build/vad.wasm", "build/vad-16k.f32", "build/vad-8k.f32"].map((f) => [`/${f}`, join(root, f)]),
  ["/ort.mjs", join(root, "node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs")],
  ["/ort-wasm-simd-threaded.wasm", join(root, "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm")],
  ...["silero_vad.onnx", "silero_vad_16k_op15.onnx", "silero_vad_16k_sequence.onnx"].map((f) => [`/models/${f}`, join(models, f)]),
  ...[...recordings].map(([name, path]) => [`/audio/${name}`, path]),
]);
const profile = mkdtempSync(join(tmpdir(), "vad-browser-"));
let browser;
const stop = (code) => { browser?.kill(); setTimeout(() => { rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); process.exit(code); }, 500); };
process.on("SIGINT", () => stop(130)); process.on("SIGTERM", () => stop(143));
const server = createServer((request, response) => {
  const { pathname } = new URL(request.url, "http://localhost");
  if (request.method === "POST") {
    let body = "";
    request.on("data", (d) => (body += d)).on("end", () => { response.end(); if (pathname === "/log") console.log(body); else stop(+body); });
    return;
  }
  const headers = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };
  if (pathname === "/setup") return response.writeHead(200, headers).end(JSON.stringify({ timed, recordings: [...recordings.keys()] }));
  const path = files.get(decodeURIComponent(pathname));
  if (!path) return response.writeHead(404, headers).end();
  response.writeHead(200, { ...headers, "Content-Type": types[extname(path)] ?? "application/octet-stream" }).end(read(path));
}).listen(0, "127.0.0.1", () => {
  const url = `http://127.0.0.1:${server.address().port}/`;
  const [command, args] = engine === "chrome"
    ? [process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", ["--headless=new", `--user-data-dir=${profile}`, "--no-first-run", "--disable-extensions", url]]
    : [join(root, "build/webkit"), [url]];
  browser = spawn(command, args, { stdio: "ignore" }).on("error", (e) => { console.log(e.message); stop(1); });
  setTimeout(() => { console.log("timed out"); stop(1); }, 100000);
});
