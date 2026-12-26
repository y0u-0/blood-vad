// Draws the README's charts from the numbers below: node scripts/charts.mjs
import { writeFileSync } from "node:fs";

const ONNX = "ONNX Runtime", OURS = "blood-vad";
const versus = (name, onnx, ours) => ({ name, bars: [[ONNX, onnx], [OURS, ours]] });
/** Medians. Times are microseconds to score 32 ms of 16 kHz audio, live, one chunk per call. */
const charts = {
  browser: {
    title: "In the browser", unit: "µs", note: "Time per 32 ms of live audio on an Apple M4 Pro. Lower is better.",
    groups: [versus("Chrome 159", 143, 12.9), versus("Safari 26.6 engine", 140, 12.7)],
  },
  server: {
    title: "On a server, in Node", unit: "µs", note: "Time per 32 ms of live audio. Lower is better.",
    groups: [versus("AMD EPYC 7763", 344, 31.8), versus("ARM Neoverse N2", 419, 34.3), versus("Apple M4 Pro", 140, 12.8)],
  },
  native: {
    title: "On a server, native, 20 live calls on one thread", unit: "µs", note: "Time per 32 ms of one call's audio. Lower is better.",
    groups: [versus("AMD EPYC 7763", 110, 21.2), versus("ARM Neoverse N2", 133, 21.9), versus("Apple M4 Pro", 68, 8.2)],
  },
  size: {
    title: "Download", unit: "MB", note: "WebAssembly and one model, gzipped.",
    groups: [versus("16 kHz", 4.9, 1.0)],
  },
  steps: {
    title: "What made it faster", unit: "µs", note: "Time per 32 ms of live audio in Node on an Apple M4 Pro.",
    groups: [
      { name: "ONNX Runtime", bars: [[ONNX, 140]] },
      { name: "Blood, with an FFT", bars: [[OURS, 20]] },
      { name: "Winograd first layer", bars: [[OURS, 15.1]] },
      { name: "Fewer branches", bars: [[OURS, 13.7]] },
      { name: "Wider weight blocks", bars: [[OURS, 12.8]] },
    ],
  },
};
const themes = {
  light: { text: "#1f2328", quiet: "#59636e", [ONNX]: "#afb8c1", [OURS]: "#c1121f" },
  dark: { text: "#f0f6fc", quiet: "#9198a1", [ONNX]: "#4d5763", [OURS]: "#ff5c64" },
};

const WIDTH = 720, LEFT = 190, RIGHT = 120, BAR = 18, GAP = 4, BETWEEN = 18, TOP = 62;

function draw({ title, unit, note, groups }, theme) {
  const longest = Math.max(...groups.flatMap(({ bars }) => bars.map(([, value]) => value)));
  const parts = [];
  let y = TOP;
  for (const { name, bars } of groups) {
    const height = bars.length * (BAR + GAP) - GAP;
    parts.push(`<text x="${LEFT - 14}" y="${y + height / 2 + 4.5}" text-anchor="end" fill="${theme.text}">${name}</text>`);
    for (const [who, value] of bars) {
      const width = Math.max(3, ((WIDTH - LEFT - RIGHT) * value) / longest);
      const speedup = bars.length > 1 && who === OURS ? `<tspan dx="8" font-weight="600" fill="${theme[OURS]}">${Math.round(bars[0][1] / value)}x ${unit === "MB" ? "smaller" : "faster"}</tspan>` : "";
      parts.push(`<rect x="${LEFT}" y="${y}" width="${width.toFixed(1)}" height="${BAR}" rx="3" fill="${theme[who]}"/>`);
      parts.push(`<text x="${(LEFT + width + 8).toFixed(1)}" y="${y + 13.5}" fill="${theme.quiet}">${value} ${unit}${speedup}</text>`);
      y += BAR + GAP;
    }
    y += BETWEEN - GAP;
  }
  const legend = [[OURS, 86], [ONNX, 110]].reduceRight(({ x, svg }, [who, width]) => ({
    x: x - width,
    svg: `<rect x="${x - width}" y="13" width="11" height="11" rx="2" fill="${theme[who]}"/><text x="${x - width + 17}" y="23" fill="${theme.quiet}">${who}</text>${svg}`,
  }), { x: WIDTH, svg: "" }).svg;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${WIDTH} ${y - BETWEEN + 10}" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="13" role="img" aria-label="${title}">
<text x="0" y="23" font-size="16" font-weight="600" fill="${theme.text}">${title}</text>
<text x="0" y="43" font-size="12" fill="${theme.quiet}">${note}</text>
${legend}
${parts.join("\n")}
</svg>
`;
}

for (const [name, chart] of Object.entries(charts)) {
  for (const [mode, theme] of Object.entries(themes)) {
    writeFileSync(new URL(`../docs/charts/${name}-${mode}.svg`, import.meta.url), draw(chart, theme));
  }
}
