/** Silero's speech segment logic, ported from utils_vad.py so results match its Python package sample for sample. */

/** Python's `round(x, digits)`: exact ties go to the even digit, where `toFixed` rounds them up. */
export function pythonRound(x, digits) {
  const exact = Math.abs(x).toFixed(100);
  const cut = exact.indexOf(".") + 1 + digits;
  if (!/^50*$/.test(exact.slice(cut))) return Number(x.toFixed(digits));
  const kept = exact.slice(0, digits === 0 ? cut - 1 : cut);
  const nearest = Number(kept) + (Number(kept.at(-1)) % 2 ? 10 ** -digits : 0);
  return Math.sign(x) * Number(nearest.toFixed(digits));
}

function exitThreshold(threshold, negThreshold) {
  return negThreshold ?? Math.max(threshold - 0.15, 0.01);
}

/** Python's `max(ends, key=length)`: the first of the longest pauses. */
function longestPause(pauses) {
  return pauses.reduce((best, pause) => (pause.length > best.length ? pause : best));
}

/** Large enough for any recording, small enough that sample positions stay exact. */
const LIMIT = 1e9;
const isAmount = (value) => value >= 0 && value <= LIMIT;
const isWhole = (value) => Number.isSafeInteger(value) && value >= 0;
/** What each option may be, by type and then by value. */
const OPTIONS = {
  threshold: ["number", isAmount, `from 0 to ${LIMIT}`],
  negThreshold: ["number", isAmount, `from 0 to ${LIMIT}`],
  minSpeechDurationMs: ["number", isAmount, `from 0 to ${LIMIT}`],
  maxSpeechDurationS: ["number", (value) => value >= 0, "from 0, or Infinity"],
  minSilenceDurationMs: ["number", isAmount, `from 0 to ${LIMIT}`],
  speechPadMs: ["number", isAmount, `from 0 to ${LIMIT}`],
  minSilenceAtMaxSpeechMs: ["number", isAmount, `from 0 to ${LIMIT}`],
  timeResolution: ["number", (value) => isWhole(value) && value <= 15, "a whole number from 0 to 15"],
  sampleRate: ["number", (value) => value === 8000 || value === 16000, "8000 or 16000"],
  audioLength: ["number", isWhole, "a whole number from 0"],
  step: ["number", (value) => isWhole(value) && value > 0 && value <= LIMIT, `a whole number from 1 to ${LIMIT}`],
  returnSeconds: ["boolean", () => true, ""],
  useLongestSilenceAtMaxSpeech: ["boolean", () => true, ""],
};

/** Rejects options that would give nonsense rather than segments. */
export function checkSegmentOptions(options) {
  for (const [name, [type, isValid, rule]] of Object.entries(OPTIONS)) {
    const value = options[name];
    if (value === undefined) continue;
    if (typeof value !== type) throw new TypeError(`${name} must be a ${type}, got ${typeof value}.`);
    if (!isValid(value)) throw new RangeError(`${name} must be ${rule}, got ${value}.`);
  }
}

/** Turns one probability per chunk into speech segments, like `get_speech_timestamps_from_probs`. */
export function segmentsFromProbabilities(probabilities, options = {}) {
  if (!Array.isArray(probabilities) && !ArrayBuffer.isView(probabilities)) throw new TypeError("Expected an array of probabilities.");
  checkSegmentOptions(options);
  const {
    sampleRate = 16000, threshold = 0.5, minSpeechDurationMs = 250, maxSpeechDurationS = Infinity,
    minSilenceDurationMs = 100, speechPadMs = 30, returnSeconds = false, timeResolution = 1, negThreshold,
    minSilenceAtMaxSpeechMs = 98, useLongestSilenceAtMaxSpeech = true, step = 1,
  } = options;
  const chunk = sampleRate === 16000 ? 512 : 256;
  const audioLength = options.audioLength ?? probabilities.length * chunk;
  const exit = exitThreshold(threshold, negThreshold);
  const minSpeech = (sampleRate * minSpeechDurationMs) / 1000;
  const pad = (sampleRate * speechPadMs) / 1000;
  const maxSpeech = sampleRate * maxSpeechDurationS - chunk - 2 * pad;
  const minSilence = (sampleRate * minSilenceDurationMs) / 1000;
  const minSilenceAtMax = (sampleRate * minSilenceAtMaxSpeechMs) / 1000;

  const segments = [];
  let start = null; // of the segment being built
  let speaking = false;
  let pauseStart = 0; // a possible end, kept while the pause is still short
  let lastPause = 0; // where to cut when a segment grows too long
  let nextStart = 0;
  let pauses = [];
  const clear = () => { lastPause = nextStart = pauseStart = 0; pauses = []; };

  for (let i = 0; i < probabilities.length; i++) {
    const probability = probabilities[i];
    if (typeof probability !== "number") throw new TypeError(`Probability ${i} must be a number, got ${typeof probability}.`);
    if (!(probability >= 0 && probability <= 1)) throw new RangeError(`Probability ${i} is ${probability}, not from 0 to 1.`);
    const now = chunk * i;

    if (probability >= threshold && pauseStart) {
      const length = now - pauseStart;
      if (length > minSilenceAtMax) pauses.push({ start: pauseStart, length });
      pauseStart = 0;
      if (nextStart < lastPause) nextStart = now;
    }
    if (probability >= threshold && !speaking) {
      speaking = true;
      start = now;
      continue;
    }

    if (speaking && now - start > maxSpeech) {
      if (useLongestSilenceAtMaxSpeech && pauses.length) {
        const pause = longestPause(pauses);
        segments.push({ start, end: pause.start });
        start = pause.length < now ? pause.start + pause.length : null;
        if (start === null) speaking = false;
        clear();
      } else if (lastPause) {
        segments.push({ start, end: lastPause });
        start = nextStart < lastPause ? null : nextStart;
        if (start === null) speaking = false;
        clear();
      } else {
        segments.push({ start, end: now });
        const paused = pauseStart || probability < exit;
        start = paused ? null : now;
        if (paused) speaking = false;
        clear();
        continue;
      }
    }

    if (probability < exit && speaking) {
      pauseStart ||= now;
      const length = now - pauseStart;
      if (!useLongestSilenceAtMaxSpeech && length > minSilenceAtMax) lastPause = pauseStart;
      if (length < minSilence) continue;
      if (pauseStart - start > minSpeech) segments.push({ start, end: pauseStart });
      start = null;
      speaking = false;
      clear();
    }
  }
  if (start !== null && audioLength - start > minSpeech) segments.push({ start, end: audioLength });

  padSegments(segments, pad, audioLength);
  if (returnSeconds) {
    for (const segment of segments) {
      segment.start = Math.max(pythonRound(segment.start / sampleRate, timeResolution), 0);
      segment.end = Math.min(pythonRound(segment.end / sampleRate, timeResolution), audioLength / sampleRate);
    }
  } else if (step > 1) {
    for (const segment of segments) {
      segment.start *= step;
      segment.end *= step;
    }
  }
  return segments;
}

/** Widens each segment by `pad`, sharing the pause between two segments that are closer than two pads. */
function padSegments(segments, pad, audioLength) {
  segments.forEach((segment, i) => {
    if (i === 0) segment.start = Math.trunc(Math.max(0, segment.start - pad));
    const next = segments[i + 1];
    if (!next) {
      segment.end = Math.trunc(Math.min(audioLength, segment.end + pad));
      return;
    }
    const silence = next.start - segment.end;
    if (silence < 2 * pad) {
      const half = Math.floor(silence / 2);
      segment.end += half;
      next.start = Math.max(0, next.start - half);
    } else {
      segment.end = Math.trunc(Math.min(audioLength, segment.end + pad));
      next.start = Math.trunc(Math.max(0, next.start - pad));
    }
  });
}

/** Reports when speech starts and ends in live audio, like `VADIterator`. */
export class VadIterator {
  constructor(vad, { threshold = 0.5, minSilenceDurationMs = 100, speechPadMs = 30, negThreshold } = {}) {
    checkSegmentOptions({ threshold, minSilenceDurationMs, speechPadMs, negThreshold });
    this.vad = vad;
    this.threshold = threshold;
    this.negThreshold = exitThreshold(threshold, negThreshold);
    this.minSilence = (vad.sampleRate * minSilenceDurationMs) / 1000;
    this.pad = (vad.sampleRate * speechPadMs) / 1000;
    this.reset();
  }
  reset() {
    this.vad.reset();
    this.speaking = false;
    this.pauseStart = 0;
    this.position = 0;
    this.lastEnd = 0;
  }
  /** Takes one chunk. Returns `{ start }` or `{ end }` in samples (or seconds) when speech changes, otherwise null. */
  process(chunk, { returnSeconds = false, timeResolution = 1 } = {}) {
    checkSegmentOptions({ returnSeconds, timeResolution });
    if (chunk.length !== this.vad.chunk) throw new RangeError(`Expected ${this.vad.chunk} samples, got ${chunk.length}.`);
    const [probability] = this.vad.run(chunk);
    this.position += chunk.length;
    const at = (sample) => (returnSeconds ? pythonRound(sample / this.vad.sampleRate, timeResolution) : Math.trunc(sample));

    // Two separate conditions, as in Python: a probability can meet both if negThreshold is above threshold.
    if (probability >= this.threshold) {
      this.pauseStart = 0;
      if (!this.speaking) {
        this.speaking = true;
        return { start: at(Math.max(this.lastEnd, this.position - this.pad - chunk.length)) };
      }
    }
    if (probability < this.negThreshold && this.speaking) {
      this.pauseStart ||= this.position;
      if (this.position - this.pauseStart < this.minSilence) return null;
      this.lastEnd = this.pauseStart + this.pad - chunk.length;
      this.pauseStart = 0;
      this.speaking = false;
      return { end: at(this.lastEnd) };
    }
    return null;
  }
}
