/** Options shared by whole-recording and live detection. Defaults match silero-vad. */
export interface ThresholdOptions {
  /** A chunk counts as speech at or above this probability. Default 0.5. */
  threshold?: number;
  /** Speech ends below this probability, even if that is above `threshold`. Default `max(threshold - 0.15, 0.01)`. */
  negThreshold?: number;
  /** Silence needed before a segment ends. Default 100. */
  minSilenceDurationMs?: number;
  /** Added to both sides of each segment. Default 30. */
  speechPadMs?: number;
}
export interface SegmentOptions extends ThresholdOptions {
  /** Shorter segments are dropped. Default 250. */
  minSpeechDurationMs?: number;
  /** Longer segments are split, at a pause if there is one. Default Infinity. */
  maxSpeechDurationS?: number;
  /** The shortest pause a long segment may be split at. Default 98. */
  minSilenceAtMaxSpeechMs?: number;
  /** Split long segments at their longest pause rather than their last. Default true. */
  useLongestSilenceAtMaxSpeech?: boolean;
  /** Report seconds instead of samples. Default false. */
  returnSeconds?: boolean;
  /** Decimal places for seconds, 0 to 15. Default 1. */
  timeResolution?: number;
}
export interface Segment {
  start: number;
  end: number;
}
/** Voice activity detection for one audio stream. */
export class Vad {
  /** Set by the model file. */
  readonly sampleRate: 8000 | 16000;
  /** Samples per chunk: 512 at 16 kHz, 256 at 8 kHz. */
  readonly chunk: 256 | 512;
  private constructor();
  /**
   * `wasm` is a compiled `WebAssembly.Module`, or the bytes of vad.wasm as an ArrayBuffer or a view of one.
   * Compile it once to open many streams cheaply. `model` is a whole .f32 file from this package.
   */
  static load(wasm: object, model: ArrayBuffer | ArrayBufferView): Promise<Vad>;
  /** Forgets the audio so far. */
  reset(): void;
  /** Scores whole chunks that follow the audio so far. Returns one speech probability per chunk. If it throws a RangeError or TypeError, nothing has changed. */
  run(samples: Float32Array): Float32Array;
  /** Resets, then scores a whole recording, with silence after it if it ends inside a chunk. */
  probabilities(audio: Float32Array): Float32Array;
  /** Resets, then finds the speech in a whole recording. */
  segments(audio: Float32Array, options?: SegmentOptions & { sampleRate?: number }): Segment[];
}
/** Reports when speech starts and ends in live audio. */
export class VadIterator {
  constructor(vad: Vad, options?: ThresholdOptions);
  readonly speaking: boolean;
  reset(): void;
  /** Takes exactly one chunk. Returns null when nothing changed. */
  process(chunk: Float32Array, options?: Pick<SegmentOptions, "returnSeconds" | "timeResolution">): { start: number } | { end: number } | null;
}
/** Turns probabilities, one per chunk, into segments. */
export function segmentsFromProbabilities(
  probabilities: ArrayLike<number>,
  options?: SegmentOptions & { sampleRate?: 8000 | 16000; audioLength?: number; step?: number },
): Segment[];
