"""Checks and times the native library against ONNX Runtime on the CPU.

Usage: native.py path/to/silero-vad [--audio folder] [--time]
"""
import argparse, ctypes, os, statistics, sys, time, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, onnxruntime as ort

root = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument("silero", type=Path); parser.add_argument("--audio", type=Path); parser.add_argument("--time", action="store_true")
args = parser.parse_args()
data = args.silero / "src/silero_vad/data"
CORES = os.cpu_count()

def read(path):
    with wave.open(str(path)) as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2 or f.getframerate() not in (8000, 16000): sys.exit(f"{path} is not mono 16-bit audio at 8 or 16 kHz.")
        return f.getframerate(), np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768

def session(name, threads=1):
    options = ort.SessionOptions(); options.intra_op_num_threads = threads; options.inter_op_num_threads = 1
    return ort.InferenceSession(str(data / name), options, providers=["CPUExecutionProvider"])

live = {16000: session("silero_vad_16k_op15.onnx"), 8000: session("silero_vad.onnx")}
def ort_live(audio, rate=16000):
    chunk = rate * 32 // 1000; context = chunk // 8
    framed, sr = np.concatenate([np.zeros(context, np.float32), audio]), np.array(rate)
    state, out = np.zeros((2, 1, 128), np.float32), np.empty(len(audio) // chunk, np.float32)
    for i in range(out.size):
        p, state = live[rate].run(None, {"input": framed[None, i * chunk : (i + 1) * chunk + context], "state": state, "sr": sr})
        out[i] = p[0, 0]
    return out

def ort_file(s):
    def run(audio):
        frames = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.zeros(64, np.float32), audio]), 576)[::512]
        h = c = np.zeros((1, 1, 128), np.float32); out = []
        for i in range(0, len(frames), 512):
            p, h, c = s.run(None, {"input": frames[i : i + 512], "h": h, "c": c}); out.append(p)
        return np.concatenate(out)
    return run

lib = ctypes.CDLL(str(root / "build" / ("libvad.dylib" if sys.platform == "darwin" else "libvad.so")))
F, N = ctypes.POINTER(ctypes.c_float), ctypes.c_size_t
for f in (lib.vad_run, lib.vad_run_parallel, lib.vad_run_many): f.argtypes, f.restype = [F, N] * 4, ctypes.c_uint32
def aligned(values):
    raw = np.zeros(values.size + 32, np.float32); at = (-raw.ctypes.data // 4) % 32
    raw[at : at + values.size] = values; return raw[at : at + values.size]
models = {rate: aligned(np.fromfile(root / f"build/vad-{rate // 1000}k.f32", np.float32)) for rate in (16000, 8000)}
ptr = lambda a: a.ctypes.data_as(F)
def blood(f, audio, rate=16000, piece=None, *, state=None):
    """Scores `audio` with `piece` chunks per call, or all of it in one."""
    model, chunk = models[rate], rate * 32 // 1000
    stream = np.zeros(320, np.float32) if state is None else state
    out = np.empty(len(audio) // chunk, np.float32); piece = piece or out.size
    for i in range(0, out.size, piece):
        x, p = audio[i * chunk : (i + piece) * chunk], out[i : i + piece]
        status = f(ptr(model), model.size, ptr(stream), 320, ptr(x), x.size, ptr(p), p.size)
        if status or lib.blood_last_trap_code(): raise RuntimeError(f"status {status}, trap {lib.blood_last_trap_code()}")
    return out

def blood_many(audios, rate=16000):
    """Scores one chunk of every stream per call."""
    model, chunk, count = models[rate], rate * 32 // 1000, len(audios)
    streams, steps = np.zeros((count, 320), np.float32), len(audios[0]) // chunk
    calls, out = np.stack(audios).reshape(count, steps, chunk).swapaxes(0, 1).copy(), np.empty((steps, count), np.float32)
    for x, p in zip(calls, out):
        status = lib.vad_run_many(ptr(model), model.size, ptr(streams), streams.size, ptr(x), x.size, ptr(p), p.size)
        if status or lib.blood_last_trap_code(): raise RuntimeError(f"status {status}, trap {lib.blood_last_trap_code()}")
    return out.T

def fail(message): sys.exit(f"FAIL: {message}")
thresholds = np.arange(1, 20) / 20
seen = {16000: 0, 8000: 0}; worst = flips = 0
extra = sorted(args.audio.glob("*.wav")) if args.audio else []
if args.audio and not extra: fail(f"no WAV files in {args.audio}")
for path in sorted((root / "test").glob("*.wav")) + extra:
    rate, audio = read(path); chunk = rate * 32 // 1000; audio = audio[: len(audio) // chunk * chunk]
    if not audio.size: fail(f"{path.name} is shorter than one chunk")
    want, got = ort_live(audio, rate), blood(lib.vad_run, audio, rate)
    for f, piece in ((lib.vad_run_parallel, None), (lib.vad_run, 1), (lib.vad_run_parallel, 45)):
        if blood(f, audio, rate, piece).tobytes() != got.tobytes(): fail(f"{path.name}: scores depend on how the audio is split")
    for who, scores in (("ONNX Runtime", want), ("this port", got)):
        if scores.size != audio.size // chunk or not ((scores >= 0) & (scores <= 1)).all(): fail(f"{path.name}: {who} gave unusable scores")
    seen[rate] += want.size; worst = max(worst, abs(got - want).max())
    flips += sum(((got >= t) != (want >= t)).sum() for t in thresholds)
    piece = audio[: chunk * 60]
    for count in (1, 3, 4, 6, 8, 9):  # streams at different places in the audio
        audios = [np.roll(piece, -i * chunk * 7) for i in range(count)]
        for a, scores in zip(audios, blood_many(audios, rate)):
            if scores.tobytes() != blood(lib.vad_run, a, rate).tobytes(): fail(f"{path.name}: vad_run_many differs from vad_run")
if not all(seen.values()): fail("no recordings were checked")
# Cross two tile boundaries and leave a single chunk in the final tile.
for rate in (8000, 16000):
    chunk = rate * 32 // 1000
    speech = read(root / f"test/speech-{rate // 1000}k.wav")[1]
    audio = np.resize(speech, 2049 * chunk)
    expected, actual = np.zeros((2, 320), np.float32)
    for part in (speech[:3 * chunk], audio, speech[3 * chunk:4 * chunk]):
        ref = blood(lib.vad_run, part, rate, piece=1, state=expected)
        got = blood(lib.vad_run_parallel, part, rate, state=actual)
        if got.tobytes() != ref.tobytes() or actual.tobytes() != expected.tobytes():
            fail(f"{rate} Hz: parallel scoring changed probabilities or stream state across tiles")
# Refused calls must say why and change nothing.
sound, spoiled = np.zeros(512 * 40, np.float32), np.zeros(512 * 40, np.float32); spoiled[-1] = np.nan
for f, streams in ((lib.vad_run, 1), (lib.vad_run_parallel, 1), (lib.vad_run_many, 40)):
    for want_status, model, size, x, n in ((1, models[16000][:-1], 320 * streams, sound, 40), (2, models[16000], 320 * streams - 1, sound, 40), (2, models[16000], 320 * streams, sound[:-1], 40), (3, models[16000], 320 * streams, spoiled, 40)):
        state, out = np.full(320 * streams, 0.25, np.float32), np.full(40, -42, np.float32)
        status = f(ptr(model), model.size, ptr(state), size, ptr(x), x.size, ptr(out), n)
        if status != want_status or lib.blood_last_trap_code() or not (state == 0.25).all() or not (out == -42).all(): fail(f"a refused call returned {status} instead of {want_status}, or changed something")
print(f"{sum(seen.values())} chunks | worst difference {worst:.1e} | changed decisions at 19 thresholds: {flips} | the same bytes however the audio is split")
if worst > 2e-4 or flips: fail("too far from ONNX Runtime")
if not args.time: sys.exit()

speech = read(root / "test/speech-16k.wav")[1]; speech = speech[: len(speech) // 512 * 512]
long = np.tile(speech, 40)  # ten minutes
file1, all_cores = ort_file(session("silero_vad_16k_sequence.onnx")), ort_file(session("silero_vad_16k_sequence.onnx", CORES))
pool = ThreadPoolExecutor(10)
twenty = lambda run: lambda: list(pool.map(lambda _: run(long[: 1875 * 512]), range(20)))
cases = {
    "one chunk per call: ort": (lambda: ort_live(speech), speech), "one chunk per call: blood": (lambda: blood(lib.vad_run, speech, piece=1), speech),
    "10 min, 1 thread: ort": (lambda: file1(long), long), "10 min, 1 thread: blood": (lambda: blood(lib.vad_run, long), long),
    "10 min, all cores: ort": (lambda: all_cores(long), long), "10 min, all cores: blood": (lambda: blood(lib.vad_run_parallel, long), long),
    "20 live streams, 1 thread: ort": (lambda: [ort_live(speech) for _ in range(20)], speech), "20 live streams, 1 thread: blood": (lambda: blood_many([speech] * 20), speech),
    "20 one-minute files, 10 threads: ort": (twenty(file1), long[: 1875 * 512 * 1]), "20 one-minute files, 10 threads: blood": (twenty(lambda a: blood(lib.vad_run, a)), long[: 1875 * 512]),
}
times = {k: [] for k in cases}
for _ in range(8):
    for name, (work, audio) in cases.items():
        chunks = len(audio) // 512 * (20 if name.startswith("20") else 1)
        s = time.perf_counter(); work(); times[name].append((time.perf_counter() - s) / chunks * 1e6)
for name, t in times.items():
    m = statistics.median(t[1:]); print(f"{name:40} {m:6.2f} us/chunk ({min(t[1:]):.2f}-{max(t[1:]):.2f}) | {32000 / m:9,.0f}x real time")
print("load average", round(os.getloadavg()[0]))
