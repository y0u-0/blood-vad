"""Records what silero-vad's own Python package returns, for test/*.test.js to compare with."""
import json, random, sys, wave
from pathlib import Path
import numpy as np, torch
source, audio_dir, out = map(Path, sys.argv[1:4])
sys.path.insert(0, str(source / "src"))
from silero_vad import VADIterator, get_speech_timestamps, get_speech_timestamps_from_probs, load_silero_vad
torch.set_num_threads(1)
random.seed(5)

def probabilities():
    """Runs of speech, silence and in-between values, so every branch of the state machine is reached."""
    values = []
    for _ in range(random.randint(0, 14)):
        low, high = random.choice([(0.5, 1), (0, 0.35), (0.3, 0.55), (0, 1)])
        values += [round(random.uniform(low, high), 3) for _ in range(random.choice([1, 2, 4, 5, 9, 30]))]
    return values

NAMES = {"sampling_rate": "sampleRate", "threshold": "threshold", "min_speech_duration_ms": "minSpeechDurationMs", "max_speech_duration_s": "maxSpeechDurationS",
         "min_silence_duration_ms": "minSilenceDurationMs", "speech_pad_ms": "speechPadMs", "return_seconds": "returnSeconds", "time_resolution": "timeResolution",
         "neg_threshold": "negThreshold", "min_silence_at_max_speech": "minSilenceAtMaxSpeechMs", "use_max_poss_sil_at_max_speech": "useLongestSilenceAtMaxSpeech",
         "audio_length_samples": "audioLength", "step": "step"}
def options(count):
    chosen = {"sampling_rate": random.choice([8000, 16000]), "threshold": random.choice([0.5, 0.3, 0.1, 0.7]), "min_speech_duration_ms": random.choice([250, 0, 64, 90]),
              "min_silence_duration_ms": random.choice([100, 0, 33, 500, 2000]), "speech_pad_ms": random.choice([30, 0, 45, 200, 33])}
    if random.random() < 0.6: chosen["max_speech_duration_s"] = random.choice([0.5, 1, 2, 3.3])
    if random.random() < 0.3: chosen["neg_threshold"] = random.choice([0.05, 0.2, 0.45])
    if random.random() < 0.3: chosen["min_silence_at_max_speech"] = random.choice([0, 32, 98, 200])
    if random.random() < 0.4: chosen["use_max_poss_sil_at_max_speech"] = False
    if random.random() < 0.4: chosen.update(return_seconds=True, time_resolution=random.choice([0, 1, 2, 3]))
    elif random.random() < 0.2: chosen["step"] = random.choice([2, 3])
    if random.random() < 0.3 and count: chosen["audio_length_samples"] = count * (512 if chosen["sampling_rate"] == 16000 else 256) - random.randint(0, 255)
    return chosen
renamed = lambda o: {NAMES[k]: v for k, v in o.items()}

scripted = []
for _ in range(1500):
    p = probabilities(); o = options(len(p))
    scripted.append({"probabilities": p, "options": renamed(o), "segments": get_speech_timestamps_from_probs(p, **o)})

recordings = []
model = load_silero_vad(onnx=True)
for rate in (16000, 8000):
    name = f"speech-{rate // 1000}k.wav"
    with wave.open(str(audio_dir / f"silero-{rate // 1000}k.wav")) as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), np.int16)[: rate * 15 + 77]  # ends inside a chunk
    with wave.open(str(out / name), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate); f.writeframes(pcm.tobytes())
    audio = torch.from_numpy(pcm.astype(np.float32) / 32768)
    chunk = rate * 32 // 1000
    cases = []
    for o in ({}, {"threshold": 0.3}, {"max_speech_duration_s": 2.0}, {"max_speech_duration_s": 2.0, "use_max_poss_sil_at_max_speech": False}, {"return_seconds": True}, {"min_silence_duration_ms": 400, "speech_pad_ms": 100}):
        cases.append({"options": renamed(o), "segments": get_speech_timestamps(audio, model, sampling_rate=rate, **o)})
    live = []
    for o in ({}, {"threshold": 0.15}, {"speech_pad_ms": 200, "min_silence_duration_ms": 300}):
        for seconds in (False, True):
            iterator, events = VADIterator(model, sampling_rate=rate, **o), []
            for i in range(0, len(audio) - chunk + 1, chunk):
                event = iterator(audio[i : i + chunk], return_seconds=seconds, time_resolution=2)
                if event: events.append({"chunk": i // chunk, **event})
            live.append({"options": renamed(o), "returnSeconds": seconds, "events": events})
    recordings.append({"file": name, "rate": rate, "probabilities": model.audio_forward(audio, rate)[0].tolist(), "segments": cases, "live": live})
rounding = [[x, d, round(x, d)] for d in (0, 1, 2, 3) for x in [k / 16000 for k in range(0, 48000, 250)] + [k / 8 for k in range(40)] + [random.random() * 100 for _ in range(100)]]
(out / "fixtures.json").write_text(json.dumps({"scripted": scripted, "recordings": recordings, "rounding": rounding}))
print(len(scripted), "scripted cases,", sum(bool(c["segments"]) for c in scripted), "with speech;", len(rounding), "roundings")
