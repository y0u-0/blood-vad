"""Voice detection from Python with the native library. Needs NumPy.

python examples/vad.py build/libvad.so build/vad-16k.f32 recording.wav
"""
import ctypes, sys, wave
import numpy as np

FLOATS, SIZE = ctypes.POINTER(ctypes.c_float), ctypes.c_size_t


class Model:
    """The library and one model. Load it once and share it between threads."""

    def __init__(self, library, model):
        self.library = ctypes.CDLL(library)
        self.library.vad_run.argtypes = [FLOATS, SIZE] * 4
        self.library.vad_run.restype = ctypes.c_uint32
        self.weights = np.fromfile(model, np.float32)
        self.chunk = 512 if self.weights[509] == 16000 else 256


class Vad:
    """One audio stream. Pass it whole chunks of int16 audio, in order."""

    def __init__(self, model):
        self.model, self.stream = model, np.zeros(320, np.float32)

    def run(self, pcm):
        samples = pcm.astype(np.float32) / 32768
        chances = np.empty(len(samples) // self.model.chunk, np.float32)
        arrays = (self.model.weights, self.stream, samples, chances)
        status = self.model.library.vad_run(*(part for a in arrays for part in (a.ctypes.data_as(FLOATS), a.size)))
        if status or self.model.library.blood_last_trap_code():
            raise ValueError(f"vad_run refused the audio with status {status}")
        return chances


if __name__ == "__main__":
    library, model, recording = sys.argv[1:]
    with wave.open(recording) as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), np.int16)
    vad = Vad(Model(library, model))
    for at in range(0, len(pcm) - vad.model.chunk + 1, vad.model.chunk):
        [chance] = vad.run(pcm[at : at + vad.model.chunk])
        print(f"{at / vad.model.chunk * 0.032:.2f} s: {chance:.3f}")
