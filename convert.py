"""Repacks silero_vad.onnx into the flat float32 buffers vad.blood reads: vad-16k.f32 and vad-8k.f32.

Usage: convert.py path/to/silero_vad.onnx build
"""
import hashlib, sys
from pathlib import Path
import numpy as np, onnx
from onnx import numpy_helper

# Winograd F(4, 3): four output frames of a three-tap convolution from six products instead of twelve.
WINOGRAD = np.array([[1 / 4, 0, 0], [-1 / 6, -1 / 6, -1 / 6], [-1 / 6, 1 / 6, -1 / 6], [1 / 24, 1 / 12, 1 / 6], [1 / 24, -1 / 12, 1 / 6], [0, 0, 1]])
TWIDDLES_AT, SPLIT_AT, ENCODER_AT = 256, 510, 768  # as in fft.blood
LAYOUT, LAYOUT_AT, RATE_AT = 20262.0, 508, 509  # as in vad.blood
# silero_vad.onnx from silero-vad at commit 446da2a. Another version may have another shape or meaning.
SOURCE_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
SIZES = {"16k": 272897, "8k": 223745}

def branches(path):
    """The combined model holds one network per sample rate, in the two branches of an If."""
    [choice] = [n for n in onnx.load(path).graph.node if n.op_type == "If"]
    for attribute in choice.attribute:
        tensors = {i.name: numpy_helper.to_array(i) for i in attribute.g.initializer}
        rate = next(iter(tensors)).split("/")[0]
        yield rate, {name.removeprefix(f"{rate}/"): value for name, value in tensors.items()}

def fourier_tables(basis):
    """Checks that the STFT matrix is a windowed DFT, because vad.blood replaces it with an FFT."""
    size = basis.shape[1]
    window, angle = basis[0], 2 * np.pi * np.arange(size // 2 + 1)[:, None] * np.arange(size) / size
    error = abs(basis - np.concatenate([window * np.cos(angle), -window * np.sin(angle)])).max()
    if error > 1e-6:
        raise SystemExit(f"The STFT matrix is not a windowed DFT (off by {error:.2e}).")
    turns = lambda count, steps: np.exp(-2j * np.pi * np.arange(count)[:, None] * steps)
    pairs = lambda z: np.stack([z.real, z.imag], -1).ravel()
    passes = [pairs(turns(n // 4, np.array([1, 2, 3]) / n)) for n in (size // 2, size // 8, size // 32)]
    tables = np.zeros(ENCODER_AT)
    for at, values in ((0, window), (TWIDDLES_AT, np.concatenate(passes)), (SPLIT_AT, pairs(turns(size // 2 + 1, np.array([1 / size]))))):
        tables[at : at + values.size] = values
    return tables

def panels(rows):
    """rows x outputs, cut into blocks of 64 outputs that are contiguous in memory."""
    count, outputs = rows.shape
    return rows.reshape(count, outputs // 64, 64).transpose(1, 0, 2).ravel()

def pack(values):
    def conv(index, taps):
        weight = values[f"encoder.{index}.reparam_conv.weight"][:, :, taps]  # outputs, inputs, taps
        return [panels(weight.transpose(2, 1, 0).reshape(-1, weight.shape[0])), values[f"encoder.{index}.reparam_conv.bias"]]
    products = np.einsum("pt,oit->pio", WINOGRAD, values["encoder.0.reparam_conv.weight"].astype(np.float64))
    parts = [
        fourier_tables(values["stft.forward_basis_buffer"][:, 0, :].astype(np.float64)),
        *map(panels, products), values["encoder.0.reparam_conv.bias"],
        *conv(1, [0, 1, 2]),
        *conv(2, [1, 2]),  # one output frame, whose first tap only reads padding
        *conv(3, [1]),  # one input frame, so the outer taps only read padding
        panels(np.concatenate([values["decoder.rnn.weight_ih"], values["decoder.rnn.weight_hh"]], 1).T),
        values["decoder.rnn.bias_ih"] + values["decoder.rnn.bias_hh"],
        values["decoder.decoder.2.weight"].ravel(), values["decoder.decoder.2.bias"],
    ]
    return np.concatenate([np.asarray(p, dtype="<f4").ravel() for p in parts])

source, target = Path(sys.argv[1]), Path(sys.argv[2])
if (digest := hashlib.sha256(source.read_bytes()).hexdigest()) != SOURCE_SHA256:
    raise SystemExit(f"Expected silero_vad.onnx with SHA-256 {SOURCE_SHA256}, got {digest}.")
target.mkdir(parents=True, exist_ok=True)
for rate, values in branches(source):
    flat = pack(values)
    flat[LAYOUT_AT], flat[RATE_AT] = LAYOUT, int(rate.removesuffix("k")) * 1000
    if flat.size != SIZES[rate] or not np.isfinite(flat).all():
        raise SystemExit(f"The {rate} model did not repack as expected.")
    (target / f"vad-{rate}.f32").write_bytes(flat.tobytes())
    print(f"vad-{rate}.f32: {flat.size} floats")
