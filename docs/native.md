# Native library

`sh build.sh` makes `build/libvad.dylib` on macOS or `build/libvad.so` on Linux, and the header `build/vad.h`. The npm
package does not include them. There is a complete program in [C](../examples/score.c) and one in
[Python](../examples/vad.py).

## Functions

| Function | What it scores |
|---|---|
| `vad_run` | The next chunks of one stream |
| `vad_run_many` | The next chunk of each of many streams. Multiples of four are the most efficient |
| `vad_run_parallel` | A long recording, on several cores |

Measure `vad_run_parallel` on your server before you choose it. On a two-core AMD server it was no faster than `vad_run`.

## Arguments

All lengths count floats, not bytes.

| Argument | What it is |
|---|---|
| `model` | The contents of `vad-16k.f32` or `vad-8k.f32`. Threads can share it |
| `stream` | 320 floats that you keep for each stream. Set them to zero to start a new recording or to change the model |
| `samples` | Mono audio from -1 to 1, in chunks of 512 samples at 16 kHz or 256 at 8 kHz |
| `chances` | Where the function writes the probability of speech, one float per chunk |

- `vad_run_many` takes the streams one after another, and one chunk per stream in the same order.
- `stream` and `chances` must not overlap any other argument.
- Two calls must not use the same stream at the same time.

## Errors

A call worked if it returned 0 and `blood_last_trap_code()` is also 0. Check both on the thread that made the call.

| Status | Meaning |
|---|---|
| 1 | `model` does not belong to this version |
| 2 | `stream`, `samples` or `chances` has the wrong length |
| 3 | A sample is NaN, infinite or beyond 32768 in size |

After status 1, 2 or 3, the stream is unchanged. If `blood_last_trap_code()` is not 0, an argument broke the rules above or
the library failed. Ignore the status and set the stream to zero.
