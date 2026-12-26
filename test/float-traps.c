/* Checks that no entry point raises a floating-point exception, on silence or on samples it refuses. Programs that
 * turn those exceptions into a crash must be able to use the library.
 *
 * clang test/float-traps.c -Ibuild -Lbuild -lvad -Wl,-rpath,"$PWD/build" -lm -o build/float-traps && build/float-traps
 */
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include "vad.h"

enum { MODEL_FLOATS = 272897, CHUNK = 512, STREAM = 320, CHUNKS = 40 };
static float model[MODEL_FLOATS], samples[CHUNKS * CHUNK], streams[CHUNKS * STREAM], chances[CHUNKS];

typedef uint32_t (*Run)(const float *, size_t, float *, size_t, const float *, size_t, float *, size_t);

static int check(const char *name, Run run, size_t state_length, float last, uint32_t expected) {
    samples[CHUNKS * CHUNK - 1] = last;
    if (feclearexcept(FE_ALL_EXCEPT)) return 1;
    uint32_t status = run(model, MODEL_FLOATS, streams, state_length, samples, CHUNKS * CHUNK, chances, CHUNKS);
    int trap = blood_last_trap_code();
    int flags = fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
    if (status == expected && !trap && !flags) return 0;
    fprintf(stderr, "%s with last sample %g returned %u (expected %u), trap %d, flags %x\n",
            name, last, status, expected, trap, flags);
    return 1;
}

int main(void) {
    FILE *file = fopen("build/vad-16k.f32", "rb");
    if (!file || fread(model, sizeof(float), MODEL_FLOATS, file) != MODEL_FLOATS) return 2;
    fclose(file);
    const float inputs[] = {0, NAN, INFINITY, FLT_MAX};
    int failed = 0;
    for (size_t i = 0; i < sizeof inputs / sizeof inputs[0]; i++) {
        uint32_t expected = i == 0 ? 0 : 3;
        failed |= check("vad_run", vad_run, STREAM, inputs[i], expected);
        failed |= check("vad_run_parallel", vad_run_parallel, STREAM, inputs[i], expected);
        failed |= check("vad_run_many", vad_run_many, CHUNKS * STREAM, inputs[i], expected);
    }
    if (!failed) puts("No floating-point exceptions.");
    return failed;
}
