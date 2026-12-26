/* Prints the chance of speech in each 32 ms chunk of 16 kHz mono float audio read from stdin.
 *
 * clang examples/score.c -Ibuild -Lbuild -lvad -Wl,-rpath,build -o build/score
 * build/score build/vad-16k.f32 < audio.f32
 */
#include <stdio.h>
#include <stdlib.h>
#include "vad.h"

enum { MODEL_FLOATS = 272897, CHUNK = 512, STREAM = 320 };

int main(int argc, char **argv) {
    static float model[MODEL_FLOATS + 1];
    float stream[STREAM] = {0}; /* zero it again to start a new recording */
    float chunk[CHUNK], chance;
    FILE *file = argc == 2 ? fopen(argv[1], "rb") : NULL;
    if (!file || fread(model, sizeof(float), MODEL_FLOATS + 1, file) != MODEL_FLOATS) {
        fprintf(stderr, "usage: score vad-16k.f32 < audio.f32\n");
        return 1;
    }
    fclose(file);
    while (fread(chunk, sizeof(float), CHUNK, stdin) == CHUNK) {
        uint32_t status = vad_run(model, MODEL_FLOATS, stream, STREAM, chunk, CHUNK, &chance, 1);
        if (status != 0 || blood_last_trap_code() != 0) {
            fprintf(stderr, "vad_run failed: status %u, trap %d\n", status, blood_last_trap_code());
            return 1;
        }
        printf("%.9g\n", chance);
    }
    return 0;
}
