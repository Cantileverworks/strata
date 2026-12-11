/* Streams through many distinct weight matrices, like a real forward pass. */
#include "../../src/native/strata_native.c"
int main(int argc, char** argv) {
    st_threads_init(argc > 1 ? atoi(argv[1]) : 0);
    int nmat = argc > 2 ? atoi(argv[2]) : 28;
    int64_t rows = 18944, cols = 3584; int type = ST_Q4_K;
    int64_t rb = st_row_bytes(type, cols);
    uint8_t* w[64];
    for (int m = 0; m < nmat; m++) {
        w[m] = st_alloc_u8(rb * rows);
        for (int64_t b = 0; b < rb * rows / 144; b++) { uint16_t h = f32_to_fp16(0.01f); memcpy(w[m] + b * 144, &h, 2); memcpy(w[m] + b * 144 + 2, &h, 2); }
    }
    float* x = st_alloc_f32(cols); float* y = st_alloc_f32(rows);
    for (int i = 0; i < cols; i++) x[i] = 0.1f;
    for (int m = 0; m < nmat; m++) st_matmul(w[m], type, rows, cols, x, y, 1);
    double t0 = st_now_ms();
    int reps = 3;
    for (int r = 0; r < reps; r++) for (int m = 0; m < nmat; m++) st_matmul(w[m], type, rows, cols, x, y, 1);
    double ms = st_now_ms() - t0;
    printf("threads=%d %d matrices (%.0f MB): %.1f GB/s\n", st_threads_count(), nmat, rb * rows * nmat / 1e6, (double)rb * rows * nmat * reps / (ms / 1000) / 1e9);
    return 0;
}
