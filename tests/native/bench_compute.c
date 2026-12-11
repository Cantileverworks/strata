#include "../../src/native/strata_native.c"
static uint32_t rng = 7;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static void run(int type, int64_t rows, int64_t cols) {
    int64_t rb = st_row_bytes(type, cols);
    uint8_t* w = st_alloc_u8(rb * rows);
    for (int64_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
    float* x = st_alloc_f32(cols); float* y = st_alloc_f32(rows);
    for (int i = 0; i < cols; i++) x[i] = 0.1f;
    for (int r = 0; r < 50; r++) st_matmul(w, type, rows, cols, x, y, 1);
    double t0 = st_now_ms(); int reps = 2000;
    for (int r = 0; r < reps; r++) st_matmul(w, type, rows, cols, x, y, 1);
    double ms = (st_now_ms() - t0) / reps;
    printf("%-5s in-cache %.0f KB: %.1f GB/s per %d threads (%.1f GB/s/thread)\n", st_type_name(type), rb * rows / 1024.0, rb * rows / (ms / 1000) / 1e9, st_threads_count(), rb * rows / (ms / 1000) / 1e9 / st_threads_count());
}
int main(int argc, char** argv) { st_threads_init(atoi(argv[1])); run(ST_Q4_K, 512, 3584); run(ST_Q6_K, 512, 3584); run(ST_Q8_0, 512, 3584); run(ST_Q4_0, 512, 3584); return 0; }
