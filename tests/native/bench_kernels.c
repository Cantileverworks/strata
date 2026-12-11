/* Matmul throughput on realistic shapes (Qwen2.5-7B FFN).
 * Build: clang -O2 -w bench_kernels.c -o bench_kernels */
#include "../../src/native/strata_native.c"

static uint32_t rng = 99;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

static void bench(int type, int64_t rows, int64_t cols, int ntok, int reps) {
    int64_t rb = st_row_bytes(type, cols);
    uint8_t* w = st_alloc_u8(rb * rows);
    for (int64_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
    /* keep scales finite */
    int64_t bb = type_block_bytes(type);
    for (int64_t b = 0; b < rb * rows / bb; b++) {
        uint8_t* x = w + b * bb;
        uint16_t h = f32_to_fp16(0.01f);
        if (type == ST_Q6_K) memcpy(x + 208, &h, 2);
        else { memcpy(x, &h, 2); if (type == ST_Q4_K || type == ST_Q5_K) memcpy(x + 2, &h, 2); }
    }
    float* x = st_alloc_f32(cols * ntok);
    float* y = st_alloc_f32(rows * ntok);
    for (int64_t i = 0; i < cols * ntok; i++) x[i] = (rnd() % 1000) / 1000.f - 0.5f;
    st_matmul(w, type, rows, cols, x, y, ntok);
    double t0 = st_now_ms();
    for (int r = 0; r < reps; r++) st_matmul(w, type, rows, cols, x, y, ntok);
    double ms = (st_now_ms() - t0) / reps;
    double gbs = (double)rb * rows / (ms / 1000.0) / 1e9;
    double gflops = 2.0 * rows * cols * ntok / (ms / 1000.0) / 1e9;
    printf("%-5s %6lldx%-6lld ntok=%-3d %8.3f ms  %6.1f GB/s  %7.1f GFLOP/s\n", st_type_name(type), (long long)rows, (long long)cols, ntok, ms, gbs, gflops);
    st_free_u8(w); st_free_f32(x); st_free_f32(y);
}

/* Q4_K against its 8-row repacked layout: same results, and the speed of each */
static void bench_repack(int64_t rows, int64_t cols, int ntok, int reps) {
    int type = ST_Q4_K;
    int64_t rb = st_row_bytes(type, cols);
    uint8_t* w = st_alloc_u8(rb * rows);
    for (int64_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
    for (int64_t b = 0; b < rb * rows / 144; b++) {
        uint16_t h = f32_to_fp16(0.001f * (1 + rnd() % 50)), m = f32_to_fp16(0.0005f * (1 + rnd() % 50));
        memcpy(w + b * 144, &h, 2); memcpy(w + b * 144 + 2, &m, 2);
    }
    int rtype = st_repack_type(type);
    uint8_t* wr = st_repack(w, type, rows, cols);
    float* x = st_alloc_f32(cols * ntok);
    float* y0 = st_alloc_f32(rows * ntok);
    float* y1 = st_alloc_f32(rows * ntok);
    for (int64_t i = 0; i < cols * ntok; i++) x[i] = (rnd() % 1000) / 1000.f - 0.5f;
    st_matmul(w, type, rows, cols, x, y0, ntok);
    st_matmul(wr, rtype, rows, cols, x, y1, ntok);
    double maxd = 0, maxv = 0;
    for (int64_t i = 0; i < rows * ntok; i++) { double d = fabs(y0[i] - y1[i]); if (d > maxd) maxd = d; if (fabs(y0[i]) > maxv) maxv = fabs(y0[i]); }
    double ms[2];
    for (int k = 0; k < 2; k++) {
        double t0 = st_now_ms();
        for (int r = 0; r < reps; r++) st_matmul(k ? wr : w, k ? rtype : type, rows, cols, x, k ? y1 : y0, ntok);
        ms[k] = (st_now_ms() - t0) / reps;
    }
    printf("%6lldx%-6lld ntok=%-3d  Q4_K %8.3f ms  Q4_Kx8 %8.3f ms  (%.2fx)  max diff %.1e of %.1e\n", (long long)rows, (long long)cols, ntok,
           ms[0], ms[1], ms[0] / ms[1], maxd, maxv);
    st_free_u8(w); st_free_u8(wr); st_free_f32(x); st_free_f32(y0); st_free_f32(y1);
}

int main(int argc, char** argv) {
    st_threads_init(argc > 1 ? atoi(argv[1]) : 0);
    if (argc > 2) {
        bench_repack(18944, 3584, 1, 20); bench_repack(3584, 18944, 1, 20);
        bench_repack(512, 3584, 3, 50); bench_repack(18944, 3584, 7, 5);
        bench_repack(18944, 3584, 32, 3); bench_repack(3584, 18944, 32, 3); bench_repack(18944, 3584, 128, 2);
        return 0;
    }
    printf("threads=%d avx2=%d\n", st_threads_count(), st_cpu_avx2());
    bench(ST_Q4_K, 18944, 3584, 1, 20);
    bench(ST_Q6_K, 3584, 18944, 1, 20);
    bench(ST_Q8_0, 18944, 3584, 1, 10);
    bench(ST_Q4_0, 18944, 3584, 1, 10);
    bench(ST_Q4_K, 18944, 3584, 32, 3);
    bench(ST_Q6_K, 3584, 18944, 32, 3);
    bench(ST_Q4_K, 18944, 3584, 128, 2);
    return 0;
}
