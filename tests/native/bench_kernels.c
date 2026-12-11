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

/* Read bandwidth the threads reach on a buffer far bigger than the caches: the
 * ceiling for one-token matmuls, which read every weight once. */
typedef struct { const __m256i* p; int64_t n; int64_t sums[ST_MAX_THREADS * 8]; } bw_ctx;
AVX2 static void bw_task(void* c_, int64_t i0, int64_t i1, int tid) {
    bw_ctx* c = (bw_ctx*)c_;
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (int64_t i = i0; i < i1; i += 4) {
        a0 = _mm256_add_epi64(a0, _mm256_load_si256(c->p + i));
        a1 = _mm256_add_epi64(a1, _mm256_load_si256(c->p + i + 1));
        a2 = _mm256_add_epi64(a2, _mm256_load_si256(c->p + i + 2));
        a3 = _mm256_add_epi64(a3, _mm256_load_si256(c->p + i + 3));
    }
    __m256i s = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    c->sums[tid * 8] += _mm256_extract_epi64(s, 0) + _mm256_extract_epi64(s, 3);
}
static void bench_bw(void) {
    int64_t bytes = (int64_t)1 << 30;
    uint8_t* buf = st_alloc_u8(bytes);
    memset(buf, 1, (size_t)bytes);
    static bw_ctx c;
    c.p = (const __m256i*)buf;
    c.n = bytes / 32;
    st_parallel(bw_task, &c, c.n, 4096);
    double t0 = st_now_ms();
    for (int r = 0; r < 5; r++) st_parallel(bw_task, &c, c.n, 4096);
    double ms = (st_now_ms() - t0) / 5;
    printf("RAM read: %.1f GB/s with %d threads\n", bytes / (ms / 1000.0) / 1e9, st_threads_count());
    st_free_u8(buf);
}

/* One generated token of Qwen2.5-7B Q4_K_M, matmuls only: 28 layers of real
 * shapes and types (Q4_K repacked as at load, Q6_K as stored) and the Q6_K head,
 * each layer its own memory, so nothing is cached between tokens. */
static uint8_t* make_weights(int type, int64_t rows, int64_t cols, int* out_type) {
    int64_t rb = st_row_bytes(type, cols);
    uint8_t* w = st_alloc_u8(rb * rows);
    for (int64_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
    int64_t bb = type_block_bytes(type);
    for (int64_t b = 0; b < rb * rows / bb; b++) {
        uint8_t* x = w + b * bb;
        uint16_t h = f32_to_fp16(0.001f * (1 + rnd() % 50)), m = f32_to_fp16(0.0005f * (1 + rnd() % 50));
        if (type == ST_Q6_K) memcpy(x + 208, &h, 2);
        else { memcpy(x, &h, 2); memcpy(x + 2, &m, 2); }
    }
    *out_type = type;
    uint8_t* r = st_repack(w, type, rows, cols);
    if (r) { st_free_u8(w); *out_type = st_repack_type(type); return r; }
    return w;
}
static void bench_decode(int reps) {
    enum { L = 28 };
    const int64_t dim = 3584, kv = 512, ffn = 18944, vocab = 152064;
    struct { int64_t rows, cols; int type; } shp[7] = {
        { dim, dim, ST_Q4_K }, { kv, dim, ST_Q4_K }, { kv, dim, ST_Q6_K }, { dim, dim, ST_Q4_K },
        { ffn, dim, ST_Q4_K }, { ffn, dim, ST_Q4_K }, { dim, ffn, ST_Q6_K } };
    const char* names[7] = { "q", "k", "v", "o", "gate", "up", "down" };
    uint8_t* w[L][7]; int t[L][7];
    int64_t bytes = 0, per[7] = { 0 };
    for (int l = 0; l < L; l++)
        for (int k = 0; k < 7; k++) {
            w[l][k] = make_weights(shp[k].type, shp[k].rows, shp[k].cols, &t[l][k]);
            per[k] = st_row_bytes(shp[k].type, shp[k].cols) * shp[k].rows;
            bytes += per[k];
        }
    int th; uint8_t* head = make_weights(ST_Q6_K, vocab, dim, &th);
    int64_t head_bytes = st_row_bytes(ST_Q6_K, dim) * vocab;
    bytes += head_bytes;
    float* x = st_alloc_f32(ffn);
    float* y = st_alloc_f32(vocab);
    for (int64_t i = 0; i < ffn; i++) x[i] = getenv("BK_CONST") ? 0.01f : (rnd() % 1000) / 1000.f - 0.5f;
    double ms_k[8] = { 0 };
    double best = 1e30;
    for (int r = 0; r < reps; r++) {
        double t0 = st_now_ms();
        for (int l = 0; l < L; l++)
            for (int k = 0; k < 7; k++) {
                double a = st_now_ms();
                st_matmul(w[l][k], t[l][k], shp[k].rows, shp[k].cols, x, y, 1);
                ms_k[k] += st_now_ms() - a;
            }
        double a = st_now_ms();
        st_matmul(head, th, vocab, dim, x, y, 1);
        ms_k[7] += st_now_ms() - a;
        double ms = st_now_ms() - t0;
        if (ms < best) best = ms;
    }
    printf("decode, matmuls only: best %.1f ms/token = %.2f tok/s, %.1f GB/s (%.2f GB per token)\n",
           best, 1000.0 / best, bytes / (best / 1000.0) / 1e9, bytes / 1e9);
    for (int k = 0; k < 8; k++) {
        int64_t b = k < 7 ? per[k] * L : head_bytes;
        double ms = ms_k[k] / reps;
        printf("  %-5s %7.1f ms/token  %5.1f GB/s  (%lld KB each)\n", k < 7 ? names[k] : "head", ms, b / (ms / 1000.0) / 1e9,
               (long long)((k < 7 ? per[k] : head_bytes) / 1024));
    }
}

int main(int argc, char** argv) {
    st_threads_init(argc > 1 ? atoi(argv[1]) : 0);
    if (argc > 2 && strcmp(argv[2], "decode") == 0) { bench_decode(argc > 3 ? atoi(argv[3]) : 8); return 0; }
    if (argc > 2 && strcmp(argv[2], "bw") == 0) {
        /* one-token matmuls against the RAM ceiling */
        bench_bw();
        bench(ST_Q4_K, 18944, 3584, 1, 20);
        bench_repack(18944, 3584, 1, 20);
        bench(ST_Q6_K, 3584, 18944, 1, 20);
        bench(ST_Q6_K, 152064, 3584, 1, 5);
        return 0;
    }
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
