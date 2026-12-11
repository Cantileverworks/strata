/* GPU mat-vec bandwidth per weight type, and per-dispatch overhead.
 * Build: clang -O2 -w bench_gpu.c -o bench_gpu */
#include "../../src/native/strata_native.c"
#include "../../src/native/strata_vk.c"

static uint32_t rng = 7;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

static void bench(int type, int64_t rows, int64_t cols, int ntok, int reps) {
    int64_t rb = st_row_bytes(type, cols);
    uint8_t* w = st_alloc_u8(rb * rows);
    for (int64_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)(rnd() & 0x3f);   /* small scales */
    int64_t gw = sv_upload_weights(w, type, rows, cols);
    int64_t gx = sv_alloc(cols * 4 * ntok), gy = sv_alloc(rows * 4 * ntok);
    sv_begin(); sv_matmul(gw, rows, cols, gx, 0, gy, 0, ntok, 0); sv_end();   /* warm up */
    sv_begin();
    for (int r = 0; r < reps; r++) { g_qc.valid = 0; sv_matmul(gw, rows, cols, gx, 0, gy, 0, ntok, 0); }
    sv_end();
    double ms = sv_last_ms() / reps;
    double gbs = sv_weight_bytes(type, rows, cols) / (ms * 1e6);
    double gflops = 2.0 * rows * cols * ntok / (ms * 1e6);
    printf("%-5s %6lldx%-6lld ntok=%-3d %7.3f ms  %6.1f GB/s  %7.1f GFLOP/s\n", st_type_name(type), (long long)rows, (long long)cols, ntok, ms, gbs, gflops);
    sv_free(gw); sv_free(gx); sv_free(gy); st_free_u8(w);
}

static void bench_attn(int n_tok, int n_ctx) {
    const int n_heads = 28, n_kv = 4, hd = 128, kv_dim = 512, ps = 64;
    int pages = (n_ctx + ps - 1) / ps;
    int64_t pool = sv_alloc((int64_t)pages * ps * kv_dim * 4);
    int32_t tab[1024];
    for (int i = 0; i < pages; i++) tab[i] = i;
    int64_t gt = sv_alloc(sizeof tab);
    sv_write(gt, 0, (uint8_t*)tab, sizeof tab);
    int64_t q = sv_alloc((int64_t)n_tok * n_heads * hd * 4), o = sv_alloc((int64_t)n_tok * n_heads * hd * 4);
    sv_begin(); sv_attention(q, 0, o, 0, pool, gt, 0, n_ctx - n_tok, n_tok, n_heads, n_kv, hd, ps, kv_dim, 0.08f, 1); sv_end();
    sv_begin();
    for (int r = 0; r < 10; r++) sv_attention(q, 0, o, 0, pool, gt, 0, n_ctx - n_tok, n_tok, n_heads, n_kv, hd, ps, kv_dim, 0.08f, 1);
    int ok = sv_end();
    printf("attention n_tok=%-3d ctx=%-5d %8.3f ms %s\n", n_tok, n_ctx, sv_last_ms() / 10, ok ? "" : sv_error());
    sv_free(pool); sv_free(gt); sv_free(q); sv_free(o);
}

int main(int argc, char** argv) {
    st_threads_init(0);
    if (!sv_init(-1)) { printf("no GPU: %s\n", sv_error()); return 1; }
    printf("GPU: %s\n", sv_device_name());
    if (argc > 1 && !strcmp(argv[1], "mm")) {   /* prompt matmuls, int8 and float */
        for (int on = 1; on >= 0; on--) {
            sv_set_int8(on);
            puts(sv_int8() ? "-- int8 --" : "-- float --");
            bench(ST_Q4_K, 18944, 3584, 512, 5); bench(ST_Q4_K, 3584, 18944, 512, 5);
            bench(ST_Q4_K, 3584, 3584, 512, 10); bench(ST_Q6_K, 3584, 18944, 512, 5);
            bench(ST_Q8_0, 18944, 3584, 512, 5); bench(ST_Q4_K, 18944, 3584, 64, 10);
        }
        return 0;
    }
    if (argc > 1) {
        bench_attn(1, 100); bench_attn(1, 500); bench_attn(1, 3000);
        bench_attn(64, 700); bench_attn(256, 512); bench_attn(256, 768); bench_attn(256, 2900);
        return 0;
    }
    int types[] = { ST_Q4_K, ST_Q6_K, ST_Q8_0, ST_Q4_0, ST_F16 };
    for (int i = 0; i < 5; i++) bench(types[i], 18944, 3584, 1, 50);
    bench(ST_Q4_K, 3584, 18944, 1, 50);
    bench(ST_Q4_K, 512, 3584, 1, 200);
    bench(ST_Q6_K, 152064, 3584, 1, 10);
    bench(ST_Q4_K, 18944, 3584, 256, 5);
    bench(ST_Q6_K, 18944, 3584, 256, 5);
    /* overhead: tiny dispatches */
    int64_t a = sv_alloc(4096), b = sv_alloc(4096);
    sv_begin();
    for (int i = 0; i < 1000; i++) sv_elt(0, a, 0, b, 0, 1024, 0);
    double t0 = st_now_ms();
    sv_end();
    printf("1000 tiny dispatches: %.3f ms GPU (%.1f us each)\n", sv_last_ms(), sv_last_ms());
    double t1 = st_now_ms();
    sv_begin();
    for (int i = 0; i < 1000; i++) sv_elt(0, a, 0, b, 0, 1024, 0);
    double rec = st_now_ms() - t1;
    sv_end();
    printf("recording 1000 dispatches: %.3f ms CPU\n", rec);
    (void)t0;
    sv_shutdown();
    return 0;
}
