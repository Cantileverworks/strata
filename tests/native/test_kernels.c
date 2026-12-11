/* Checks every SIMD dot product against the scalar dequantize-then-dot reference,
 * plus attention over pages against a naive implementation.
 * Build: clang -O2 -I../../src/native test_kernels.c -o test_kernels */
#include "../../src/native/strata_native.c"

static uint32_t rng = 12345;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static float rndf(void) { return (rnd() % 20001) / 10000.f - 1.f; }

static void set_f16(uint8_t* p, float v) { uint16_t h = f32_to_fp16(v); memcpy(p, &h, 2); }

/* random but well-formed blocks: random bytes, then sane scale fields */
static void fill_blocks(int type, uint8_t* w, int64_t n) {
    int64_t bytes = st_row_bytes(type, n), bb = type_block_bytes(type);
    for (int64_t i = 0; i < bytes; i++) w[i] = (uint8_t)rnd();
    for (int64_t b = 0; b < bytes / bb; b++) {
        uint8_t* x = w + b * bb;
        float d = 0.001f + (rnd() % 1000) / 100000.f;
        switch (type) {
            case ST_Q4_0: case ST_Q5_0: case ST_Q8_0: set_f16(x, d); break;
            case ST_Q4_1: case ST_Q5_1: set_f16(x, d); set_f16(x + 2, -d * 4); break;
            case ST_Q4_K: case ST_Q5_K: set_f16(x, d); set_f16(x + 2, d / 2); break;
            case ST_Q6_K: set_f16(x + 208, d); break;
            case ST_Q2_K: set_f16(x + 80, d); set_f16(x + 82, d / 2); break;
            case ST_Q3_K: set_f16(x + 108, d); break;
        }
    }
    if (type == ST_F16) for (int64_t i = 0; i < n; i++) set_f16(w + 2 * i, rndf());
    if (type == ST_F32) for (int64_t i = 0; i < n; i++) ((float*)w)[i] = rndf();
    if (type == ST_BF16) for (int64_t i = 0; i < n; i++) { float f = rndf(); uint32_t u; memcpy(&u, &f, 4); uint16_t h = u >> 16; memcpy(w + 2 * i, &h, 2); }
}

static int fails = 0;

static void check_type(int type) {
    const int64_t cols = 3584, rows = 37;
    const int ntok = 13;  /* exercises the 4-token kernels and the single-token tail */
    uint8_t* w = st_alloc_u8(st_row_bytes(type, cols) * rows);
    for (int r = 0; r < rows; r++) fill_blocks(type, w + r * st_row_bytes(type, cols), cols);
    float* x = st_alloc_f32(cols * ntok);
    for (int i = 0; i < cols * ntok; i++) x[i] = rndf();
    float* y = st_alloc_f32(rows * ntok);
    st_matmul(w, type, rows, cols, x, y, ntok);
    double maxrel = 0;
    for (int t = 0; t < ntok; t++) {
        for (int r = 0; r < rows; r++) {
            float ref = dot_generic(type, w + r * st_row_bytes(type, cols), x + t * cols, cols);
            /* scale-aware error: compare to the norm of the products */
            float* deq = st_alloc_f32(cols);
            st_dequant(w + r * st_row_bytes(type, cols), type, deq, cols);
            double mag = 0;
            for (int i = 0; i < cols; i++) mag += fabs(deq[i] * x[t * cols + i]);
            st_free_f32(deq);
            double rel = fabs(y[t * rows + r] - ref) / (mag + 1e-9);
            if (rel > maxrel) maxrel = rel;
        }
    }
    int ok = maxrel < 5e-3;
    if (!ok) fails++;
    printf("%-5s fmt=%d  max scaled err %.2e  %s\n", st_type_name(type), act_format(type), maxrel, ok ? "ok" : "FAIL");
    st_free_u8(w); st_free_f32(x); st_free_f32(y);
}

static void check_attention(int kv_type) {
    const int n_heads = 28, n_kv = 4, hd = 128, kv_dim = n_kv * hd, page = 16, n_ctx = 70, n_tok = 3;
    int n_pages = (n_ctx + page - 1) / page;
    float* K = st_alloc_f32((int64_t)n_ctx * kv_dim);
    float* V = st_alloc_f32((int64_t)n_ctx * kv_dim);
    for (int i = 0; i < n_ctx * kv_dim; i++) { K[i] = rndf(); V[i] = rndf(); }
    uint8_t* pages[16];
    int32_t types[16];
    int64_t rb = st_kv_row_bytes(kv_type, kv_dim);
    for (int p = 0; p < n_pages; p++) { pages[p] = st_alloc_u8(rb * page * 2); types[p] = kv_type; }
    for (int j = 0; j < n_ctx; j++) {
        st_kv_store(pages[j / page] + (j % page) * rb, kv_type, K + j * kv_dim, kv_dim);
        st_kv_store(pages[j / page] + (int64_t)page * rb + (j % page) * rb, kv_type, V + j * kv_dim, kv_dim);
    }
    float* q = st_alloc_f32(n_tok * n_heads * hd);
    float* out = st_alloc_f32(n_tok * n_heads * hd);
    for (int i = 0; i < n_tok * n_heads * hd; i++) q[i] = rndf();
    int32_t pos[3] = { n_ctx - 3, n_ctx - 2, n_ctx - 1 };
    float scale = 1.f / sqrtf((float)hd);
    st_attention(q, out, n_tok, pos, pages, types, page, n_heads, n_kv, hd, scale, 0);
    double maxerr = 0;
    float sc[128];
    for (int t = 0; t < n_tok; t++) for (int h = 0; h < n_heads; h++) {
        int kvh = h / (n_heads / n_kv);
        const float* qq = q + (t * n_heads + h) * hd;
        float mx = -1e30f, sum = 0;
        for (int j = 0; j <= pos[t]; j++) {
            float s = 0;
            for (int i = 0; i < hd; i++) s += qq[i] * K[j * kv_dim + kvh * hd + i];
            sc[j] = s * scale;
            if (sc[j] > mx) mx = sc[j];
        }
        for (int j = 0; j <= pos[t]; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
        for (int i = 0; i < hd; i++) {
            double o = 0;
            for (int j = 0; j <= pos[t]; j++) o += sc[j] / sum * V[j * kv_dim + kvh * hd + i];
            double e = fabs(o - out[(t * n_heads + h) * hd + i]);
            if (e > maxerr) maxerr = e;
        }
    }
    double tol = kv_type == ST_F32 ? 1e-4 : kv_type == ST_F16 ? 2e-3 : kv_type == ST_Q8_0 ? 2e-2 : 1.5e-1;
    int ok = maxerr < tol;
    if (!ok) fails++;
    printf("attention kv=%-5s max abs err %.2e  %s\n", st_type_name(kv_type), maxerr, ok ? "ok" : "FAIL");
}

static void check_convert_and_shift(void) {
    /* rope_shift by delta must equal roping at pos+delta */
    const int n_kv = 2, hd = 64, kv_dim = n_kv * hd, page = 4;
    float row[128], a[128], b[128];
    for (int i = 0; i < kv_dim; i++) row[i] = rndf();
    memcpy(a, row, sizeof row);
    memcpy(b, row, sizeof row);
    int32_t p5 = 5, p12 = 12;
    st_rope(a, 1, &p12, n_kv, hd, hd, 10000.f, 1.f, 1, NULL);
    st_rope(b, 1, &p5, n_kv, hd, hd, 10000.f, 1.f, 1, NULL);
    uint8_t* pg = st_alloc_u8(st_kv_row_bytes(ST_F32, kv_dim) * page * 2);
    st_kv_store(pg, ST_F32, b, kv_dim);
    st_kv_rope_shift(pg, ST_F32, page, 1, kv_dim, n_kv, hd, hd, 10000.f, 1.f, 1, 7, NULL);
    double e = 0;
    for (int i = 0; i < kv_dim; i++) { double d = fabs(((float*)pg)[i] - a[i]); if (d > e) e = d; }
    int ok = e < 1e-4;
    if (!ok) fails++;
    printf("rope shift max err %.2e  %s\n", e, ok ? "ok" : "FAIL");
}

static void check_silu(void) {
    int n = 100003;
    float* g = st_alloc_f32(n); float* u = st_alloc_f32(n); float* r = st_alloc_f32(n);
    for (int i = 0; i < n; i++) { g[i] = rndf() * 30; u[i] = rndf(); r[i] = g[i] / (1.f + expf(-g[i])) * u[i]; }
    st_silu_mul(g, u, n);
    double e = 0;
    for (int i = 0; i < n; i++) { double d = fabs(g[i] - r[i]) / (fabs(r[i]) + 1e-3); if (d > e) e = d; }
    int ok = e < 1e-4; if (!ok) fails++;
    printf("silu max rel err %.2e  %s\n", e, ok ? "ok" : "FAIL");
}

/* Q4_K repacked 8 rows at a time (st_repack) must give the Q4_K results */
static void check_repack(int ntok) {
    const int64_t rows = 72, cols = 1024;
    int64_t rb = st_row_bytes(ST_Q4_K, cols);
    uint8_t* w = st_alloc_u8(rb * rows);
    for (int r = 0; r < rows; r++) fill_blocks(ST_Q4_K, w + r * rb, cols);
    float* x = st_alloc_f32(cols * ntok);
    for (int i = 0; i < cols * ntok; i++) x[i] = rndf();
    float* ref = st_alloc_f32(rows * ntok);
    float* got = st_alloc_f32(rows * ntok);
    st_matmul(w, ST_Q4_K, rows, cols, x, ref, ntok);
    uint8_t* wr = st_repack(w, ST_Q4_K, rows, cols);
    if (!wr) { printf("repack Q4_K: not available (no AVX2)\n"); st_free_u8(w); return; }
    st_matmul(wr, st_repack_type(ST_Q4_K), rows, cols, x, got, ntok);
    double e = 0, mag = 0;
    for (int i = 0; i < rows * ntok; i++) { double d = fabs(got[i] - ref[i]); if (d > e) e = d; if (fabs(ref[i]) > mag) mag = fabs(ref[i]); }
    int ok = e <= 1e-5 * (mag + 1); if (!ok) fails++;
    printf("repack Q4_K ntok=%-3d max err %.2e of %.2e  %s\n", ntok, e, mag, ok ? "ok" : "FAIL");
    st_free_u8(w); st_free_u8(wr); st_free_f32(x); st_free_f32(ref); st_free_f32(got);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);   /* show progress even when piped */
    st_threads_init(0);
    check_repack(1); check_repack(3); check_repack(4); check_repack(37);
    printf("avx2=%d threads=%d cores=%d\n", st_cpu_avx2(), st_threads_count(), st_cpu_cores());
    int types[] = { ST_F32, ST_F16, ST_BF16, ST_Q4_0, ST_Q4_1, ST_Q5_0, ST_Q5_1, ST_Q8_0, ST_Q2_K, ST_Q3_K, ST_Q4_K, ST_Q5_K, ST_Q6_K };
    for (unsigned i = 0; i < sizeof types / sizeof types[0]; i++) check_type(types[i]);
    check_attention(ST_F32);
    check_attention(ST_F16);
    check_attention(ST_Q8_0);
    check_attention(ST_Q4_0);
    check_convert_and_shift();
    check_silu();
    printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails != 0;
}
