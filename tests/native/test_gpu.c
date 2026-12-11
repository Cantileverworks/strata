/* Checks each Vulkan op against the CPU kernels.
 * Build: clang -O2 -w test_gpu.c -o test_gpu */
#include "../../src/native/strata_native.c"
#include "../../src/native/strata_vk.c"

static uint32_t rng = 4242;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static float rndf(void) { return (rnd() % 20001) / 10000.f - 1.f; }
static void set_f16(uint8_t* p, float v) { uint16_t h = f32_to_fp16(v); memcpy(p, &h, 2); }
static int fails;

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
}

static int64_t g_cols = 1024;
static void check_matmul(int type, int ntok) {
    const int64_t cols = g_cols, rows = 200;
    int64_t rb = st_row_bytes(type, cols);
    uint8_t* w = st_alloc_u8(rb * rows);
    for (int r = 0; r < rows; r++) fill_blocks(type, w + r * rb, cols);
    float* x = st_alloc_f32(cols * ntok);
    for (int i = 0; i < cols * ntok; i++) x[i] = rndf();
    float* ref = st_alloc_f32(rows * ntok);
    float* got = st_alloc_f32(rows * ntok);
    for (int t = 0; t < ntok; t++) for (int r = 0; r < rows; r++) ref[t * rows + r] = dot_generic(type, w + r * rb, x + t * cols, cols);
    int64_t gw = sv_upload_weights(w, type, rows, cols);
    int64_t gx = sv_alloc(cols * ntok * 4), gy = sv_alloc(rows * ntok * 4);
    sv_begin();
    sv_stage(gx, 0, (uint8_t*)x, cols * ntok * 4);
    sv_matmul(gw, rows, cols, gx, 0, gy, 0, ntok, 0);
    sv_fetch(gy, 0, (uint8_t*)got, rows * ntok * 4);
    int okr = sv_end();
    double maxrel = 0;
    for (int t = 0; t < ntok; t++) for (int r = 0; r < rows; r++) {
        float* deq = st_alloc_f32(cols);
        st_dequant(w + r * rb, type, deq, cols);
        double mag = 0;
        for (int i = 0; i < cols; i++) mag += fabs(deq[i] * x[t * cols + i]);
        st_free_f32(deq);
        double rel = fabs(got[t * rows + r] - ref[t * rows + r]) / (mag + 1e-9);
        if (rel > maxrel) maxrel = rel;
    }
    double tol = (type == ST_F32 || type == ST_F16 || type == ST_Q4_K || type == ST_Q5_K || type == ST_Q6_K || type == ST_Q4_0 || type == ST_Q8_0) ? 1e-4 : 1e-2;
    /* int8 activations: x is rounded to 1/254 of its block's largest value */
    int q8 = ntok > 4 && sv_int8() && type != ST_F32 && type != ST_F16;
    int mvq = ntok <= 4 && sv_int8() && (type == ST_Q4_K || type == ST_Q6_K) && !(getenv("STRATA_MVQ") && atoi(getenv("STRATA_MVQ")) == 0);
    if (q8 || mvq) tol = 4e-3;
    int ok = okr && maxrel < tol;
    if (!ok) fails++;
    printf("gpu %-4s %-5s ntok=%-4d cols=%-5lld max scaled err %.2e  %s\n",  mvq ? "mvq" : ntok <= 4 ? "mv" : q8 ? "mmq" : "mm", st_type_name(type), ntok, (long long)cols, maxrel, ok ? "ok" : "FAIL");
    sv_free(gw); sv_free(gx); sv_free(gy);
    st_free_u8(w); st_free_f32(x); st_free_f32(ref); st_free_f32(got);
}

static void check_norm_rope_elt(void) {
    const int n = 512, rows = 3, nh = 4, hd = 128;
    float x[3 * 512], w[512], ref[3 * 512], got[3 * 512];
    for (int i = 0; i < rows * n; i++) x[i] = rndf();
    for (int i = 0; i < n; i++) w[i] = rndf();
    st_rmsnorm(x, w, ref, n, rows, 1e-6f);
    int64_t gx = sv_alloc(sizeof x), gw = sv_alloc(sizeof w), go = sv_alloc(sizeof x);
    sv_write(gw, 0, (uint8_t*)w, sizeof w);
    sv_begin();
    sv_stage(gx, 0, (uint8_t*)x, sizeof x);
    sv_rmsnorm(gx, 0, gw, 0, go, 0, n, rows, 1e-6f);
    sv_fetch(go, 0, (uint8_t*)got, sizeof got);
    sv_end();
    double e = 0;
    for (int i = 0; i < rows * n; i++) { double d = fabs(got[i] - ref[i]); if (d > e) e = d; }
    int ok = e < 1e-4; if (!ok) fails++;
    printf("gpu rmsnorm max err %.2e  %s\n", e, ok ? "ok" : "FAIL");

    /* rope: 3 tokens x 4 heads x 128, neox, table from the CPU */
    int32_t pos[3] = { 5, 900, 31000 };
    memcpy(ref, x, sizeof x);
    st_rope(ref, rows, pos, nh, hd, hd, 1000000.f, 1.f, 1, NULL);
    float table[3 * 64 * 2];
    for (int t = 0; t < rows; t++) {
        float cs[64], sn[64];
        rope_angles(pos[t], hd, 1000000.f, 1.f, NULL, cs, sn);
        for (int i = 0; i < 64; i++) { table[(t * 64 + i) * 2] = cs[i]; table[(t * 64 + i) * 2 + 1] = sn[i]; }
    }
    int64_t gt = sv_alloc(sizeof table);
    sv_begin();
    sv_stage(gx, 0, (uint8_t*)x, sizeof x);
    sv_stage(gt, 0, (uint8_t*)table, sizeof table);
    sv_rope(gx, 0, gt, rows, nh, hd, hd, 1);
    sv_fetch(gx, 0, (uint8_t*)got, sizeof got);
    sv_end();
    e = 0;
    for (int i = 0; i < rows * n; i++) { double d = fabs(got[i] - ref[i]); if (d > e) e = d; }
    ok = e < 1e-5; if (!ok) fails++;
    printf("gpu rope max err %.2e  %s\n", e, ok ? "ok" : "FAIL");

    /* silu_mul and bias */
    float a[1000], b[1000], r2[1000], g2[1000];
    for (int i = 0; i < 1000; i++) { a[i] = rndf() * 8; b[i] = rndf(); r2[i] = a[i] / (1 + expf(-a[i])) * b[i]; }
    int64_t ga = sv_alloc(sizeof a), gb = sv_alloc(sizeof b);
    sv_begin();
    sv_stage(ga, 0, (uint8_t*)a, sizeof a);
    sv_stage(gb, 0, (uint8_t*)b, sizeof b);
    sv_elt(1, ga, 0, gb, 0, 1000, 0);
    sv_elt(2, ga, 0, gb, 0, 1000, 100);   /* += b[i % 100] */
    sv_fetch(ga, 0, (uint8_t*)g2, sizeof g2);
    sv_end();
    e = 0;
    for (int i = 0; i < 1000; i++) { double d = fabs(g2[i] - (r2[i] + b[i % 100])); if (d > e) e = d; }
    ok = e < 1e-5; if (!ok) fails++;
    printf("gpu silu_mul+bias max err %.2e  %s\n", e, ok ? "ok" : "FAIL");
}

static void check_attention_kv(int n_tok, int n_ctx, int n_heads, int n_kv, int hd, int kvt);
static void check_attention(int n_tok, int n_ctx) { check_attention_kv(n_tok, n_ctx, 28, 4, 128, ST_F16); }
static void check_attention_shape(int n_tok, int n_ctx, int n_heads, int n_kv, int hd) { check_attention_kv(n_tok, n_ctx, n_heads, n_kv, hd, ST_F16); }
static void check_attention_kv(int n_tok, int n_ctx, int n_heads, int n_kv, int hd, int kvt) {
    const int kv_dim = n_kv * hd, ps = 16;
    int n_pages = (n_ctx + ps - 1) / ps;
    float* K = st_alloc_f32((int64_t)n_ctx * kv_dim);
    float* Vv = st_alloc_f32((int64_t)n_ctx * kv_dim);
    for (int i = 0; i < n_ctx * kv_dim; i++) { K[i] = rndf(); Vv[i] = rndf(); }
    /* CPU reference with f16 pages */
    static uint8_t* pages[1024];
    static int32_t types[1024];
    int64_t rbb = st_kv_row_bytes(kvt, kv_dim);
    for (int p = 0; p < n_pages; p++) { pages[p] = st_alloc_u8(rbb * ps * 2); types[p] = kvt; }
    for (int j = 0; j < n_ctx; j++) {
        st_kv_store(pages[j / ps] + (j % ps) * rbb, kvt, K + j * kv_dim, kv_dim);
        st_kv_store(pages[j / ps] + (int64_t)ps * rbb + (j % ps) * rbb, kvt, Vv + j * kv_dim, kv_dim);
    }
    float* q = st_alloc_f32(n_tok * n_heads * hd);
    float* ref = st_alloc_f32(n_tok * n_heads * hd);
    float* got = st_alloc_f32(n_tok * n_heads * hd);
    for (int i = 0; i < n_tok * n_heads * hd; i++) q[i] = rndf();
    int32_t* pos = st_alloc_i32(n_tok);
    int pos0 = n_ctx - n_tok;
    for (int t = 0; t < n_tok; t++) pos[t] = pos0 + t;
    float scale = 1.f / sqrtf((float)hd);
    st_attention(q, ref, n_tok, pos, pages, types, ps, n_heads, n_kv, hd, scale, 0);

    /* GPU: pool with shuffled slots to exercise the page table */
    int64_t pool = sv_alloc((int64_t)(n_pages + 3) * sv_kv_page_bytes(kvt, ps, kv_dim));
    static int32_t tab[1024];
    for (int p = 0; p < n_pages; p++) tab[p] = (p * 7 + 3) % (n_pages + 3);
    /* make the mapping injective for this test */
    for (int p = 0; p < n_pages; p++) tab[p] = n_pages + 2 - p;
    int64_t gtab = sv_alloc(sizeof tab), gk = sv_alloc((int64_t)n_ctx * kv_dim * 4), gv = sv_alloc((int64_t)n_ctx * kv_dim * 4);
    int64_t gq = sv_alloc((int64_t)n_tok * n_heads * hd * 4), go = sv_alloc((int64_t)n_tok * n_heads * hd * 4);
    sv_write(gtab, 0, (uint8_t*)tab, sizeof tab);
    sv_begin();
    sv_stage(gk, 0, (uint8_t*)K, (int64_t)n_ctx * kv_dim * 4);
    sv_stage(gv, 0, (uint8_t*)Vv, (int64_t)n_ctx * kv_dim * 4);
    sv_stage(gq, 0, (uint8_t*)q, (int64_t)n_tok * n_heads * hd * 4);
    sv_kv_store(gk, 0, gv, 0, pool, gtab, 0, 0, n_ctx, ps, kv_dim, kvt);
    sv_attention(gq, 0, go, 0, pool, gtab, 0, pos0, n_tok, n_heads, n_kv, hd, ps, kv_dim, scale, kvt);
    sv_fetch(go, 0, (uint8_t*)got, (int64_t)n_tok * n_heads * hd * 4);
    int okr = sv_end();
    double e = 0;
    for (int i = 0; i < n_tok * n_heads * hd; i++) { double d = fabs(got[i] - ref[i]); if (d > e) e = d; }
    int ok = okr && e < (kvt == ST_Q8_0 ? 2e-2 : 2e-3); if (!ok) fails++;
    printf("%s ", kvt == ST_Q8_0 ? "[q8_0]" : "[f16] ");
    printf("gpu attention n_tok=%d ctx=%d max err %.2e  %s\n", n_tok, n_ctx, e, ok ? "ok" : "FAIL");
}

int main(void) {
    st_threads_init(0);
    if (!sv_init(-1)) { printf("no GPU: %s\n", sv_error()); return 1; }
    printf("GPU: %s, %.1f GB VRAM, %.2f GB free\n", sv_device_name(), sv_vram_total() / 1e9, sv_vram_free() / 1e9);
    int types[] = { ST_F32, ST_F16, ST_Q4_0, ST_Q8_0, ST_Q4_K, ST_Q5_K, ST_Q6_K, ST_Q4_1, ST_Q3_K };
    for (unsigned i = 0; i < sizeof types / sizeof types[0]; i++) { check_matmul(types[i], 1); check_matmul(types[i], 3); check_matmul(types[i], 37); }
    check_norm_rope_elt();
    check_attention(1, 300);
    check_attention(19, 200);
    check_attention(256, 487);
    check_attention(256, 768);
    check_attention(1, 3000);
    check_attention(3, 2000);
    check_attention(40, 100);
    check_attention_shape(1, 777, 32, 8, 128);
    check_attention_shape(5, 500, 32, 32, 64);
    check_attention_shape(2, 900, 16, 2, 256);
    check_attention_shape(33, 300, 8, 1, 96);
    check_attention_kv(1, 300, 28, 4, 128, ST_Q8_0);
    check_attention_kv(1, 3000, 28, 4, 128, ST_Q8_0);
    check_attention_kv(256, 768, 28, 4, 128, ST_Q8_0);
    check_attention_kv(3, 900, 32, 8, 128, ST_Q8_0);
    check_attention_kv(2, 500, 16, 2, 256, ST_Q8_0);
    check_attention_kv(7, 200, 32, 32, 64, ST_Q8_0);
    check_matmul(ST_Q4_K, 256); check_matmul(ST_Q6_K, 300);
    if (sv_int8()) {
        printf("int8 matmul on; the same with it off:\n");
        sv_set_int8(0);
        for (unsigned i = 2; i < 7; i++) check_matmul(types[i], 37);
        sv_set_int8(1);
        /* more tokens than the int8 scratch holds: split into passes */
        g_cols = 4096;
        check_matmul(ST_Q4_K, 2100);
        g_cols = 1024;
    } else printf("int8 matmul not available on this GPU\n");
    printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    sv_shutdown();
    return fails != 0;
}
