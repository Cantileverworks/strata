/* Strata GPU backend (Vulkan compute).
 *
 * Vulkan is loaded at run time, so a Strata binary runs on machines without it
 * and falls back to the CPU. Any GPU with a Vulkan 1.1 driver works: NVIDIA,
 * AMD, Intel, discrete or integrated.
 *
 * Buffers are int64 handles (0 = none). Work is recorded between sv_begin() and
 * sv_end(), which submits it as one command buffer and waits. Offsets in the
 * op calls are in floats; offsets in sv_stage / sv_fetch / sv_write / sv_read
 * are in bytes.
 */
#pragma once
#include <stdint.h>
#include <stddef.h>

int         sv_init(int device);              /* device < 0: the best one. 1 on success */
int         sv_ready(void);
const char* sv_device_name(void);
const char* sv_error(void);                   /* why sv_init failed */
int64_t     sv_vram_total(void);              /* device-local heap size */
int64_t     sv_vram_free(void);               /* budget left now, as the driver reports it */
int64_t     sv_vram_mine(void);               /* bytes Strata holds */
int64_t     sv_vram_over(void);               /* bytes in use past the driver's current budget (0 if within) */
int         sv_unified(void);                 /* 1 on integrated GPUs (shared memory) */
void        sv_shutdown(void);

int64_t     sv_alloc(int64_t bytes);          /* device-local buffer, zeroed. 0 if out of memory */
void        sv_free(int64_t buf);
int64_t     sv_alloc_host(int64_t bytes);     /* in system memory, for GPU copies (sv_copy); not counted as VRAM */
void        sv_copy(int64_t src, int64_t src_off, int64_t dst, int64_t dst_off, int64_t bytes);  /* recorded in the batch */
int         sv_has_xfer(void);                /* 1 when copies can run alongside compute (sv_xfer) */
int         sv_xfer(int64_t src, int64_t src_off, int64_t dst, int64_t dst_off, int64_t bytes);  /* -> ticket, -1 if unavailable */
void        sv_xfer_use(int ticket, int64_t dst);   /* the work recorded next waits for that copy (and reads dst) */
int         sv_write(int64_t buf, int64_t off, const uint8_t* src, int64_t n);
int         sv_read(int64_t buf, int64_t off, uint8_t* dst, int64_t n);

/* Uploads a weight matrix, repacked to the GPU block layout. Types the shaders
 * do not read directly are converted to Q8_0. 0 if out of memory. */
int64_t     sv_upload_weights(const uint8_t* src, int type, int64_t rows, int64_t cols);
int64_t     sv_weight_bytes(int type, int64_t rows, int64_t cols);   /* VRAM it will take */
int64_t     sv_alloc_host_mapped(int64_t bytes);  /* sv_alloc_host, also mapped for the CPU; 0 on unified GPUs */
uint8_t*    sv_host_ptr(int64_t buf);             /* where the CPU sees a mapped host buffer */
int         sv_host_cached(int64_t buf);          /* 1 when CPU reads from it are cached (fast) */
int64_t     sv_weights_into(int64_t buf, int64_t off, const uint8_t* src, int type, int64_t rows, int64_t cols);
int         sv_same_layout(int type);             /* 1 when the CPU kernels can read the GPU layout */
void        sv_set_weight_type(int64_t buf, int type);

void        sv_begin(void);
int         sv_end(void);                     /* submit, wait, deliver fetches. 1 on success */
void        sv_stage(int64_t buf, int64_t off, const uint8_t* src, int64_t n);
void        sv_fetch(int64_t buf, int64_t off, uint8_t* dst, int64_t n);

void        sv_matmul(int64_t w, int64_t rows, int64_t cols, int64_t x, int64_t x_off,
                      int64_t y, int64_t y_off, int n_tok, int accumulate);
void        sv_rmsnorm(int64_t x, int64_t x_off, int64_t wt, int64_t w_off,
                       int64_t out, int64_t o_off, int n, int rows, float eps);
/* op 0: a += b   1: a = silu(a) * b   2: a[i] += b[i % period]   3: a = b */
void        sv_elt(int op, int64_t a, int64_t a_off, int64_t b, int64_t b_off, int64_t count, int period);
void        sv_rope(int64_t x, int64_t x_off, int64_t table, int n_tok, int n_heads, int head_dim,
                    int n_rot, int neox);
/* KV pool pages: kv_type 1 (f16) or 8 (q8_0, kv_dim a multiple of 64). A page
 * holds page_size positions of K and V for one layer. */
int64_t     sv_kv_page_bytes(int kv_type, int page_size, int kv_dim);
void        sv_kv_store(int64_t k, int64_t k_off, int64_t v, int64_t v_off, int64_t pool,
                        int64_t tab, int tab_off, int pos0, int n_tok, int page_size, int kv_dim, int kv_type);
void        sv_attention(int64_t q, int64_t q_off, int64_t out, int64_t o_off, int64_t pool,
                         int64_t tab, int tab_off, int pos0, int n_tok, int n_heads, int n_kv,
                         int head_dim, int page_size, int kv_dim, float scale, int kv_type);

double      sv_last_ms(void);                 /* GPU wall time of the last sv_end */

/* typed conveniences (offsets and counts in elements) */
int         sv_write_f32(int64_t buf, int64_t off, const float* src, int64_t n);
int         sv_write_i32(int64_t buf, int64_t off, const int32_t* src, int64_t n);
void        sv_stage_f32(int64_t buf, int64_t off, const float* src, int64_t n);
void        sv_fetch_f32(int64_t buf, int64_t off, float* dst, int64_t n);
int         sv_int8(void);                    /* 1 when prompt matmuls use int8 dot products */
void        sv_set_int8(int on);              /* turn that off (or back on, where supported) */
void        sv_set_mvq(int on);               /* int8 mat-vec for generation (on where int8 is) */
int64_t     sv_stage_room(void);              /* bytes the staging and readback buffers hold per submit */
void        sv_prof_report(void);              /* with STRATA_VK_DEBUG=2: GPU time per pipeline since the last report */
