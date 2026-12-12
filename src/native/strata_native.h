/* Strata native compute layer.
 *
 * The engine (model, tokenizer, KV cache, sessions, sampling) is written in Nexa.
 * This header is the small set of hot loops underneath it: SIMD quantized matmul,
 * attention over the paged KV cache, a spin/sleep thread pool, and file mapping.
 *
 * Every kernel has a portable scalar path; AVX2/FMA/F16C paths are picked at run
 * time, so one binary runs on any x86-64 CPU and is fast on the ones that can.
 */
#pragma once
#include <stdint.h>
#include <stddef.h>

/* GGML tensor type ids, as stored in GGUF files. */
#define ST_F32   0
#define ST_F16   1
#define ST_Q4_0  2
#define ST_Q4_1  3
#define ST_Q5_0  6
#define ST_Q5_1  7
#define ST_Q8_0  8
#define ST_Q2_K  10
#define ST_Q3_K  11
#define ST_Q4_K  12
#define ST_Q5_K  13
#define ST_Q6_K  14
#define ST_BF16  30
/* internal layouts (never in files): see st_repack */
#define ST_Q4_K_X8 112   /* Q4_K, 8 rows interleaved */

/* ---- system ---------------------------------------------------------------- */
int      st_cpu_avx2(void);          /* 1 when AVX2 + FMA + F16C can be used */
int      st_cpu_cores(void);         /* physical cores (best effort) */
int      st_cpu_threads(void);       /* logical processors */
double   st_now_ms(void);
int64_t  st_ram_total(void);         /* bytes of physical memory */

/* ---- memory ---------------------------------------------------------------- */
float*    st_alloc_f32(int64_t n);   /* 64-byte aligned, zeroed */
uint8_t*  st_alloc_u8(int64_t n);
int32_t*  st_alloc_i32(int64_t n);
void      st_free_f32(float* p);
void      st_free_u8(uint8_t* p);
void      st_free_i32(int32_t* p);
int64_t   st_mem_in_use(void);       /* bytes currently held by st_alloc_* */
void      st_copy(uint8_t* dst, const uint8_t* src, int64_t n);
void      st_copy_f32(float* dst, const float* src, int64_t n);
void      st_zero_f32(float* dst, int64_t n);

/* ---- mapped files ---------------------------------------------------------- */
uint8_t*  st_map(const char* path);          /* read-only map of a whole file, or NULL */
int64_t   st_map_size(const uint8_t* base);
void      st_map_trim(const uint8_t* base);
void      st_unmap(uint8_t* base);
float*    st_as_f32(uint8_t* p);             /* reinterpret helpers (Nexa has no pointer casts) */
uint8_t*  st_f32_bytes(float* p);
void      st_prefetch(const uint8_t* p, int64_t n);   /* warm the page cache in the background */
/* Keeps a range resident (no working-set trimming / swapping). Returns 1 on success. */
int       st_lock(const uint8_t* p, int64_t n);
/* Reads a mapped range into private memory, returning a new buffer (NULL on failure). */
uint8_t*  st_load_private(const uint8_t* p, int64_t n);

/* little-endian readers for parsing */
uint32_t  st_rd_u32(const uint8_t* p, int64_t off);
uint64_t  st_rd_u64(const uint8_t* p, int64_t off);
int32_t   st_rd_i32(const uint8_t* p, int64_t off);
int64_t   st_rd_i64(const uint8_t* p, int64_t off);
float     st_rd_f32(const uint8_t* p, int64_t off);
double    st_rd_f64(const uint8_t* p, int64_t off);
int       st_rd_u8(const uint8_t* p, int64_t off);

/* ---- binary files ------------------------------------------------------------ */
int64_t   st_file_open_write(const char* path);  /* handle, or 0 */
int64_t   st_file_open_append(const char* path);
int       st_file_write(int64_t h, const uint8_t* p, int64_t n);
int       st_file_write_i32(int64_t h, int32_t v);
int       st_file_write_i64(int64_t h, int64_t v);
int64_t   st_file_tell(int64_t h);
void      st_file_close(int64_t h);
int       st_file_exists(const char* path);
int       st_file_delete(const char* path);
int       st_file_rename(const char* from, const char* to);   /* replaces `to` */
int64_t   st_file_size(const char* path);                     /* -1 if missing */
int       st_mkdir(const char* path);

/* ---- threads --------------------------------------------------------------- */
void      st_threads_init(int n);   /* n <= 0: one per physical core */
int       st_threads_count(void);

/* ---- tensors ------------------------------------------------------------- */
int       st_type_ok(int type);                       /* supported weight type? */
/* A copy of a weight matrix in a faster CPU layout (of type st_repack_type(type)).
 * NULL when the type or shape has none, or without AVX2. Free with st_free_u8. */
uint8_t*  st_repack(const uint8_t* w, int type, int64_t rows, int64_t cols);
int       st_repack_type(int type);
int       st_is_repacked(int type);                   /* a type st_repack makes (its memory is ours to free) */
int64_t   st_row_bytes(int type, int64_t n);          /* bytes of n values of type */
int       st_block_size(int type);
const char* st_type_name(int type);
const char* st_web_ui(void);                          /* the web chat page (web/index.html), NUL-terminated */

/* y[t*rows + r] = dot(W row r, x[t*cols ...]) for t < n_tok, r < rows.
 * W is rows x cols of `type`. Runs on the thread pool. */
void      st_matmul(const uint8_t* w, int type, int64_t rows, int64_t cols,
                    const float* x, float* y, int n_tok);
/* Same, but only rows [r0, r1), writing y[t*ld + (r - r0)]. */
void      st_matmul_rows(const uint8_t* w, int type, int64_t r0, int64_t r1, int64_t cols,
                         const float* x, float* y, int64_t ld, int n_tok);

void      st_get_row(const uint8_t* w, int type, int64_t cols, int64_t row, float* out);
void      st_dequant(const uint8_t* src, int type, float* out, int64_t n);

void      st_rmsnorm(const float* x, const float* w, float* out, int64_t n, int n_rows, float eps);
void      st_add(float* y, const float* x, int64_t n);                       /* y += x */
void      st_add_bias(float* y, const float* b, int64_t n, int n_rows);      /* y[r] += b */
void      st_silu_mul(float* gate, const float* up, int64_t n);              /* gate = silu(gate)*up */
void      st_gelu_mul(float* gate, const float* up, int64_t n);
void      st_scale(float* y, float s, int64_t n);
int       st_argmax(const float* x, int64_t n);

/* RoPE in place over n_tok rows of n_heads*head_dim; pos[t] is each row's position.
 * neox=1 rotates (i, i+n_rot/2) pairs (Qwen, GPT-NeoX); neox=0 rotates (2i, 2i+1) (LLaMA).
 * freq_factors may be NULL (LLaMA 3.1 long-context scaling otherwise). */
void      st_rope(float* x, int n_tok, const int32_t* pos, int n_heads, int head_dim,
                  int n_rot, float theta, float freq_scale, int neox, const float* freq_factors);

/* ---- KV cache pages -------------------------------------------------------- */
/* A page holds `page_size` token slots for one layer: all K rows, then all V rows.
 * Each row is kv_dim values of the page's type (ST_F16 / ST_Q8_0 / ST_F32 / ST_Q4_0). */
int64_t   st_kv_row_bytes(int type, int kv_dim);
void      st_kv_store(uint8_t* row, int type, const float* src, int kv_dim);
void      st_kv_load(const uint8_t* row, int type, float* dst, int kv_dim);
/* Convert every row of a page from one type to another. */
void      st_kv_convert_page(uint8_t* dst, int dst_type, const uint8_t* src, int src_type,
                             int page_size, int kv_dim);
/* Re-rotate the K rows of a page by delta positions (context shifting). */
void      st_kv_rope_shift(uint8_t* page, int type, int page_size, int n_used, int kv_dim,
                           int n_kv_heads, int head_dim, int n_rot, float theta, float freq_scale,
                           int neox, int delta, const float* freq_factors);

/* Causal attention for n_tok query rows against the paged cache.
 * q: n_tok x (n_heads*head_dim); out: same shape.
 * pos[t]: the position of query t; it attends to cache positions 0..pos[t].
 * pages[p], types[p]: page p of this layer and its storage type. */
void      st_attention(const float* q, float* out, int n_tok, const int32_t* pos,
                       uint8_t* const* pages, const int32_t* types, int page_size,
                       int n_heads, int n_kv_heads, int head_dim, float scale, float softcap);

/* ---- profiling (STRATA_PROFILE=1) ------------------------------------------ */
void      st_prof_reset(void);
void      st_prof_report(void);
double    st_prof_ms(int slot);

/* ---- console --------------------------------------------------------------- */
void      st_progress(int pct, int done, int total);   /* "\r  prompt  42% (430/1024)" on stderr */
void      st_progress_clear(void);
void      st_progress_as(const char* label, int pct, int done, int total);
int       st_console_is_tty(void);                  /* stderr is a console (progress is shown only then) */

/* ---- misc ------------------------------------------------------------------ */
int64_t   st_next_id(void);                            /* process-unique, increasing */
/* (cos, sin) pairs for each token: out[t * n_rot/2 + i] = {cos, sin}, computed in double */
void      st_rope_table(const int32_t* pos, int n_tok, int n_rot, float theta, float freq_scale,
                        const float* ff, float* out);
int       st_env_int(const char* name, int fallback);  /* integer environment variable */

/* ---- built-in tools ------------------------------------------------------- */
/* Runs a command line in cwd, capturing stdout+stderr (at most max_out bytes);
 * killed with everything it started after timeout_ms. */
const char* st_run(const char* cmd, const char* cwd, int timeout_ms, int max_out);
int       st_run_exit(void);                     /* its exit code; -1 timed out, -2 did not start */
/* A long-lived process for MCP stdio: newline-delimited JSON on stdin/stdout.
 * st_mcp_start returns a 1-based id, or 0 if it could not start. stderr is discarded. */
int         st_mcp_start(const char* cmdline, const char* cwd);
int         st_mcp_write(int id, const char* data, int n);          /* bytes written, 0 on failure */
const char* st_mcp_readline(int id, int timeout_ms);                /* one line, "" on timeout or EOF */
void        st_mcp_kill(int id);
void        st_mcp_kill_all(void);
const char* st_realpath(const char* path);       /* canonical path with links resolved, "" if missing */
const char* st_fmt_num(double x);                /* %.15g */
int       st_utc_offset_min(void);               /* local time minus UTC */

/* ---- JSON-constrained sampling (format json / schema, tool calls) --------- */
int64_t   st_json_new(int n_vocab);                     /* every token disallowed until set */
void      st_json_set_token(int64_t h, int id, const char* s, int n);  /* the token's bytes */
void      st_json_free(int64_t h);
/* A schema as nodes. types: bits 1 object, 2 array, 4 string, 8 number, 16 integer,
 * 32 boolean, 64 null. Node -1 is any value; an object node with no keys takes any keys. */
void      st_json_schema_clear(int64_t h);
int       st_json_node_new(int64_t h);                  /* any value, until set */
void      st_json_node_set(int64_t h, int id, int types, int items, int min_items, int max_items);
int       st_json_node_lit(int64_t h, int id, const char* raw, int len);   /* enum value as JSON; 0 if full */
int       st_json_node_key(int64_t h, int id, const char* raw, int len, int child, int required);  /* "key" with quotes */
void      st_json_reset(int64_t h, int root, int lead_ws);   /* expect root (-1: any object); lead_ws: a line break may come first */
int       st_json_feed(int64_t h, const char* s, int n);   /* 0 if the bytes are invalid */
int       st_json_done(int64_t h);                      /* the value is complete */
int       st_json_mask(int64_t h, float* logits, int n_vocab);  /* -1e30 on tokens that cannot follow */
