/* Strata native compute layer. See strata_native.h. */
#include "strata_native.h"

#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
#include <stdatomic.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define ST_X86 1
#include <immintrin.h>
#include <cpuid.h>
#else
#define ST_X86 0
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <direct.h>
#else
#include <pthread.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <sched.h>
#include <signal.h>
#include <sys/wait.h>
#endif

#define ST_INLINE static inline __attribute__((always_inline))
#if ST_X86
#define AVX2 __attribute__((target("avx2,fma,f16c")))
#define AVX2_INLINE static inline __attribute__((always_inline, target("avx2,fma,f16c")))
#endif

/* =========================================================================
 * profiling
 * ========================================================================= */

enum { PROF_MATMUL = 0, PROF_ATTN = 1, PROF_ROPE = 2, PROF_NORM = 3, PROF_ELT = 4, PROF_KV = 5, PROF_QUANT = 6, PROF_N = 7 };
static const char* g_prof_names[PROF_N] = { "matmul", "attention", "rope", "rmsnorm", "elementwise", "kv store", "act quant" };
static double g_prof[PROF_N];
static int64_t g_prof_calls[PROF_N];
static int g_prof_on = -1;
double st_now_ms(void);
static inline int prof_on(void) { if (g_prof_on < 0) g_prof_on = getenv("STRATA_PROFILE") != NULL; return g_prof_on; }
#define PROF_BEGIN double _pt0 = prof_on() ? st_now_ms() : 0
#define PROF_END(slot) do { if (g_prof_on > 0) { g_prof[slot] += st_now_ms() - _pt0; g_prof_calls[slot]++; } } while (0)

void st_prof_reset(void) { memset(g_prof, 0, sizeof g_prof); memset(g_prof_calls, 0, sizeof g_prof_calls); }
double st_prof_ms(int slot) { return slot >= 0 && slot < PROF_N ? g_prof[slot] : 0; }
void st_prof_report(void) {
    if (!prof_on()) return;
    double total = 0;
    for (int i = 0; i < PROF_N; i++) total += g_prof[i];
    fprintf(stderr, "profile (native time %.1f ms):\n", total);
    for (int i = 0; i < PROF_N; i++)
        if (g_prof_calls[i]) fprintf(stderr, "  %-12s %9.1f ms  %5.1f%%  %8lld calls\n", g_prof_names[i], g_prof[i], 100 * g_prof[i] / (total > 0 ? total : 1), (long long)g_prof_calls[i]);
}

/* =========================================================================
 * system
 * ========================================================================= */

static int g_avx2 = -1;

int st_cpu_avx2(void) {
    if (g_avx2 >= 0) return g_avx2;
    g_avx2 = 0;
#if ST_X86
    unsigned a, b, c, d;
    if (__get_cpuid(1, &a, &b, &c, &d)) {
        int fma = (c >> 12) & 1, f16c = (c >> 29) & 1, osxsave = (c >> 27) & 1, avx = (c >> 28) & 1;
        if (fma && f16c && osxsave && avx) {
            unsigned lo, hi;
            __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
            if ((lo & 6) == 6 && __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((b >> 5) & 1)) g_avx2 = 1;
        }
    }
    if (getenv("STRATA_NO_AVX2")) g_avx2 = 0;
#endif
    return g_avx2;
}

int st_cpu_threads(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (int)si.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

int st_cpu_cores(void) {
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformation(NULL, &len);
    if (len == 0) return st_cpu_threads();
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION* buf = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION*)malloc(len);
    if (!buf) return st_cpu_threads();
    int cores = 0;
    if (GetLogicalProcessorInformation(buf, &len)) {
        DWORD n = len / sizeof(*buf);
        for (DWORD i = 0; i < n; i++)
            if (buf[i].Relationship == RelationProcessorCore) cores++;
    }
    free(buf);
    return cores > 0 ? cores : st_cpu_threads();
#else
    /* Count distinct (physical id, core id) pairs. */
    FILE* f = fopen("/proc/cpuinfo", "r");
    if (!f) return st_cpu_threads();
    char line[256];
    int ids[1024], n = 0, phys = 0;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "physical id", 11)) phys = atoi(strchr(line, ':') + 1);
        else if (!strncmp(line, "core id", 7)) {
            int id = phys * 4096 + atoi(strchr(line, ':') + 1), seen = 0;
            for (int i = 0; i < n; i++) if (ids[i] == id) { seen = 1; break; }
            if (!seen && n < 1024) ids[n++] = id;
        }
    }
    fclose(f);
    return n > 0 ? n : st_cpu_threads();
#endif
}

double st_now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}

int64_t st_ram_total(void) {
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) return (int64_t)ms.ullTotalPhys;
    return 0;
#else
    long pages = sysconf(_SC_PHYS_PAGES), sz = sysconf(_SC_PAGE_SIZE);
    return (int64_t)pages * sz;
#endif
}

/* =========================================================================
 * memory
 * ========================================================================= */

static _Atomic int64_t g_mem_in_use;

static void* st_aligned_alloc(int64_t n) {
    if (n <= 0) n = 1;
    size_t total = (size_t)n + 64 + 16;
    uint8_t* raw = (uint8_t*)calloc(1, total);
    if (!raw) return NULL;
    uintptr_t p = ((uintptr_t)raw + 16 + 63) & ~(uintptr_t)63;
    ((void**)p)[-1] = raw;
    ((int64_t*)p)[-2] = n;
    atomic_fetch_add(&g_mem_in_use, n);
    return (void*)p;
}

static void st_aligned_free(void* p) {
    if (!p) return;
    atomic_fetch_sub(&g_mem_in_use, ((int64_t*)p)[-2]);
    free(((void**)p)[-1]);
}

float*   st_alloc_f32(int64_t n) { return (float*)st_aligned_alloc(n * 4); }
uint8_t* st_alloc_u8(int64_t n)  { return (uint8_t*)st_aligned_alloc(n); }
int32_t* st_alloc_i32(int64_t n) { return (int32_t*)st_aligned_alloc(n * 4); }
void st_free_f32(float* p)   { st_aligned_free(p); }
void st_free_u8(uint8_t* p)  { st_aligned_free(p); }
void st_free_i32(int32_t* p) { st_aligned_free(p); }
int64_t st_mem_in_use(void) { return atomic_load(&g_mem_in_use); }
void st_copy(uint8_t* dst, const uint8_t* src, int64_t n) { memcpy(dst, src, (size_t)n); }
void st_copy_f32(float* dst, const float* src, int64_t n) { memcpy(dst, src, (size_t)n * 4); }
void st_zero_f32(float* dst, int64_t n) { memset(dst, 0, (size_t)n * 4); }

/* =========================================================================
 * mapped files
 * ========================================================================= */

typedef struct {
    uint8_t* base;
    int64_t size;
#ifdef _WIN32
    HANDLE file, map;
#endif
} st_mapping;

#define ST_MAX_MAPS 256
static st_mapping g_maps[ST_MAX_MAPS];

uint8_t* st_map(const char* path) {
    int slot = -1;
    for (int i = 0; i < ST_MAX_MAPS; i++) if (!g_maps[i].base) { slot = i; break; }
    if (slot < 0) return NULL;
#ifdef _WIN32
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE | FILE_SHARE_WRITE, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
    if (f == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz) || sz.QuadPart == 0) { CloseHandle(f); return NULL; }
    HANDLE m = CreateFileMappingA(f, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!m) { CloseHandle(f); return NULL; }
    void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) { CloseHandle(m); CloseHandle(f); return NULL; }
    g_maps[slot].file = f;
    g_maps[slot].map = m;
    g_maps[slot].size = sz.QuadPart;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size == 0) { close(fd); return NULL; }
    void* p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return NULL;
    g_maps[slot].size = st.st_size;
#endif
    g_maps[slot].base = (uint8_t*)p;
    return (uint8_t*)p;
}

/* Drops a mapping's pages from the process's working set (they stay in the
 * OS file cache, and come back on the next read). For weights that were
 * copied to the GPU and are read rarely or never after that. */
void st_map_trim(const uint8_t* base) {
    for (int i = 0; i < ST_MAX_MAPS; i++) {
        if (g_maps[i].base != base) continue;
#ifdef _WIN32
        VirtualUnlock((LPVOID)base, (SIZE_T)g_maps[i].size);   /* unlocking unlocked pages trims them */
#else
        madvise((void*)base, (size_t)g_maps[i].size, MADV_DONTNEED);
#endif
        return;
    }
}

int64_t st_map_size(const uint8_t* base) {
    for (int i = 0; i < ST_MAX_MAPS; i++) if (g_maps[i].base == base) return g_maps[i].size;
    return 0;
}

void st_unmap(uint8_t* base) {
    for (int i = 0; i < ST_MAX_MAPS; i++) {
        if (g_maps[i].base != base || !base) continue;
#ifdef _WIN32
        UnmapViewOfFile(base);
        CloseHandle(g_maps[i].map);
        CloseHandle(g_maps[i].file);
#else
        munmap(base, (size_t)g_maps[i].size);
#endif
        memset(&g_maps[i], 0, sizeof g_maps[i]);
        return;
    }
}

float*   st_as_f32(uint8_t* p) { return (float*)p; }
uint8_t* st_f32_bytes(float* p) { return (uint8_t*)p; }

#ifdef _WIN32
typedef struct { PVOID VirtualAddress; SIZE_T NumberOfBytes; } st_mem_range;
typedef BOOL(WINAPI* st_prefetch_fn)(HANDLE, ULONG_PTR, st_mem_range*, ULONG);
#endif

void st_prefetch(const uint8_t* p, int64_t n) {
    if (!p || n <= 0) return;
#ifdef _WIN32
    static st_prefetch_fn fn;
    static int looked;
    if (!looked) {
        looked = 1;
        HMODULE k = GetModuleHandleA("kernel32.dll");
        if (k) fn = (st_prefetch_fn)(void*)GetProcAddress(k, "PrefetchVirtualMemory");
    }
    if (fn) {
        st_mem_range r = { (PVOID)p, (SIZE_T)n };
        fn(GetCurrentProcess(), 1, &r, 0);
    }
#else
    madvise((void*)((uintptr_t)p & ~(uintptr_t)4095), (size_t)n, MADV_WILLNEED);
#endif
}

int st_lock(const uint8_t* p, int64_t n) {
    if (!p || n <= 0) return 0;
#ifdef _WIN32
    HANDLE proc = GetCurrentProcess();
    SIZE_T mn = 0, mx = 0;
    DWORD flags = 0;
    if (!GetProcessWorkingSetSizeEx(proc, &mn, &mx, &flags)) return 0;
    SIZE_T want_min = mn + (SIZE_T)n + ((SIZE_T)256 << 20);
    SIZE_T want_max = mx > want_min ? mx : want_min + ((SIZE_T)512 << 20);
    if (!SetProcessWorkingSetSizeEx(proc, want_min, want_max, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) return 0;
    return VirtualLock((LPVOID)p, (SIZE_T)n) ? 1 : 0;
#else
    return mlock(p, (size_t)n) == 0;
#endif
}

uint8_t* st_load_private(const uint8_t* p, int64_t n) {
    uint8_t* m = st_alloc_u8(n);
    if (!m) return NULL;
    memcpy(m, p, (size_t)n);
    return m;
}

uint32_t st_rd_u32(const uint8_t* p, int64_t off) { uint32_t v; memcpy(&v, p + off, 4); return v; }
uint64_t st_rd_u64(const uint8_t* p, int64_t off) { uint64_t v; memcpy(&v, p + off, 8); return v; }
int32_t  st_rd_i32(const uint8_t* p, int64_t off) { int32_t v; memcpy(&v, p + off, 4); return v; }
int64_t  st_rd_i64(const uint8_t* p, int64_t off) { int64_t v; memcpy(&v, p + off, 8); return v; }
float    st_rd_f32(const uint8_t* p, int64_t off) { float v; memcpy(&v, p + off, 4); return v; }
double   st_rd_f64(const uint8_t* p, int64_t off) { double v; memcpy(&v, p + off, 8); return v; }
int      st_rd_u8(const uint8_t* p, int64_t off)  { return p[off]; }

/* =========================================================================
 * binary files
 * ========================================================================= */

int64_t st_file_open_write(const char* path) { FILE* f = fopen(path, "wb"); return (int64_t)(intptr_t)f; }
int64_t st_file_open_append(const char* path) { FILE* f = fopen(path, "ab"); return (int64_t)(intptr_t)f; }
int st_file_write(int64_t h, const uint8_t* p, int64_t n) {
    if (!h) return 0;
    return fwrite(p, 1, (size_t)n, (FILE*)(intptr_t)h) == (size_t)n;
}
int st_file_write_i32(int64_t h, int32_t v) { return st_file_write(h, (const uint8_t*)&v, 4); }
int st_file_write_i64(int64_t h, int64_t v) { return st_file_write(h, (const uint8_t*)&v, 8); }
int64_t st_file_tell(int64_t h) {
    if (!h) return -1;
#ifdef _WIN32
    return _ftelli64((FILE*)(intptr_t)h);
#else
    return (int64_t)ftello((FILE*)(intptr_t)h);
#endif
}
void st_file_close(int64_t h) { if (h) fclose((FILE*)(intptr_t)h); }
int st_file_exists(const char* path) { FILE* f = fopen(path, "rb"); if (!f) return 0; fclose(f); return 1; }
int st_file_delete(const char* path) { return remove(path) == 0; }
int st_file_rename(const char* from, const char* to) {
#ifdef _WIN32
    return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING) != 0;
#else
    return rename(from, to) == 0;
#endif
}
int64_t st_file_size(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    int64_t n = _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    int64_t n = (int64_t)ftello(f);
#endif
    fclose(f);
    return n;
}
int st_mkdir(const char* path) {
#ifdef _WIN32
    return _mkdir(path) == 0;
#else
    return mkdir(path, 0755) == 0;
#endif
}

/* =========================================================================
 * fp16 / bf16
 * ========================================================================= */

static float g_fp16[65536];

static float fp16_slow(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1F, mant = h & 0x3FF, f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            f = sign | (exp << 23) | ((mant & 0x3FF) << 13);
        }
    } else if (exp == 31) f = sign | 0x7F800000u | (mant << 13);
    else f = sign | ((exp + 112) << 23) | (mant << 13);
    float r;
    memcpy(&r, &f, 4);
    return r;
}

__attribute__((constructor)) static void st_init_tables(void) {
    for (int i = 0; i < 65536; i++) g_fp16[i] = fp16_slow((uint16_t)i);
}

ST_INLINE float FP16(const uint8_t* p) { uint16_t h; memcpy(&h, p, 2); return g_fp16[h]; }

static uint16_t f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t e = (int32_t)((x >> 23) & 0xFF);
    uint32_t mant = x & 0x7FFFFF;
    if (e == 0xFF) return (uint16_t)(sign | 0x7C00 | (mant ? 0x200 : 0));
    int32_t exp = e - 127 + 15;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000;
        uint32_t shift = (uint32_t)(14 - exp), hm = mant >> shift, rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1))) hm++;
        return (uint16_t)(sign | hm);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13), rem = mant & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
    return (uint16_t)h;
}

ST_INLINE float BF16(const uint8_t* p) {
    uint16_t h;
    memcpy(&h, p, 2);
    uint32_t f = (uint32_t)h << 16;
    float r;
    memcpy(&r, &f, 4);
    return r;
}

/* =========================================================================
 * thread pool: workers spin briefly between jobs, then sleep on a condition.
 * ========================================================================= */

typedef void (*st_job_fn)(void* ctx, int64_t i0, int64_t i1, int tid);

#define ST_MAX_THREADS 256

static struct {
    int n;                       /* threads including the caller */
    st_job_fn fn;
    void* ctx;
    int64_t total, chunk;
    _Atomic int64_t next;
    _Atomic int gen;
    _Atomic int done;
    _Atomic int sleepers;
    _Atomic int quit;
#ifdef _WIN32
    SRWLOCK lock;
    CONDITION_VARIABLE cond;
#else
    pthread_mutex_t lock;
    pthread_cond_t cond;
#endif
} P;

ST_INLINE void cpu_relax(void) {
#if ST_X86
    _mm_pause();
#endif
}

static void pool_run_chunks(int tid) {
    for (;;) {
        int64_t i = atomic_fetch_add(&P.next, P.chunk);
        if (i >= P.total) break;
        int64_t e = i + P.chunk;
        if (e > P.total) e = P.total;
        P.fn(P.ctx, i, e, tid);
    }
}

static int g_n_core_masks;     /* cores found for pinning (Windows only; 0 elsewhere) */
#ifdef _WIN32
static DWORD_PTR g_core_masks[ST_MAX_THREADS];
static void pin_thread(int tid) {
    if (tid < g_n_core_masks) SetThreadAffinityMask(GetCurrentThread(), g_core_masks[tid]);
}
static void find_core_masks(void) {
    DWORD len = 0;
    GetLogicalProcessorInformation(NULL, &len);
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION* buf = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION*)malloc(len ? len : 1);
    if (buf && GetLogicalProcessorInformation(buf, &len)) {
        DWORD n = len / sizeof(*buf);
        for (DWORD i = 0; i < n && g_n_core_masks < ST_MAX_THREADS; i++)
            if (buf[i].Relationship == RelationProcessorCore) {
                DWORD_PTR m = buf[i].ProcessorMask;
                g_core_masks[g_n_core_masks++] = m & (~m + 1);   /* first logical processor of the core */
            }
    }
    free(buf);
}
#else
static void pin_thread(int tid) { (void)tid; }
static void find_core_masks(void) {}
#endif
static int g_pin = 0;

#ifdef _WIN32
static DWORD WINAPI pool_worker(LPVOID arg)
#else
static void* pool_worker(void* arg)
#endif
{
    int tid = (int)(intptr_t)arg;
    if (g_pin) pin_thread(tid);
    /* the generation the pool was made at (0), not the current one: a job can be
     * posted before this thread first runs, and it must still take part in it,
     * or st_parallel waits for it forever */
    int seen = 0;
    for (;;) {
        double t0 = 0;
        int spins = 0;
        while (atomic_load(&P.gen) == seen) {
            cpu_relax();
            if ((++spins & 1023) == 0) {
                double now = st_now_ms();
                if (t0 == 0) t0 = now;
                else if (now - t0 > 3.0) {
#ifdef _WIN32
                    AcquireSRWLockExclusive(&P.lock);
                    atomic_fetch_add(&P.sleepers, 1);
                    while (atomic_load(&P.gen) == seen) SleepConditionVariableSRW(&P.cond, &P.lock, INFINITE, 0);
                    atomic_fetch_sub(&P.sleepers, 1);
                    ReleaseSRWLockExclusive(&P.lock);
#else
                    pthread_mutex_lock(&P.lock);
                    atomic_fetch_add(&P.sleepers, 1);
                    while (atomic_load(&P.gen) == seen) pthread_cond_wait(&P.cond, &P.lock);
                    atomic_fetch_sub(&P.sleepers, 1);
                    pthread_mutex_unlock(&P.lock);
#endif
                    break;
                }
            }
        }
        seen = atomic_load(&P.gen);
        if (atomic_load(&P.quit)) break;
        pool_run_chunks(tid);
        atomic_fetch_add(&P.done, 1);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

void st_threads_init(int n) {
    if (P.n > 0) return;
    if (n <= 0) n = st_cpu_cores();
    if (n > ST_MAX_THREADS) n = ST_MAX_THREADS;
    if (n < 1) n = 1;
    P.n = n;
    g_pin = getenv("STRATA_PIN") != NULL && atoi(getenv("STRATA_PIN")) != 0;
    if (g_pin) { find_core_masks(); if (n > g_n_core_masks) g_pin = 0; else pin_thread(0); }
#ifdef _WIN32
    InitializeSRWLock(&P.lock);
    InitializeConditionVariable(&P.cond);
    for (int i = 1; i < n; i++) {
        HANDLE h = CreateThread(NULL, 0, pool_worker, (LPVOID)(intptr_t)i, 0, NULL);
        if (h) CloseHandle(h);
    }
#else
    pthread_mutex_init(&P.lock, NULL);
    pthread_cond_init(&P.cond, NULL);
    for (int i = 1; i < n; i++) {
        pthread_t t;
        pthread_create(&t, NULL, pool_worker, (void*)(intptr_t)i);
        pthread_detach(t);
    }
#endif
}

int st_threads_count(void) { return P.n > 0 ? P.n : 1; }

static void st_parallel(st_job_fn fn, void* ctx, int64_t total, int64_t chunk) {
    if (total <= 0) return;
    if (chunk < 1) chunk = 1;
    if (P.n <= 1 || total <= chunk) { fn(ctx, 0, total, 0); return; }
    P.fn = fn;
    P.ctx = ctx;
    P.total = total;
    P.chunk = chunk;
    atomic_store(&P.next, 0);
    atomic_store(&P.done, 0);
    atomic_fetch_add(&P.gen, 1);
    if (atomic_load(&P.sleepers) > 0) {
#ifdef _WIN32
        AcquireSRWLockExclusive(&P.lock);
        WakeAllConditionVariable(&P.cond);
        ReleaseSRWLockExclusive(&P.lock);
#else
        pthread_mutex_lock(&P.lock);
        pthread_cond_broadcast(&P.cond);
        pthread_mutex_unlock(&P.lock);
#endif
    }
    pool_run_chunks(0);
    while (atomic_load(&P.done) < P.n - 1) cpu_relax();
}

/* =========================================================================
 * quantized block formats
 * ========================================================================= */

#define QK_K 256

/* activation formats (internal; never written to disk) */
typedef struct { float d; float s; int8_t qs[32]; } q8a_t;                    /* s = d * sum(qs) */
typedef struct { float d; int8_t qs[QK_K]; int16_t bsums[QK_K / 16]; int16_t bsum32[QK_K / 32]; } q8k_t;

enum { ACT_F32 = 0, ACT_Q8A = 1, ACT_Q8K = 2 };

int st_block_size(int type) {
    switch (type) {
        case ST_F32: case ST_F16: case ST_BF16: return 1;
        case ST_Q4_0: case ST_Q4_1: case ST_Q5_0: case ST_Q5_1: case ST_Q8_0: return 32;
        case ST_Q2_K: case ST_Q3_K: case ST_Q4_K: case ST_Q5_K: case ST_Q6_K: case ST_Q4_K_X8: return QK_K;
    }
    return 0;
}

static int64_t type_block_bytes(int type) {
    switch (type) {
        case ST_F32: return 4;
        case ST_F16: case ST_BF16: return 2;
        case ST_Q4_0: return 18;
        case ST_Q4_1: return 20;
        case ST_Q5_0: return 22;
        case ST_Q5_1: return 24;
        case ST_Q8_0: return 34;
        case ST_Q2_K: return 84;
        case ST_Q3_K: return 110;
        case ST_Q4_K: return 144;
        case ST_Q5_K: return 176;
        case ST_Q6_K: return 210;
        case ST_Q4_K_X8: return 148;   /* per row: 1184 bytes per 8 rows */
    }
    return 0;
}

int64_t st_row_bytes(int type, int64_t n) {
    int bs = st_block_size(type);
    if (bs == 0) return 0;
    return (n / bs) * type_block_bytes(type);
}

const char* st_type_name(int type) {
    switch (type) {
        case ST_F32: return "F32"; case ST_F16: return "F16"; case ST_BF16: return "BF16";
        case ST_Q4_0: return "Q4_0"; case ST_Q4_1: return "Q4_1"; case ST_Q5_0: return "Q5_0";
        case ST_Q5_1: return "Q5_1"; case ST_Q8_0: return "Q8_0"; case ST_Q2_K: return "Q2_K";
        case ST_Q3_K: return "Q3_K"; case ST_Q4_K: return "Q4_K"; case ST_Q5_K: return "Q5_K";
        case ST_Q6_K: return "Q6_K"; case ST_Q4_K_X8: return "Q4_Kx8";
    }
    return "?";
}

int st_type_ok(int type) {
    switch (type) {
        case ST_F32: case ST_F16: case ST_BF16: case ST_Q4_0: case ST_Q4_1: case ST_Q5_0: case ST_Q5_1:
        case ST_Q8_0: case ST_Q2_K: case ST_Q3_K: case ST_Q4_K: case ST_Q5_K: case ST_Q6_K: return 1;
    }
    return 0;
}

ST_INLINE void q4k_scales(const uint8_t* q, uint8_t* sc, uint8_t* m) {
    for (int j = 0; j < 4; j++) { sc[j] = q[j] & 63; m[j] = q[j + 4] & 63; }
    for (int j = 4; j < 8; j++) {
        sc[j] = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/* ---- dequantization (reference; used for embeddings and the scalar path) ---- */

static void dequant_block(int type, const uint8_t* x, float* y) {
    switch (type) {
    case ST_Q4_0: {
        float d = FP16(x);
        const uint8_t* qs = x + 2;
        for (int j = 0; j < 16; j++) { y[j] = ((qs[j] & 0xF) - 8) * d; y[j + 16] = ((qs[j] >> 4) - 8) * d; }
    } break;
    case ST_Q4_1: {
        float d = FP16(x), m = FP16(x + 2);
        const uint8_t* qs = x + 4;
        for (int j = 0; j < 16; j++) { y[j] = (qs[j] & 0xF) * d + m; y[j + 16] = (qs[j] >> 4) * d + m; }
    } break;
    case ST_Q5_0: {
        float d = FP16(x);
        uint32_t qh; memcpy(&qh, x + 2, 4);
        const uint8_t* qs = x + 6;
        for (int j = 0; j < 16; j++) {
            int xh0 = ((qh >> j) << 4) & 0x10, xh1 = (qh >> (j + 12)) & 0x10;
            y[j] = (((qs[j] & 0xF) | xh0) - 16) * d;
            y[j + 16] = (((qs[j] >> 4) | xh1) - 16) * d;
        }
    } break;
    case ST_Q5_1: {
        float d = FP16(x), m = FP16(x + 2);
        uint32_t qh; memcpy(&qh, x + 4, 4);
        const uint8_t* qs = x + 8;
        for (int j = 0; j < 16; j++) {
            int xh0 = ((qh >> j) << 4) & 0x10, xh1 = (qh >> (j + 12)) & 0x10;
            y[j] = ((qs[j] & 0xF) | xh0) * d + m;
            y[j + 16] = ((qs[j] >> 4) | xh1) * d + m;
        }
    } break;
    case ST_Q8_0: {
        float d = FP16(x);
        const int8_t* qs = (const int8_t*)(x + 2);
        for (int j = 0; j < 32; j++) y[j] = qs[j] * d;
    } break;
    case ST_Q2_K: {
        /* scales[16], qs[64], d, dmin */
        const uint8_t* sc = x;
        const uint8_t* q = x + 16;
        float d = FP16(x + 80), dmin = FP16(x + 82);
        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t s = sc[is++];
                float dl = d * (s & 0xF), ml = dmin * (s >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l] >> shift) & 3)) - ml;
                s = sc[is++];
                dl = d * (s & 0xF); ml = dmin * (s >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3)) - ml;
                shift += 2;
            }
            q += 32;
        }
    } break;
    case ST_Q3_K: {
        /* hmask[32], qs[64], scales[12], d */
        const uint8_t* hm = x;
        const uint8_t* q = x + 32;
        const uint8_t* sraw = x + 96;
        float d_all = FP16(x + 108);
        uint32_t aux[4];
        const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
        memcpy(aux, sraw, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = (const int8_t*)aux;
        int is = 0;
        uint8_t m = 1;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    } break;
    case ST_Q4_K: {
        float d = FP16(x), dmin = FP16(x + 2);
        uint8_t sc[8], mn[8];
        q4k_scales(x + 4, sc, mn);
        const uint8_t* q = x + 16;
        for (int j = 0, is = 0; j < QK_K; j += 64, is += 2) {
            float d1 = d * sc[is], m1 = dmin * mn[is], d2 = d * sc[is + 1], m2 = dmin * mn[is + 1];
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32;
        }
    } break;
    case ST_Q5_K: {
        float d = FP16(x), dmin = FP16(x + 2);
        uint8_t sc[8], mn[8];
        q4k_scales(x + 4, sc, mn);
        const uint8_t* qh = x + 16;
        const uint8_t* ql = x + 48;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0, is = 0; j < QK_K; j += 64, is += 2) {
            float d1 = d * sc[is], m1 = dmin * mn[is], d2 = d * sc[is + 1], m2 = dmin * mn[is + 1];
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            u1 <<= 2;
            u2 <<= 2;
        }
    } break;
    case ST_Q6_K: {
        const uint8_t* ql = x;
        const uint8_t* qh = x + 128;
        const int8_t* sc = (const int8_t*)(x + 192);
        float d = FP16(x + 208);
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    } break;
    }
}

void st_dequant(const uint8_t* src, int type, float* out, int64_t n) {
    if (type == ST_F32) { memcpy(out, src, (size_t)n * 4); return; }
    if (type == ST_F16) { for (int64_t i = 0; i < n; i++) out[i] = FP16(src + 2 * i); return; }
    if (type == ST_BF16) { for (int64_t i = 0; i < n; i++) out[i] = BF16(src + 2 * i); return; }
    int bs = st_block_size(type);
    int64_t bb = type_block_bytes(type);
    for (int64_t i = 0; i < n / bs; i++) dequant_block(type, src + i * bb, out + i * bs);
}

void st_get_row(const uint8_t* w, int type, int64_t cols, int64_t row, float* out) {
    st_dequant(w + row * st_row_bytes(type, cols), type, out, cols);
}

/* ---- activation quantization ---- */

static void quantize_q8a(const float* x, q8a_t* y, int64_t n) {
    for (int64_t i = 0; i < n / 32; i++) {
        const float* v = x + i * 32;
        float amax = 0;
        for (int j = 0; j < 32; j++) { float a = fabsf(v[j]); if (a > amax) amax = a; }
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        int sum = 0;
        for (int j = 0; j < 32; j++) { int q = (int)lrintf(v[j] * id); y[i].qs[j] = (int8_t)q; sum += q; }
        y[i].d = d;
        y[i].s = d * sum;
    }
}

static void quantize_q8k(const float* x, q8k_t* y, int64_t n) {
    for (int64_t i = 0; i < n / QK_K; i++) {
        const float* v = x + i * QK_K;
        float amax = 0;
        for (int j = 0; j < QK_K; j++) { float a = fabsf(v[j]); if (a > amax) amax = a; }
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        for (int j = 0; j < QK_K; j++) y[i].qs[j] = (int8_t)lrintf(v[j] * id);
        for (int g = 0; g < QK_K / 16; g++) {
            int s = 0;
            for (int j = 0; j < 16; j++) s += y[i].qs[g * 16 + j];
            y[i].bsums[g] = (int16_t)s;
        }
        for (int g = 0; g < QK_K / 32; g++) y[i].bsum32[g] = (int16_t)(y[i].bsums[2 * g] + y[i].bsums[2 * g + 1]);
        y[i].d = d;
    }
}

/* =========================================================================
 * dot products
 * ========================================================================= */

/* scalar: dequantize a block, dot it against f32 activations */
static float dot_generic(int type, const uint8_t* w, const float* x, int64_t n) {
    if (type == ST_F32) {
        const float* f = (const float*)w;
        float s = 0;
        for (int64_t i = 0; i < n; i++) s += f[i] * x[i];
        return s;
    }
    if (type == ST_F16) { float s = 0; for (int64_t i = 0; i < n; i++) s += FP16(w + 2 * i) * x[i]; return s; }
    if (type == ST_BF16) { float s = 0; for (int64_t i = 0; i < n; i++) s += BF16(w + 2 * i) * x[i]; return s; }
    int bs = st_block_size(type);
    int64_t bb = type_block_bytes(type);
    float tmp[QK_K];
    double s = 0;
    for (int64_t i = 0; i < n / bs; i++) {
        dequant_block(type, w + i * bb, tmp);
        const float* xv = x + i * bs;
        float bsum = 0;
        for (int j = 0; j < bs; j++) bsum += tmp[j] * xv[j];
        s += bsum;
    }
    return (float)s;
}

#if ST_X86

AVX2_INLINE float hsum_ps(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

AVX2_INLINE __m256 mul_sum_i8_pairs(__m256i x, __m256i y) {
    __m256i ax = _mm256_sign_epi8(x, x);
    __m256i sy = _mm256_sign_epi8(y, x);
    __m256i dot = _mm256_maddubs_epi16(ax, sy);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(dot, _mm256_set1_epi16(1)));
}

AVX2_INLINE __m256i nibbles32(const uint8_t* p) {
    __m128i t = _mm_loadu_si128((const __m128i*)p);
    __m256i b = _mm256_insertf128_si256(_mm256_castsi128_si256(t), _mm_srli_epi16(t, 4), 1);
    return _mm256_and_si256(_mm256_set1_epi8(0x0F), b);
}

AVX2 static float dot_f32_avx2(const uint8_t* w, const float* x, int64_t n) {
    const float* f = (const float*)w;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(f + i), _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(f + i + 8), _mm256_loadu_ps(x + i + 8), a1);
    }
    float s = hsum_ps(_mm256_add_ps(a0, a1));
    for (; i < n; i++) s += f[i] * x[i];
    return s;
}

AVX2 static float dot_f16_avx2(const uint8_t* w, const float* x, int64_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + 2 * i))), _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + 2 * i + 16))), _mm256_loadu_ps(x + i + 8), a1);
    }
    float s = hsum_ps(_mm256_add_ps(a0, a1));
    for (; i < n; i++) s += FP16(w + 2 * i) * x[i];
    return s;
}

AVX2 static float dot_bf16_avx2(const uint8_t* w, const float* x, int64_t n) {
    __m256 a0 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + 2 * i))), 16);
        a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(v), _mm256_loadu_ps(x + i), a0);
    }
    float s = hsum_ps(a0);
    for (; i < n; i++) s += BF16(w + 2 * i) * x[i];
    return s;
}

AVX2 static float dot_generic_avx2(int type, const uint8_t* w, const float* x, int64_t n) {
    int bs = st_block_size(type);
    int64_t bb = type_block_bytes(type);
    float tmp[QK_K] __attribute__((aligned(32)));
    __m256 acc = _mm256_setzero_ps();
    for (int64_t i = 0; i < n / bs; i++) {
        dequant_block(type, w + i * bb, tmp);
        const float* xv = x + i * bs;
        for (int j = 0; j < bs; j += 8) acc = _mm256_fmadd_ps(_mm256_load_ps(tmp + j), _mm256_loadu_ps(xv + j), acc);
    }
    return hsum_ps(acc);
}

AVX2 static float dot_q8_0_avx2(const uint8_t* w, const q8a_t* y, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    for (int64_t i = 0; i < n / 32; i++) {
        const uint8_t* x = w + i * 34;
        __m256 d = _mm256_set1_ps(FP16(x) * y[i].d);
        __m256i xv = _mm256_loadu_si256((const __m256i*)(x + 2));
        __m256i yv = _mm256_loadu_si256((const __m256i*)y[i].qs);
        acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs(xv, yv), acc);
    }
    return hsum_ps(acc);
}

AVX2 static float dot_q4_0_avx2(const uint8_t* w, const q8a_t* y, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i off = _mm256_set1_epi8(8);
    for (int64_t i = 0; i < n / 32; i++) {
        const uint8_t* x = w + i * 18;
        __m256 d = _mm256_set1_ps(FP16(x) * y[i].d);
        __m256i xv = _mm256_sub_epi8(nibbles32(x + 2), off);
        __m256i yv = _mm256_loadu_si256((const __m256i*)y[i].qs);
        acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs(xv, yv), acc);
    }
    return hsum_ps(acc);
}

AVX2 static float dot_q4_1_avx2(const uint8_t* w, const q8a_t* y, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    float accm = 0;
    for (int64_t i = 0; i < n / 32; i++) {
        const uint8_t* x = w + i * 20;
        __m256 d = _mm256_set1_ps(FP16(x) * y[i].d);
        accm += FP16(x + 2) * y[i].s;
        __m256i xv = nibbles32(x + 4);
        __m256i yv = _mm256_loadu_si256((const __m256i*)y[i].qs);
        __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(xv, yv), _mm256_set1_epi16(1));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p), acc);
    }
    return hsum_ps(acc) + accm;
}

/* K-quant 6-bit scales/mins: 12 bytes -> 8 scales (bytes 0-7) + 8 mins (bytes 8-15) */
ST_INLINE void k4_unpack(const uint8_t* s12, uint32_t u[4]) {
    const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    memcpy(u, s12, 12);
    u[3] = ((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = u[1] & kmask1;
    u[1] = (u[2] & kmask2) | (((u[0] >> 6) & kmask3) << 4);
    u[2] = uaux;
    u[0] &= kmask1;
}

/* sum over the 8 sub-blocks of mins[j] * (bsums[2j] + bsums[2j+1]) */
AVX2_INLINE __m128 k4_mins(const uint32_t u[4], const int16_t* bsums, float dmin, __m128 acc) {
    const __m128i mins = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, (int)u[3], (int)u[2]));
    const __m256i q8sums = _mm256_loadu_si256((const __m256i*)bsums);
    const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
    const __m128i prod = _mm_madd_epi16(mins, q8s);
    return _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc);
}

AVX2_INLINE float hsum_ps128(__m128 r) {
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

AVX2 static float dot_q4_K_avx2(const uint8_t* w, const q8k_t* y, int64_t n) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    __m128 accm = _mm_setzero_ps();
    uint32_t u[4];
    for (int64_t i = 0; i < n / QK_K; i++) {
        const uint8_t* x = w + i * 144;
        const q8k_t* b = y + i;
        const float d = b->d * FP16(x), dmin = -b->d * FP16(x + 2);
        k4_unpack(x + 4, u);
        accm = k4_mins(u, b->bsums, dmin, accm);
        const uint8_t* sc = (const uint8_t*)u;
        const uint8_t* q4 = x + 16;
        const int8_t* q8 = b->qs;
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i bits = _mm256_loadu_si256((const __m256i*)(q4 + 32 * j));
            const __m256i lo = _mm256_and_si256(bits, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
            const __m256i y0 = _mm256_loadu_si256((const __m256i*)(q8 + 64 * j));
            const __m256i y1 = _mm256_loadu_si256((const __m256i*)(q8 + 64 * j + 32));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, y0), _mm256_set1_epi16(sc[2 * j])));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, y1), _mm256_set1_epi16(sc[2 * j + 1])));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1)), acc);
    }
    return hsum_ps(acc) + hsum_ps128(accm);
}

AVX2 static float dot_q5_K_avx2(const uint8_t* w, const q8k_t* y, int64_t n) {
    const __m256i m4 = _mm256_set1_epi8(0xF), one = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    __m128 accm = _mm_setzero_ps();
    uint32_t u[4];
    for (int64_t i = 0; i < n / QK_K; i++) {
        const uint8_t* x = w + i * 176;
        const q8k_t* b = y + i;
        const float d = b->d * FP16(x), dmin = -b->d * FP16(x + 2);
        k4_unpack(x + 4, u);
        accm = k4_mins(u, b->bsums, dmin, accm);
        const uint8_t* sc = (const uint8_t*)u;
        __m256i hbits = _mm256_loadu_si256((const __m256i*)(x + 16));
        const uint8_t* q5 = x + 48;
        const int8_t* q8 = b->qs;
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i bits = _mm256_loadu_si256((const __m256i*)(q5 + 32 * j));
            const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(hbits, one), 4);
            const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hbits, 1), one), 4);
            hbits = _mm256_srli_epi16(hbits, 2);
            const __m256i lo = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
            const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
            const __m256i y0 = _mm256_loadu_si256((const __m256i*)(q8 + 64 * j));
            const __m256i y1 = _mm256_loadu_si256((const __m256i*)(q8 + 64 * j + 32));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, y0), _mm256_set1_epi16(sc[2 * j])));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, y1), _mm256_set1_epi16(sc[2 * j + 1])));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1)), acc);
    }
    return hsum_ps(acc) + hsum_ps128(accm);
}

AVX2 static float dot_q6_K_avx2(const uint8_t* w, const q8k_t* y, int64_t n) {
    const __m256i m4 = _mm256_set1_epi8(0xF), m2 = _mm256_set1_epi8(3);
    __m256 acc = _mm256_setzero_ps();
    for (int64_t i = 0; i < n / QK_K; i++) {
        const uint8_t* x = w + i * 210;
        const q8k_t* b = y + i;
        const float d = b->d * FP16(x + 208);
        const uint8_t* ql = x;
        const uint8_t* qh = x + 128;
        const int8_t* sc = (const int8_t*)(x + 192);
        const int8_t* q8 = b->qs;
        /* the -32 offset: sum_g scale[g] * 32 * bsums[g], taken off once per block */
        const __m256i scales16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)sc));
        const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)b->bsums), scales16), 5);
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        for (int half = 0; half < 2; half++) {
            const __m256i b1 = _mm256_loadu_si256((const __m256i*)ql);
            const __m256i b2 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            const __m256i bh = _mm256_loadu_si256((const __m256i*)qh);
            ql += 64;
            qh += 32;
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(b1, m4), _mm256_slli_epi16(_mm256_and_si256(bh, m2), 4));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(b2, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(bh, 2), m2), 4));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(bh, 4), m2), 4));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(bh, 6), m2), 4));
            const __m256i y0 = _mm256_loadu_si256((const __m256i*)q8);
            const __m256i y1 = _mm256_loadu_si256((const __m256i*)(q8 + 32));
            const __m256i y2 = _mm256_loadu_si256((const __m256i*)(q8 + 64));
            const __m256i y3 = _mm256_loadu_si256((const __m256i*)(q8 + 96));
            q8 += 128;
            const __m256i c0 = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
            const __m256i c1 = _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2]));
            const __m256i c2 = _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4]));
            const __m256i c3 = _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6]));
            sc += 8;
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(q0, y0), c0));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y1), c1));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y2), c2));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y3), c3));
        }
        const __m256i sumi = _mm256_sub_epi32(_mm256_add_epi32(s0, s1), q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_ps(acc);
}

/* Four tokens at once: each weight block is unpacked once and used four times.
 * y points at token 0's activation row; token t's row is `stride` bytes later. */
AVX2_INLINE void dotN_q4_K(const uint8_t* w, const uint8_t* yb, int64_t stride, int64_t n, float* out, const int NT) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[8];
    for (int t = 0; t < NT; t++) acc[t] = _mm256_setzero_ps();
    __m128 accm[8];
    for (int t = 0; t < NT; t++) accm[t] = _mm_setzero_ps();
    uint32_t u[4];
    for (int64_t i = 0; i < n / QK_K; i++) {
        const uint8_t* x = w + i * 144;
        const float dw = FP16(x), mw = -FP16(x + 2);
        k4_unpack(x + 4, u);
        const uint8_t* sc = (const uint8_t*)u;
        const q8k_t* b[8];
        for (int t = 0; t < NT; t++) {
            b[t] = (const q8k_t*)(yb + t * stride) + i;
            accm[t] = k4_mins(u, b[t]->bsums, mw * b[t]->d, accm[t]);
        }
        __m256i s[8];
        for (int t = 0; t < NT; t++) s[t] = _mm256_setzero_si256();
        const uint8_t* q4 = x + 16;
        for (int j = 0; j < 4; j++) {
            const __m256i bits = _mm256_loadu_si256((const __m256i*)(q4 + 32 * j));
            const __m256i lo = _mm256_and_si256(bits, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
            const __m256i sl = _mm256_set1_epi16(sc[2 * j]), sh = _mm256_set1_epi16(sc[2 * j + 1]);
            for (int t = 0; t < NT; t++) {
                const int8_t* q8 = b[t]->qs + 64 * j;
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i*)q8)), sl);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i*)(q8 + 32))), sh);
                s[t] = _mm256_add_epi32(s[t], _mm256_add_epi32(p0, p1));
            }
        }
        for (int t = 0; t < NT; t++) acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * b[t]->d), _mm256_cvtepi32_ps(s[t]), acc[t]);
    }
    for (int t = 0; t < NT; t++) out[t] = hsum_ps(acc[t]) + hsum_ps128(accm[t]);
}

AVX2_INLINE void dotN_q6_K(const uint8_t* w, const uint8_t* yb, int64_t stride, int64_t n, float* out, const int NT) {
    const __m256i m4 = _mm256_set1_epi8(0xF), m2 = _mm256_set1_epi8(3);
    __m256 acc[8];
    for (int t = 0; t < NT; t++) acc[t] = _mm256_setzero_ps();
    for (int64_t i = 0; i < n / QK_K; i++) {
        const uint8_t* x = w + i * 210;
        const float dw = FP16(x + 208);
        const int8_t* scb = (const int8_t*)(x + 192);
        const __m256i scales16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)scb));
        const q8k_t* b[8];
        __m256i s[8];
        for (int t = 0; t < NT; t++) {
            b[t] = (const q8k_t*)(yb + t * stride) + i;
            s[t] = _mm256_sub_epi32(_mm256_setzero_si256(),
                     _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)b[t]->bsums), scales16), 5));
        }
        const uint8_t* ql = x;
        const uint8_t* qh = x + 128;
        const int8_t* sc = scb;
        for (int half = 0; half < 2; half++) {
            const __m256i b1 = _mm256_loadu_si256((const __m256i*)ql);
            const __m256i b2 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            const __m256i bh = _mm256_loadu_si256((const __m256i*)qh);
            __m256i q[4], c[4];
            q[0] = _mm256_or_si256(_mm256_and_si256(b1, m4), _mm256_slli_epi16(_mm256_and_si256(bh, m2), 4));
            q[1] = _mm256_or_si256(_mm256_and_si256(b2, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(bh, 2), m2), 4));
            q[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(bh, 4), m2), 4));
            q[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(bh, 6), m2), 4));
            for (int k = 0; k < 4; k++) c[k] = _mm256_set_m128i(_mm_set1_epi16(sc[2 * k + 1]), _mm_set1_epi16(sc[2 * k]));
            for (int t = 0; t < NT; t++) {
                const int8_t* q8 = b[t]->qs + 128 * half;
                for (int k = 0; k < 4; k++)
                    s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(_mm256_maddubs_epi16(q[k], _mm256_loadu_si256((const __m256i*)(q8 + 32 * k))), c[k]));
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        for (int t = 0; t < NT; t++) acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * b[t]->d), _mm256_cvtepi32_ps(s[t]), acc[t]);
    }
    for (int t = 0; t < NT; t++) out[t] = hsum_ps(acc[t]);
}

AVX2_INLINE void dotN_q8_0(const uint8_t* w, const uint8_t* yb, int64_t stride, int64_t n, float* out, const int NT) {
    __m256 acc[8];
    for (int t = 0; t < NT; t++) acc[t] = _mm256_setzero_ps();
    for (int64_t i = 0; i < n / 32; i++) {
        const uint8_t* x = w + i * 34;
        const float dw = FP16(x);
        const __m256i xv = _mm256_loadu_si256((const __m256i*)(x + 2));
        const __m256i ax = _mm256_sign_epi8(xv, xv);
        for (int t = 0; t < NT; t++) {
            const q8a_t* b = (const q8a_t*)(yb + t * stride) + i;
            const __m256i sy = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)b->qs), xv);
            const __m256 p = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1)));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * b->d), p, acc[t]);
        }
    }
    for (int t = 0; t < NT; t++) out[t] = hsum_ps(acc[t]);
}

AVX2 static void dot4_q4_K_avx2(const uint8_t* w, const uint8_t* yb, int64_t st, int64_t n, float* o) { dotN_q4_K(w, yb, st, n, o, 4); }
AVX2 static void dot8_q4_K_avx2(const uint8_t* w, const uint8_t* yb, int64_t st, int64_t n, float* o) { dotN_q4_K(w, yb, st, n, o, 8); }
AVX2 static void dot4_q6_K_avx2(const uint8_t* w, const uint8_t* yb, int64_t st, int64_t n, float* o) { dotN_q6_K(w, yb, st, n, o, 4); }
AVX2 static void dot4_q8_0_avx2(const uint8_t* w, const uint8_t* yb, int64_t st, int64_t n, float* o) { dotN_q8_0(w, yb, st, n, o, 4); }

/* ---- Q4_K with 8 rows interleaved (ST_Q4_K_X8) ----
 * One block holds the same 256 columns of 8 rows. In a 32-byte register of qs,
 * row r has bytes 4r..4r+3, so one maddubs against 4 broadcast activation bytes
 * gives all 8 rows, and the int16 sums of a whole 32-wide sub-block (8 steps,
 * at most 8 * 2 * 15 * 127 = 30480) are scaled with a single madd. */
typedef struct {
    uint16_t d[8], dmin[8];        /* f16, per row */
    uint8_t sc[8][8];              /* [sub-block][row] 6-bit scales */
    uint8_t mn[4][8][2];           /* [sub-block pair][row][which] 6-bit mins */
    uint8_t qs[4][8][32];          /* [pair][step][row * 4 + byte]: low nibble sub-block 2p, high 2p+1 */
} q4kx8_t;

static void repack_q4k_x8(const uint8_t* src, int64_t row_bytes, int64_t nb, q4kx8_t* dst) {
    for (int64_t i = 0; i < nb; i++) {
        q4kx8_t* o = dst + i;
        for (int r = 0; r < 8; r++) {
            const uint8_t* x = src + r * row_bytes + i * 144;
            memcpy(&o->d[r], x, 2);
            memcpy(&o->dmin[r], x + 2, 2);
            uint32_t u[4];
            k4_unpack(x + 4, u);
            const uint8_t* sm = (const uint8_t*)u;
            for (int j = 0; j < 8; j++) o->sc[j][r] = sm[j];
            for (int p = 0; p < 4; p++) { o->mn[p][r][0] = sm[8 + 2 * p]; o->mn[p][r][1] = sm[9 + 2 * p]; }
            for (int p = 0; p < 4; p++)
                for (int k = 0; k < 8; k++) memcpy(&o->qs[p][k][r * 4], x + 16 + p * 32 + k * 4, 4);
        }
    }
}

/* out[t * ld + r] for 8 rows and NT tokens */
AVX2_INLINE void q4kx8_dot(const q4kx8_t* W, const uint8_t* yb, int64_t stride, int64_t nb, float* out, int64_t ld, const int NT) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[4];
    for (int t = 0; t < NT; t++) acc[t] = _mm256_setzero_ps();
    for (int64_t i = 0; i < nb; i++) {
        const q4kx8_t* x = W + i;
        const q8k_t* b[4];
        for (int t = 0; t < NT; t++) b[t] = (const q8k_t*)(yb + t * stride) + i;
        const __m256 dw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)x->d));
        const __m256 dm = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)x->dmin));
        /* mins: sum over sub-blocks of min[r][j] * sum(q8 of sub-block j) */
        for (int t = 0; t < NT; t++) {
            __m256i im = _mm256_setzero_si256();
            for (int p = 0; p < 4; p++) {
                int32_t pair;
                memcpy(&pair, &b[t]->bsum32[2 * p], 4);
                im = _mm256_add_epi32(im, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)x->mn[p])), _mm256_set1_epi32(pair)));
            }
            acc[t] = _mm256_fnmadd_ps(_mm256_mul_ps(dm, _mm256_set1_ps(b[t]->d)), _mm256_cvtepi32_ps(im), acc[t]);
        }
        __m256i isum[4];
        for (int t = 0; t < NT; t++) isum[t] = _mm256_setzero_si256();
        for (int j = 0; j < 8; j++) {
            const int p = j >> 1, hi = j & 1;
            __m256i s16[4];
            for (int t = 0; t < NT; t++) s16[t] = _mm256_setzero_si256();
            for (int k = 0; k < 8; k++) {
                const __m256i bits = _mm256_loadu_si256((const __m256i*)x->qs[p][k]);
                const __m256i q = hi ? _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4) : _mm256_and_si256(bits, m4);
                for (int t = 0; t < NT; t++) {
                    int32_t a4;
                    memcpy(&a4, b[t]->qs + j * 32 + k * 4, 4);
                    s16[t] = _mm256_add_epi16(s16[t], _mm256_maddubs_epi16(q, _mm256_set1_epi32(a4)));
                }
            }
            __m256i scv = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)x->sc[j]));
            scv = _mm256_or_si256(scv, _mm256_slli_epi32(scv, 16));
            for (int t = 0; t < NT; t++) isum[t] = _mm256_add_epi32(isum[t], _mm256_madd_epi16(s16[t], scv));
        }
        for (int t = 0; t < NT; t++)
            acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw, _mm256_set1_ps(b[t]->d)), _mm256_cvtepi32_ps(isum[t]), acc[t]);
    }
    for (int t = 0; t < NT; t++) _mm256_storeu_ps(out + t * ld, acc[t]);
}

AVX2 static void q4kx8_dot1(const q4kx8_t* W, const uint8_t* yb, int64_t st, int64_t nb, float* o, int64_t ld) { q4kx8_dot(W, yb, st, nb, o, ld, 1); }
AVX2 static void q4kx8_dot2(const q4kx8_t* W, const uint8_t* yb, int64_t st, int64_t nb, float* o, int64_t ld) { q4kx8_dot(W, yb, st, nb, o, ld, 2); }
AVX2 static void q4kx8_dot3(const q4kx8_t* W, const uint8_t* yb, int64_t st, int64_t nb, float* o, int64_t ld) { q4kx8_dot(W, yb, st, nb, o, ld, 3); }
AVX2 static void q4kx8_dot4(const q4kx8_t* W, const uint8_t* yb, int64_t st, int64_t nb, float* o, int64_t ld) { q4kx8_dot(W, yb, st, nb, o, ld, 4); }

/* silu(g) * u with a vectorized exp (Cephes-style, ~1e-7 relative error) */
AVX2_INLINE __m256 exp256(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.f)));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

AVX2 static void silu_mul_avx2(float* g, const float* u, int64_t n) {
    const __m256 one = _mm256_set1_ps(1.f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(g + i);
        __m256 sg = _mm256_div_ps(x, _mm256_add_ps(one, exp256(_mm256_sub_ps(_mm256_setzero_ps(), x))));
        _mm256_storeu_ps(g + i, _mm256_mul_ps(sg, _mm256_loadu_ps(u + i)));
    }
    for (; i < n; i++) g[i] = g[i] / (1.f + expf(-g[i])) * u[i];
}

AVX2 static void axpy_f32_avx2(float* y, float a, const float* x, int n) {
    __m256 av = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; i++) y[i] += a * x[i];
}

AVX2 static void axpy_f16_avx2(float* y, float a, const uint8_t* x, int n) {
    __m256 av = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + 2 * i))), _mm256_loadu_ps(y + i)));
    for (; i < n; i++) y[i] += a * FP16(x + 2 * i);
}

AVX2 static void f32_to_f16_avx2(uint8_t* dst, const float* src, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i*)(dst + 2 * i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; i++) { uint16_t h = f32_to_fp16(src[i]); memcpy(dst + 2 * i, &h, 2); }
}

/* ---- activation quantization, AVX2 ----
 * The same results as quantize_q8a / quantize_q8k: v * (1/d), rounded to nearest
 * with ties to even (cvtps_epi32 under the default rounding mode, as lrintf).
 * Calling lrintf per value was slow in the binaries NexaC builds, and slower for
 * real activations than for test data: about 70 ms of every generated token. */
AVX2_INLINE float hmax_abs8(const float* v, int n8) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 mx = _mm256_setzero_ps();
    for (int j = 0; j < n8; j++) mx = _mm256_max_ps(mx, _mm256_andnot_ps(sign, _mm256_loadu_ps(v + 8 * j)));
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

/* 32 floats times id, rounded, as 32 int8 in order */
AVX2_INLINE __m256i quant32(const float* v, __m256 id) {
    __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v), id));
    __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + 8), id));
    __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + 16), id));
    __m256i d = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + 24), id));
    /* packs work within 128-bit lanes: put the 32 bytes back in order */
    __m256i ab = _mm256_packs_epi32(a, b), cd = _mm256_packs_epi32(c, d);
    __m256i q = _mm256_packs_epi16(ab, cd);
    return _mm256_permutevar8x32_epi32(q, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

/* sums of int8: the 16-byte halves of q (lo, hi) */
AVX2_INLINE void sums16x2(__m256i q, int* lo, int* hi) {
    __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), q), _mm256_set1_epi16(1));
    s = _mm256_hadd_epi32(s, s);
    s = _mm256_hadd_epi32(s, s);
    *lo = _mm256_extract_epi32(s, 0);
    *hi = _mm256_extract_epi32(s, 4);
}

AVX2 static void quantize_q8a_avx2(const float* x, q8a_t* y, int64_t n) {
    for (int64_t i = 0; i < n / 32; i++) {
        const float* v = x + i * 32;
        float amax = hmax_abs8(v, 4);
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        __m256i q = quant32(v, _mm256_set1_ps(id));
        _mm256_storeu_si256((__m256i*)y[i].qs, q);
        int lo, hi;
        sums16x2(q, &lo, &hi);
        y[i].d = d;
        y[i].s = d * (lo + hi);
    }
}

AVX2 static void quantize_q8k_avx2(const float* x, q8k_t* y, int64_t n) {
    for (int64_t i = 0; i < n / QK_K; i++) {
        const float* v = x + i * QK_K;
        float amax = hmax_abs8(v, QK_K / 8);
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        const __m256 vid = _mm256_set1_ps(id);
        for (int g = 0; g < QK_K / 32; g++) {
            __m256i q = quant32(v + 32 * g, vid);
            _mm256_storeu_si256((__m256i*)(y[i].qs + 32 * g), q);
            int lo, hi;
            sums16x2(q, &lo, &hi);
            y[i].bsums[2 * g] = (int16_t)lo;
            y[i].bsums[2 * g + 1] = (int16_t)hi;
            y[i].bsum32[g] = (int16_t)(lo + hi);
        }
        y[i].d = d;
    }
}

#endif /* ST_X86 */

/* Which activation format a weight type wants, given the CPU. */
static int act_format(int type) {
#if ST_X86
    if (st_cpu_avx2()) {
        switch (type) {
            case ST_Q8_0: case ST_Q4_0: case ST_Q4_1: return ACT_Q8A;
            case ST_Q4_K: case ST_Q5_K: case ST_Q6_K: case ST_Q4_K_X8: return ACT_Q8K;
        }
    }
#endif
    (void)type;
    return ACT_F32;
}

static int64_t act_row_bytes(int fmt, int64_t cols) {
    if (fmt == ACT_Q8A) return (cols / 32) * (int64_t)sizeof(q8a_t);
    if (fmt == ACT_Q8K) return (cols / QK_K) * (int64_t)sizeof(q8k_t);
    return 0;
}

ST_INLINE float vec_dot(int type, int fmt, const uint8_t* w, const uint8_t* xq, const float* x, int64_t n) {
#if ST_X86
    if (fmt == ACT_Q8K) {
        if (type == ST_Q4_K) return dot_q4_K_avx2(w, (const q8k_t*)xq, n);
        if (type == ST_Q6_K) return dot_q6_K_avx2(w, (const q8k_t*)xq, n);
        return dot_q5_K_avx2(w, (const q8k_t*)xq, n);
    }
    if (fmt == ACT_Q8A) {
        if (type == ST_Q4_0) return dot_q4_0_avx2(w, (const q8a_t*)xq, n);
        if (type == ST_Q8_0) return dot_q8_0_avx2(w, (const q8a_t*)xq, n);
        return dot_q4_1_avx2(w, (const q8a_t*)xq, n);
    }
    if (g_avx2 == 1) {
        if (type == ST_F32) return dot_f32_avx2(w, x, n);
        if (type == ST_F16) return dot_f16_avx2(w, x, n);
        if (type == ST_BF16) return dot_bf16_avx2(w, x, n);
        return dot_generic_avx2(type, w, x, n);
    }
#endif
    (void)fmt; (void)xq;
    return dot_generic(type, w, x, n);
}

/* =========================================================================
 * matmul
 * ========================================================================= */

typedef struct {
    const uint8_t* w;
    int type, fmt;
    int64_t r0, cols, row_bytes, xq_stride, ld;
    const uint8_t* xq;
    const float* x;
    float* y;
    int n_tok;
} mm_ctx;

#define MM_TOK_TILE 16

static int g_prefetch_rows = -1;

static void mm_task(void* c_, int64_t i0, int64_t i1, int tid) {
    (void)tid;
    const mm_ctx* c = (const mm_ctx*)c_;
    const int pf = g_prefetch_rows;
    for (int t0 = 0; t0 < c->n_tok; t0 += MM_TOK_TILE) {
        int t1 = t0 + MM_TOK_TILE < c->n_tok ? t0 + MM_TOK_TILE : c->n_tok;
        for (int64_t r = i0; r < i1; r++) {
            const uint8_t* wr = c->w + (c->r0 + r) * c->row_bytes;
#if ST_X86
            if (pf > 0 && c->n_tok == 1 && r + pf < i1) {
                const uint8_t* nx = wr + pf * c->row_bytes;
                for (int64_t o = 0; o < c->row_bytes; o += 64) _mm_prefetch((const char*)(nx + o), _MM_HINT_T0);
            }
#endif
            int t = t0;
#if ST_X86
            if (c->fmt != ACT_F32 && (c->type == ST_Q4_K || c->type == ST_Q6_K || c->type == ST_Q8_0)) {
                float o4[8];
                /* 8-token tiles pay off for Q4_K; Q6_K and Q8_0 spill registers at 8 */
                if (c->type == ST_Q4_K)
                    for (; t + 8 <= t1; t += 8) {
                        dot8_q4_K_avx2(wr, c->xq + t * c->xq_stride, c->xq_stride, c->cols, o4);
                        for (int k = 0; k < 8; k++) c->y[(t + k) * c->ld + r] = o4[k];
                    }
                for (; t + 4 <= t1; t += 4) {
                    const uint8_t* yb = c->xq + t * c->xq_stride;
                    if (c->type == ST_Q4_K) dot4_q4_K_avx2(wr, yb, c->xq_stride, c->cols, o4);
                    else if (c->type == ST_Q6_K) dot4_q6_K_avx2(wr, yb, c->xq_stride, c->cols, o4);
                    else dot4_q8_0_avx2(wr, yb, c->xq_stride, c->cols, o4);
                    for (int k = 0; k < 4; k++) c->y[(t + k) * c->ld + r] = o4[k];
                }
            }
#endif
            for (; t < t1; t++)
                c->y[t * c->ld + r] = vec_dot(c->type, c->fmt, wr, c->xq + t * c->xq_stride, c->x + t * c->cols, c->cols);
        }
    }
}

static uint8_t* g_xq;
static int64_t g_xq_cap;

#if ST_X86
/* repacked weights: tasks are groups of 8 rows */
static void mmx8_task(void* c_, int64_t g0, int64_t g1, int tid) {
    (void)tid;
    const mm_ctx* c = (const mm_ctx*)c_;
    const int64_t nb = c->cols / QK_K;
    for (int t0 = 0; t0 < c->n_tok; t0 += MM_TOK_TILE) {
        int t1 = t0 + MM_TOK_TILE < c->n_tok ? t0 + MM_TOK_TILE : c->n_tok;
        for (int64_t g = g0; g < g1; g++) {
            const q4kx8_t* W = (const q4kx8_t*)c->w + (c->r0 / 8 + g) * nb;
            float* yo = c->y + g * 8;
            int t = t0;
            for (; t + 4 <= t1; t += 4) q4kx8_dot4(W, c->xq + t * c->xq_stride, c->xq_stride, nb, yo + t * c->ld, c->ld);
            const uint8_t* yb = c->xq + t * c->xq_stride;
            switch (t1 - t) {
                case 3: q4kx8_dot3(W, yb, c->xq_stride, nb, yo + t * c->ld, c->ld); break;
                case 2: q4kx8_dot2(W, yb, c->xq_stride, nb, yo + t * c->ld, c->ld); break;
                case 1: q4kx8_dot1(W, yb, c->xq_stride, nb, yo + t * c->ld, c->ld); break;
            }
        }
    }
}
#endif

typedef struct { const uint8_t* src; uint8_t* dst; int64_t row_bytes, nb; } rp_ctx;
static void rp_task(void* c_, int64_t g0, int64_t g1, int tid) {
    (void)tid;
    const rp_ctx* c = (const rp_ctx*)c_;
#if ST_X86
    for (int64_t g = g0; g < g1; g++)
        repack_q4k_x8(c->src + g * 8 * c->row_bytes, c->row_bytes, c->nb, (q4kx8_t*)c->dst + g * c->nb);
#else
    (void)c; (void)g0; (void)g1;
#endif
}

int st_repack_type(int type) { return type == ST_Q4_K ? ST_Q4_K_X8 : type; }
int st_is_repacked(int type) { return type == ST_Q4_K_X8; }

uint8_t* st_repack(const uint8_t* w, int type, int64_t rows, int64_t cols) {
#if ST_X86
    if (!st_cpu_avx2() || type != ST_Q4_K || rows % 8 || cols % QK_K) return NULL;
    if (getenv("STRATA_NO_REPACK")) return NULL;
    rp_ctx c = { w, NULL, st_row_bytes(ST_Q4_K, cols), cols / QK_K };
    c.dst = st_alloc_u8(st_row_bytes(ST_Q4_K_X8, cols) * rows);
    if (!c.dst) return NULL;
    st_parallel(rp_task, &c, rows / 8, 16);
    return c.dst;
#else
    (void)w; (void)type; (void)rows; (void)cols;
    return NULL;
#endif
}

typedef struct { const float* x; uint8_t* xq; int fmt; int64_t cols, stride; } qz_ctx;
static void qz_task(void* c_, int64_t i0, int64_t i1, int tid) {
    (void)tid;
    const qz_ctx* c = (const qz_ctx*)c_;
    for (int64_t t = i0; t < i1; t++) {
#if ST_X86
        if (st_cpu_avx2()) {
            if (c->fmt == ACT_Q8A) quantize_q8a_avx2(c->x + t * c->cols, (q8a_t*)(c->xq + t * c->stride), c->cols);
            else quantize_q8k_avx2(c->x + t * c->cols, (q8k_t*)(c->xq + t * c->stride), c->cols);
            continue;
        }
#endif
        if (c->fmt == ACT_Q8A) quantize_q8a(c->x + t * c->cols, (q8a_t*)(c->xq + t * c->stride), c->cols);
        else quantize_q8k(c->x + t * c->cols, (q8k_t*)(c->xq + t * c->stride), c->cols);
    }
}

void st_matmul_rows(const uint8_t* w, int type, int64_t r0, int64_t r1, int64_t cols,
                    const float* x, float* y, int64_t ld, int n_tok) {
    PROF_BEGIN;
    st_cpu_avx2();
    if (g_prefetch_rows < 0) { const char* e = getenv("STRATA_PREFETCH"); g_prefetch_rows = e ? atoi(e) : 0; }
    mm_ctx c;
    c.w = w; c.type = type; c.fmt = act_format(type);
    c.r0 = r0; c.cols = cols; c.row_bytes = st_row_bytes(type, cols);
    c.x = x; c.y = y; c.ld = ld; c.n_tok = n_tok;
    c.xq_stride = act_row_bytes(c.fmt, cols);
    c.xq = NULL;
    if (c.fmt != ACT_F32) {
        int64_t need = c.xq_stride * n_tok;
        if (need > g_xq_cap) {
            st_free_u8(g_xq);
            g_xq_cap = need + need / 2;
            g_xq = st_alloc_u8(g_xq_cap);
        }
        qz_ctx q = { x, g_xq, c.fmt, cols, c.xq_stride };
        double tq = prof_on() ? st_now_ms() : 0;
        st_parallel(qz_task, &q, n_tok, 1);
        if (g_prof_on > 0) { g_prof[PROF_QUANT] += st_now_ms() - tq; g_prof_calls[PROF_QUANT]++; }
        c.xq = g_xq;
    }
    int64_t rows = r1 - r0;
    int nth = st_threads_count();
#if ST_X86
    if (type == ST_Q4_K_X8) {
        int64_t groups = rows / 8;
        int64_t gchunk = groups / ((int64_t)nth * 8);
        if (gchunk < 1) gchunk = 1;
        if (n_tok >= 32 && gchunk > 4) gchunk = 4;
        st_parallel(mmx8_task, &c, groups, gchunk);
        PROF_END(PROF_MATMUL);
        return;
    }
#endif
    int64_t chunk = rows / ((int64_t)nth * 8);
    if (chunk < 4) chunk = 4;
    if (n_tok >= 32 && chunk > 32) chunk = 32;
    st_parallel(mm_task, &c, rows, chunk);
    PROF_END(PROF_MATMUL);
}

void st_matmul(const uint8_t* w, int type, int64_t rows, int64_t cols, const float* x, float* y, int n_tok) {
    st_matmul_rows(w, type, 0, rows, cols, x, y, rows, n_tok);
}

/* =========================================================================
 * elementwise
 * ========================================================================= */

void st_rmsnorm(const float* x, const float* w, float* out, int64_t n, int n_rows, float eps) {
    PROF_BEGIN;
    for (int r = 0; r < n_rows; r++) {
        const float* v = x + r * n;
        float* o = out + r * n;
        double ss = 0;
        for (int64_t i = 0; i < n; i++) ss += (double)v[i] * v[i];
        float s = (float)(1.0 / sqrt(ss / (double)n + eps));
        if (w) for (int64_t i = 0; i < n; i++) o[i] = v[i] * s * w[i];
        else for (int64_t i = 0; i < n; i++) o[i] = v[i] * s;
    }
    PROF_END(PROF_NORM);
}

void st_add(float* y, const float* x, int64_t n) { PROF_BEGIN; for (int64_t i = 0; i < n; i++) y[i] += x[i]; PROF_END(PROF_ELT); }

void st_add_bias(float* y, const float* b, int64_t n, int n_rows) {
    for (int r = 0; r < n_rows; r++) for (int64_t i = 0; i < n; i++) y[r * n + i] += b[i];
}

typedef struct { float* g; const float* u; } silu_ctx;
static void silu_task(void* c_, int64_t i0, int64_t i1, int tid) {
    (void)tid;
    const silu_ctx* c = (const silu_ctx*)c_;
#if ST_X86
    if (g_avx2 == 1) { silu_mul_avx2(c->g + i0, c->u + i0, i1 - i0); return; }
#endif
    for (int64_t i = i0; i < i1; i++) c->g[i] = c->g[i] / (1.f + expf(-c->g[i])) * c->u[i];
}

void st_silu_mul(float* g, const float* u, int64_t n) {
    PROF_BEGIN;
    st_cpu_avx2();
    silu_ctx c = { g, u };
    st_parallel(silu_task, &c, n, n >= 65536 ? 16384 : n);
    PROF_END(PROF_ELT);
}

void st_gelu_mul(float* g, const float* u, int64_t n) {
    const float c = 0.7978845608f;
    for (int64_t i = 0; i < n; i++) {
        float x = g[i];
        g[i] = 0.5f * x * (1.f + tanhf(c * (x + 0.044715f * x * x * x))) * u[i];
    }
}

void st_scale(float* y, float s, int64_t n) { for (int64_t i = 0; i < n; i++) y[i] *= s; }

int st_argmax(const float* x, int64_t n) {
    int64_t best = 0;
    for (int64_t i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return (int)best;
}

static void rope_row(float* v, int n_heads, int hd, int n_rot, const float* cs, const float* sn, int neox) {
    int half = n_rot / 2;
    for (int h = 0; h < n_heads; h++) {
        float* x = v + h * hd;
        if (neox) {
            for (int i = 0; i < half; i++) {
                float x0 = x[i], x1 = x[i + half];
                x[i] = x0 * cs[i] - x1 * sn[i];
                x[i + half] = x0 * sn[i] + x1 * cs[i];
            }
        } else {
            for (int i = 0; i < half; i++) {
                float x0 = x[2 * i], x1 = x[2 * i + 1];
                x[2 * i] = x0 * cs[i] - x1 * sn[i];
                x[2 * i + 1] = x0 * sn[i] + x1 * cs[i];
            }
        }
    }
}

static void rope_angles(int pos, int n_rot, float theta, float freq_scale, const float* ff, float* cs, float* sn) {
    for (int i = 0; i < n_rot / 2; i++) {
        double freq = pow((double)theta, -2.0 * i / (double)n_rot);
        if (ff) freq /= ff[i];
        double a = (double)pos * freq * freq_scale;
        cs[i] = (float)cos(a);
        sn[i] = (float)sin(a);
    }
}

void st_rope(float* x, int n_tok, const int32_t* pos, int n_heads, int head_dim,
             int n_rot, float theta, float freq_scale, int neox, const float* ff) {
    PROF_BEGIN;
    float cs[512], sn[512];
    if (n_rot > 1024) n_rot = 1024;
    for (int t = 0; t < n_tok; t++) {
        rope_angles(pos[t], n_rot, theta, freq_scale, ff, cs, sn);
        rope_row(x + (int64_t)t * n_heads * head_dim, n_heads, head_dim, n_rot, cs, sn, neox);
    }
    PROF_END(PROF_ROPE);
}

/* =========================================================================
 * KV cache rows
 * ========================================================================= */

int64_t st_kv_row_bytes(int type, int kv_dim) { return st_row_bytes(type, kv_dim); }

static void quant_q8_0_row(uint8_t* dst, const float* src, int n) {
    for (int b = 0; b < n / 32; b++) {
        const float* v = src + b * 32;
        float amax = 0;
        for (int j = 0; j < 32; j++) { float a = fabsf(v[j]); if (a > amax) amax = a; }
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        uint16_t h = f32_to_fp16(d);
        memcpy(dst + b * 34, &h, 2);
        int8_t* q = (int8_t*)(dst + b * 34 + 2);
        for (int j = 0; j < 32; j++) q[j] = (int8_t)lrintf(v[j] * id);
    }
}

static void quant_q4_0_row(uint8_t* dst, const float* src, int n) {
    for (int b = 0; b < n / 32; b++) {
        const float* v = src + b * 32;
        float amax = 0, mx = 0;
        for (int j = 0; j < 32; j++) { float a = fabsf(v[j]); if (a > amax) { amax = a; mx = v[j]; } }
        float d = mx / -8.f, id = d ? 1.f / d : 0.f;
        uint16_t h = f32_to_fp16(d);
        memcpy(dst + b * 18, &h, 2);
        uint8_t* q = dst + b * 18 + 2;
        for (int j = 0; j < 16; j++) {
            int a = (int)(v[j] * id + 8.5f), c = (int)(v[j + 16] * id + 8.5f);
            if (a > 15) a = 15;
            if (c > 15) c = 15;
            if (a < 0) a = 0;
            if (c < 0) c = 0;
            q[j] = (uint8_t)(a | (c << 4));
        }
    }
}

void st_kv_store(uint8_t* row, int type, const float* src, int kv_dim) {
    PROF_BEGIN;
    switch (type) {
    case ST_F32: memcpy(row, src, (size_t)kv_dim * 4); break;
    case ST_F16:
#if ST_X86
        if (st_cpu_avx2()) { f32_to_f16_avx2(row, src, kv_dim); break; }
#endif
        for (int i = 0; i < kv_dim; i++) { uint16_t h = f32_to_fp16(src[i]); memcpy(row + 2 * i, &h, 2); }
        break;
    case ST_Q8_0: quant_q8_0_row(row, src, kv_dim); break;
    case ST_Q4_0: quant_q4_0_row(row, src, kv_dim); break;
    }
    PROF_END(PROF_KV);
}

void st_kv_load(const uint8_t* row, int type, float* dst, int kv_dim) { st_dequant(row, type, dst, kv_dim); }

void st_kv_convert_page(uint8_t* dst, int dst_type, const uint8_t* src, int src_type, int page_size, int kv_dim) {
    float* tmp = (float*)malloc((size_t)kv_dim * 4);
    int64_t sb = st_row_bytes(src_type, kv_dim), db = st_row_bytes(dst_type, kv_dim);
    for (int r = 0; r < 2 * page_size; r++) {
        st_dequant(src + r * sb, src_type, tmp, kv_dim);
        st_kv_store(dst + r * db, dst_type, tmp, kv_dim);
    }
    free(tmp);
}

void st_kv_rope_shift(uint8_t* page, int type, int page_size, int n_used, int kv_dim,
                      int n_kv_heads, int head_dim, int n_rot, float theta, float freq_scale,
                      int neox, int delta, const float* ff) {
    (void)page_size;
    float cs[512], sn[512];
    float* tmp = (float*)malloc((size_t)kv_dim * 4);
    int64_t rb = st_row_bytes(type, kv_dim);
    rope_angles(delta, n_rot, theta, freq_scale, ff, cs, sn);
    for (int r = 0; r < n_used; r++) {
        st_dequant(page + r * rb, type, tmp, kv_dim);
        rope_row(tmp, n_kv_heads, head_dim, n_rot, cs, sn, neox);
        st_kv_store(page + r * rb, type, tmp, kv_dim);
    }
    free(tmp);
}

/* =========================================================================
 * attention over the paged cache
 * ========================================================================= */

typedef struct {
    const float* q;
    float* out;
    int n_tok;
    const int32_t* pos;
    uint8_t* const* pages;
    const int32_t* types;
    int page_size, n_heads, n_kv, hd;
    float scale, softcap;
} att_ctx;

static float* g_att_scratch[ST_MAX_THREADS];
static int64_t g_att_cap;

ST_INLINE float head_dot(const uint8_t* k, int type, const float* q, int hd) {
#if ST_X86
    if (g_avx2 == 1) {
        if (type == ST_F16) return dot_f16_avx2(k, q, hd);
        if (type == ST_F32) return dot_f32_avx2(k, q, hd);
        return dot_generic_avx2(type, k, q, hd);
    }
#endif
    return dot_generic(type, k, q, hd);
}

ST_INLINE void head_axpy(float* o, float a, const uint8_t* v, int type, int hd) {
#if ST_X86
    if (g_avx2 == 1) {
        if (type == ST_F16) { axpy_f16_avx2(o, a, v, hd); return; }
        if (type == ST_F32) { axpy_f32_avx2(o, a, (const float*)v, hd); return; }
    }
#endif
    float tmp[1024];
    st_dequant(v, type, tmp, hd);
    for (int i = 0; i < hd; i++) o[i] += a * tmp[i];
}

static void att_task(void* c_, int64_t i0, int64_t i1, int tid) {
    const att_ctx* c = (const att_ctx*)c_;
    float* sc = g_att_scratch[tid];
    int group = c->n_heads / c->n_kv;
    int kv_dim = c->n_kv * c->hd;
    for (int64_t i = i0; i < i1; i++) {
        int t = (int)(i / c->n_heads), h = (int)(i % c->n_heads), kvh = h / group;
        const float* q = c->q + ((int64_t)t * c->n_heads + h) * c->hd;
        float* o = c->out + ((int64_t)t * c->n_heads + h) * c->hd;
        int n_ctx = c->pos[t] + 1;
        int n_pages = (n_ctx + c->page_size - 1) / c->page_size;
        float mx = -INFINITY;
        int j = 0;
        for (int p = 0; p < n_pages; p++) {
            int type = c->types[p];
            int64_t rb = st_row_bytes(type, kv_dim), hoff = st_row_bytes(type, kvh * c->hd);
            const uint8_t* kbase = c->pages[p] + hoff;
            int lim = n_ctx - p * c->page_size;
            if (lim > c->page_size) lim = c->page_size;
            for (int s = 0; s < lim; s++, j++) {
                float v = head_dot(kbase + s * rb, type, q, c->hd) * c->scale;
                if (c->softcap > 0) v = c->softcap * tanhf(v / c->softcap);
                sc[j] = v;
                if (v > mx) mx = v;
            }
        }
        float sum = 0;
        for (j = 0; j < n_ctx; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
        float inv = 1.f / sum;
        memset(o, 0, (size_t)c->hd * 4);
        j = 0;
        for (int p = 0; p < n_pages; p++) {
            int type = c->types[p];
            int64_t rb = st_row_bytes(type, kv_dim), hoff = st_row_bytes(type, kvh * c->hd);
            const uint8_t* vbase = c->pages[p] + (int64_t)c->page_size * rb + hoff;
            int lim = n_ctx - p * c->page_size;
            if (lim > c->page_size) lim = c->page_size;
            for (int s = 0; s < lim; s++, j++) {
                float wgt = sc[j] * inv;
                if (wgt < 1e-9f) continue;
                head_axpy(o, wgt, vbase + s * rb, type, c->hd);
            }
        }
    }
}

void st_attention(const float* q, float* out, int n_tok, const int32_t* pos,
                  uint8_t* const* pages, const int32_t* types, int page_size,
                  int n_heads, int n_kv_heads, int head_dim, float scale, float softcap) {
    PROF_BEGIN;
    st_cpu_avx2();
    int64_t need = 0;
    for (int t = 0; t < n_tok; t++) if (pos[t] + 1 > need) need = pos[t] + 1;
    if (need > g_att_cap) {
        int64_t cap = need + 1024;
        for (int i = 0; i < ST_MAX_THREADS; i++) { st_free_f32(g_att_scratch[i]); g_att_scratch[i] = NULL; }
        for (int i = 0; i < st_threads_count(); i++) g_att_scratch[i] = st_alloc_f32(cap);
        g_att_cap = cap;
    }
    att_ctx c = { q, out, n_tok, pos, pages, types, page_size, n_heads, n_kv_heads, head_dim, scale, softcap };
    st_parallel(att_task, &c, (int64_t)n_tok * n_heads, 1);
    PROF_END(PROF_ATTN);
}

/* =========================================================================
 * console
 * ========================================================================= */

void st_progress_as(const char* label, int pct, int done, int total) {
    if (!st_console_is_tty()) return;
    fprintf(stderr, "\r  %s %3d%% (%d/%d)", label, pct, done, total);
    fflush(stderr);
}

void st_progress(int pct, int done, int total) { st_progress_as("reading prompt", pct, done, total); }

void st_progress_clear(void) {
    if (!st_console_is_tty()) return;
    fprintf(stderr, "\r%*s\r", 48, "");
    fflush(stderr);
}

/* =========================================================================
 * misc
 * ========================================================================= */
int st_console_is_tty(void) {
#ifdef _WIN32
    DWORD mode;
    return GetConsoleMode(GetStdHandle(STD_ERROR_HANDLE), &mode) != 0;
#else
    return isatty(2);
#endif
}
int64_t st_next_id(void) {
    static volatile long long counter = 0;
#ifdef _WIN32
    return (int64_t)InterlockedIncrement64(&counter);
#else
    return (int64_t)__atomic_add_fetch(&counter, 1, __ATOMIC_SEQ_CST);
#endif
}

void st_rope_table(const int32_t* pos, int n_tok, int n_rot, float theta, float freq_scale,
                   const float* ff, float* out) {
    float cs[512], sn[512];
    if (n_rot > 1024) n_rot = 1024;
    int h = n_rot / 2;
    for (int t = 0; t < n_tok; t++) {
        rope_angles(pos[t], n_rot, theta, freq_scale, ff, cs, sn);
        for (int i = 0; i < h; i++) { out[((int64_t)t * h + i) * 2] = cs[i]; out[((int64_t)t * h + i) * 2 + 1] = sn[i]; }
    }
}

int st_env_int(const char* name, int fallback) {
    const char* v = getenv(name);
    if (!v || !*v) return fallback;
    return atoi(v);
}

/* ---- JSON-constrained sampling ----------------------------------------------
 * A byte-level JSON checker. Before each sampled token, every vocabulary token
 * whose bytes would make the text so far invalid gets a -1e30 logit, so the
 * model can only write valid JSON. Whitespace runs outside strings hold one line
 * break at most and indentation that fits the depth, so a model cannot pad with
 * blank space.
 *
 * A schema, given as nodes (st_json_node_*), narrows that further: each value's
 * types, an object's keys (each at most once, the required ones before it
 * closes, no others), enum / const values, array items and their count. Node -1
 * is "any value"; an object node without keys takes any keys. */
enum { JS_VALUE, JS_ARR_FIRST, JS_OBJ_FIRST, JS_OBJ_KEY, JS_COLON, JS_AFTER,
       JS_STR, JS_STR_ESC, JS_STR_U, JS_NUM, JS_LIT, JS_SET, JS_DONE };
#define JS_DEPTH 64
#define JS_MAX_WS 48
#define JT_OBJ 1
#define JT_ARR 2
#define JT_STR 4
#define JT_NUM 8
#define JT_INT 16
#define JT_BOOL 32
#define JT_NULL 64
#define JT_ANY 127

typedef struct {
    int types, items, min_items, max_items;
    int n_lits, *lits;                  /* enum / const: whole JSON values (pool entries) */
    int n_keys, *keys, *key_child;      /* object keys, JSON-encoded with their quotes */
    uint64_t required;
} js_node;

typedef struct {
    int32_t node, count, prop;   /* schema node; array: values begun; object: the key just read */
    char kind;                   /* 'o' object, 'a' array */
    uint64_t seen;               /* object: keys written */
} js_frame;

typedef struct {
    uint8_t mode, key, depth, num, num_int, lit, lit_i, u_n, ws, nl, lead, set_key;
    int32_t cur, set_node, pos;  /* the node the next value must match; enum / key matching */
    uint64_t mask;               /* the enum values or keys still possible */
    js_frame fr[JS_DEPTH];       /* last, so a trial copy can take only the top frames */
} js_state;

typedef struct {
    js_state st;
    int n_vocab;
    char** tok;     /* bytes of each token; NULL: never allowed */
    int* tok_n;
    js_node* nodes; int n_nodes, cap_nodes;
    char* pool; int pool_n, pool_cap;
    int *str_off, *str_len; int n_str, cap_str;
} js_ctx;
static const char* js_lits[3] = { "true", "false", "null" };

static int js_is_ws(int c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }
static int js_hex(int c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
static const js_node* js_n(const js_ctx* c, int id) { return id >= 0 && id < c->n_nodes ? &c->nodes[id] : NULL; }

static int js_close(js_state* s) {
    s->depth--;
    s->mode = s->depth == 0 ? JS_DONE : JS_AFTER;
    return 1;
}

/* enum values or keys being matched: candidate i of the current set */
static int js_cand(const js_ctx* c, const js_state* s, int i) {
    const js_node* n = &c->nodes[s->set_node];
    return s->set_key ? n->keys[i] : n->lits[i];
}

/* After a byte of an enum value or key: finishes it once one is complete
 * (a number waits for the byte after it, since "1" may go on to "12"). */
static int js_set_check(const js_ctx* c, js_state* s) {
    for (int i = 0; i < 64; i++) {
        if (!(s->mask >> i & 1)) continue;
        int e = js_cand(c, s, i);
        if (c->str_len[e] != s->pos) continue;
        char f = c->pool[c->str_off[e]];
        if (!s->set_key && (f == '-' || (f >= '0' && f <= '9'))) return 1;
        if (s->set_key) {
            js_frame* fr = &s->fr[s->depth - 1];
            fr->seen |= 1ull << i;
            fr->prop = i;
            s->mode = JS_COLON;
        } else {
            s->mode = JS_AFTER;
        }
        return 1;
    }
    return 1;
}

static int js_push(js_state* s, int node, char kind) {
    if (s->depth >= JS_DEPTH) return 0;
    js_frame* f = &s->fr[s->depth++];
    f->node = node; f->kind = kind; f->count = 0; f->prop = -1; f->seen = 0;
    return 1;
}

static int js_value_start(const js_ctx* c, js_state* s, int node, int ch) {
    const js_node* n = js_n(c, node);
    if (n && n->n_lits > 0 && s->depth > 0) {
        uint64_t m = 0;
        for (int i = 0; i < n->n_lits; i++) {
            int e = n->lits[i];
            if (c->str_len[e] > 0 && (unsigned char)c->pool[c->str_off[e]] == ch) m |= 1ull << i;
        }
        if (!m) return 0;
        s->mode = JS_SET; s->set_node = node; s->set_key = 0; s->mask = m; s->pos = 1;
        return js_set_check(c, s);
    }
    int t = n ? n->types : JT_ANY;
    if (s->depth == 0) {   /* the reply is an object (or a schema's array) */
        int r = t & (n ? (JT_OBJ | JT_ARR) : JT_OBJ);
        t = r ? r : JT_OBJ;
    }
    if (ch == '{' && (t & JT_OBJ)) { if (!js_push(s, node, 'o')) return 0; s->mode = JS_OBJ_FIRST; return 1; }
    if (ch == '[' && (t & JT_ARR)) { if (!js_push(s, node, 'a')) return 0; s->mode = JS_ARR_FIRST; return 1; }
    if (ch == '"' && (t & JT_STR)) { s->mode = JS_STR; s->key = 0; return 1; }
    if (t & (JT_NUM | JT_INT)) {
        s->num_int = !(t & JT_NUM);
        if (ch == '-') { s->mode = JS_NUM; s->num = 1; return 1; }
        if (ch == '0') { s->mode = JS_NUM; s->num = 2; return 1; }
        if (ch >= '1' && ch <= '9') { s->mode = JS_NUM; s->num = 3; return 1; }
    }
    for (int i = 0; i < 3; i++) {
        if (ch != js_lits[i][0]) continue;
        if (!(t & (i == 2 ? JT_NULL : JT_BOOL))) return 0;
        s->mode = JS_LIT; s->lit = (uint8_t)i; s->lit_i = 1;
        return 1;
    }
    return 0;
}

/* a key starts (its opening quote) */
static int js_key_start(const js_ctx* c, js_state* s) {
    js_frame* f = &s->fr[s->depth - 1];
    const js_node* n = js_n(c, f->node);
    if (!n || n->n_keys == 0) { s->mode = JS_STR; s->key = 1; f->prop = -1; return 1; }
    uint64_t all = n->n_keys >= 64 ? ~0ull : (1ull << n->n_keys) - 1;
    uint64_t m = all & ~f->seen;
    if (!m) return 0;
    s->mode = JS_SET; s->set_node = f->node; s->set_key = 1; s->mask = m; s->pos = 1;
    return 1;
}

/* One byte; 0 if it makes the text invalid. */
static int js_step(const js_ctx* c, js_state* s, int ch) {
    if (s->mode < JS_STR) {
        if (js_is_ws(ch)) {
            if (s->depth == 0 && !s->lead) return 0;
            if (ch == '\n' && ++s->nl > 1) return 0;
            return ++s->ws <= 2 + 4 * s->depth && s->ws <= JS_MAX_WS;
        }
        s->ws = 0;
        s->nl = 0;
    }
    js_frame* f = s->depth > 0 ? &s->fr[s->depth - 1] : NULL;
    const js_node* fn = f ? js_n(c, f->node) : NULL;
    switch (s->mode) {
    case JS_VALUE: return js_value_start(c, s, s->cur, ch);
    case JS_ARR_FIRST:
        if (ch == ']') { if (fn && fn->min_items > 0) return 0; return js_close(s); }
        if (fn && fn->max_items == 0) return 0;
        f->count = 1;
        s->cur = fn ? fn->items : -1;
        return js_value_start(c, s, s->cur, ch);
    case JS_OBJ_FIRST:
        if (ch == '}') { if (fn && fn->required) return 0; return js_close(s); }
        if (ch == '"') return js_key_start(c, s);
        return 0;
    case JS_OBJ_KEY: if (ch == '"') return js_key_start(c, s); return 0;
    case JS_COLON:
        if (ch != ':') return 0;
        s->mode = JS_VALUE;
        s->cur = fn && fn->n_keys > 0 && f->prop >= 0 ? fn->key_child[f->prop] : -1;
        return 1;
    case JS_AFTER:
        if (f->kind == 'o') {
            if (ch == '}') { if (fn && (fn->required & ~f->seen)) return 0; return js_close(s); }
            if (ch == ',') {
                if (fn && fn->n_keys > 0) {
                    uint64_t all = fn->n_keys >= 64 ? ~0ull : (1ull << fn->n_keys) - 1;
                    if (!(all & ~f->seen)) return 0;   /* no key is left to write */
                }
                s->mode = JS_OBJ_KEY;
                return 1;
            }
            return 0;
        }
        if (ch == ']') { if (fn && f->count < fn->min_items) return 0; return js_close(s); }
        if (ch == ',') {
            if (fn && fn->max_items >= 0 && f->count >= fn->max_items) return 0;
            f->count++;
            s->cur = fn ? fn->items : -1;
            s->mode = JS_VALUE;
            return 1;
        }
        return 0;
    case JS_STR:
        if (ch == '"') { s->mode = s->key ? JS_COLON : JS_AFTER; return 1; }
        if (ch == '\\') { s->mode = JS_STR_ESC; return 1; }
        return ch >= 0x20;
    case JS_STR_ESC:
        if (ch == 'u') { s->mode = JS_STR_U; s->u_n = 0; return 1; }
        if (ch && strchr("\"\\/bfnrt", ch)) { s->mode = JS_STR; return 1; }
        return 0;
    case JS_STR_U:
        if (!js_hex(ch)) return 0;
        if (++s->u_n == 4) s->mode = JS_STR;
        return 1;
    case JS_NUM: {
        /* 1 '-', 2 '0', 3 digits, 4 '.', 5 fraction, 6 'e', 7 exponent sign, 8 exponent */
        int d = ch >= '0' && ch <= '9';
        int frac = !s->num_int;
        switch (s->num) {
        case 1: if (ch == '0') { s->num = 2; return 1; } if (d) { s->num = 3; return 1; } return 0;
        case 2: case 3:
            if (d && s->num == 3) return 1;
            if (frac && ch == '.') { s->num = 4; return 1; }
            if (frac && (ch == 'e' || ch == 'E')) { s->num = 6; return 1; }
            break;
        case 4: if (d) { s->num = 5; return 1; } return 0;
        case 5: if (d) return 1; if (ch == 'e' || ch == 'E') { s->num = 6; return 1; } break;
        case 6: if (ch == '+' || ch == '-') { s->num = 7; return 1; } if (d) { s->num = 8; return 1; } return 0;
        case 7: if (d) { s->num = 8; return 1; } return 0;
        case 8: if (d) return 1; break;
        }
        if (d) return 0;   /* "01" */
        s->mode = JS_AFTER;   /* the number has ended; this byte follows it */
        return js_step(c, s, ch);
    }
    case JS_LIT: {
        const char* w = js_lits[s->lit];
        if (ch != w[s->lit_i]) return 0;
        if (w[++s->lit_i] == 0) s->mode = JS_AFTER;
        return 1;
    }
    case JS_SET: {
        uint64_t m = 0;
        int complete = 0;
        for (int i = 0; i < 64; i++) {
            if (!(s->mask >> i & 1)) continue;
            int e = js_cand(c, s, i);
            if (c->str_len[e] > s->pos && (unsigned char)c->pool[c->str_off[e] + s->pos] == ch) m |= 1ull << i;
            if (c->str_len[e] == s->pos) complete = 1;
        }
        if (m) { s->mask = m; s->pos++; return js_set_check(c, s); }
        if (complete && !s->set_key) { s->mode = JS_AFTER; return js_step(c, s, ch); }   /* a number value ended */
        return 0;
    }
    default: return 0;   /* JS_DONE: nothing may follow */
    }
}

int64_t st_json_new(int n_vocab) {
    js_ctx* c = (js_ctx*)calloc(1, sizeof(js_ctx));
    c->n_vocab = n_vocab;
    c->tok = (char**)calloc((size_t)n_vocab, sizeof(char*));
    c->tok_n = (int*)calloc((size_t)n_vocab, sizeof(int));
    return (int64_t)(intptr_t)c;
}
void st_json_set_token(int64_t h, int id, const char* s, int n) {
    js_ctx* c = (js_ctx*)(intptr_t)h;
    if (id < 0 || id >= c->n_vocab || n <= 0) return;
    free(c->tok[id]);
    c->tok[id] = (char*)malloc((size_t)n);
    memcpy(c->tok[id], s, (size_t)n);
    c->tok_n[id] = n;
}
void st_json_schema_clear(int64_t h) {
    js_ctx* c = (js_ctx*)(intptr_t)h;
    for (int i = 0; i < c->n_nodes; i++) {
        free(c->nodes[i].lits); free(c->nodes[i].keys); free(c->nodes[i].key_child);
    }
    c->n_nodes = 0; c->n_str = 0; c->pool_n = 0;
}
void st_json_free(int64_t h) {
    js_ctx* c = (js_ctx*)(intptr_t)h;
    if (!c) return;
    st_json_schema_clear(h);
    for (int i = 0; i < c->n_vocab; i++) free(c->tok[i]);
    free(c->tok); free(c->tok_n);
    free(c->nodes); free(c->pool); free(c->str_off); free(c->str_len);
    free(c);
}
int st_json_node_new(int64_t h) {
    js_ctx* c = (js_ctx*)(intptr_t)h;
    if (c->n_nodes == c->cap_nodes) {
        c->cap_nodes = c->cap_nodes ? c->cap_nodes * 2 : 16;
        c->nodes = (js_node*)realloc(c->nodes, (size_t)c->cap_nodes * sizeof(js_node));
    }
    js_node* n = &c->nodes[c->n_nodes];
    memset(n, 0, sizeof(*n));
    n->types = JT_ANY; n->items = -1; n->min_items = 0; n->max_items = -1;
    return c->n_nodes++;
}
void st_json_node_set(int64_t h, int id, int types, int items, int min_items, int max_items) {
    js_ctx* c = (js_ctx*)(intptr_t)h;
    if (id < 0 || id >= c->n_nodes) return;
    js_node* n = &c->nodes[id];
    n->types = types; n->items = items; n->min_items = min_items; n->max_items = max_items;
}
static int js_add_str(js_ctx* c, const char* s, int len) {
    if (c->pool_n + len > c->pool_cap) {
        while (c->pool_n + len > c->pool_cap) c->pool_cap = c->pool_cap ? c->pool_cap * 2 : 4096;
        c->pool = (char*)realloc(c->pool, (size_t)c->pool_cap);
    }
    if (c->n_str == c->cap_str) {
        c->cap_str = c->cap_str ? c->cap_str * 2 : 64;
        c->str_off = (int*)realloc(c->str_off, (size_t)c->cap_str * sizeof(int));
        c->str_len = (int*)realloc(c->str_len, (size_t)c->cap_str * sizeof(int));
    }
    memcpy(c->pool + c->pool_n, s, (size_t)len);
    c->str_off[c->n_str] = c->pool_n;
    c->str_len[c->n_str] = len;
    c->pool_n += len;
    return c->n_str++;
}
/* An allowed value (enum / const), written as JSON. At most 64 per node. */
int st_json_node_lit(int64_t h, int id, const char* raw, int len) {
    js_ctx* c = (js_ctx*)(intptr_t)h;
    if (id < 0 || id >= c->n_nodes || len <= 0) return 0;
    if (c->nodes[id].n_lits >= 64) return 0;
    int e = js_add_str(c, raw, len);
    js_node* n = &c->nodes[id];
    n->lits = (int*)realloc(n->lits, (size_t)(n->n_lits + 1) * sizeof(int));
    n->lits[n->n_lits++] = e;
    return 1;
}
/* An object key (JSON-encoded, with its quotes) and its value's node. At most 64 per node. */
int st_json_node_key(int64_t h, int id, const char* raw, int len, int child, int required) {
    js_ctx* c = (js_ctx*)(intptr_t)h;
    if (id < 0 || id >= c->n_nodes || len < 2) return 0;
    if (c->nodes[id].n_keys >= 64) return 0;
    int e = js_add_str(c, raw, len);
    js_node* n = &c->nodes[id];
    n->keys = (int*)realloc(n->keys, (size_t)(n->n_keys + 1) * sizeof(int));
    n->key_child = (int*)realloc(n->key_child, (size_t)(n->n_keys + 1) * sizeof(int));
    if (required) n->required |= 1ull << n->n_keys;
    n->keys[n->n_keys] = e;
    n->key_child[n->n_keys] = child;
    n->n_keys++;
    return 1;
}
void st_json_reset(int64_t h, int root, int lead_ws) {
    js_ctx* c = (js_ctx*)(intptr_t)h;
    memset(&c->st, 0, offsetof(js_state, fr));
    c->st.mode = JS_VALUE;
    c->st.cur = root;
    c->st.lead = (uint8_t)(lead_ws != 0);
}
int st_json_feed(int64_t h, const char* s, int n) {
    js_ctx* c = (js_ctx*)(intptr_t)h;
    for (int i = 0; i < n; i++) if (!js_step(c, &c->st, (unsigned char)s[i])) return 0;
    return 1;
}
int st_json_done(int64_t h) { return ((js_ctx*)(intptr_t)h)->st.mode == JS_DONE; }

typedef struct { js_ctx* c; float* logits; } js_mask_ctx;
static void js_mask_task(void* ctx_, int64_t i0, int64_t i1, int tid) {
    (void)tid;
    js_mask_ctx* m = (js_mask_ctx*)ctx_;
    const js_ctx* c = m->c;
    const js_state* st = &c->st;
    js_state s;
    for (int64_t id = i0; id < i1; id++) {
        const char* t = c->tok[id];
        int good = t != NULL;
        if (good) {
            /* a token of n bytes can only reach the top n+1 frames: copy just those */
            int nt = c->tok_n[id];
            int k = st->depth < nt + 1 ? st->depth : nt + 1;
            memcpy(&s, st, offsetof(js_state, fr));
            memcpy(&s.fr[st->depth - k], &st->fr[st->depth - k], (size_t)k * sizeof(js_frame));
            for (int i = 0; i < nt && good; i++) good = js_step(c, &s, (unsigned char)t[i]);
        }
        if (!good) m->logits[id] = -1e30f;
    }
}
/* Masks every token that cannot come next. Returns how many remain allowed. */
int st_json_mask(int64_t h, float* logits, int n_vocab) {
    js_ctx* c = (js_ctx*)(intptr_t)h;
    if (n_vocab > c->n_vocab) {
        for (int i = c->n_vocab; i < n_vocab; i++) logits[i] = -1e30f;
        n_vocab = c->n_vocab;
    }
    js_mask_ctx m = { c, logits };
    st_parallel(js_mask_task, &m, n_vocab, 4096);
    int left = 0;
    for (int i = 0; i < n_vocab; i++) left += logits[i] > -1e29f;
    return left;
}

/* ---- built-in tools: helpers ------------------------------------------------ */
static char* g_run_out;
static int g_run_exit;

/* Runs a command line (Windows: CreateProcess; elsewhere: sh -c) in cwd, with
 * stdin empty and stdout+stderr captured up to max_out bytes. Past timeout_ms
 * the command and everything it started are killed. The exit code is
 * st_run_exit(): -1 timed out, -2 could not start. */
const char* st_run(const char* cmd, const char* cwd, int timeout_ms, int max_out) {
    free(g_run_out);
    if (max_out < 256) max_out = 256;
    g_run_out = (char*)malloc((size_t)max_out + 1);
    size_t n = 0;
    g_run_exit = -2;
    double t0 = st_now_ms();
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE rd, wr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) { strcpy(g_run_out, "could not create a pipe"); return g_run_out; }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    STARTUPINFOA si; memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul; si.hStdOutput = wr; si.hStdError = wr;
    PROCESS_INFORMATION pi;
    /* a job, so a timeout kills whatever the command started too */
    HANDLE job = CreateJobObjectA(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li; memset(&li, 0, sizeof li);
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li);
    char* cl = _strdup(cmd);
    BOOL started = CreateProcessA(NULL, cl, NULL, NULL, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED, NULL,
                                  cwd && *cwd ? cwd : NULL, &si, &pi);
    free(cl);
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!started) {
        snprintf(g_run_out, (size_t)max_out, "could not start it (error %lu)", GetLastError());
        CloseHandle(rd); CloseHandle(job);
        return g_run_out;
    }
    AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    int exited = 0;
    for (;;) {
        DWORD avail = 0;
        if (PeekNamedPipe(rd, NULL, 0, NULL, &avail, NULL) && avail > 0) {
            char tmp[4096];
            DWORD got = 0;
            if (ReadFile(rd, tmp, avail > sizeof tmp ? (DWORD)sizeof tmp : avail, &got, NULL) && got > 0) {
                size_t take = got;
                if (n + take > (size_t)max_out) take = (size_t)max_out - n;
                memcpy(g_run_out + n, tmp, take);
                n += take;
            }
            continue;
        }
        if (exited) break;   /* exited and drained */
        if (WaitForSingleObject(pi.hProcess, 20) == WAIT_OBJECT_0) { exited = 1; continue; }
        if (st_now_ms() - t0 > timeout_ms) { TerminateJobObject(job, 1); g_run_exit = -1; break; }
    }
    if (g_run_exit != -1) {
        DWORD code = 0;
        GetExitCodeProcess(pi.hProcess, &code);
        g_run_exit = (int)code;
    }
    CloseHandle(pi.hProcess);
    CloseHandle(rd);
    CloseHandle(job);
#else
    int fds[2];
    if (pipe(fds) != 0) { strcpy(g_run_out, "could not create a pipe"); return g_run_out; }
    pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); strcpy(g_run_out, "could not start it (fork failed)"); return g_run_out; }
    if (pid == 0) {
        setpgid(0, 0);
        int nul = open("/dev/null", O_RDONLY);
        if (nul >= 0) dup2(nul, 0);
        dup2(fds[1], 1); dup2(fds[1], 2);
        close(fds[0]); close(fds[1]);
        if (cwd && *cwd && chdir(cwd) != 0) _exit(126);
        execl("/bin/sh", "sh", "-c", cmd, (char*)NULL);
        _exit(127);
    }
    close(fds[1]);
    fcntl(fds[0], F_SETFL, fcntl(fds[0], F_GETFL) | O_NONBLOCK);
    int status = 0, exited = 0;
    for (;;) {
        char tmp[4096];
        ssize_t got = read(fds[0], tmp, sizeof tmp);
        if (got > 0) {
            size_t take = (size_t)got;
            if (n + take > (size_t)max_out) take = (size_t)max_out - n;
            memcpy(g_run_out + n, tmp, take);
            n += take;
            continue;
        }
        if (exited) break;
        if (waitpid(pid, &status, WNOHANG) == pid) { exited = 1; continue; }
        if (st_now_ms() - t0 > timeout_ms) {
            kill(-pid, SIGKILL);
            waitpid(pid, &status, 0);
            g_run_exit = -1;
            break;
        }
        struct timespec ts = { 0, 20 * 1000000 };
        nanosleep(&ts, NULL);
    }
    close(fds[0]);
    if (g_run_exit != -1) g_run_exit = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
    g_run_out[n] = 0;
    return g_run_out;
}
int st_run_exit(void) { return g_run_exit; }

/* The canonical absolute path of an existing file or folder (links resolved),
 * or "" if there is none. */
const char* st_realpath(const char* path) {
    static char out[4096];
    out[0] = 0;
#ifdef _WIN32
    HANDLE h = CreateFileA(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                           OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (h == INVALID_HANDLE_VALUE) return out;
    DWORD k = GetFinalPathNameByHandleA(h, out, sizeof out, FILE_NAME_NORMALIZED);
    CloseHandle(h);
    if (k == 0 || k >= sizeof out) { out[0] = 0; return out; }
    /* \\?\C:\x -> C:\x ; \\?\UNC\server\share -> \\server\share */
    if (strncmp(out, "\\\\?\\UNC\\", 8) == 0) { memmove(out + 2, out + 8, strlen(out + 8) + 1); }
    else if (strncmp(out, "\\\\?\\", 4) == 0) { memmove(out, out + 4, strlen(out + 4) + 1); }
#else
    char* r = realpath(path, NULL);
    if (!r) return out;
    snprintf(out, sizeof out, "%s", r);
    free(r);
#endif
    return out;
}

/* A number as a calculator shows it: whole numbers below 2^53 in full (they are
 * exact), anything else to 15 significant digits. */
const char* st_fmt_num(double x) {
    static char out[64];
    if (x == 0) x = 0;   /* no "-0" */
    if (x == floor(x) && fabs(x) < 9007199254740992.0) snprintf(out, sizeof out, "%.0f", x);   /* exact */
    else snprintf(out, sizeof out, "%.15g", x);
    return out;
}

/* Local time minus UTC, in minutes. */
int st_utc_offset_min(void) {
    time_t now = time(NULL);
    struct tm lt, gt;
#ifdef _WIN32
    localtime_s(&lt, &now); gmtime_s(&gt, &now);
#else
    localtime_r(&now, &lt); gmtime_r(&now, &gt);
#endif
    int d = (lt.tm_yday - gt.tm_yday);
    if (d > 1) d = -1; else if (d < -1) d = 1;   /* across a year boundary */
    return d * 1440 + (lt.tm_hour - gt.tm_hour) * 60 + (lt.tm_min - gt.tm_min);
}

/* ---- MCP stdio processes --------------------------------------------------- */
#define ST_MCP_MAX 16
#define ST_MCP_LINE (2 * 1024 * 1024)

typedef struct {
    int used;
    int alive;
#ifdef _WIN32
    HANDLE proc;
    HANDLE in_wr;
    HANDLE out_rd;
    HANDLE job;
#else
    pid_t pid;
    int in_wr;
    int out_rd;
#endif
    char* buf;
    size_t len;
    size_t cap;
} StMcp;

static StMcp g_mcp[ST_MCP_MAX];
static char* g_mcp_line;

static void st_mcp_free_slot(StMcp* p) {
#ifdef _WIN32
    if (p->in_wr) { CloseHandle(p->in_wr); p->in_wr = NULL; }
    if (p->out_rd) { CloseHandle(p->out_rd); p->out_rd = NULL; }
    if (p->proc) {
        TerminateProcess(p->proc, 1);
        CloseHandle(p->proc);
        p->proc = NULL;
    }
    if (p->job) { CloseHandle(p->job); p->job = NULL; }   /* KILL_ON_JOB_CLOSE takes the children */
#else
    if (p->in_wr >= 0) { close(p->in_wr); p->in_wr = -1; }
    if (p->out_rd >= 0) { close(p->out_rd); p->out_rd = -1; }
    if (p->pid > 0) {
        kill(-p->pid, SIGKILL);
        waitpid(p->pid, NULL, 0);
        p->pid = 0;
    }
#endif
    free(p->buf);
    memset(p, 0, sizeof *p);
#ifndef _WIN32
    p->in_wr = -1;
    p->out_rd = -1;
#endif
}

static int st_mcp_append(StMcp* p, const char* s, size_t n) {
    if (p->len + n > 4 * 1024 * 1024) {
        size_t drop = p->len / 2;
        memmove(p->buf, p->buf + drop, p->len - drop);
        p->len -= drop;
    }
    if (p->len + n + 1 > p->cap) {
        size_t cap = p->cap ? p->cap * 2 : 8192;
        while (cap < p->len + n + 1) cap *= 2;
        char* b = (char*)realloc(p->buf, cap);
        if (!b) return 0;
        p->buf = b;
        p->cap = cap;
    }
    memcpy(p->buf + p->len, s, n);
    p->len += n;
    return 1;
}

int st_mcp_start(const char* cmdline, const char* cwd) {
    if (!cmdline || !cmdline[0]) return 0;
    int slot = -1;
    for (int i = 0; i < ST_MCP_MAX; i++) {
        if (!g_mcp[i].used || !g_mcp[i].alive) { slot = i; break; }
    }
    if (slot < 0) return 0;
    if (g_mcp[slot].used) st_mcp_free_slot(&g_mcp[slot]);
    StMcp* p = &g_mcp[slot];
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof sa);
    sa.nLength = sizeof sa;
    sa.bInheritHandle = TRUE;
    HANDLE in_rd = NULL, in_wr = NULL, out_rd = NULL, out_wr = NULL;
    if (!CreatePipe(&in_rd, &in_wr, &sa, 0)) return 0;
    if (!CreatePipe(&out_rd, &out_wr, &sa, 0)) {
        CloseHandle(in_rd); CloseHandle(in_wr); return 0;
    }
    SetHandleInformation(in_wr, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileA("NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    STARTUPINFOA si;
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = in_rd;
    si.hStdOutput = out_wr;
    si.hStdError = (nul != INVALID_HANDLE_VALUE) ? nul : out_wr;
    PROCESS_INFORMATION pi;
    memset(&pi, 0, sizeof pi);
    HANDLE job = CreateJobObjectA(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
    memset(&li, 0, sizeof li);
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li);
    char* cl = _strdup(cmdline);
    BOOL ok = CreateProcessA(NULL, cl, NULL, NULL, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED, NULL,
                             cwd && cwd[0] ? cwd : NULL, &si, &pi);
    free(cl);
    CloseHandle(in_rd);
    CloseHandle(out_wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) {
        CloseHandle(in_wr); CloseHandle(out_rd); CloseHandle(job);
        return 0;
    }
    AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    p->used = 1;
    p->alive = 1;
    p->proc = pi.hProcess;
    p->in_wr = in_wr;
    p->out_rd = out_rd;
    p->job = job;
#else
    int in_pipe[2], out_pipe[2];
    if (pipe(in_pipe) != 0) return 0;
    if (pipe(out_pipe) != 0) { close(in_pipe[0]); close(in_pipe[1]); return 0; }
    pid_t pid = fork();
    if (pid < 0) {
        close(in_pipe[0]); close(in_pipe[1]); close(out_pipe[0]); close(out_pipe[1]);
        return 0;
    }
    if (pid == 0) {
        setpgid(0, 0);
        dup2(in_pipe[0], 0);
        dup2(out_pipe[1], 1);
        int nul = open("/dev/null", O_WRONLY);
        if (nul >= 0) dup2(nul, 2);
        close(in_pipe[0]); close(in_pipe[1]); close(out_pipe[0]); close(out_pipe[1]);
        if (cwd && cwd[0] && chdir(cwd) != 0) _exit(126);
        execl("/bin/sh", "sh", "-c", cmdline, (char*)NULL);
        _exit(127);
    }
    close(in_pipe[0]);
    close(out_pipe[1]);
    fcntl(out_pipe[0], F_SETFL, fcntl(out_pipe[0], F_GETFL) | O_NONBLOCK);
    p->used = 1;
    p->alive = 1;
    p->pid = pid;
    p->in_wr = in_pipe[1];
    p->out_rd = out_pipe[0];
#endif
    return slot + 1;
}

int st_mcp_write(int id, const char* data, int n) {
    if (id < 1 || id > ST_MCP_MAX || !data || n < 0) return 0;
    StMcp* p = &g_mcp[id - 1];
    if (!p->alive) return 0;
#ifdef _WIN32
    int left = n;
    const char* s = data;
    while (left > 0) {
        DWORD w = 0;
        if (!WriteFile(p->in_wr, s, (DWORD)left, &w, NULL) || w == 0) { p->alive = 0; return 0; }
        s += w;
        left -= (int)w;
    }
    return n;
#else
    int left = n;
    const char* s = data;
    while (left > 0) {
        ssize_t w = write(p->in_wr, s, (size_t)left);
        if (w < 0) { if (errno == EINTR) continue; p->alive = 0; return 0; }
        s += w;
        left -= (int)w;
    }
    return n;
#endif
}

const char* st_mcp_readline(int id, int timeout_ms) {
    static char empty[] = "";
    if (id < 1 || id > ST_MCP_MAX) return empty;
    StMcp* p = &g_mcp[id - 1];
    if (!p->alive || !p->out_rd) return empty;
    if (!g_mcp_line) g_mcp_line = (char*)malloc(ST_MCP_LINE);
    if (!g_mcp_line) return empty;
    double t0 = st_now_ms();
    for (;;) {
        for (size_t i = 0; i < p->len; i++) {
            if (p->buf[i] != '\n') continue;
            size_t n = i;
            if (n > 0 && p->buf[n - 1] == '\r') n--;
            if (n == 0) {
                memmove(p->buf, p->buf + i + 1, p->len - (i + 1));
                p->len -= i + 1;
                i = (size_t)-1;
                continue;
            }
            if (n >= ST_MCP_LINE) n = ST_MCP_LINE - 1;
            memcpy(g_mcp_line, p->buf, n);
            g_mcp_line[n] = 0;
            memmove(p->buf, p->buf + i + 1, p->len - (i + 1));
            p->len -= i + 1;
            return g_mcp_line;
        }
        if (timeout_ms > 0 && st_now_ms() - t0 > timeout_ms) return empty;
#ifdef _WIN32
        DWORD avail = 0;
        if (!PeekNamedPipe(p->out_rd, NULL, 0, NULL, &avail, NULL)) { p->alive = 0; return empty; }
        if (avail == 0) {
            DWORD code = 0;
            if (GetExitCodeProcess(p->proc, &code) && code != STILL_ACTIVE) { p->alive = 0; return empty; }
            Sleep(15);
            continue;
        }
        char tmp[4096];
        DWORD got = 0;
        DWORD want = avail < sizeof tmp ? avail : (DWORD)sizeof tmp;
        if (!ReadFile(p->out_rd, tmp, want, &got, NULL) || got == 0) { p->alive = 0; return empty; }
        if (!st_mcp_append(p, tmp, got)) { p->alive = 0; return empty; }
#else
        char tmp[4096];
        ssize_t got = read(p->out_rd, tmp, sizeof tmp);
        if (got > 0) {
            if (!st_mcp_append(p, tmp, (size_t)got)) { p->alive = 0; return empty; }
            continue;
        }
        if (got == 0) { p->alive = 0; return empty; }
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) { p->alive = 0; return empty; }
        int status = 0;
        if (waitpid(p->pid, &status, WNOHANG) == p->pid) { p->alive = 0; p->pid = 0; return empty; }
        struct timespec ts = { 0, 15 * 1000000 };
        nanosleep(&ts, NULL);
#endif
    }
}

void st_mcp_kill(int id) {
    if (id < 1 || id > ST_MCP_MAX) return;
    if (g_mcp[id - 1].used) st_mcp_free_slot(&g_mcp[id - 1]);
}

void st_mcp_kill_all(void) {
    for (int i = 0; i < ST_MCP_MAX; i++) if (g_mcp[i].used) st_mcp_free_slot(&g_mcp[i]);
}

/* ---- the web chat page that `strata serve` returns at / ---- */
#include "web_ui.inc"
const char* st_web_ui(void) { return (const char*)ST_WEB_UI; }
