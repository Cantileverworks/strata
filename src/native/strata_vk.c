/* Strata GPU backend (Vulkan compute). See strata_vk.h. */
#include "strata_vk.h"
#include "strata_native.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VK_NO_PROTOTYPES
#include "third_party/vulkan/vulkan_core.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "vk_shaders.inc"

/* ---------------------------------------------------------------------------
 * function loading
 * ------------------------------------------------------------------------- */

#define SV_INSTANCE_FNS(X) \
    X(DestroyInstance) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) \
    X(GetPhysicalDeviceQueueFamilyProperties) X(GetPhysicalDeviceMemoryProperties) \
    X(GetPhysicalDeviceMemoryProperties2) X(CreateDevice) X(GetDeviceProcAddr) \
    X(EnumerateDeviceExtensionProperties) X(GetPhysicalDeviceFeatures2) X(GetPhysicalDeviceProperties2)

#define SV_DEVICE_FNS(X) \
    X(DestroyDevice) X(GetDeviceQueue) X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) \
    X(AllocateMemory) X(FreeMemory) X(BindBufferMemory) X(MapMemory) X(UnmapMemory) \
    X(InvalidateMappedMemoryRanges) X(CreateShaderModule) X(DestroyShaderModule) \
    X(CreateDescriptorSetLayout) X(CreatePipelineLayout) X(CreateComputePipelines) \
    X(CreateDescriptorPool) X(ResetDescriptorPool) X(AllocateDescriptorSets) X(UpdateDescriptorSets) \
    X(CreateCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) \
    X(ResetCommandBuffer) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) \
    X(CmdDispatch) X(CmdPipelineBarrier) X(CmdCopyBuffer) X(CmdFillBuffer) X(QueueSubmit) \
    X(CreateFence) X(WaitForFences) X(ResetFences) X(DeviceWaitIdle) X(DestroyPipeline) \
    X(DestroyPipelineLayout) X(DestroyDescriptorSetLayout) X(DestroyDescriptorPool) \
    X(DestroyCommandPool) X(DestroyFence) X(CreateSemaphore) X(DestroySemaphore) X(QueueWaitIdle)

#define SV_DECL(name) static PFN_vk##name vk##name;
static PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
static PFN_vkCreateInstance vkCreateInstance;
SV_INSTANCE_FNS(SV_DECL)
SV_DEVICE_FNS(SV_DECL)

/* ---------------------------------------------------------------------------
 * state
 * ------------------------------------------------------------------------- */

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    int64_t size;
    int type;        /* for weights: the GGML type as stored (after any conversion) */
    int used;
    int host;        /* in system memory (sv_alloc_host), not VRAM */
    uint8_t* map;    /* sv_alloc_host_mapped: where the CPU sees it */
    int cached;      /* ... and CPU reads from it are cached (fast) */
    int use_batch, use_item;   /* the compute segment that last read it (sv_xfer_use) */
} sv_buffer;

#define SV_MAX_BUFFERS 4096
#define SV_STAGE_BYTES ((int64_t)64 << 20)
#define SV_MAX_SETS 8192
#define SV_MAX_FETCH 64
#define SV_MAX_ITEMS 512

enum { P_MV = 0, P_MM = 8, P_RMSNORM = 16, P_ELT, P_ROPE, P_KV_STORE, P_ATTN, P_ATTN_MERGE, P_ATTN_D256, P_KV_STORE_Q8, P_ATTN_Q8, P_ATTN_Q8_D256, P_QUANT_ACT, P_ATTN_PF, P_ATTN_PF_Q8,
       P_MMQ, P_MVQ = P_MMQ + 8, P_MVQ8 = P_MVQ + 8, P_MVQ4 = P_MVQ8 + 8, P_COUNT = P_MVQ4 + 8 };

/* Partial results of split attention (see sv_attention): made at init, since
 * buffers cannot be created while a command buffer is being recorded. */
#define SV_ATTN_PART_BYTES ((int64_t)8 << 20)
static int64_t g_attn_part;

/* int8 matmul (mmq.comp): activations are quantized into these scratch buffers
 * first; a batch larger than they hold is done in several dispatches. The last
 * quantized input is remembered, so Q, K and V (and gate and up), which read
 * the same activations, quantize them once. */
#define SV_XQ_BYTES ((int64_t)8 << 20)
static int64_t g_qx, g_qd;
static int g_int8;              /* 1: use mmq for quantized weights */
static int g_mvq = 1;           /* 1: and mvq for generation (STRATA_MVQ=0 turns it off) */
static int g_mvq8 = 1;          /* 1: the 8-token mvq for 2..64 tokens (STRATA_MVQ8=0 turns it off) */
static struct { int64_t x, x_off, cols; int n_tok, valid; } g_qc;
static int g_vk_debug;
static double g_prof_ms[64];
static long g_prof_n[64];
int sv_end(void);
void sv_begin(void);


static struct {
    int ready;
    char err[256];
    char name[256];
    void* lib;
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkPhysicalDeviceMemoryProperties memprops;
    uint32_t mt_device, mt_upload, mt_readback;
    int has_budget;
    int has_dot;        /* VK_KHR_shader_integer_dot_product enabled */
    int unified;
    int64_t vram_total, mine;

    sv_buffer bufs[SV_MAX_BUFFERS];

    /* staging for immediate uploads/downloads, and per-batch ring */
    VkBuffer up_buf; VkDeviceMemory up_mem; uint8_t* up_ptr;
    VkBuffer rb_buf; VkDeviceMemory rb_mem; uint8_t* rb_ptr; int rb_coherent;
    VkBuffer bs_buf; VkDeviceMemory bs_mem; uint8_t* bs_ptr; int64_t bs_used;
    int64_t rb_used;
    struct { uint8_t* dst; int64_t off, n; } fetch[SV_MAX_FETCH];
    int n_fetch;

    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipes[P_COUNT];
    VkDescriptorPool dpool;
    VkCommandPool cpool;
    VkCommandBuffer cmd;     /* the command buffer being recorded (the current segment) */
    VkFence fence;
    /* Copies on a transfer queue that overlap compute (sv_xfer): a batch is then
     * a list of items, compute segments and copies, submitted in the order they
     * were recorded, each waiting on the semaphore of the item it depends on. */
    uint32_t tfam;
    VkQueue tqueue;
    VkCommandPool tpool;
    int has_xfer;
    VkCommandBuffer segs[SV_MAX_ITEMS]; int n_segs, seg_used;
    VkCommandBuffer xcbs[SV_MAX_ITEMS]; int n_xcbs, x_used;
    struct { int xfer; VkCommandBuffer cb; VkSemaphore wait; VkSemaphore sig[4]; int nsig; } items[SV_MAX_ITEMS * 2];
    int n_items, cur_item;
    VkSemaphore sems[SV_MAX_ITEMS * 4]; int sem_waited[SV_MAX_ITEMS * 4]; int n_sems, sem_used;
    int batch;
    int recording;
    int64_t dummy;
    double last_ms;
} V;

static int fail(const char* msg) {
    snprintf(V.err, sizeof V.err, "%s", msg);
    return 0;
}

const char* sv_error(void) { return V.err; }
int sv_ready(void) { return V.ready; }
const char* sv_device_name(void) { return V.name; }
int64_t sv_vram_total(void) { return V.vram_total; }
int64_t sv_vram_mine(void) { return V.mine; }
int sv_unified(void) { return V.unified; }
double sv_last_ms(void) { return V.last_ms; }

/* ---------------------------------------------------------------------------
 * init
 * ------------------------------------------------------------------------- */

static int load_library(void) {
#ifdef _WIN32
    HMODULE h = LoadLibraryA("vulkan-1.dll");
    if (!h) return fail("vulkan-1.dll not found (no Vulkan driver)");
    vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)(void*)GetProcAddress(h, "vkGetInstanceProcAddr");
#else
    void* h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#ifdef __APPLE__
    if (!h) h = dlopen("libvulkan.1.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("libMoltenVK.dylib", RTLD_NOW | RTLD_LOCAL);
#endif
    if (!h) return fail("libvulkan not found (no Vulkan driver)");
    vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
#endif
    V.lib = (void*)h;
    if (!vkGetInstanceProcAddr) return fail("vkGetInstanceProcAddr missing");
    vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(NULL, "vkCreateInstance");
    return vkCreateInstance ? 1 : fail("vkCreateInstance missing");
}

static uint32_t find_memtype(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < V.memprops.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = V.memprops.memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) && (f & want) == want && !(f & avoid)) return i;
    }
    return UINT32_MAX;
}

static int create_raw_buffer(int64_t size, uint32_t memtype_pref_flags, int host, VkBuffer* out_buf,
                             VkDeviceMemory* out_mem, uint32_t* out_type) {
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = (VkDeviceSize)size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    uint32_t fams[2] = { V.qfam, V.tfam };
    if (V.has_xfer) {   /* the transfer queue writes buffers that compute reads */
        bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bi.queueFamilyIndexCount = 2;
        bi.pQueueFamilyIndices = fams;
    }
    if (vkCreateBuffer(V.dev, &bi, NULL, out_buf) != VK_SUCCESS) return 0;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(V.dev, *out_buf, &req);
    uint32_t mt;
    if (host) {
        mt = find_memtype(req.memoryTypeBits, memtype_pref_flags, 0);
        if (mt == UINT32_MAX) mt = find_memtype(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    } else {
        /* device-local, preferably not the small host-visible BAR window */
        mt = find_memtype(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, V.unified ? 0 : VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (mt == UINT32_MAX) mt = find_memtype(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    }
    if (mt == UINT32_MAX) { vkDestroyBuffer(V.dev, *out_buf, NULL); return 0; }
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    if (vkAllocateMemory(V.dev, &ai, NULL, out_mem) != VK_SUCCESS) { vkDestroyBuffer(V.dev, *out_buf, NULL); return 0; }
    vkBindBufferMemory(V.dev, *out_buf, *out_mem, 0);
    if (out_type) *out_type = mt;
    return 1;
}

static int create_pipelines(void) {
    VkDescriptorSetLayoutBinding b[6];
    for (int i = 0; i < 6; i++) {
        memset(&b[i], 0, sizeof b[i]);
        b[i].binding = (uint32_t)i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dci.bindingCount = 6;
    dci.pBindings = b;
    if (vkCreateDescriptorSetLayout(V.dev, &dci, NULL, &V.dsl) != VK_SUCCESS) return fail("descriptor set layout");
    VkPushConstantRange pr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 128 };
    VkPipelineLayoutCreateInfo pci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pci.setLayoutCount = 1;
    pci.pSetLayouts = &V.dsl;
    pci.pushConstantRangeCount = 1;
    pci.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(V.dev, &pci, NULL, &V.pl) != VK_SUCCESS) return fail("pipeline layout");

    static const char* type_names[8] = { "f32", "f16", "q4_0", "q8_0", "q4_k", "q5_k", "q6_k", NULL };
    for (int s = 0; s < SV_N_SHADERS; s++) {
        const sv_shader_src* src = &sv_shaders[s];
        int slot = -1;
        for (int t = 0; type_names[t]; t++) {
            char nm[32];
            snprintf(nm, sizeof nm, "mv_%s", type_names[t]);
            if (!strcmp(src->name, nm)) slot = P_MV + t;
            snprintf(nm, sizeof nm, "mm_%s", type_names[t]);
            if (!strcmp(src->name, nm)) slot = P_MM + t;
        }
        if (!strcmp(src->name, "rmsnorm")) slot = P_RMSNORM;
        if (!strcmp(src->name, "elt")) slot = P_ELT;
        if (!strcmp(src->name, "rope")) slot = P_ROPE;
        if (!strcmp(src->name, "kv_store")) slot = P_KV_STORE;
        if (!strcmp(src->name, "attn")) slot = P_ATTN;
        if (!strcmp(src->name, "attn_merge")) slot = P_ATTN_MERGE;
        if (!strcmp(src->name, "attn_d256")) slot = P_ATTN_D256;
        if (!strcmp(src->name, "kv_store_q8")) slot = P_KV_STORE_Q8;
        if (!strcmp(src->name, "attn_q8")) slot = P_ATTN_Q8;
        if (!strcmp(src->name, "attn_q8_d256")) slot = P_ATTN_Q8_D256;
        if (!strcmp(src->name, "quant_act")) slot = P_QUANT_ACT;
        if (!strcmp(src->name, "attn_pf")) slot = P_ATTN_PF;
        if (!strcmp(src->name, "attn_pf_q8")) slot = P_ATTN_PF_Q8;
        if (!strncmp(src->name, "mmq_", 4) || !strncmp(src->name, "mvq_", 4) || !strncmp(src->name, "mvq8_", 5) || !strncmp(src->name, "mvq4_", 5)) {
            if (!V.has_dot) continue;
            int base = src->name[1] == 'm' ? P_MMQ : (src->name[3] == '8' ? P_MVQ8 : (src->name[3] == '4' ? P_MVQ4 : P_MVQ));
            const char* tn = src->name + (src->name[3] == '_' ? 4 : 5);
            for (int t = 0; type_names[t]; t++) if (!strcmp(tn, type_names[t])) slot = base + t;
        }
        if (slot < 0) continue;
        VkShaderModuleCreateInfo mci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        mci.codeSize = src->size;
        mci.pCode = src->code;
        VkShaderModule mod;
        if (vkCreateShaderModule(V.dev, &mci, NULL, &mod) != VK_SUCCESS) return fail("shader module");
        VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = V.pl;
        VkResult r = vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &V.pipes[slot]);
        vkDestroyShaderModule(V.dev, mod, NULL);
        if (r != VK_SUCCESS) { snprintf(V.err, sizeof V.err, "pipeline %s failed (%d)", src->name, (int)r); return 0; }
    }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, SV_MAX_SETS * 6 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = SV_MAX_SETS;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(V.dev, &dpi, NULL, &V.dpool) != VK_SUCCESS) return fail("descriptor pool");
    return 1;
}

static int type_slot(int type) {
    switch (type) {
        case ST_F32: return 0; case ST_F16: return 1; case ST_Q4_0: return 2; case ST_Q8_0: return 3;
        case ST_Q4_K: return 4; case ST_Q5_K: return 5; case ST_Q6_K: return 6;
    }
    return -1;
}

int sv_init(int device) {
    if (V.ready) return 1;
    V.err[0] = 0;
    if (getenv("STRATA_NO_GPU")) return fail("disabled by STRATA_NO_GPU");
    if (!load_library()) return 0;

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "strata";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, NULL, &V.inst) != VK_SUCCESS) return fail("vkCreateInstance failed (Vulkan 1.1 needed)");
#define SV_LOAD_I(name) vk##name = (PFN_vk##name)vkGetInstanceProcAddr(V.inst, "vk" #name); if (!vk##name) return fail("missing vk" #name);
    SV_INSTANCE_FNS(SV_LOAD_I)

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(V.inst, &n, NULL);
    if (n == 0) return fail("no Vulkan devices");
    VkPhysicalDevice devs[16];
    if (n > 16) n = 16;
    vkEnumeratePhysicalDevices(V.inst, &n, devs);
    const char* env = getenv("STRATA_GPU");
    if (env) device = atoi(env);
    int best = -1;
    int64_t best_score = -1;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.apiVersion < VK_API_VERSION_1_1) continue;
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(devs[i], &mp);
        int64_t heap = 0;
        for (uint32_t h = 0; h < mp.memoryHeapCount; h++)
            if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT && (int64_t)mp.memoryHeaps[h].size > heap) heap = (int64_t)mp.memoryHeaps[h].size;
        int64_t score = heap;
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += (int64_t)1 << 40;
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 0;
        if (device >= 0) score = (int)i == device ? 1 : -1;
        if (score > best_score) { best_score = score; best = (int)i; }
    }
    if (best < 0 || best_score <= 0) return fail("no usable GPU");
    V.phys = devs[best];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(V.phys, &props);
    snprintf(V.name, sizeof V.name, "%s", props.deviceName);
    V.unified = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    vkGetPhysicalDeviceMemoryProperties(V.phys, &V.memprops);
    for (uint32_t h = 0; h < V.memprops.memoryHeapCount; h++)
        if (V.memprops.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT && (int64_t)V.memprops.memoryHeaps[h].size > V.vram_total)
            V.vram_total = (int64_t)V.memprops.memoryHeaps[h].size;

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(V.phys, &nq, NULL);
    VkQueueFamilyProperties qf[32];
    if (nq > 32) nq = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(V.phys, &nq, qf);
    V.qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; i++)   /* prefer a compute queue without graphics (async compute) */
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { V.qfam = i; break; }
    if (V.qfam == UINT32_MAX)
        for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { V.qfam = i; break; }
    if (V.qfam == UINT32_MAX) return fail("no compute queue");

    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(V.phys, NULL, &ne, NULL);
    VkExtensionProperties* exts = (VkExtensionProperties*)calloc(ne ? ne : 1, sizeof *exts);
    vkEnumerateDeviceExtensionProperties(V.phys, NULL, &ne, exts);
    const char* enable[4];
    uint32_t n_enable = 0;
    int dot_ext = 0;
    for (uint32_t i = 0; i < ne; i++) {
        if (!strcmp(exts[i].extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) { V.has_budget = 1; enable[n_enable++] = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME; }
        if (!strcmp(exts[i].extensionName, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) dot_ext = 1;
    }
    free(exts);

    /* int8 dot products: used when the driver says they are hardware-accelerated
     * (STRATA_INT8=0 turns them off, =1 uses them even when not accelerated) */
    VkPhysicalDeviceShaderIntegerDotProductFeatures dotf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES };
    const char* int8_env = getenv("STRATA_INT8");
    if (dot_ext && !(int8_env && atoi(int8_env) == 0)) {
        VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        f2.pNext = &dotf;
        vkGetPhysicalDeviceFeatures2(V.phys, &f2);
        VkPhysicalDeviceShaderIntegerDotProductProperties dp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES };
        VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        p2.pNext = &dp;
        vkGetPhysicalDeviceProperties2(V.phys, &p2);
        int fast = dp.integerDotProduct4x8BitPackedSignedAccelerated || (int8_env && atoi(int8_env) == 1);
        if (dotf.shaderIntegerDotProduct && fast) {
            V.has_dot = 1;
            enable[n_enable++] = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
        }
    }
    dotf.pNext = NULL;

    /* a transfer-only family (the copy engines) for copies that overlap compute */
    V.tfam = UINT32_MAX;
    const char* xenv = getenv("STRATA_XFER");
    if (!(xenv && atoi(xenv) == 0))
        for (uint32_t i = 0; i < nq; i++)
            if ((qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qf[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT))) { V.tfam = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci[2] = { { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO }, { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO } };
    qci[0].queueFamilyIndex = V.qfam;
    qci[0].queueCount = 1;
    qci[0].pQueuePriorities = &prio;
    qci[1].queueFamilyIndex = V.tfam;
    qci[1].queueCount = 1;
    qci[1].pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = V.tfam != UINT32_MAX ? 2 : 1;
    dci.pQueueCreateInfos = qci;
    dci.enabledExtensionCount = n_enable;
    dci.ppEnabledExtensionNames = enable;
    if (V.has_dot) { dotf.shaderIntegerDotProduct = VK_TRUE; dci.pNext = &dotf; }
    if (vkCreateDevice(V.phys, &dci, NULL, &V.dev) != VK_SUCCESS) return fail("vkCreateDevice failed");
#define SV_LOAD_D(name) vk##name = (PFN_vk##name)vkGetDeviceProcAddr(V.dev, "vk" #name); if (!vk##name) return fail("missing vk" #name);
    SV_DEVICE_FNS(SV_LOAD_D)
    vkGetDeviceQueue(V.dev, V.qfam, 0, &V.queue);
    if (V.tfam != UINT32_MAX) {
        vkGetDeviceQueue(V.dev, V.tfam, 0, &V.tqueue);
        VkCommandPoolCreateInfo tpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        tpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        tpi.queueFamilyIndex = V.tfam;
        V.has_xfer = vkCreateCommandPool(V.dev, &tpi, NULL, &V.tpool) == VK_SUCCESS;
    }

    if (!create_raw_buffer(SV_STAGE_BYTES, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1, &V.up_buf, &V.up_mem, NULL))
        return fail("staging buffer");
    uint32_t rbt = 0;
    if (!create_raw_buffer(SV_STAGE_BYTES, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1, &V.rb_buf, &V.rb_mem, &rbt))
        return fail("readback buffer");
    V.rb_coherent = (V.memprops.memoryTypes[rbt].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    if (!create_raw_buffer(SV_STAGE_BYTES, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1, &V.bs_buf, &V.bs_mem, NULL))
        return fail("batch staging buffer");
    vkMapMemory(V.dev, V.up_mem, 0, VK_WHOLE_SIZE, 0, (void**)&V.up_ptr);
    vkMapMemory(V.dev, V.rb_mem, 0, VK_WHOLE_SIZE, 0, (void**)&V.rb_ptr);
    vkMapMemory(V.dev, V.bs_mem, 0, VK_WHOLE_SIZE, 0, (void**)&V.bs_ptr);

    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = V.qfam;
    if (vkCreateCommandPool(V.dev, &cpi, NULL, &V.cpool) != VK_SUCCESS) return fail("command pool");
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cai.commandPool = V.cpool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(V.dev, &cai, &V.cmd) != VK_SUCCESS) return fail("command buffer");
    V.segs[0] = V.cmd;
    V.n_segs = 1;
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(V.dev, &fci, NULL, &V.fence) != VK_SUCCESS) return fail("fence");
    if (!create_pipelines()) return 0;
    V.ready = 1;
    V.dummy = sv_alloc(256);
    g_attn_part = sv_alloc(SV_ATTN_PART_BYTES);
    if (V.has_dot) {
        g_qx = sv_alloc(SV_XQ_BYTES);
        g_qd = sv_alloc(SV_XQ_BYTES / 4);
        g_int8 = g_qx && g_qd;
    }
    g_mvq = !(getenv("STRATA_MVQ") && atoi(getenv("STRATA_MVQ")) == 0);
    g_mvq8 = !(getenv("STRATA_MVQ8") && atoi(getenv("STRATA_MVQ8")) == 0);
    g_vk_debug = getenv("STRATA_VK_DEBUG") ? atoi(getenv("STRATA_VK_DEBUG")) : 0;
    if (!V.dummy) { V.ready = 0; return fail("out of device memory"); }
    return 1;
}

int64_t sv_vram_free(void) {
    if (!V.ready) return 0;
    if (V.has_budget && vkGetPhysicalDeviceMemoryProperties2) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
        VkPhysicalDeviceMemoryProperties2 mp2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 };
        mp2.pNext = &bp;
        vkGetPhysicalDeviceMemoryProperties2(V.phys, &mp2);
        int64_t best = 0;
        for (uint32_t h = 0; h < mp2.memoryProperties.memoryHeapCount; h++) {
            if (!(mp2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
            int64_t free_ = (int64_t)bp.heapBudget[h] - (int64_t)bp.heapUsage[h];
            if (free_ > best) best = free_;
        }
        return best;
    }
    return (int64_t)(V.vram_total * 0.85) - V.mine;
}

/* Bytes of VRAM in use beyond what the driver now lets this process keep there
 * (0 when within it, or when the driver cannot tell). Windows lowers the budget
 * as a process allocates, so it is only meaningful after allocating; past it,
 * the OS moves allocations to system memory and the GPU reads them over PCIe. */
int64_t sv_vram_over(void) {
    if (!V.ready || !V.has_budget || !vkGetPhysicalDeviceMemoryProperties2) return 0;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT bp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
    VkPhysicalDeviceMemoryProperties2 mp2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 };
    mp2.pNext = &bp;
    vkGetPhysicalDeviceMemoryProperties2(V.phys, &mp2);
    int64_t worst = 0;
    for (uint32_t h = 0; h < mp2.memoryProperties.memoryHeapCount; h++) {
        if (!(mp2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
        if (mp2.memoryProperties.memoryHeaps[h].size < ((VkDeviceSize)1 << 30)) continue;   /* the small BAR window */
        int64_t over = (int64_t)bp.heapUsage[h] - (int64_t)bp.heapBudget[h];
        if (over > worst) worst = over;
    }
    return worst;
}

void sv_shutdown(void) {
    g_attn_part = 0;
    g_qx = g_qd = 0; g_int8 = 0; g_qc.valid = 0;
    if (!V.ready) return;
    vkDeviceWaitIdle(V.dev);
    for (int i = 0; i < SV_MAX_BUFFERS; i++) if (V.bufs[i].used) sv_free(i + 1);
    for (int i = 0; i < P_COUNT; i++) if (V.pipes[i]) vkDestroyPipeline(V.dev, V.pipes[i], NULL);
    vkDestroyPipelineLayout(V.dev, V.pl, NULL);
    vkDestroyDescriptorSetLayout(V.dev, V.dsl, NULL);
    vkDestroyDescriptorPool(V.dev, V.dpool, NULL);
    vkDestroyCommandPool(V.dev, V.cpool, NULL);
    if (V.has_xfer) vkDestroyCommandPool(V.dev, V.tpool, NULL);
    for (int i = 0; i < V.n_sems; i++) vkDestroySemaphore(V.dev, V.sems[i], NULL);
    V.n_sems = 0; V.n_segs = 0; V.n_xcbs = 0; V.has_xfer = 0;
    vkDestroyFence(V.dev, V.fence, NULL);
    vkDestroyBuffer(V.dev, V.up_buf, NULL); vkFreeMemory(V.dev, V.up_mem, NULL);
    vkDestroyBuffer(V.dev, V.rb_buf, NULL); vkFreeMemory(V.dev, V.rb_mem, NULL);
    vkDestroyBuffer(V.dev, V.bs_buf, NULL); vkFreeMemory(V.dev, V.bs_mem, NULL);
    vkDestroyDevice(V.dev, NULL);
    vkDestroyInstance(V.inst, NULL);
    V.ready = 0;
}

/* ---------------------------------------------------------------------------
 * buffers
 * ------------------------------------------------------------------------- */

static sv_buffer* B(int64_t h) {
    if (h <= 0 || h > SV_MAX_BUFFERS || !V.bufs[h - 1].used) return NULL;
    return &V.bufs[h - 1];
}

/* one-off command buffer for immediate transfers (outside a batch) */
static VkCommandBuffer imm_begin(void) {
    V.cmd = V.segs[0];
    vkResetCommandBuffer(V.cmd, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(V.cmd, &bi);
    return V.cmd;
}

static int imm_end(void) {
    vkEndCommandBuffer(V.cmd);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1;
    si.pCommandBuffers = &V.cmd;
    if (vkQueueSubmit(V.queue, 1, &si, V.fence) != VK_SUCCESS) return 0;
    vkWaitForFences(V.dev, 1, &V.fence, VK_TRUE, UINT64_MAX);
    vkResetFences(V.dev, 1, &V.fence);
    return 1;
}

int64_t sv_alloc(int64_t bytes) {
    if (!V.ready || bytes <= 0) return 0;
    if (V.recording) return 0;
    int slot = -1;
    for (int i = 0; i < SV_MAX_BUFFERS; i++) if (!V.bufs[i].used) { slot = i; break; }
    if (slot < 0) return 0;
    int64_t size = (bytes + 255) & ~(int64_t)255;
    sv_buffer* b = &V.bufs[slot];
    if (!create_raw_buffer(size, 0, 0, &b->buf, &b->mem, NULL)) return 0;
    b->size = size;
    b->used = 1;
    b->type = -1;
    V.mine += size;
    VkCommandBuffer c = imm_begin();
    vkCmdFillBuffer(c, b->buf, 0, VK_WHOLE_SIZE, 0);
    imm_end();
    return slot + 1;
}

/* A buffer in system memory that the GPU can copy to and from (pinned, host
 * visible). For data too big for VRAM that the GPU still needs now and then. */
int64_t sv_alloc_host(int64_t bytes) {
    if (!V.ready || bytes <= 0 || V.recording) return 0;
    int slot = -1;
    for (int i = 0; i < SV_MAX_BUFFERS; i++) if (!V.bufs[i].used) { slot = i; break; }
    if (slot < 0) return 0;
    int64_t size = (bytes + 255) & ~(int64_t)255;
    sv_buffer* b = &V.bufs[slot];
    if (V.unified) {
        /* one memory for both: an ordinary buffer is already in system memory */
        if (!create_raw_buffer(size, 0, 0, &b->buf, &b->mem, NULL)) return 0;
    } else {
        if (!create_raw_buffer(size, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1, &b->buf, &b->mem, NULL)) return 0;
    }
    b->size = size;
    b->used = 1;
    b->type = -1;
    b->host = !V.unified;
    if (!b->host) V.mine += size;
    return slot + 1;
}

/* Like sv_alloc_host, and mapped for the CPU as well: for weights that live in
 * system memory and are copied to the GPU when it needs them, which the CPU can
 * also read in place when the memory is cached (sv_host_cached). */
int64_t sv_alloc_host_mapped(int64_t bytes) {
    if (!V.ready || bytes <= 0 || V.recording || V.unified) return 0;
    int slot = -1;
    for (int i = 0; i < SV_MAX_BUFFERS; i++) if (!V.bufs[i].used) { slot = i; break; }
    if (slot < 0) return 0;
    int64_t size = (bytes + 255) & ~(int64_t)255;
    sv_buffer* b = &V.bufs[slot];
    uint32_t mt = UINT32_MAX;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    if (!create_raw_buffer(size, want, 1, &b->buf, &b->mem, &mt)) return 0;
    void* p = NULL;
    if (vkMapMemory(V.dev, b->mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
        vkDestroyBuffer(V.dev, b->buf, NULL);
        vkFreeMemory(V.dev, b->mem, NULL);
        return 0;
    }
    b->map = (uint8_t*)p;
    b->cached = (V.memprops.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    b->size = size;
    b->used = 1;
    b->type = -1;
    b->host = 1;
    return slot + 1;
}

uint8_t* sv_host_ptr(int64_t h) { sv_buffer* b = B(h); return b ? b->map : NULL; }
int sv_host_cached(int64_t h) { sv_buffer* b = B(h); return b && b->map && b->cached; }

void sv_free(int64_t h) {
    sv_buffer* b = B(h);
    if (!b) return;
    if (b->map) vkUnmapMemory(V.dev, b->mem);
    vkDestroyBuffer(V.dev, b->buf, NULL);
    vkFreeMemory(V.dev, b->mem, NULL);
    if (!b->host) V.mine -= b->size;
    memset(b, 0, sizeof *b);
}

int sv_write(int64_t h, int64_t off, const uint8_t* src, int64_t n) {
    sv_buffer* b = B(h);
    if (!b || V.recording || off + n > b->size) return 0;
    while (n > 0) {
        int64_t c = n < SV_STAGE_BYTES ? n : SV_STAGE_BYTES;
        memcpy(V.up_ptr, src, (size_t)c);
        VkCommandBuffer cb = imm_begin();
        VkBufferCopy r = { 0, (VkDeviceSize)off, (VkDeviceSize)c };
        vkCmdCopyBuffer(cb, V.up_buf, b->buf, 1, &r);
        if (!imm_end()) return 0;
        src += c; off += c; n -= c;
    }
    return 1;
}

static void rb_invalidate(void) {
    if (V.rb_coherent) return;
    VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
    r.memory = V.rb_mem;
    r.size = VK_WHOLE_SIZE;
    vkInvalidateMappedMemoryRanges(V.dev, 1, &r);
}

int sv_read(int64_t h, int64_t off, uint8_t* dst, int64_t n) {
    sv_buffer* b = B(h);
    if (!b || V.recording || off + n > b->size) return 0;
    while (n > 0) {
        int64_t c = n < SV_STAGE_BYTES ? n : SV_STAGE_BYTES;
        VkCommandBuffer cb = imm_begin();
        VkBufferCopy r = { (VkDeviceSize)off, 0, (VkDeviceSize)c };
        vkCmdCopyBuffer(cb, b->buf, V.rb_buf, 1, &r);
        if (!imm_end()) return 0;
        rb_invalidate();
        memcpy(dst, V.rb_ptr, (size_t)c);
        dst += c; off += c; n -= c;
    }
    return 1;
}

/* GPU block layout: bytes per block, and the layout the shaders read */
static int gpu_type(int type) { return type_slot(type) >= 0 ? type : ST_Q8_0; }

static int64_t gpu_block_bytes(int gtype) {
    switch (gtype) {
        case ST_Q4_K: return 144; case ST_Q5_K: return 176; case ST_Q6_K: return 212;
        case ST_Q8_0: return 36; case ST_Q4_0: return 20; case ST_F16: return 2; case ST_F32: return 4;
    }
    return 0;
}

int64_t sv_weight_bytes(int type, int64_t rows, int64_t cols) {
    int g = gpu_type(type);
    int bs = st_block_size(g);
    return ((cols / bs) * gpu_block_bytes(g) * rows + 255) & ~(int64_t)255;
}

static void f32_to_q8_gpu(const float* x, uint8_t* out, int64_t n) {
    for (int64_t b = 0; b < n / 32; b++) {
        const float* v = x + b * 32;
        float amax = 0;
        for (int j = 0; j < 32; j++) { float a = v[j] < 0 ? -v[j] : v[j]; if (a > amax) amax = a; }
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        uint8_t* blk = out + b * 36;
        /* f16 d via the native converter: store through a float->half helper */
        float df = d;
        uint32_t u;
        memcpy(&u, &df, 4);
        /* round-to-nearest f32 -> f16 */
        uint32_t sign = (u >> 16) & 0x8000;
        int32_t e = (int32_t)((u >> 23) & 0xFF) - 127 + 15;
        uint32_t mant = u & 0x7FFFFF;
        uint16_t h;
        if (e <= 0) h = (uint16_t)sign;
        else if (e >= 31) h = (uint16_t)(sign | 0x7C00);
        else { h = (uint16_t)(sign | ((uint32_t)e << 10) | (mant >> 13)); if ((mant & 0x1FFF) > 0x1000) h++; }
        memcpy(blk, &h, 2);
        blk[2] = blk[3] = 0;
        for (int j = 0; j < 32; j++) {
            float q = v[j] * id;
            int qi = (int)(q < 0 ? q - 0.5f : q + 0.5f);
            ((int8_t*)(blk + 4))[j] = (int8_t)qi;
        }
    }
}

/* Repack `rows` rows of a GGUF matrix into the GPU layout. */
static void repack_rows(const uint8_t* src, int type, int64_t rows, int64_t cols, uint8_t* dst, float* tmp) {
    int g = gpu_type(type);
    int64_t src_row = st_row_bytes(type, cols);
    int64_t dst_row = (cols / st_block_size(g)) * gpu_block_bytes(g);
    for (int64_t r = 0; r < rows; r++) {
        const uint8_t* s = src + r * src_row;
        uint8_t* d = dst + r * dst_row;
        if (g != type) {   /* convert through f32 to Q8_0 */
            st_dequant(s, type, tmp, cols);
            f32_to_q8_gpu(tmp, d, cols);
            continue;
        }
        switch (type) {
        case ST_Q6_K:
            for (int64_t b = 0; b < cols / 256; b++) { memcpy(d + b * 212, s + b * 210, 210); d[b * 212 + 210] = d[b * 212 + 211] = 0; }
            break;
        case ST_Q8_0:
            for (int64_t b = 0; b < cols / 32; b++) { memcpy(d + b * 36, s + b * 34, 2); d[b * 36 + 2] = d[b * 36 + 3] = 0; memcpy(d + b * 36 + 4, s + b * 34 + 2, 32); }
            break;
        case ST_Q4_0:
            for (int64_t b = 0; b < cols / 32; b++) { memcpy(d + b * 20, s + b * 18, 2); d[b * 20 + 2] = d[b * 20 + 3] = 0; memcpy(d + b * 20 + 4, s + b * 18 + 2, 16); }
            break;
        default:
            memcpy(d, s, (size_t)src_row);
        }
    }
}

/* Writes a matrix in the GPU layout into a mapped host buffer at byte `off`.
 * Returns the bytes it takes (sv_weight_bytes), 0 when it does not fit. */
int64_t sv_weights_into(int64_t h, int64_t off, const uint8_t* src, int type, int64_t rows, int64_t cols) {
    sv_buffer* b = B(h);
    int64_t total = sv_weight_bytes(type, rows, cols);
    if (!b || !b->map || off + total > b->size) return 0;
    float* tmp = (float*)malloc((size_t)cols * 4);
    repack_rows(src, type, rows, cols, b->map + off, tmp);
    free(tmp);
    return total;
}

/* 1 when the GPU layout of a type is the GGUF one, so the CPU kernels can read it */
int sv_same_layout(int type) {
    return gpu_type(type) == type && (type == ST_Q4_K || type == ST_Q5_K || type == ST_F16 || type == ST_F32);
}

/* The type a buffer's weights are read as, for a buffer reused by several
 * matrices (each copied in before its matmul). */
void sv_set_weight_type(int64_t h, int type) { sv_buffer* b = B(h); if (b) b->type = gpu_type(type); }

int64_t sv_upload_weights(const uint8_t* src, int type, int64_t rows, int64_t cols) {
    if (!V.ready) return 0;
    int g = gpu_type(type);
    int64_t total = sv_weight_bytes(type, rows, cols);
    int64_t h = sv_alloc(total);
    if (!h) return 0;
    sv_buffer* b = B(h);
    b->type = g;
    int64_t dst_row = (cols / st_block_size(g)) * gpu_block_bytes(g);
    int64_t src_row = st_row_bytes(type, cols);
    int64_t per = SV_STAGE_BYTES / dst_row;
    if (per < 1) { sv_free(h); return 0; }
    float* tmp = (float*)malloc((size_t)cols * 4);
    int64_t off = 0;
    for (int64_t r = 0; r < rows; r += per) {
        int64_t nr = rows - r < per ? rows - r : per;
        repack_rows(src + r * src_row, type, nr, cols, V.up_ptr, tmp);
        VkCommandBuffer cb = imm_begin();
        VkBufferCopy cp = { 0, (VkDeviceSize)off, (VkDeviceSize)(nr * dst_row) };
        vkCmdCopyBuffer(cb, V.up_buf, b->buf, 1, &cp);
        if (!imm_end()) { free(tmp); sv_free(h); return 0; }
        off += nr * dst_row;
    }
    free(tmp);
    return h;
}

/* ---------------------------------------------------------------------------
 * recording
 * ------------------------------------------------------------------------- */

static double g_t0;

/* A new semaphore for this batch (index into V.sems), or -1. */
static int sem_new(void) {
    if (V.sem_used == V.n_sems) {
        if (V.n_sems >= SV_MAX_ITEMS * 4) return -1;
        VkSemaphoreCreateInfo ci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        if (vkCreateSemaphore(V.dev, &ci, NULL, &V.sems[V.n_sems]) != VK_SUCCESS) return -1;
        V.n_sems++;
    }
    V.sem_waited[V.sem_used] = 0;
    return V.sem_used++;
}

/* Starts a compute segment: a command buffer of its own, submitted after the
 * items before it and waiting on semaphore `wait` (-1: none). */
static int open_segment(int wait) {
    if (V.seg_used == V.n_segs) {
        if (V.n_segs >= SV_MAX_ITEMS) return 0;
        VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cai.commandPool = V.cpool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(V.dev, &cai, &V.segs[V.n_segs]) != VK_SUCCESS) return 0;
        V.n_segs++;
    }
    VkCommandBuffer cb = V.segs[V.seg_used++];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    V.cmd = cb;
    V.cur_item = V.n_items++;
    V.items[V.cur_item].xfer = 0;
    V.items[V.cur_item].cb = cb;
    V.items[V.cur_item].wait = wait >= 0 ? V.sems[wait] : VK_NULL_HANDLE;
    V.items[V.cur_item].nsig = 0;
    if (wait >= 0) V.sem_waited[wait] = 1;
    return 1;
}

void sv_begin(void) {
    if (!V.ready || V.recording) return;
    vkResetDescriptorPool(V.dev, V.dpool, 0);
    V.batch++;
    V.seg_used = 0;
    V.x_used = 0;
    V.n_items = 0;
    V.sem_used = 0;
    open_segment(-1);
    V.recording = 1;
    V.bs_used = 0;
    V.rb_used = 0;
    V.n_fetch = 0;
    g_qc.valid = 0;
    g_t0 = st_now_ms();
}

int sv_has_xfer(void) { return V.ready && V.has_xfer && g_vk_debug != 1 && g_vk_debug != 2; }

/* Records a copy on the transfer queue, to run alongside the compute work
 * recorded so far: it starts once the compute segment that last read `dst`
 * (sv_xfer_use) has finished. Returns a ticket for sv_xfer_use, or -1 when
 * there is no transfer queue (copy with sv_copy instead). */
int sv_xfer(int64_t src, int64_t src_off, int64_t dst, int64_t dst_off, int64_t n) {
    sv_buffer *a = B(src), *b = B(dst);
    if (!sv_has_xfer() || !V.recording || !a || !b || n <= 0) return -1;
    if (V.n_items + 2 > SV_MAX_ITEMS * 2 || V.sem_used + 2 > SV_MAX_ITEMS * 4) return -1;
    if (V.x_used == V.n_xcbs) {
        if (V.n_xcbs >= SV_MAX_ITEMS) return -1;
        VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cai.commandPool = V.tpool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(V.dev, &cai, &V.xcbs[V.n_xcbs]) != VK_SUCCESS) return -1;
        V.n_xcbs++;
    }
    int wait = -1;
    if (b->use_batch == V.batch && b->use_item >= 0 && V.items[b->use_item].nsig < 4) {
        wait = sem_new();
        if (wait < 0) return -1;
        V.items[b->use_item].sig[V.items[b->use_item].nsig++] = V.sems[wait];
        V.sem_waited[wait] = 1;
    }
    int sig = sem_new();
    if (sig < 0) return -1;
    VkCommandBuffer cb = V.xcbs[V.x_used++];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    VkBufferCopy r = { (VkDeviceSize)src_off, (VkDeviceSize)dst_off, (VkDeviceSize)n };
    vkCmdCopyBuffer(cb, a->buf, b->buf, 1, &r);
    vkEndCommandBuffer(cb);
    int i = V.n_items++;
    V.items[i].xfer = 1;
    V.items[i].cb = cb;
    V.items[i].wait = wait >= 0 ? V.sems[wait] : VK_NULL_HANDLE;
    V.items[i].sig[0] = V.sems[sig];
    V.items[i].nsig = 1;
    return sig;
}

/* Waits for a copy from sv_xfer before the work recorded next (which reads `dst`). */
void sv_xfer_use(int ticket, int64_t dst) {
    if (ticket < 0 || !V.recording) return;
    vkEndCommandBuffer(V.cmd);
    if (!open_segment(ticket)) return;
    sv_buffer* b = B(dst);
    if (b) { b->use_batch = V.batch; b->use_item = V.cur_item; }
}

static void barrier(VkPipelineStageFlags src, VkAccessFlags sa, VkPipelineStageFlags dst, VkAccessFlags da) {
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    mb.srcAccessMask = sa;
    mb.dstAccessMask = da;
    vkCmdPipelineBarrier(V.cmd, src, dst, 0, 1, &mb, 0, NULL, 0, NULL);
}

int sv_end(void) {
    if (!V.recording) return 0;
    vkEndCommandBuffer(V.cmd);
    V.recording = 0;
    double t_rec = st_now_ms() - g_t0;
    /* items in recording order: each waits only on an item before it */
    int last_c = 0, any_x = 0;
    for (int i = 0; i < V.n_items; i++) if (!V.items[i].xfer) last_c = i;
    VkResult r = VK_SUCCESS;
    for (int i = 0; i < V.n_items && r == VK_SUCCESS; i++) {
        VkPipelineStageFlags ws = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1;
        si.pCommandBuffers = &V.items[i].cb;
        if (V.items[i].wait != VK_NULL_HANDLE) {
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &V.items[i].wait;
            si.pWaitDstStageMask = &ws;
        }
        si.signalSemaphoreCount = (uint32_t)V.items[i].nsig;
        si.pSignalSemaphores = V.items[i].sig;
        any_x |= V.items[i].xfer;
        r = vkQueueSubmit(V.items[i].xfer ? V.tqueue : V.queue, 1, &si, i == last_c ? V.fence : VK_NULL_HANDLE);
    }
    V.cmd = V.segs[0];
    if (r != VK_SUCCESS) { snprintf(V.err, sizeof V.err, "submit failed (%d)", (int)r); return 0; }
    r = vkWaitForFences(V.dev, 1, &V.fence, VK_TRUE, UINT64_MAX);
    if (r == VK_SUCCESS && any_x) r = vkQueueWaitIdle(V.tqueue);
    if (r != VK_SUCCESS) { snprintf(V.err, sizeof V.err, "GPU work failed (%d%s)", (int)r, r == VK_ERROR_DEVICE_LOST ? ", device lost" : ""); return 0; }
    vkResetFences(V.dev, 1, &V.fence);
    /* a copy nobody waited for leaves its semaphore signaled: replace it */
    for (int i = 0; i < V.sem_used; i++) {
        if (V.sem_waited[i]) continue;
        vkDestroySemaphore(V.dev, V.sems[i], NULL);
        VkSemaphoreCreateInfo ci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        vkCreateSemaphore(V.dev, &ci, NULL, &V.sems[i]);
    }
    if (V.n_fetch) rb_invalidate();
    for (int i = 0; i < V.n_fetch; i++) memcpy(V.fetch[i].dst, V.rb_ptr + V.fetch[i].off, (size_t)V.fetch[i].n);
    V.last_ms = st_now_ms() - g_t0;
    if (g_vk_debug == 3) fprintf(stderr, "[submit %.1f ms, recording %.1f]", V.last_ms, t_rec);
    return 1;
}

void sv_stage(int64_t h, int64_t off, const uint8_t* src, int64_t n) {
    sv_buffer* b = B(h);
    if (!b || !V.recording || V.bs_used + n > SV_STAGE_BYTES) return;
    memcpy(V.bs_ptr + V.bs_used, src, (size_t)n);
    if (h == g_qc.x) g_qc.valid = 0;
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferCopy r = { (VkDeviceSize)V.bs_used, (VkDeviceSize)off, (VkDeviceSize)n };
    vkCmdCopyBuffer(V.cmd, V.bs_buf, b->buf, 1, &r);
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    V.bs_used = (V.bs_used + n + 255) & ~(int64_t)255;
}

/* Copies bytes between two buffers, in order with the work recorded around it. */
void sv_copy(int64_t src, int64_t src_off, int64_t dst, int64_t dst_off, int64_t n) {
    sv_buffer* a = B(src);
    sv_buffer* b = B(dst);
    if (!a || !b || !V.recording || n <= 0 || src_off + n > a->size || dst_off + n > b->size) return;
    if (dst == g_qc.x) g_qc.valid = 0;
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferCopy r = { (VkDeviceSize)src_off, (VkDeviceSize)dst_off, (VkDeviceSize)n };
    vkCmdCopyBuffer(V.cmd, a->buf, b->buf, 1, &r);
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
}

void sv_fetch(int64_t h, int64_t off, uint8_t* dst, int64_t n) {
    sv_buffer* b = B(h);
    if (!b || !V.recording || V.rb_used + n > SV_STAGE_BYTES || V.n_fetch >= SV_MAX_FETCH) return;
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy r = { (VkDeviceSize)off, (VkDeviceSize)V.rb_used, (VkDeviceSize)n };
    vkCmdCopyBuffer(V.cmd, b->buf, V.rb_buf, 1, &r);
    /* later dispatches may overwrite the source (WAR), and the host reads the copy */
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    V.fetch[V.n_fetch].dst = dst;
    V.fetch[V.n_fetch].off = V.rb_used;
    V.fetch[V.n_fetch].n = n;
    V.n_fetch++;
    V.rb_used = (V.rb_used + n + 255) & ~(int64_t)255;
}

static void dispatch(int pipe, const int64_t* bufs, int nbuf, const void* pc, uint32_t pc_size,
                     uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!V.recording || !V.pipes[pipe]) return;
    /* anything but a matmul may write the cached matmul input */
    if (pipe != P_QUANT_ACT && !(pipe >= P_MV && pipe < P_MM + 8) && !(pipe >= P_MMQ && pipe < P_MVQ4 + 8)) g_qc.valid = 0;
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = V.dpool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &V.dsl;
    VkDescriptorSet set;
    if (vkAllocateDescriptorSets(V.dev, &ai, &set) != VK_SUCCESS) return;
    VkDescriptorBufferInfo info[6];
    VkWriteDescriptorSet wr[6];
    for (int i = 0; i < 6; i++) {
        sv_buffer* b = i < nbuf ? B(bufs[i]) : NULL;
        if (!b) b = B(V.dummy);
        info[i].buffer = b->buf;
        info[i].offset = 0;
        info[i].range = VK_WHOLE_SIZE;
        memset(&wr[i], 0, sizeof wr[i]);
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = set;
        wr[i].dstBinding = (uint32_t)i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(V.dev, 6, wr, 0, NULL);
    vkCmdBindPipeline(V.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, V.pipes[pipe]);
    vkCmdBindDescriptorSets(V.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, V.pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(V.cmd, V.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc);
    vkCmdDispatch(V.cmd, gx ? gx : 1, gy ? gy : 1, gz ? gz : 1);
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (g_vk_debug == 1 || g_vk_debug == 2) {
        /* STRATA_VK_DEBUG=1: run each dispatch on its own, to find one that faults;
         * =2 also times each pipeline (report with sv_prof_report) */
        double t0 = st_now_ms();
        if (!sv_end()) {
            fprintf(stderr, "strata: GPU dispatch of pipeline %d (grid %u x %u x %u) failed: %s\n", pipe, gx, gy, gz, V.err);
            exit(1);
        }
        g_prof_ms[pipe] += st_now_ms() - t0;
        g_prof_n[pipe]++;
        sv_begin();
    }
}

void sv_matmul(int64_t w, int64_t rows, int64_t cols, int64_t x, int64_t x_off,
               int64_t y, int64_t y_off, int n_tok, int accumulate) {
    sv_buffer* wb = B(w);
    if (!wb || n_tok <= 0) return;
    int slot = type_slot(wb->type);
    if (slot < 0) return;
    uint32_t pc[8] = { (uint32_t)rows, (uint32_t)cols, (uint32_t)x_off, (uint32_t)y_off, (uint32_t)rows, (uint32_t)accumulate, (uint32_t)n_tok, 0 };
    int64_t bufs[3] = { w, x, y };
    /* 2..64 tokens: the 8-token mat-vec, which reads each weight block once for
     * up to 8 tokens (the prompt kernel works in 128-token tiles: ~13x one token
     * for 8). STRATA_MVQ8=0 turns it off. */
    int multi = g_mvq8 && V.pipes[P_MVQ8 + slot] && V.pipes[P_MVQ4 + slot];
    int mv_max = multi ? 64 : 4;
    if (n_tok <= mv_max && g_int8 && g_mvq && V.pipes[P_MVQ + slot] && (int64_t)n_tok * cols * 2 <= SV_XQ_BYTES) {
        /* int8 mat-vec: x quantized once (cached across the matmuls that share it) */
        if (!(g_qc.valid && g_qc.x == x && g_qc.x_off == x_off && g_qc.cols == cols && g_qc.n_tok == n_tok)) {
            uint32_t qp[2] = { (uint32_t)x_off, (uint32_t)(n_tok * cols / 32) };
            int64_t qb[3] = { x, g_qx, g_qd };
            int64_t groups = (n_tok * cols / 32 + 255) / 256;
            dispatch(P_QUANT_ACT, qb, 3, qp, sizeof qp, (uint32_t)groups, 1, 1);
            g_qc.x = x; g_qc.x_off = x_off; g_qc.cols = cols; g_qc.n_tok = n_tok; g_qc.valid = 1;
        }
        int64_t mb[4] = { w, g_qx, y, g_qd };
        if (n_tok == 1 || !multi) {
            uint32_t mp[7] = { (uint32_t)rows, (uint32_t)cols, 0, (uint32_t)y_off, (uint32_t)rows, (uint32_t)accumulate, 1 };
            dispatch(P_MVQ + slot, mb, 4, mp, sizeof mp, (uint32_t)((rows + 3) / 4), 1, (uint32_t)n_tok);
        } else {
            /* 8 tokens a pass; 4 or fewer left take the 4-token kernel (8 costs
             * ~the same for 1 token as for 8) */
            for (int t0 = 0; t0 < n_tok; ) {
                int left = n_tok - t0;
                int nt = left > 8 ? 8 : left;
                int pipe = nt > 4 ? P_MVQ8 : P_MVQ4;
                uint32_t mp[7] = { (uint32_t)rows, (uint32_t)cols, (uint32_t)(t0 * (cols / 32)), (uint32_t)(y_off + (int64_t)t0 * rows),
                                   (uint32_t)rows, (uint32_t)accumulate, (uint32_t)nt };
                dispatch(pipe + slot, mb, 4, mp, sizeof mp, (uint32_t)((rows + 3) / 4), 1, 1);
                t0 += nt;
            }
        }
        if (y == x) g_qc.valid = 0;
    }
    else if (n_tok <= 4) dispatch(P_MV + slot, bufs, 3, pc, sizeof pc, (uint32_t)((rows + 3) / 4), 1, (uint32_t)n_tok);
    else if (g_int8 && V.pipes[P_MMQ + slot]) {
        /* tokens per pass: as many as the scratch holds, in whole 128-token tiles */
        int64_t per = SV_XQ_BYTES / cols / 128 * 128;
        if (per < 128) per = 128;
        for (int64_t t0 = 0; t0 < n_tok; t0 += per) {
            int64_t nt = n_tok - t0 < per ? n_tok - t0 : per;
            int64_t xo = x_off + t0 * cols;
            if (!(g_qc.valid && g_qc.x == x && g_qc.x_off == xo && g_qc.cols == cols && g_qc.n_tok == nt)) {
                uint32_t qp[2] = { (uint32_t)xo, (uint32_t)(nt * cols / 32) };
                int64_t qb[3] = { x, g_qx, g_qd };
                int64_t groups = (nt * cols / 32 + 255) / 256;
                uint32_t gx = (uint32_t)(groups < 65535 ? groups : 65535);
                dispatch(P_QUANT_ACT, qb, 3, qp, sizeof qp, gx, (uint32_t)((groups + gx - 1) / gx), 1);
                g_qc.x = x; g_qc.x_off = xo; g_qc.cols = cols; g_qc.n_tok = (int)nt; g_qc.valid = 1;
            }
            uint32_t mp[7] = { (uint32_t)rows, (uint32_t)cols, 0, (uint32_t)(y_off + t0 * rows), (uint32_t)rows, (uint32_t)accumulate, (uint32_t)nt };
            int64_t mb[4] = { w, g_qx, y, g_qd };
            dispatch(P_MMQ + slot, mb, 4, mp, sizeof mp, (uint32_t)((rows + 127) / 128), (uint32_t)((nt + 127) / 128), 1);
            if (y == x) g_qc.valid = 0;
        }
    }
    else dispatch(P_MM + slot, bufs, 3, pc, sizeof pc, (uint32_t)((rows + 127) / 128), (uint32_t)((n_tok + 127) / 128), 1);
}

int sv_int8(void) { return g_int8; }
void sv_set_mvq(int on) { g_mvq = on; }
void sv_set_int8(int on) { g_int8 = on && V.has_dot && g_qx && g_qd; }

void sv_rmsnorm(int64_t x, int64_t x_off, int64_t wt, int64_t w_off, int64_t out, int64_t o_off, int n, int rows, float eps) {
    struct { uint32_t n, x_off, o_off, w_off; float eps; uint32_t has_w; } pc = { (uint32_t)n, (uint32_t)x_off, (uint32_t)o_off, (uint32_t)w_off, eps, wt ? 1u : 0u };
    int64_t bufs[3] = { x, wt ? wt : V.dummy, out };
    dispatch(P_RMSNORM, bufs, 3, &pc, sizeof pc, (uint32_t)rows, 1, 1);
}

void sv_elt(int op, int64_t a, int64_t a_off, int64_t b, int64_t b_off, int64_t count, int period) {
    uint32_t pc[5] = { (uint32_t)op, (uint32_t)count, (uint32_t)a_off, (uint32_t)b_off, (uint32_t)(period > 0 ? period : 1) };
    int64_t bufs[2] = { a, b };
    int64_t groups = (count + 255) / 256;
    uint32_t gx = (uint32_t)(groups < 65535 ? groups : 65535);
    uint32_t gy = (uint32_t)((groups + 65534) / 65535);
    dispatch(P_ELT, bufs, 2, pc, sizeof pc, gx, gy, 1);
}

void sv_rope(int64_t x, int64_t x_off, int64_t table, int n_tok, int n_heads, int head_dim, int n_rot, int neox) {
    uint32_t pc[6] = { (uint32_t)x_off, (uint32_t)n_heads, (uint32_t)head_dim, (uint32_t)n_rot, (uint32_t)neox, (uint32_t)n_tok };
    int64_t bufs[2] = { x, table };
    dispatch(P_ROPE, bufs, 2, pc, sizeof pc, (uint32_t)((n_rot / 2 + 63) / 64), (uint32_t)n_heads, (uint32_t)n_tok);
}

int64_t sv_kv_page_bytes(int kv_type, int page_size, int kv_dim) {
    if (kv_type == 8) return (int64_t)page_size * kv_dim * 17 / 8;     /* q8_0: (1 + 1/16) bytes per value, K and V */
    return (int64_t)page_size * kv_dim * 4;                            /* f16 */
}

void sv_kv_store(int64_t k, int64_t k_off, int64_t v, int64_t v_off, int64_t pool, int64_t tab, int tab_off,
                 int pos0, int n_tok, int page_size, int kv_dim, int kv_type) {
    uint32_t pc[7] = { (uint32_t)k_off, (uint32_t)v_off, (uint32_t)pos0, (uint32_t)n_tok, (uint32_t)page_size, (uint32_t)kv_dim, (uint32_t)tab_off };
    int64_t bufs[4] = { k, v, pool, tab };
    if (kv_type == 8) dispatch(P_KV_STORE_Q8, bufs, 4, pc, sizeof pc, (uint32_t)((kv_dim / 64 + 63) / 64), (uint32_t)n_tok, 1);
    else dispatch(P_KV_STORE, bufs, 4, pc, sizeof pc, (uint32_t)((kv_dim / 2 + 255) / 256), (uint32_t)n_tok, 1);
}

/* Partial results of split attention live in one scratch buffer, made on first
 * use at a size that covers any split decode/short-batch layout (see below). */

void sv_attention(int64_t q, int64_t q_off, int64_t out, int64_t o_off, int64_t pool, int64_t tab, int tab_off,
                  int pos0, int n_tok, int n_heads, int n_kv, int head_dim, int page_size, int kv_dim, float scale,
                  int kv_type) {
    const int R = 16, C = 32;
    int G = n_heads / n_kv;
    /* prompt batches: the tiled kernel (attn_pf.comp), 64 query rows per workgroup */
    static int pf = -1;
    if (pf < 0) pf = getenv("STRATA_ATTN_PF") ? atoi(getenv("STRATA_ATTN_PF")) : 1;
    if (pf && head_dim <= 128 && n_tok * G >= 64) {
        struct { uint32_t q_off, o_off, pos0, n_heads, n_kv, head_dim, page_size, tab_off; float scale; uint32_t kv_dim, n_tok; } pp =
            { (uint32_t)q_off, (uint32_t)o_off, (uint32_t)pos0, (uint32_t)n_heads, (uint32_t)n_kv, (uint32_t)head_dim,
              (uint32_t)page_size, (uint32_t)tab_off, scale, (uint32_t)kv_dim, (uint32_t)n_tok };
        int64_t pb[4] = { q, out, pool, tab };
        dispatch(kv_type == 8 ? P_ATTN_PF_Q8 : P_ATTN_PF, pb, 4, &pp, sizeof pp, (uint32_t)n_kv, (uint32_t)((n_tok * G + 63) / 64), 1);
        return;
    }
    int blocks = (n_tok * G + R - 1) / R;
    int n_max = pos0 + n_tok;
    /* split the context when there are too few workgroups to fill the GPU */
    int split_len = (n_max + C - 1) / C * C, n_split = 1;
    int groups = n_kv * blocks;
    static int no_split = -1;
    if (no_split < 0) no_split = getenv("STRATA_ATTN_NOSPLIT") != NULL;
    if (groups < 96 && n_max > 2 * C && !no_split) {
        int want = (128 + groups - 1) / groups;
        split_len = (n_max + want - 1) / want;
        if (split_len < 2 * C) split_len = 2 * C;
        split_len = (split_len + C - 1) / C * C;
        n_split = (n_max + split_len - 1) / split_len;
        int64_t need = (int64_t)n_tok * n_heads * n_split * (head_dim + 2) * 4;
        if (!g_attn_part || need > SV_ATTN_PART_BYTES) { n_split = 1; split_len = (n_max + C - 1) / C * C; }
    }
    struct { uint32_t q_off, o_off, pos0, n_heads, n_kv, head_dim, page_size, tab_off; float scale;
             uint32_t kv_dim, n_tok, split_len, n_split; } pc =
        { (uint32_t)q_off, (uint32_t)o_off, (uint32_t)pos0, (uint32_t)n_heads, (uint32_t)n_kv, (uint32_t)head_dim,
          (uint32_t)page_size, (uint32_t)tab_off, scale, (uint32_t)kv_dim, (uint32_t)n_tok, (uint32_t)split_len, (uint32_t)n_split };
    int64_t bufs[5] = { q, out, pool, tab, n_split > 1 ? g_attn_part : V.dummy };
    int pipe = kv_type == 8 ? (head_dim > 128 ? P_ATTN_Q8_D256 : P_ATTN_Q8) : (head_dim > 128 ? P_ATTN_D256 : P_ATTN);
    dispatch(pipe, bufs, 5, &pc, sizeof pc, (uint32_t)n_kv, (uint32_t)blocks, (uint32_t)n_split);
    if (n_split > 1) {
        uint32_t mp[4] = { (uint32_t)o_off, (uint32_t)n_heads, (uint32_t)head_dim, (uint32_t)n_split };
        int64_t mb[2] = { g_attn_part, out };
        dispatch(P_ATTN_MERGE, mb, 2, mp, sizeof mp, (uint32_t)n_heads, (uint32_t)n_tok, 1);
    }
}

int sv_write_f32(int64_t buf, int64_t off, const float* src, int64_t n) { return sv_write(buf, off * 4, (const uint8_t*)src, n * 4); }
int sv_write_i32(int64_t buf, int64_t off, const int32_t* src, int64_t n) { return sv_write(buf, off * 4, (const uint8_t*)src, n * 4); }
void sv_stage_f32(int64_t buf, int64_t off, const float* src, int64_t n) { sv_stage(buf, off * 4, (const uint8_t*)src, n * 4); }
void sv_fetch_f32(int64_t buf, int64_t off, float* dst, int64_t n) { sv_fetch(buf, off * 4, (uint8_t*)dst, n * 4); }
int64_t sv_stage_room(void) { return SV_STAGE_BYTES; }

void sv_prof_report(void) {
    static const char* names[] = { "mv_f32", "mv_f16", "mv_q4_0", "mv_q8_0", "mv_q4_k", "mv_q5_k", "mv_q6_k", "",
                                   "mm_f32", "mm_f16", "mm_q4_0", "mm_q8_0", "mm_q4_k", "mm_q5_k", "mm_q6_k", "",
                                   "rmsnorm", "elt", "rope", "kv_store", "attn", "attn_merge", "attn_d256",
                                   "kv_store_q8", "attn_q8", "attn_q8_d256", "quant_act", "attn_pf", "attn_pf_q8",
                                   "mmq_f32", "mmq_f16", "mmq_q4_0", "mmq_q8_0", "mmq_q4_k", "mmq_q5_k", "mmq_q6_k", "" };
    static const char* q[] = { "f32", "f16", "q4_0", "q8_0", "q4_k", "q5_k", "q6_k", "" };
    if (!g_vk_debug) return;
    for (int i = 0; i < P_COUNT; i++) {
        if (!g_prof_n[i]) continue;
        char nm[32];
        if (i < P_MVQ) snprintf(nm, sizeof nm, "%s", names[i]);
        else snprintf(nm, sizeof nm, "%s_%s", i < P_MVQ8 ? "mvq" : (i < P_MVQ4 ? "mvq8" : "mvq4"), q[(i - P_MVQ) % 8]);
        fprintf(stderr, "  gpu %-10s %6ld calls %9.1f ms  (%.3f ms each)\n", nm, g_prof_n[i], g_prof_ms[i], g_prof_ms[i] / g_prof_n[i]);
        g_prof_ms[i] = 0; g_prof_n[i] = 0;
    }
}
