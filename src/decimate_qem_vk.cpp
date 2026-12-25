// Vulkan compute host driver for the CuMesh QEM edge-collapse simplifier. Mirrors the CUDA/HIP
// port (src/decimate_qem.cu) and the validated CPU algorithm (src/decimate_qem.cpp), but runs the
// four per-round COMPUTE kernels (0 qem / 1 cost / 2 propagate / 3 collapse, selected by a
// push-constant) on a headless Vulkan device. The GPU only does the per-round compute; the HOST
// builds CSR vertex->face adjacency, the unique undirected edge list + boundary flags, and does the
// stream compaction between rounds -- byte-for-byte the same as the CPU simplify_round tail.
//
// Structure follows deform_conv_vk.cpp: a cached headless compute context (instance/device/queue,
// one pipeline built from the SPIR-V header, a 12-binding storage descriptor set, one command
// buffer), device-local buffers fed through a host-visible staging buffer, and upload -> dispatch
// -> barrier -> download per round. The propagate kernel min-reduces a packed cost|id via a 64-bit
// atomicMin, so the device MUST expose shaderBufferInt64Atomics + shaderInt64; if it does not, the
// context init fails and decimate_qem() falls back to the CPU path.
#include "uv_bake.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#ifndef TRELLIS_DECIMATE_SPV_HEADER
#error "TRELLIS_DECIMATE_SPV_HEADER must point at the glslc -mfmt=c output"
#endif

namespace trellis {

namespace {

static const uint32_t kDecimateSpv[] =
#include TRELLIS_DECIMATE_SPV_HEADER
;

// push-constant block; field order MUST match layout(push_constant) PC in decimate_qem.comp.
struct PushConsts {
    int32_t kernel, V, F, E;
    float lam_len, lam_skinny, thresh;
};

// storage buffer bindings, in descriptor order (matches the shader's layout(binding=N)).
enum {
    B_VERTS = 0, B_FACES, B_OFF, B_V2F, B_EDGES, B_BOUNDARY,
    B_QEM, B_COST, B_VNEW, B_PROP, B_VDEAD, B_FDEAD, B_COUNT
};

struct Buf {
    VkBuffer       buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void*          ptr = nullptr;   // mapped (staging only)
    VkDeviceSize   cap = 0;
};

struct VkCtx {
    bool tried = false, ok = false;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    uint32_t mt_dev = UINT32_MAX;    // device-local (prefer non-host-visible VRAM)
    uint32_t mt_up = UINT32_MAX;     // host-visible + coherent (upload staging)
    uint32_t mt_dl = UINT32_MAX;     // host-visible + cached (download staging)
    bool up_cached = false;
    bool up_devlocal = false;
    bool dl_cached = false;
    bool dl_coherent = false;
    VkDeviceSize non_coherent_atom = 1;
    bool has_atomic_ext = false;     // VK_KHR_shader_atomic_int64 advertised (promoted in 1.2)
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    Buf dbuf[B_COUNT];               // device-local: the 12 storage buffers
    VkBuffer bound_buf[B_COUNT] = {}; // track currently bound descriptor handles
    Buf staging_up;                  // host-visible upload scratch
    Buf staging_dl;                  // host-cached (preferred) download scratch
};

VkCtx g;
std::mutex g_mu;

#define VKCHK(x) do { if ((x) != VK_SUCCESS) return false; } while (0)

static inline VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) {
    if (a <= 1) return v;
    const VkDeviceSize r = v % a;
    return r ? (v + (a - r)) : v;
}

struct MemPick {
    uint32_t mt_dev = UINT32_MAX;
    uint32_t mt_up = UINT32_MAX;
    uint32_t mt_dl = UINT32_MAX;
    bool up_cached = false;
    bool up_devlocal = false;
    bool dl_cached = false;
    bool dl_coherent = false;
    VkDeviceSize atom = 1;
    bool has_ext = false;
};

// True iff `pd` has a compute queue, a device-local + a host-visible/coherent memory type, and
// 64-bit shader buffer atomics + shaderInt64 (both required by the propagate kernel). Fills the
// out-params on success. Prefers HOST_CACHED system RAM for download staging so CPU reads and
// compaction run at full DDR bandwidth instead of uncached write-combined PCIe reads.
bool device_usable(VkPhysicalDevice pd, uint32_t& qi_out, MemPick& mp_out) {
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
    uint32_t qi = UINT32_MAX;
    for (uint32_t i = 0; i < qn; ++i)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qi = i; break; }
    if (qi == UINT32_MAX) return false;

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    MemPick pick;
    int best_dev_score = -1, best_up_score = -1, best_dl_score = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        const bool dev_local = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        const bool host_vis  = (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        const bool host_coh  = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        const bool host_cach = (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;

        if (dev_local) {
            const int score = host_vis ? 1 : 2;
            if (score > best_dev_score) { best_dev_score = score; pick.mt_dev = i; }
        }
        if (host_vis && host_coh) {
            // Prefer non-DEVICE_LOCAL system RAM (avoids exhausting the 256MB ReBAR aperture).
            // Prefer HOST_CACHED too for full DDR read/write speed and snooped DMA uploads.
            const int score = dev_local ? 1 : (host_cach ? 3 : 2);
            if (score > best_up_score) {
                best_up_score = score;
                pick.mt_up = i;
                pick.up_cached = host_cach;
                pick.up_devlocal = dev_local;
            }
        }
        if (host_vis && host_cach) {
            // Strictly prefer HOST_VISIBLE | HOST_COHERENT | HOST_CACHED system RAM.
            const int score = (host_coh ? 4 : 2) + (dev_local ? 0 : 1);
            if (score > best_dl_score) {
                best_dl_score = score;
                pick.mt_dl = i;
                pick.dl_cached = true;
                pick.dl_coherent = host_coh;
            }
        }
    }
    if (pick.mt_dev == UINT32_MAX || pick.mt_up == UINT32_MAX) return false;
    if (pick.mt_dl == UINT32_MAX) {
        pick.mt_dl = pick.mt_up;
        pick.dl_cached = pick.up_cached;
        pick.dl_coherent = true;
    }

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);
    pick.atom = props.limits.nonCoherentAtomSize > 0 ? props.limits.nonCoherentAtomSize : 1;

    // 64-bit atomics: shaderBufferInt64Atomics for atomicMin(prop[...]) and shaderInt64 for the
    // uint64_t arithmetic the shader packs cost|id with.
    VkPhysicalDeviceShaderAtomicInt64Features a64{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &a64;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    if (!a64.shaderBufferInt64Atomics || !f2.features.shaderInt64) return false;

    // The atomics feature is promoted to Vulkan 1.2 core, but enabling the extension by name when
    // the driver advertises it keeps older loaders happy; skip it if not listed.
    bool has_ext = false;
    uint32_t en = 0;
    if (vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, nullptr) == VK_SUCCESS && en) {
        std::vector<VkExtensionProperties> exts(en);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, exts.data());
        for (auto& e : exts)
            if (std::strcmp(e.extensionName, VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME) == 0) { has_ext = true; break; }
    }
    pick.has_ext = has_ext;

    qi_out = qi;
    mp_out = pick;
    return true;
}

bool pick_device() {
    uint32_t n = 0;
    if (vkEnumeratePhysicalDevices(g.instance, &n, nullptr) != VK_SUCCESS || n == 0) return false;
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(g.instance, &n, devs.data());

    int best_rank = -1;
    VkDeviceSize best_heap = 0;
    char best_name[256] = {0};
    for (auto pd : devs) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd, &props);
        // Never run on a software rasterizer (e.g. llvmpipe): it reports system RAM as a huge
        // device-local heap and would win a size-only heuristic while being CPU-slow.
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;

        uint32_t qi; MemPick pick;
        if (!device_usable(pd, qi, pick)) continue;

        int rank = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU   ? 3
                 : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2
                 : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU    ? 1 : 0;
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        VkDeviceSize heap = 0;
        for (uint32_t i = 0; i < mp.memoryHeapCount; ++i)
            if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                heap = heap > mp.memoryHeaps[i].size ? heap : mp.memoryHeaps[i].size;
        if (rank > best_rank || (rank == best_rank && heap >= best_heap)) {
            best_rank = rank; best_heap = heap;
            g.phys = pd; g.qfam = qi;
            g.mt_dev = pick.mt_dev;
            g.mt_up = pick.mt_up;
            g.mt_dl = pick.mt_dl;
            g.up_cached = pick.up_cached;
            g.up_devlocal = pick.up_devlocal;
            g.dl_cached = pick.dl_cached;
            g.dl_coherent = pick.dl_coherent;
            g.non_coherent_atom = pick.atom;
            g.has_atomic_ext = pick.has_ext;
            std::snprintf(best_name, sizeof(best_name), "%s", props.deviceName);
        }
    }
    if (g.phys != VK_NULL_HANDLE)
        fprintf(stderr, "[decimate_vk] using %s (dl_cached=%d dl_coherent=%d up_cached=%d up_devlocal=%d)\n",
                best_name, g.dl_cached ? 1 : 0, g.dl_coherent ? 1 : 0,
                g.up_cached ? 1 : 0, g.up_devlocal ? 1 : 0);
    return g.phys != VK_NULL_HANDLE;
}

bool init_ctx() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "trellis-decimate";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VKCHK(vkCreateInstance(&ici, nullptr, &g.instance));
    if (!pick_device()) return false;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = g.qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;

    // Enable the 64-bit atomics + shaderInt64 features the shader requires.
    VkPhysicalDeviceShaderAtomicInt64Features a64{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES};
    a64.shaderBufferInt64Atomics = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &a64;
    f2.features.shaderInt64 = VK_TRUE;

    const char* ext = VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;                                  // features via pNext -> pEnabledFeatures must be null
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    if (g.has_atomic_ext) { dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = &ext; }
    VKCHK(vkCreateDevice(g.phys, &dci, nullptr, &g.dev));
    vkGetDeviceQueue(g.dev, g.qfam, 0, &g.queue);

    VkDescriptorSetLayoutBinding b[B_COUNT];
    for (uint32_t i = 0; i < B_COUNT; ++i)
        b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.bindingCount = B_COUNT; dlci.pBindings = b;
    VKCHK(vkCreateDescriptorSetLayout(g.dev, &dlci, nullptr, &g.dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConsts)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &g.dsl;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VKCHK(vkCreatePipelineLayout(g.dev, &plci, nullptr, &g.pl));

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = sizeof(kDecimateSpv); smci.pCode = kDecimateSpv;
    VKCHK(vkCreateShaderModule(g.dev, &smci, nullptr, &g.shader));

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = g.shader; cpci.stage.pName = "main";
    cpci.layout = g.pl;
    VKCHK(vkCreateComputePipelines(g.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &g.pipe));

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, B_COUNT};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
    VKCHK(vkCreateDescriptorPool(g.dev, &dpci, nullptr, &g.dpool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = g.dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &g.dsl;
    VKCHK(vkAllocateDescriptorSets(g.dev, &dsai, &g.dset));

    VkCommandPoolCreateInfo cpci2{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci2.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci2.queueFamilyIndex = g.qfam;
    VKCHK(vkCreateCommandPool(g.dev, &cpci2, nullptr, &g.cpool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = g.cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VKCHK(vkAllocateCommandBuffers(g.dev, &cbai, &g.cmd));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VKCHK(vkCreateFence(g.dev, &fci, nullptr, &g.fence));
    return true;
}

bool ensure_buf(Buf& b, VkDeviceSize bytes, VkBufferUsageFlags usage, uint32_t memtype, bool map, bool* recreated = nullptr) {
    if (bytes == 0) bytes = 4;                       // never create a zero-size buffer
    if (b.cap >= bytes && b.buf != VK_NULL_HANDLE) return true;
    if (recreated) *recreated = true;
    if (b.ptr) { vkUnmapMemory(g.dev, b.mem); b.ptr = nullptr; }
    if (b.buf) vkDestroyBuffer(g.dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(g.dev, b.mem, nullptr);
    b.buf = VK_NULL_HANDLE; b.mem = VK_NULL_HANDLE; b.cap = 0;

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VKCHK(vkCreateBuffer(g.dev, &bci, nullptr, &b.buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(g.dev, b.buf, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size; mai.memoryTypeIndex = memtype;
    VKCHK(vkAllocateMemory(g.dev, &mai, nullptr, &b.mem));
    VKCHK(vkBindBufferMemory(g.dev, b.buf, b.mem, 0));
    if (map) VKCHK(vkMapMemory(g.dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.ptr));
    b.cap = bytes;
    return true;
}

void mem_barrier(VkAccessFlags src, VkAccessFlags dst, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = src; mb.dstAccessMask = dst;
    vkCmdPipelineBarrier(g.cmd, ss, ds, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

bool invalidate_dl(VkDeviceSize offset, VkDeviceSize bytes) {
    if (g.dl_coherent || bytes == 0) return true;
    const VkDeviceSize a = g.non_coherent_atom;
    const VkDeviceSize start = (offset / a) * a;
    VkDeviceSize end = align_up(offset + bytes, a);
    if (end > g.staging_dl.cap) end = g.staging_dl.cap;
    VkMappedMemoryRange rng{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    rng.memory = g.staging_dl.mem;
    rng.offset = start;
    rng.size = end - start;
    return vkInvalidateMappedMemoryRanges(g.dev, 1, &rng) == VK_SUCCESS;
}

struct DecimTimings {
    double csr = 0, edges = 0, stage = 0, gpu = 0, dl = 0, compact = 0;
    int rounds = 0, retries = 0;
};

struct Work {
    std::vector<int32_t> off, v2f, cur, boundary, edges, vmap;
    std::vector<float> nv;
    std::vector<std::vector<int32_t>> t_edges, t_bnd, t_nf;
    std::vector<int32_t> vdead_copy, fdead_copy;
};

inline double qem_now() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// One simplify round: build CSR adjacency / edges / boundary on the host (reusing scratch
// vectors; edges built in parallel directly from CSR with zero hash table!), run
// QEM/COST/PROPAGATE once on the GPU, then run COLLAPSE with in-place thresh escalation if zero
// edges collapsed. Download into HOST_CACHED staging (preferred) and compact in parallel
// directly from cached staging (zero-copy when cached, bit-exact vertex/face ordering).
bool simplify_round_vk(std::vector<float>& verts, int& V, std::vector<int32_t>& faces, int& F,
                       float lam_len, float lam_skinny, float& thresh, bool& collapsed_any,
                       DecimTimings& tm, Work& wk) {
    collapsed_any = false;
    const int hw = (int)std::max(1u, std::min(std::thread::hardware_concurrency(), 64u));
    double t0 = qem_now();

    // --- vertex -> incident face adjacency (CSR), exactly as decimate_qem.cpp ---
    wk.off.resize((size_t)V + 1);
    std::fill_n(wk.off.data(), (size_t)V + 1, 0);
    int32_t* off_p = wk.off.data();
    const int32_t* faces_p = faces.data();
    for (int f = 0; f < F; ++f) {
        off_p[faces_p[3*f] + 1]++;
        off_p[faces_p[3*f+1] + 1]++;
        off_p[faces_p[3*f+2] + 1]++;
    }
    for (int i = 0; i < V; ++i) off_p[i+1] += off_p[i];
    const int v2f_sz = off_p[V];
    wk.v2f.resize((size_t)v2f_sz);
    wk.cur.resize((size_t)V);
    std::copy_n(off_p, (size_t)V, wk.cur.data());
    {
        int32_t* v2f_p = wk.v2f.data();
        int32_t* cur_p = wk.cur.data();
        for (int f = 0; f < F; ++f) {
            const int v0 = faces_p[3*f], v1 = faces_p[3*f+1], v2 = faces_p[3*f+2];
            v2f_p[cur_p[v0]++] = f;
            v2f_p[cur_p[v1]++] = f;
            v2f_p[cur_p[v2]++] = f;
        }
    }
    double t1 = qem_now();
    tm.csr += t1 - t0;

    // --- unique undirected edges (e0<e1) + boundary vertices built in parallel from CSR ---
    // Each undirected edge (a,b) with a<b is emitted strictly by its smaller endpoint `a`,
    // eliminating the multi-million-node std::unordered_map completely and scaling across cores.
    wk.boundary.resize((size_t)V);
    std::fill_n(wk.boundary.data(), (size_t)V, 0);
    int E = 0;
    {
        const int nt = (V < 8192) ? 1 : std::min(hw, V);
        if ((int)wk.t_edges.size() < nt) wk.t_edges.resize((size_t)nt);
        if ((int)wk.t_bnd.size() < nt) wk.t_bnd.resize((size_t)nt);
        const int32_t* v2f_p = wk.v2f.data();
        auto build_edges = [&](int tid, int v0, int v1) {
            auto& le = wk.t_edges[(size_t)tid];
            auto& lb = wk.t_bnd[(size_t)tid];
            le.clear();
            lb.clear();
            const size_t est = (size_t)(v1 - v0) * 6;
            if (le.capacity() < est) le.reserve(est);
            int32_t small_nb[64];
            std::vector<int32_t> big_nb;
            for (int a = v0; a < v1; ++a) {
                const int j0 = off_p[a], j1 = off_p[a + 1];
                int n = 0;
                const int cap_hint = (j1 - j0) * 2;
                int32_t* nb = small_nb;
                if (cap_hint > 64) {
                    big_nb.clear();
                    if ((int)big_nb.capacity() < cap_hint) big_nb.reserve((size_t)cap_hint);
                    for (int j = j0; j < j1; ++j) {
                        const int f = v2f_p[j];
                        const int x = faces_p[3*f], y = faces_p[3*f+1], z = faces_p[3*f+2];
                        if (x > a) big_nb.push_back(x);
                        if (y > a) big_nb.push_back(y);
                        if (z > a) big_nb.push_back(z);
                    }
                    n = (int)big_nb.size();
                    nb = big_nb.data();
                } else {
                    for (int j = j0; j < j1; ++j) {
                        const int f = v2f_p[j];
                        const int x = faces_p[3*f], y = faces_p[3*f+1], z = faces_p[3*f+2];
                        if (x > a) small_nb[n++] = x;
                        if (y > a) small_nb[n++] = y;
                        if (z > a) small_nb[n++] = z;
                    }
                }
                if (n == 0) continue;
                if (n <= 16) {
                    for (int i = 1; i < n; ++i) {
                        const int32_t key = nb[i];
                        int k = i - 1;
                        while (k >= 0 && nb[k] > key) { nb[k + 1] = nb[k]; --k; }
                        nb[k + 1] = key;
                    }
                } else {
                    std::sort(nb, nb + n);
                }
                int p = 0;
                while (p < n) {
                    const int32_t b = nb[p];
                    int q = p + 1;
                    while (q < n && nb[q] == b) ++q;
                    le.push_back(a);
                    le.push_back(b);
                    if (q - p == 1) { lb.push_back(a); lb.push_back(b); }
                    p = q;
                }
            }
        };
        if (nt == 1) {
            build_edges(0, 0, V);
        } else {
            std::vector<std::thread> pool;
            pool.reserve((size_t)nt);
            const int chunk = (V + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                const int v0 = t * chunk, v1 = std::min(V, v0 + chunk);
                if (v0 >= v1) { wk.t_edges[(size_t)t].clear(); wk.t_bnd[(size_t)t].clear(); continue; }
                pool.emplace_back(build_edges, t, v0, v1);
            }
            for (auto& th : pool) th.join();
        }
        std::vector<size_t> eoff((size_t)nt + 1, 0);
        for (int t = 0; t < nt; ++t) eoff[(size_t)t + 1] = eoff[(size_t)t] + wk.t_edges[(size_t)t].size();
        const size_t total_e = eoff[(size_t)nt];
        wk.edges.resize(total_e);
        if (nt == 1 || total_e < 65536) {
            for (int t = 0; t < nt; ++t) {
                const auto& le = wk.t_edges[(size_t)t];
                if (!le.empty()) std::memcpy(wk.edges.data() + eoff[(size_t)t], le.data(), le.size() * sizeof(int32_t));
            }
        } else {
            std::vector<std::thread> pool;
            pool.reserve((size_t)nt);
            for (int t = 0; t < nt; ++t) {
                const auto& le = wk.t_edges[(size_t)t];
                if (le.empty()) continue;
                const size_t dst = eoff[(size_t)t];
                pool.emplace_back([&, t, dst]() {
                    const auto& src = wk.t_edges[(size_t)t];
                    std::memcpy(wk.edges.data() + dst, src.data(), src.size() * sizeof(int32_t));
                });
            }
            for (auto& th : pool) th.join();
        }
        for (int t = 0; t < nt; ++t)
            for (int32_t v : wk.t_bnd[(size_t)t]) wk.boundary[(size_t)v] = 1;
        E = (int)(total_e / 2);
    }
    double t2 = qem_now();
    tm.edges += t2 - t1;

    // --- device buffer sizes for this round ---
    const VkDeviceSize szVerts = (VkDeviceSize)V * 3 * 4;
    const VkDeviceSize szFaces = (VkDeviceSize)F * 3 * 4;
    const VkDeviceSize szOff   = (VkDeviceSize)(V + 1) * 4;
    const VkDeviceSize szV2f   = (VkDeviceSize)v2f_sz * 4;
    const VkDeviceSize szEdges = (VkDeviceSize)E * 2 * 4;
    const VkDeviceSize szBnd   = (VkDeviceSize)V * 4;
    const VkDeviceSize szQem   = (VkDeviceSize)V * 10 * 4;
    const VkDeviceSize szCost  = (VkDeviceSize)E * 4;
    const VkDeviceSize szVnew  = (VkDeviceSize)E * 3 * 4;
    const VkDeviceSize szProp  = (VkDeviceSize)F * 8;      // uint64 per face
    const VkDeviceSize szVdead = (VkDeviceSize)V * 4;
    const VkDeviceSize szFdead = (VkDeviceSize)F * 4;
    const VkDeviceSize sizes[B_COUNT] = {
        szVerts, szFaces, szOff, szV2f, szEdges, szBnd,
        szQem, szCost, szVnew, szProp, szVdead, szFdead };

    const VkBufferUsageFlags devUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bool desc_dirty = false;
    for (int i = 0; i < B_COUNT; ++i) {
        if (!ensure_buf(g.dbuf[i], sizes[i], devUsage, g.mt_dev, false, &desc_dirty)) return false;
        if (g.bound_buf[i] != g.dbuf[i].buf) desc_dirty = true;
    }

    // Separate upload staging (mt_up) and download staging (mt_dl, HOST_CACHED preferred).
    // Round offsets to 16 bytes for clean DMA/SIMD alignment.
    const VkDeviceSize upVerts = 0;
    const VkDeviceSize upFaces = align_up(upVerts + szVerts, 16);
    const VkDeviceSize upOff   = align_up(upFaces + szFaces, 16);
    const VkDeviceSize upV2f   = align_up(upOff   + szOff,   16);
    const VkDeviceSize upEdges = align_up(upV2f   + szV2f,   16);
    const VkDeviceSize upBnd   = align_up(upEdges + szEdges, 16);
    const VkDeviceSize upTotal = align_up(upBnd   + szBnd,   16);
    if (!ensure_buf(g.staging_up, upTotal, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, g.mt_up, true))
        return false;

    const VkDeviceSize dlVdead = 0;
    const VkDeviceSize dlVerts = align_up(dlVdead + szVdead, 16);
    const VkDeviceSize dlFaces = align_up(dlVerts + szVerts, 16);
    const VkDeviceSize dlFdead = align_up(dlFaces + szFaces, 16);
    const VkDeviceSize dlTotal = align_up(dlFdead + szFdead, g.non_coherent_atom > 16 ? g.non_coherent_atom : 16);
    if (!ensure_buf(g.staging_dl, dlTotal, VK_BUFFER_USAGE_TRANSFER_DST_BIT, g.mt_dl, true))
        return false;

    char* up_sp = (char*)g.staging_up.ptr;
    char* dl_sp = (char*)g.staging_dl.ptr;
    std::memcpy(up_sp + upVerts, verts.data(),       (size_t)szVerts);
    std::memcpy(up_sp + upFaces, faces.data(),       (size_t)szFaces);
    std::memcpy(up_sp + upOff,   wk.off.data(),      (size_t)szOff);
    if (szV2f)   std::memcpy(up_sp + upV2f,   wk.v2f.data(),      (size_t)szV2f);
    if (szEdges) std::memcpy(up_sp + upEdges, wk.edges.data(),    (size_t)szEdges);
    std::memcpy(up_sp + upBnd,   wk.boundary.data(), (size_t)szBnd);

    // --- descriptor set -> the 12 device buffers (only rewrite when handles changed) ---
    if (desc_dirty) {
        VkDescriptorBufferInfo dbi[B_COUNT]; VkWriteDescriptorSet w[B_COUNT];
        for (uint32_t i = 0; i < B_COUNT; ++i) {
            dbi[i] = {g.dbuf[i].buf, 0, VK_WHOLE_SIZE};
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[i].dstSet = g.dset; w[i].dstBinding = i; w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &dbi[i];
            g.bound_buf[i] = g.dbuf[i].buf;
        }
        vkUpdateDescriptorSets(g.dev, B_COUNT, w, 0, nullptr);
    }
    double t3 = qem_now();
    tm.stage += t3 - t2;

    const uint32_t gV = (uint32_t)((V + 255) / 256);
    const uint32_t gE = (uint32_t)((E + 255) / 256);

    auto submit_and_wait = [&]() -> bool {
        VKCHK(vkEndCommandBuffer(g.cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &g.cmd;
        VKCHK(vkResetFences(g.dev, 1, &g.fence));
        VKCHK(vkQueueSubmit(g.queue, 1, &si, g.fence));
        VKCHK(vkWaitForFences(g.dev, 1, &g.fence, VK_TRUE, UINT64_MAX));
        return true;
    };

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKCHK(vkResetCommandBuffer(g.cmd, 0));
    VKCHK(vkBeginCommandBuffer(g.cmd, &bi));

    // upload: staging_up -> device (verts, faces, off, v2f, edges, boundary)
    struct { int idx; VkDeviceSize src, sz; } ups[6] = {
        {B_VERTS, upVerts, szVerts}, {B_FACES, upFaces, szFaces}, {B_OFF, upOff, szOff},
        {B_V2F, upV2f, szV2f}, {B_EDGES, upEdges, szEdges}, {B_BOUNDARY, upBnd, szBnd} };
    for (auto& u : ups) if (u.sz) {
        VkBufferCopy bc{u.src, 0, u.sz};
        vkCmdCopyBuffer(g.cmd, g.staging_up.buf, g.dbuf[u.idx].buf, 1, &bc);
    }
    // zero the per-round scratch; prop must start at UINT64_MAX (0xff.. fill) for the atomicMin.
    if (szQem)   vkCmdFillBuffer(g.cmd, g.dbuf[B_QEM].buf,   0, szQem,   0);
    if (szCost)  vkCmdFillBuffer(g.cmd, g.dbuf[B_COST].buf,  0, szCost,  0);
    if (szVnew)  vkCmdFillBuffer(g.cmd, g.dbuf[B_VNEW].buf,  0, szVnew,  0);
    if (szVdead) vkCmdFillBuffer(g.cmd, g.dbuf[B_VDEAD].buf, 0, szVdead, 0);
    if (szFdead) vkCmdFillBuffer(g.cmd, g.dbuf[B_FDEAD].buf, 0, szFdead, 0);
    if (szProp)  vkCmdFillBuffer(g.cmd, g.dbuf[B_PROP].buf,  0, szProp,  0xFFFFFFFFu);

    mem_barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    vkCmdBindPipeline(g.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipe);
    vkCmdBindDescriptorSets(g.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.pl, 0, 1, &g.dset, 0, nullptr);

    PushConsts pc{0, V, F, E, lam_len, lam_skinny, thresh};
    // kernel 0: QEM per vertex
    pc.kernel = 0; vkCmdPushConstants(g.cmd, g.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    if (gV) vkCmdDispatch(g.cmd, gV, 1, 1);
    mem_barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    // kernel 1: cost per edge
    pc.kernel = 1; vkCmdPushConstants(g.cmd, g.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    if (gE) vkCmdDispatch(g.cmd, gE, 1, 1);
    mem_barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    // kernel 2: propagate per edge (64-bit atomicMin)
    pc.kernel = 2; vkCmdPushConstants(g.cmd, g.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    if (gE) vkCmdDispatch(g.cmd, gE, 1, 1);
    mem_barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    // kernel 3: collapse per edge (mutates verts + faces in place)
    pc.kernel = 3; vkCmdPushConstants(g.cmd, g.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    if (gE) vkCmdDispatch(g.cmd, gE, 1, 1);
    mem_barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    // Download only vdead first so empty rounds can escalate thresh in-place on the GPU.
    { VkBufferCopy bc{0, dlVdead, szVdead}; vkCmdCopyBuffer(g.cmd, g.dbuf[B_VDEAD].buf, g.staging_dl.buf, 1, &bc); }
    mem_barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
    if (!submit_and_wait()) return false;
    if (!invalidate_dl(dlVdead, szVdead)) return false;

    const int32_t* vdead_sp = (const int32_t*)(dl_sp + dlVdead);
    auto has_any_dead = [&]() -> bool {
        if (V < 65536 || hw == 1) {
            for (int i = 0; i < V; ++i) if (vdead_sp[i]) return true;
            return false;
        }
        std::atomic<bool> found{false};
        const int nt = std::min(hw, (V + 65535) / 65536);
        const int chunk = (V + nt - 1) / nt;
        std::vector<std::thread> pool;
        pool.reserve((size_t)nt);
        for (int t = 0; t < nt; ++t) {
            const int i0 = t * chunk, i1 = std::min(V, i0 + chunk);
            if (i0 >= i1) break;
            pool.emplace_back([&, i0, i1]() {
                for (int i = i0; i < i1; ++i) {
                    if ((i & 4095) == 0 && found.load(std::memory_order_relaxed)) return;
                    if (vdead_sp[i]) { found.store(true, std::memory_order_relaxed); return; }
                }
            });
        }
        for (auto& th : pool) th.join();
        return found.load(std::memory_order_relaxed);
    };

    while (!has_any_dead()) {
        if (thresh > 1e12f) {
            tm.gpu += qem_now() - t3;
            return true;
        }
        thresh *= 10.0f;
        ++tm.retries;
        // Kernels 0..2 do not depend on thresh, and no collapse modified verts/faces/vdead/fdead.
        VKCHK(vkResetCommandBuffer(g.cmd, 0));
        VKCHK(vkBeginCommandBuffer(g.cmd, &bi));
        vkCmdBindPipeline(g.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipe);
        vkCmdBindDescriptorSets(g.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.pl, 0, 1, &g.dset, 0, nullptr);
        pc.kernel = 3; pc.thresh = thresh;
        vkCmdPushConstants(g.cmd, g.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        if (gE) vkCmdDispatch(g.cmd, gE, 1, 1);
        mem_barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferCopy bc{0, dlVdead, szVdead};
        vkCmdCopyBuffer(g.cmd, g.dbuf[B_VDEAD].buf, g.staging_dl.buf, 1, &bc);
        mem_barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
        if (!submit_and_wait()) return false;
        if (!invalidate_dl(dlVdead, szVdead)) return false;
    }
    double t4 = qem_now();
    tm.gpu += t4 - t3;

    // download remaining mutated mesh buffers: verts, faces, fdead into staging_dl
    VKCHK(vkResetCommandBuffer(g.cmd, 0));
    VKCHK(vkBeginCommandBuffer(g.cmd, &bi));
    { VkBufferCopy bc{0, dlVerts, szVerts}; vkCmdCopyBuffer(g.cmd, g.dbuf[B_VERTS].buf, g.staging_dl.buf, 1, &bc); }
    { VkBufferCopy bc{0, dlFaces, szFaces}; vkCmdCopyBuffer(g.cmd, g.dbuf[B_FACES].buf, g.staging_dl.buf, 1, &bc); }
    { VkBufferCopy bc{0, dlFdead, szFdead}; vkCmdCopyBuffer(g.cmd, g.dbuf[B_FDEAD].buf, g.staging_dl.buf, 1, &bc); }
    mem_barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
    if (!submit_and_wait()) return false;
    if (!invalidate_dl(dlVerts, dlTotal - dlVerts)) return false;

    const float*   src_v = (const float*)(dl_sp + dlVerts);
    const int32_t* src_f = (const int32_t*)(dl_sp + dlFaces);
    const int32_t* fdead = (const int32_t*)(dl_sp + dlFdead);
    const int32_t* vdead = vdead_sp;

    // Zero-copy compact directly from cached staging_dl; on rare non-cached fallback drivers,
    // do one sequential memcpy into host vectors first so random accesses never hit WC memory.
    if (!g.dl_cached) {
        std::memcpy(verts.data(), src_v, (size_t)szVerts);
        std::memcpy(faces.data(), src_f, (size_t)szFaces);
        wk.vdead_copy.resize((size_t)V);
        wk.fdead_copy.resize((size_t)F);
        std::memcpy(wk.vdead_copy.data(), vdead_sp, (size_t)szVdead);
        std::memcpy(wk.fdead_copy.data(), fdead, (size_t)szFdead);
        src_v = verts.data();
        src_f = faces.data();
        vdead = wk.vdead_copy.data();
        fdead = wk.fdead_copy.data();
    }
    double t5 = qem_now();
    tm.dl += t5 - t4;

    // --- parallel bit-exact vertex + face compaction (same order as CPU tail) ---
    const int nt = (V < 8192 && F < 8192) ? 1 : hw;
    wk.vmap.resize((size_t)V);
    int nV = 0;
    {
        const int vnt = (V < 8192) ? 1 : std::min(nt, V);
        const int vchunk = (V + vnt - 1) / vnt;
        std::vector<int> vcount((size_t)vnt, 0);
        auto count_v = [&](int t) {
            const int i0 = t * vchunk, i1 = std::min(V, i0 + vchunk);
            int c = 0;
            for (int i = i0; i < i1; ++i) c += (vdead[i] == 0);
            vcount[(size_t)t] = c;
        };
        if (vnt == 1) {
            count_v(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve((size_t)vnt);
            for (int t = 0; t < vnt; ++t) pool.emplace_back(count_v, t);
            for (auto& th : pool) th.join();
        }
        std::vector<int> voff((size_t)vnt + 1, 0);
        for (int t = 0; t < vnt; ++t) voff[(size_t)t + 1] = voff[(size_t)t] + vcount[(size_t)t];
        nV = voff[(size_t)vnt];
        wk.nv.resize((size_t)nV * 3);
        int32_t* vmap_p = wk.vmap.data();
        float* nv_p = wk.nv.data();
        auto scatter_v = [&](int t) {
            const int i0 = t * vchunk, i1 = std::min(V, i0 + vchunk);
            int out_i = voff[(size_t)t];
            for (int i = i0; i < i1; ++i) {
                if (!vdead[i]) {
                    vmap_p[i] = out_i;
                    nv_p[3*out_i]     = src_v[3*i];
                    nv_p[3*out_i + 1] = src_v[3*i + 1];
                    nv_p[3*out_i + 2] = src_v[3*i + 2];
                    ++out_i;
                } else {
                    vmap_p[i] = -1;
                }
            }
        };
        if (vnt == 1) {
            scatter_v(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve((size_t)vnt);
            for (int t = 0; t < vnt; ++t) pool.emplace_back(scatter_v, t);
            for (auto& th : pool) th.join();
        }
    }

    int nF = 0;
    {
        const int fnt = (F < 8192) ? 1 : std::min(nt, F);
        const int fchunk = (F + fnt - 1) / fnt;
        if ((int)wk.t_nf.size() < fnt) wk.t_nf.resize((size_t)fnt);
        const int32_t* vmap_p = wk.vmap.data();
        auto filter_f = [&](int t) {
            const int f0 = t * fchunk, f1 = std::min(F, f0 + fchunk);
            auto& lf = wk.t_nf[(size_t)t];
            lf.clear();
            const size_t est = (size_t)(f1 > f0 ? (f1 - f0) : 0) * 3;
            if (lf.capacity() < est) lf.reserve(est);
            for (int f = f0; f < f1; ++f) {
                if (fdead[f]) continue;
                const int a = vmap_p[src_f[3*f]];
                const int b = vmap_p[src_f[3*f + 1]];
                const int c = vmap_p[src_f[3*f + 2]];
                if (a < 0 || b < 0 || c < 0 || a == b || b == c || a == c) continue;
                lf.push_back(a);
                lf.push_back(b);
                lf.push_back(c);
            }
        };
        if (fnt == 1) {
            filter_f(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve((size_t)fnt);
            for (int t = 0; t < fnt; ++t) pool.emplace_back(filter_f, t);
            for (auto& th : pool) th.join();
        }
        std::vector<size_t> foff((size_t)fnt + 1, 0);
        for (int t = 0; t < fnt; ++t) foff[(size_t)t + 1] = foff[(size_t)t] + wk.t_nf[(size_t)t].size();
        const size_t total_f3 = foff[(size_t)fnt];
        nF = (int)(total_f3 / 3);
        // Safe even when !g.dl_cached (src_f == faces.data()) because all filter_f threads joined.
        faces.resize(total_f3);
        if (fnt == 1 || total_f3 < 65536) {
            for (int t = 0; t < fnt; ++t) {
                const auto& lf = wk.t_nf[(size_t)t];
                if (!lf.empty()) std::memcpy(faces.data() + foff[(size_t)t], lf.data(), lf.size() * sizeof(int32_t));
            }
        } else {
            std::vector<std::thread> pool;
            pool.reserve((size_t)fnt);
            for (int t = 0; t < fnt; ++t) {
                const auto& lf = wk.t_nf[(size_t)t];
                if (lf.empty()) continue;
                const size_t dst = foff[(size_t)t];
                pool.emplace_back([&, t, dst]() {
                    const auto& src = wk.t_nf[(size_t)t];
                    std::memcpy(faces.data() + dst, src.data(), src.size() * sizeof(int32_t));
                });
            }
            for (auto& th : pool) th.join();
        }
    }
    V = nV; F = nF;
    verts.swap(wk.nv);
    collapsed_any = true;
    tm.compact += qem_now() - t5;
    return true;
}

}  // namespace

// C++-linkage entry point (declared in decimate_qem.cpp under TRELLIS_HAVE_VK_DECIMATE).
bool decimate_qem_vk(const std::vector<float>& in_verts, int V0,
                     const std::vector<int32_t>& in_faces, int F0,
                     int target_faces, std::vector<float>& ov, std::vector<int32_t>& of) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g.tried) {
        g.tried = true;
        g.ok = init_ctx();
        if (!g.ok)
            fprintf(stderr, "[decimate_vk] no usable Vulkan compute device (needs 64-bit atomics); CPU fallback\n");
    }
    if (!g.ok) return false;
    if (V0 <= 0 || F0 <= 0) return false;
    if (F0 <= target_faces) { ov = in_verts; of = in_faces; return true; }

    std::vector<float> verts = in_verts;
    std::vector<int32_t> faces = in_faces;
    int V = V0, F = F0;

    float thresh = 1e-8f;
    const float lam_len = 1e-2f, lam_skinny = 1e-3f;
    int prevF = F;
    DecimTimings tm;
    Work wk;
    for (int round = 0; round < 400 && F > target_faces; ++round) {
        bool collapsed_any = false;
        if (!simplify_round_vk(verts, V, faces, F, lam_len, lam_skinny, thresh, collapsed_any, tm, wk)) return false;
        ++tm.rounds;
        if (!collapsed_any) break;   // thresh exceeded 1e12f with zero collapses left
        if (F <= target_faces) break;
        int removed = prevF - F;
        if (removed <= 0 || (float)removed / prevF < 1e-2f) thresh *= 10.0f;
        prevF = F;
        if (thresh > 1e12f) break;   // fully collapsed within tolerance; stop escalating
    }

    if (V <= 0 || F <= 0) return false;

    // final compaction to referenced vertices only (matches decimate_qem CPU tail)
    std::vector<int> used((size_t)V, -1); int nV = 0;
    for (int f = 0; f < F; ++f)
        for (int k = 0; k < 3; ++k) { int v = faces[3*f+k]; if (v < 0 || v >= V) return false; if (used[v] < 0) used[v] = nV++; }
    ov.assign((size_t)nV * 3, 0.f);
    for (int i = 0; i < V; ++i) if (used[i] >= 0) { ov[3*used[i]] = verts[3*i]; ov[3*used[i]+1] = verts[3*i+1]; ov[3*used[i]+2] = verts[3*i+2]; }
    of.resize((size_t)F * 3);
    for (int f = 0; f < F; ++f) for (int k = 0; k < 3; ++k) of[3*f+k] = used[faces[3*f+k]];
    printf("  decimate_qem_vk(target=%d): V %d->%d, F %d->%d (rounds=%d, retries=%d, thresh=%.1e) [csr=%.2fs edges=%.2fs stage=%.2fs gpu=%.2fs dl=%.2fs compact=%.2fs]\n",
           target_faces, V0, nV, F0, F, tm.rounds, tm.retries, (double)thresh,
           tm.csr, tm.edges, tm.stage, tm.gpu, tm.dl, tm.compact);
    fflush(stdout);
    return true;
}

}  // namespace trellis
