// ggml Direct3D 12 backend
//
// Design (see docs/build.md, "D3D12"):
//  - every tensor lives in a DEFAULT-heap buffer bound through root UAV descriptors (no descriptor heaps)
//  - kernel parameters go through a persistently mapped UPLOAD-heap arena bound as a root CBV
//  - HLSL is embedded as source and compiled at runtime with dxcompiler.dll (+ dxil.dll for signing)
//  - execution is synchronous: one direct queue, one command list, fence wait after every submit

#include "ggml-d3d12.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-d3d12-reorder.hpp"

#include "ggml-d3d12-shaders.hpp"
#include "ggml-d3d12-matrix.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <dxcapi.h>
#ifdef GGML_D3D12_FXC_FA
#include <d3dcompiler.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef GGML_D3D12_DEBUG
#define D3D12_LOG_DEBUG(...) GGML_LOG_DEBUG("ggml_d3d12: " __VA_ARGS__)
#else
#define D3D12_LOG_DEBUG(...)
#endif

// Below 16 columns the matvec kernel is as fast or faster (MTT S80 pp8 -9%, R9700 pp2 -27%, 2026-09-21)
// exp361: MUL_MAT_ID tiled gate (tokens), separate from the dense MUL_MAT gate; env GGML_D3D12_TILED_MMID
#ifndef GGML_D3D12_TILED_MMID_DEFAULT
#define GGML_D3D12_TILED_MMID_DEFAULT 16
#endif
// exp361: word-window mat-vec for 2..4 columns per dispatch (Q4_0, Q8_0); env GGML_D3D12_MV_MULTI (0 = off)
#ifndef GGML_D3D12_MV_MULTI_DEFAULT
#define GGML_D3D12_MV_MULTI_DEFAULT 1
#endif
// exp529: defaults of the exp528 matmul (exp526 variant v3)
#define GGML_D3D12_BT_TM 64
#define GGML_D3D12_BT_TN 32
#define GGML_D3D12_BT_RM 4
#define GGML_D3D12_BT_RN 2
#define GGML_D3D12_BT_LAYOUT 1
#ifndef GGML_D3D12_BT_ASPLIT
#define GGML_D3D12_BT_ASPLIT 1
#endif
#ifndef GGML_D3D12_BT_ASPLIT_MT
#define GGML_D3D12_BT_ASPLIT_MT 4   // exp635 / exp637 / exp642: S80 pp512 +13 % (Q4_0) / +62 % (Q8_0)
#endif
#define GGML_D3D12_BT_AMODE 2
#ifndef GGML_D3D12_BT_DP4A
#define GGML_D3D12_BT_DP4A 1   // exp622 / exp653 / exp656: int8 dot (dot4add, SM 6.4) prompt matmul; not on Moore Threads
#endif
#ifndef GGML_D3D12_BT_AL
#define GGML_D3D12_BT_AL 1   // exp648: aligned loads for the DP4a weights staging
#endif
#define GGML_D3D12_BT_BVEC 1
#define GGML_D3D12_BT_HALF 1
// exp504: bigger register tile for the dense Q4_0 / Q8_0 prompt matmul (0 = old 64 x 32 tile)
#ifndef GGML_D3D12_BIGTILE
#define GGML_D3D12_BIGTILE 1
#endif
// tile shape of the BIG_TILE kernel: BT_TM x BT_TN per workgroup, BT_RM x BT_RN per thread (256 threads)
#ifndef GGML_D3D12_BT_TM
#define GGML_D3D12_BT_TM 128
#define GGML_D3D12_BT_TN 64
#define GGML_D3D12_BT_RM 8
#define GGML_D3D12_BT_RN 4
#endif
#ifndef GGML_D3D12_TILED_DEFAULT
#define GGML_D3D12_TILED_DEFAULT    16
#endif
#define D3D12_WG_SIZE               256
#define D3D12_MAX_WG_PER_DIM        65535
#define D3D12_MAX_ROOT_UAVS         12   // 2 DWORDs each in the root signature
#define D3D12_BINDING_ALIGNMENT     256   // root CBV alignment, also used for tensor UAV base addresses
#define D3D12_PARAM_SLOT_SIZE       256
#define D3D12_ROOT_CONST_COUNT      63   // 64-DWORD root signature - 1 for the UAV table; mul_mat_vec MMID N_MATS=3 uses 62
#define D3D12_PARAM_SLOT_COUNT      8192
#define D3D12_QUERY_CAPACITY        (2 * D3D12_PARAM_SLOT_COUNT)
#define D3D12_STAGING_SIZE          (64ull * 1024 * 1024)
#define D3D12_MEMSET_BYTES_PER_THREAD 16
// Windows moves whole buffers to system memory when a process is over its VRAM budget. With 256 MiB
// buffers less of the hot data moved (MTT S80, a 13.7 GB model over a 13 GB budget: tg32 5.5 -> 8.5 t/s).
#define D3D12_DEFAULT_MAX_ALLOC     (256ull * 1024 * 1024)
#define D3D12_DEFAULT_SUBMIT_BATCH  64    // dispatches per command list (GGML_D3D12_SUBMIT_BATCH)
#define D3D12_SPARE_LISTS           2     // lists a mid-graph flush can leave running on the GPU

#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))
// work budget per submission for kernels with long per-thread loops (flash attention, gated delta net,
// argsort): small enough that one command list stays well inside the Windows GPU timeout on slow cards
#define D3D12_FLASH_ATTN_WORK (1ull << 25)
#define D3D12_FLASH_ATTN_BLK      32                    // KV entries per flash attention block thread
#define D3D12_FLASH_ATTN_WG       64                    // threads per workgroup of flash attention pass 1 (prompt) and combine
#define D3D12_FLASH_ATTN_TMP_MAX  (64ull * 1024 * 1024)   // cap on the block results buffer

/* Minimal COM smart pointer (avoids a WRL dependency for MinGW builds) */

template <typename T> struct com_ptr {
    T * p = nullptr;

    com_ptr() = default;
    com_ptr(const com_ptr & o) : p(o.p) { if (p) { p->AddRef(); } }
    com_ptr(com_ptr && o) noexcept : p(o.p) { o.p = nullptr; }
    com_ptr & operator=(const com_ptr & o) {
        if (this != &o) { reset(); p = o.p; if (p) { p->AddRef(); } }
        return *this;
    }
    com_ptr & operator=(com_ptr && o) noexcept {
        if (this != &o) { reset(); p = o.p; o.p = nullptr; }
        return *this;
    }
    ~com_ptr() { reset(); }

    void reset() { if (p) { p->Release(); p = nullptr; } }
    T ** put() { reset(); return &p; }
    T * get() const { return p; }
    T * operator->() const { return p; }
    explicit operator bool() const { return p != nullptr; }
};

static double ggml_d3d12_time_us() {
    static LARGE_INTEGER freq = {};
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double) now.QuadPart * 1e6 / (double) freq.QuadPart;
}

static void ggml_d3d12_check(HRESULT hr, const char * what) {
    if (FAILED(hr)) {
        GGML_LOG_ERROR("ggml_d3d12: %s failed with HRESULT 0x%08lx\n", what, (unsigned long) hr);
        GGML_ABORT("ggml_d3d12: %s failed", what);
    }
}

static std::string ggml_d3d12_wide_to_utf8(const wchar_t * w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) {
        WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    }
    return s;
}

static std::wstring ggml_d3d12_utf8_to_wide(const std::string & s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(n > 0 ? n - 1 : 0, L'\0');
    if (n > 1) {
        MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    }
    return w;
}

// All device buffers report the same fake host base pointer; a tensor's byte offset inside its
// buffer is recovered from tensor->data (same scheme as the WebGPU backend).
static void * const d3d12_ptr_base = (void *) (uintptr_t) 0x1000;  // NOLINT

static size_t ggml_d3d12_tensor_offset(const ggml_tensor * tensor) {
    const ggml_tensor * base_tensor = tensor->view_src ? tensor->view_src : tensor;
    return (size_t) ((uintptr_t) base_tensor->data - (uintptr_t) d3d12_ptr_base) + tensor->view_offs;
}

/* Structs */

struct d3d12_caps {
    D3D_SHADER_MODEL shader_model = D3D_SHADER_MODEL_6_0;
    bool             native_16bit = false;
    bool             wave_ops     = false;
    uint32_t         wave_min     = 0;
    uint32_t         wave_max     = 0;
    bool             uma          = false;
    bool             matrix       = false;   // exp1626: 64 x 32 x 32 F16 products to F32 in waves of 64 on the matrix units
};

struct d3d12_pipeline {
    com_ptr<ID3D12PipelineState> pso;
    std::string                  name;
};

struct d3d12_device_ctx {
    std::string name;   // "D3D120"
    std::string desc;   // adapter description
    uint32_t    vendor_id     = 0;
    size_t      dedicated_mem = 0;
    size_t      shared_mem    = 0;
    size_t      max_alloc     = D3D12_DEFAULT_MAX_ALLOC;
    d3d12_caps  caps;

    com_ptr<IDXGIAdapter1>            adapter;
    com_ptr<ID3D12Device>             device;
    com_ptr<ID3D12CommandQueue>       queue;
    com_ptr<ID3D12CommandAllocator>   allocator;
    com_ptr<ID3D12GraphicsCommandList> cmd_list;
    com_ptr<ID3D12Fence>              fence;
    uint64_t                          fence_value = 0;
    // a mid-graph flush swaps the current list with the oldest spare instead of waiting for the GPU
    com_ptr<ID3D12CommandAllocator>    spare_alloc[D3D12_SPARE_LISTS];
    com_ptr<ID3D12GraphicsCommandList> spare_list[D3D12_SPARE_LISTS];
    uint64_t                          spare_fence[D3D12_SPARE_LISTS] = {};
    uint32_t                          spare_next  = 0;
    // memory ranges touched since the last UAV barrier, so independent dispatches can skip it
    struct mem_range { const char * lo; const char * hi; bool write; };
    std::vector<mem_range>            touched;
    bool                              barrier_pending = true;
    bool                              barrier_owed    = false;   // a group needed a barrier no dispatch recorded yet
    bool                              untracked       = false;   // the last group had nodes past the range list
    size_t                            group_first     = 0;       // index in touched of the current group's ranges
    bool                              all_barriers    = false;   // GGML_D3D12_ALL_BARRIERS: one per dispatch
    bool                              sync_flush  = false;   // GGML_D3D12_SYNC_FLUSH: every flush waits
    HANDLE                            fence_event = nullptr;
    com_ptr<ID3D12RootSignature>      root_sig;
    // exp163/exp167, on for Intel only (RX: tg -16%, FA crash): UAVs through a descriptor table instead of root UAV
    // addresses, params as root constants instead of a root CBV. One block of D3D12_MAX_ROOT_UAVS descriptors per
    // parameter slot (same lifetime). va_map finds the resource behind a bound address. GGML_D3D12_UAV_TABLE=0/1
    // overrides the vendor choice.
    bool                              uav_table = false;
    com_ptr<ID3D12DescriptorHeap>     uav_heap;
    UINT                              uav_inc = 0;
    std::map<uint64_t, std::pair<ID3D12Resource *, uint64_t>> va_map;   // base va -> (resource, size)

    // staging for set/get tensor
    com_ptr<ID3D12Resource> upload_buf;
    void *                  upload_ptr = nullptr;
    // exp408: small set_tensor calls (graph inputs) are queued on their own list and executed without a CPU wait
    com_ptr<ID3D12Resource>            small_buf;                 // UPLOAD heap ring, persistently mapped
    uint8_t *                          small_ptr   = nullptr;
    size_t                             small_off   = 0;
    com_ptr<ID3D12CommandAllocator>    small_alloc;
    com_ptr<ID3D12GraphicsCommandList> small_list;
    bool                               small_open  = false;       // small_list is recording
    uint64_t                           small_fence = 0;           // fence value after the last executed small list
    // exp411: tail readback (copy of the last graph node, executed behind the graph list, read by the next get_tensor)
    com_ptr<ID3D12CommandAllocator>    tail_alloc;
    com_ptr<ID3D12GraphicsCommandList> tail_list;
    ID3D12Resource *                   tail_res    = nullptr;     // set by graph_compute for this submit only
    size_t                             tail_off    = 0;
    size_t                             tail_size   = 0;
    ID3D12Resource *                   want_res    = nullptr;     // learned: what the last get_tensor asked for
    size_t                             want_off    = 0;
    size_t                             want_size   = 0;
    ID3D12Resource *                   spec_res    = nullptr;     // what readback_buf holds right now
    size_t                             spec_off    = 0;
    size_t                             spec_size   = 0;
    bool                               spec_valid  = false;
    bool                               tail_ready  = false;       // tail_reads is set for this submit
    // exp1628: with several backends (experts on the CPU) the host reads other places after every graph. graph_reads: what it read after
    // the graph with this key; readback_buf holds copies of these places from the end of the graph to the next write
    struct host_read {
        ID3D12Resource * res;
        size_t           off, size, dst;   // dst = place in readback_buf
        bool             used;
    };
    std::unordered_map<uint64_t, std::vector<host_read>> graph_reads;
    std::vector<host_read>             tail_reads;                // copies in readback_buf, valid while spec_valid
    uint64_t                           graph_key   = 0;           // the last computed graph, 0 = none
    uint64_t                           n_tail      = 0;           // tail copies made
    uint64_t                           n_tail_hit  = 0;           // get_tensor calls served from one
    com_ptr<ID3D12Resource> readback_buf;

    // flash attention block results, grown on demand
    com_ptr<ID3D12Resource> fa_tmp;
    size_t                  fa_tmp_size = 0;
    uint64_t                fa_work     = D3D12_FLASH_ATTN_WORK;   // adapted to the measured submit time

    // parameter arena (root CBV slots)
    com_ptr<ID3D12Resource>   param_buf;
    uint8_t *                 param_ptr = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS param_va  = 0;
    uint32_t                  param_next_slot = 0;
    uint32_t                  submit_batch    = D3D12_DEFAULT_SUBMIT_BATCH;
    uint32_t                  dispatches_in_list = 0;

    // shader compiler
    HMODULE                 dxc_module = nullptr;
    com_ptr<IDxcCompiler3>  compiler;
    com_ptr<IDxcUtils>      utils;
    std::unordered_map<std::string, d3d12_pipeline> pipelines;

    // parallel compilation: a collect pass over a new graph queues the missing pipelines, worker threads build them
    struct pipeline_job {
        std::string              key;
        const char *             source;
        std::vector<std::string> defines;
        D3D_SHADER_MODEL         min_sm;
    };
    bool                      collecting       = false;
    std::vector<pipeline_job> pipeline_jobs;
    std::mutex                pipelines_mutex;   // guards pipelines and the compile counters while workers run
    int                       last_graph_nodes = -1;

    bool recording = false;

    // counters printed at backend free when GGML_D3D12_STATS is set
    bool     stats            = false;
    uint64_t n_barriers       = 0;   // UAV barriers actually recorded
    uint64_t n_graphs         = 0;
    uint64_t n_nodes          = 0;
    uint64_t n_dispatches     = 0;
    uint64_t n_submits        = 0;
    uint64_t n_set_tensor     = 0;
    uint64_t n_get_tensor     = 0;
    uint64_t bytes_set        = 0;
    uint64_t bytes_get        = 0;
    double   t_wait_us        = 0;   // time inside fence waits
    double   t_submit_us      = 0;   // time inside Close + ExecuteCommandLists + Signal
    double   t_compile_us     = 0;   // time inside shader compilation (part of encode)
    uint64_t n_compiles       = 0;
    bool     no_barrier       = false; // GGML_D3D12_NO_BARRIER: measurement only, results are wrong
    // GGML_D3D12_DRED: device removed extended data. The breadcrumbs only say how many operations of
    // the failing list completed, so the names of the dispatches in the list are recorded alongside
    // them to turn that count into a shader name. Off by default: breadcrumbs cost per dispatch.
    bool                     dred = false;
    std::vector<std::string> dispatch_names;
    // exp1574: GATED_DELTA_NET nodes of this graph that take their inputs before the small steps, and the nodes left out for it
    struct gdn_raw { ggml_tensor * q; ggml_tensor * k; ggml_tensor * alpha; ggml_tensor * a; ggml_tensor * b; float eps_q, post_q, eps_k, post_k; ggml_tensor * dt; };
    // exp1595: SSM_CONV nodes that take the state and the new word before the CONCAT and write the new state themselves
    struct conv_raw { ggml_tensor * state; ggml_tensor * x; ggml_tensor * cpy; bool in_place; };
    std::unordered_map<const ggml_tensor *, conv_raw> conv_plan;
    std::unordered_map<const ggml_tensor *, gdn_raw> gdn_plan;
    std::unordered_map<const ggml_tensor *, bool>    gdn_skip;
    bool     no_fuse          = false; // GGML_D3D12_NO_FUSE: encode every node on its own, for bisecting
    uint32_t mm_tpr_max       = D3D12_WG_SIZE; // GGML_D3D12_MM_TPR: cap on matvec threads per row (1 = no reduction tree)
    uint32_t mm_tpr_iq        = 0;             // exp867: lower cap for IQ types (0 = mm_tpr_max)
    uint32_t tiled_min_cols   = GGML_D3D12_TILED_DEFAULT; // GGML_D3D12_TILED: columns from which the tiled kernels are used (0 = never)
    uint32_t tiled_mmid_min_cols = GGML_D3D12_TILED_MMID_DEFAULT; // GGML_D3D12_TILED_MMID: same for MUL_MAT_ID (exp361)
    bool     mv_multi         = GGML_D3D12_MV_MULTI_DEFAULT != 0; // GGML_D3D12_MV_MULTI (exp361)
    uint32_t tiled_type_cols[GGML_TYPE_COUNT] = {}; // exp368: dense tiled gate per weight type (device x type table in the device init); 0 = tiled_min_cols
    com_ptr<ID3D12Resource> mmid_scratch;          // expert lists for the tiled mul_mat_id, see mul_mat_id_prep.hlsl
    size_t                  mmid_scratch_size = 0;
    com_ptr<ID3D12Resource> tickets;               // exp1577: one counter per running product with a norm behind it, always back to 0
    uint32_t                next_ticket = 0;
    com_ptr<ID3D12Resource> head_scratch;          // lists of mul_mat_head.hlsl
    com_ptr<ID3D12Resource> topk_scratch;          // full sorted index rows of a long TOP_K, see ggml_d3d12_argsort
    size_t                  topk_scratch_size = 0;
    std::string disable_ops;           // GGML_D3D12_DISABLE_OPS: comma separated op names sent to the CPU
    std::mutex  rejected_mutex;
    std::map<std::string, uint64_t> rejected;   // with stats: "op src types -> type" refused by supports_op
    uint64_t n_flush_arena    = 0;   // mid-graph submits because the param arena was full
    uint64_t n_flush_batch    = 0;   // mid-graph submits because submit_batch was reached
    double   t_graph_us       = 0;   // time inside graph_compute
    double   t_graph_submit_us = 0;  // the part of t_submit_us spent inside graph_compute
    double   t_graph_wait_us   = 0;  // the part of t_wait_us spent inside graph_compute
    double   t_set_us         = 0;
    double   t_get_us         = 0;

    // GPU timestamp profiling per dispatch when GGML_D3D12_PROFILE is set
    bool                        profile = false;
    com_ptr<ID3D12QueryHeap>    query_heap;
    com_ptr<ID3D12Resource>     query_readback;
    uint64_t                    timestamp_freq = 0;
    uint32_t                    query_count    = 0;   // dispatches with queries in the open list
    std::vector<std::string>    query_names;
    std::map<std::string, std::pair<double, uint64_t>> prof;   // name -> (gpu us, count)

    std::recursive_mutex mutex;

    ggml_backend_buffer_type buft = {};

    ~d3d12_device_ctx() {
        if (fence_event) {
            CloseHandle(fence_event);
        }
    }
};

struct ggml_backend_d3d12_buffer_context {
    std::shared_ptr<d3d12_device_ctx> dev;
    com_ptr<ID3D12Resource>           res;
    D3D12_GPU_VIRTUAL_ADDRESS         va = 0;
    size_t                            size = 0;
};

struct ggml_backend_d3d12_context {
    std::shared_ptr<d3d12_device_ctx> dev;
    std::string                       name;
};

// the registry owns the device contexts; buffers and backends hold shared references
static std::shared_ptr<d3d12_device_ctx> ggml_d3d12_shared_dev(d3d12_device_ctx * dev);
static void ggml_d3d12_atexit();

/* Device helpers */

static com_ptr<ID3D12Resource> ggml_d3d12_create_buffer(d3d12_device_ctx & dev,
                                                        size_t             size,
                                                        D3D12_HEAP_TYPE    heap_type,
                                                        const wchar_t *    name) {
    D3D12_HEAP_PROPERTIES heap = {};
    heap.Type                  = heap_type;
    heap.CPUPageProperty       = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    heap.MemoryPoolPreference  = D3D12_MEMORY_POOL_UNKNOWN;
    heap.CreationNodeMask      = 1;
    heap.VisibleNodeMask       = 1;

    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension           = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Alignment           = 0;
    desc.Width               = size;
    desc.Height              = 1;
    desc.DepthOrArraySize    = 1;
    desc.MipLevels           = 1;
    desc.Format              = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count    = 1;
    desc.SampleDesc.Quality  = 0;
    desc.Layout              = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags               = heap_type == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                                                                    : D3D12_RESOURCE_FLAG_NONE;

    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    if (heap_type == D3D12_HEAP_TYPE_UPLOAD) {
        state = D3D12_RESOURCE_STATE_GENERIC_READ;
    } else if (heap_type == D3D12_HEAP_TYPE_READBACK) {
        state = D3D12_RESOURCE_STATE_COPY_DEST;
    }

    com_ptr<ID3D12Resource> res;
    HRESULT hr = dev.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                                     IID_PPV_ARGS(res.put()));
    if (FAILED(hr)) {
        GGML_LOG_ERROR("ggml_d3d12: failed to allocate %zu bytes (heap type %d), HRESULT 0x%08lx\n", size,
                       (int) heap_type, (unsigned long) hr);
        return {};
    }
    if (name) {
        res->SetName(name);
    }
    if (dev.uav_table && heap_type == D3D12_HEAP_TYPE_DEFAULT) {
        dev.va_map[res->GetGPUVirtualAddress()] = { res.get(), (uint64_t) size };
    }
    return res;
}

#define D3D12_SMALL_RING  (4ull << 20)    // exp408: ring for small uploads
#define D3D12_SMALL_MAX   (256u << 10)    // exp408: largest set_tensor that is queued instead of waited for

static void ggml_d3d12_wait_value(d3d12_device_ctx & dev, uint64_t v) {
    if (dev.fence->GetCompletedValue() < v) {
        ggml_d3d12_check(dev.fence->SetEventOnCompletion(v, dev.fence_event), "ID3D12Fence::SetEventOnCompletion");
        WaitForSingleObject(dev.fence_event, INFINITE);
    }
}

// exp408: execute the queued small uploads without waiting; the queue runs lists in order, so everything submitted
// afterwards sees the data
static void ggml_d3d12_small_flush(d3d12_device_ctx & dev) {
    if (!dev.small_open) {
        return;
    }
    ggml_d3d12_check(dev.small_list->Close(), "ID3D12GraphicsCommandList::Close (small)");
    ID3D12CommandList * lists[] = { dev.small_list.get() };
    dev.queue->ExecuteCommandLists(1, lists);
    dev.small_fence = ++dev.fence_value;
    ggml_d3d12_check(dev.queue->Signal(dev.fence.get(), dev.small_fence), "ID3D12CommandQueue::Signal (small)");
    dev.small_open = false;
}

// begin recording on the (single) command list; the previous submission has always completed
static void ggml_d3d12_begin(d3d12_device_ctx & dev, bool compute) {
    GGML_ASSERT(!dev.recording);
    ggml_d3d12_small_flush(dev);
    ggml_d3d12_check(dev.allocator->Reset(), "ID3D12CommandAllocator::Reset");
    ggml_d3d12_check(dev.cmd_list->Reset(dev.allocator.get(), nullptr), "ID3D12GraphicsCommandList::Reset");
    if (compute) {
        if (dev.uav_table) {
            ID3D12DescriptorHeap * heaps[] = { dev.uav_heap.get() };
            dev.cmd_list->SetDescriptorHeaps(1, heaps);
        }
        dev.cmd_list->SetComputeRootSignature(dev.root_sig.get());
    }
    dev.dispatch_names.clear();
    // a list begun mid-graph (batch flush, flash attention chunks, scratch resize) must still see the ranges of the
    // group being encoded, or the next reader of its output skips its barrier; the older ones are covered by the
    // barrier the new list starts with
    dev.touched.erase(dev.touched.begin(), dev.touched.begin() + std::min(dev.group_first, dev.touched.size()));
    dev.group_first = 0;
    dev.barrier_pending = !dev.no_barrier;
    dev.barrier_owed    = false;
    dev.recording = true;
}

// GGML_D3D12_DRED: print what the driver recorded about the removal. The breadcrumbs of the list
// that did not finish give the number of completed operations; counting the dispatches among them
// names the one that was in flight. A page fault address means the shader read out of bounds.
static void ggml_d3d12_report_dred(d3d12_device_ctx & dev) {
    com_ptr<ID3D12DeviceRemovedExtendedData1> dred;
    if (FAILED(dev.device->QueryInterface(IID_PPV_ARGS(dred.put())))) {
        GGML_LOG_ERROR("ggml_d3d12: DRED unavailable on this device\n");
        return;
    }
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 bc = {};
    if (SUCCEEDED(dred->GetAutoBreadcrumbsOutput1(&bc))) {
        for (const D3D12_AUTO_BREADCRUMB_NODE1 * n = bc.pHeadAutoBreadcrumbNode; n; n = n->pNext) {
            const uint32_t done = n->pLastBreadcrumbValue ? *n->pLastBreadcrumbValue : 0;
            if (done == n->BreadcrumbCount) {
                continue;   // this list ran to the end, it is not the one that failed
            }
            const std::string list_name = n->pCommandListDebugNameW ? ggml_d3d12_wide_to_utf8(n->pCommandListDebugNameW)
                                                                    : std::string("?");
            GGML_LOG_ERROR("ggml_d3d12: DRED list '%s': %u of %u operations completed\n", list_name.c_str(),
                           (unsigned) done, (unsigned) n->BreadcrumbCount);
            uint32_t ndisp = 0;
            for (uint32_t i = 0; i < done; i++) {
                if (n->pCommandHistory[i] == D3D12_AUTO_BREADCRUMB_OP_DISPATCH) {
                    ndisp++;
                }
            }
            if (ndisp < dev.dispatch_names.size()) {
                GGML_LOG_ERROR("ggml_d3d12: DRED failed in dispatch %u: %s\n", (unsigned) ndisp,
                               dev.dispatch_names[ndisp].c_str());
                if (ndisp > 0) {
                    GGML_LOG_ERROR("ggml_d3d12: DRED previous dispatch: %s\n", dev.dispatch_names[ndisp - 1].c_str());
                }
            } else {
                GGML_LOG_ERROR("ggml_d3d12: DRED %u dispatches completed of %zu recorded\n", (unsigned) ndisp,
                               dev.dispatch_names.size());
            }
        }
    }
    D3D12_DRED_PAGE_FAULT_OUTPUT pf = {};
    if (SUCCEEDED(dred->GetPageFaultAllocationOutput(&pf)) && pf.PageFaultVA != 0) {
        GGML_LOG_ERROR("ggml_d3d12: DRED page fault at GPU VA 0x%llx\n", (unsigned long long) pf.PageFaultVA);
        for (const D3D12_DRED_ALLOCATION_NODE * a = pf.pHeadExistingAllocationNode; a; a = a->pNext) {
            GGML_LOG_ERROR("ggml_d3d12: DRED   live allocation '%s' type %d\n",
                           a->ObjectNameA ? a->ObjectNameA : "?", (int) a->AllocationType);
        }
        for (const D3D12_DRED_ALLOCATION_NODE * a = pf.pHeadRecentFreedAllocationNode; a; a = a->pNext) {
            GGML_LOG_ERROR("ggml_d3d12: DRED   freed allocation '%s' type %d\n",
                           a->ObjectNameA ? a->ObjectNameA : "?", (int) a->AllocationType);
        }
    }
}

// Moore Threads GPUs run a little faster on a compute-only queue (MTT S80: tg +1.2 %, exp1533). GGML_D3D12_COMPUTE_QUEUE=0 / 1 = off / on for every GPU
static D3D12_COMMAND_LIST_TYPE ggml_d3d12_list_type(const d3d12_device_ctx & dev) {
    static const char * e = getenv("GGML_D3D12_COMPUTE_QUEUE");
    return (e ? atoi(e) != 0 : dev.vendor_id == 0x1ED5) ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT;
}

// exp411: execute the tail copy of the graph's last node right behind the graph list; returns the fence value to wait for
static uint64_t ggml_d3d12_tail_copy(d3d12_device_ctx & dev) {
    if (!dev.readback_buf) {
        dev.readback_buf = ggml_d3d12_create_buffer(dev, D3D12_STAGING_SIZE, D3D12_HEAP_TYPE_READBACK, L"ggml_d3d12_readback");
        GGML_ASSERT(dev.readback_buf);
    }
    if (!dev.tail_list) {
        ggml_d3d12_check(dev.device->CreateCommandAllocator(ggml_d3d12_list_type(dev), IID_PPV_ARGS(dev.tail_alloc.put())),
                         "CreateCommandAllocator (tail)");
        ggml_d3d12_check(dev.device->CreateCommandList(0, ggml_d3d12_list_type(dev), dev.tail_alloc.get(), nullptr,
                                                       IID_PPV_ARGS(dev.tail_list.put())), "CreateCommandList (tail)");
    } else {
        // the previous tail list finished: every submit_and_wait waits for the value of its own tail list
        ggml_d3d12_check(dev.tail_alloc->Reset(), "ID3D12CommandAllocator::Reset (tail)");
        ggml_d3d12_check(dev.tail_list->Reset(dev.tail_alloc.get(), nullptr), "ID3D12GraphicsCommandList::Reset (tail)");
    }
    if (dev.tail_res != nullptr) {
        dev.tail_list->CopyBufferRegion(dev.readback_buf.get(), 0, dev.tail_res, dev.tail_off, dev.tail_size);
    }
    for (const auto & r : dev.tail_reads) {
        dev.tail_list->CopyBufferRegion(dev.readback_buf.get(), r.dst, r.res, r.off, r.size);
    }
    ggml_d3d12_check(dev.tail_list->Close(), "ID3D12GraphicsCommandList::Close (tail)");
    ID3D12CommandList * lists[] = { dev.tail_list.get() };
    dev.queue->ExecuteCommandLists(1, lists);
    const uint64_t v = ++dev.fence_value;
    ggml_d3d12_check(dev.queue->Signal(dev.fence.get(), v), "ID3D12CommandQueue::Signal (tail)");
    dev.spec_res   = dev.tail_res;
    dev.spec_off   = dev.tail_off;
    dev.spec_size  = dev.tail_size;
    dev.spec_valid = true;
    dev.tail_res   = nullptr;
    dev.tail_ready = false;
    dev.n_tail++;
    return v;
}

static void ggml_d3d12_submit_and_wait(d3d12_device_ctx & dev) {
    GGML_ASSERT(dev.recording);
    if (dev.query_count > 0) {
        dev.cmd_list->ResolveQueryData(dev.query_heap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2 * dev.query_count,
                                       dev.query_readback.get(), 0);
    }
    const double ts = ggml_d3d12_time_us();
    ggml_d3d12_check(dev.cmd_list->Close(), "ID3D12GraphicsCommandList::Close");
    ID3D12CommandList * lists[] = { dev.cmd_list.get() };
    dev.queue->ExecuteCommandLists(1, lists);
    uint64_t v = ++dev.fence_value;
    ggml_d3d12_check(dev.queue->Signal(dev.fence.get(), v), "ID3D12CommandQueue::Signal");
    if (dev.tail_res != nullptr || dev.tail_ready) {
        v = ggml_d3d12_tail_copy(dev);   // exp411: the one wait below covers the graph list and its tail copy
    }
    const double t0 = ggml_d3d12_time_us();
    dev.t_submit_us += t0 - ts;
    if (dev.fence->GetCompletedValue() < v) {
        ggml_d3d12_check(dev.fence->SetEventOnCompletion(v, dev.fence_event), "ID3D12Fence::SetEventOnCompletion");
        WaitForSingleObject(dev.fence_event, INFINITE);
    }
    dev.t_wait_us += ggml_d3d12_time_us() - t0;
    dev.n_submits++;
    dev.recording           = false;
    dev.param_next_slot     = 0;
    dev.dispatches_in_list  = 0;

    if (dev.query_count > 0) {
        void *      ptr   = nullptr;
        D3D12_RANGE range = { 0, 2 * dev.query_count * sizeof(uint64_t) };
        if (SUCCEEDED(dev.query_readback->Map(0, &range, &ptr))) {
            const uint64_t * ts = (const uint64_t *) ptr;
            for (uint32_t i = 0; i < dev.query_count; i++) {
                const double us = (double) (ts[2 * i + 1] - ts[2 * i]) * 1e6 / (double) dev.timestamp_freq;
                auto & e = dev.prof[dev.query_names[i]];
                e.first += us;
                e.second++;
            }
            D3D12_RANGE no_write = { 0, 0 };
            dev.query_readback->Unmap(0, &no_write);
        }
        dev.query_count = 0;
        dev.query_names.clear();
    }

    HRESULT removed = dev.device->GetDeviceRemovedReason();
    if (FAILED(removed)) {
        GGML_LOG_ERROR("ggml_d3d12: device removed, reason 0x%08lx\n", (unsigned long) removed);
        if (dev.dred) {
            ggml_d3d12_report_dred(dev);
        } else {
            GGML_LOG_ERROR("ggml_d3d12: set GGML_D3D12_DRED=1 to name the dispatch that failed\n");
        }
        // abort() does not flush stdio, and stderr is fully buffered when it is a pipe, so without this
        // everything printed above is lost and only the abort message survives
        fflush(stderr);
        GGML_ABORT("ggml_d3d12: device removed");
    }
}

// mid-graph flush without waiting: submit, then continue on the oldest spare list once the GPU is done with it.
// The parameter arena is not rewound, so slots of lists still in flight are never overwritten.
static void ggml_d3d12_submit_async(d3d12_device_ctx & dev) {
    GGML_ASSERT(dev.recording && dev.query_count == 0);
    const double ts = ggml_d3d12_time_us();
    ggml_d3d12_check(dev.cmd_list->Close(), "ID3D12GraphicsCommandList::Close");
    ID3D12CommandList * lists[] = { dev.cmd_list.get() };
    dev.queue->ExecuteCommandLists(1, lists);
    const uint64_t v = ++dev.fence_value;
    ggml_d3d12_check(dev.queue->Signal(dev.fence.get(), v), "ID3D12CommandQueue::Signal");
    const double t0 = ggml_d3d12_time_us();
    dev.t_submit_us += t0 - ts;

    const uint32_t k = dev.spare_next;
    dev.spare_next   = (k + 1) % D3D12_SPARE_LISTS;
    std::swap(dev.allocator, dev.spare_alloc[k]);
    std::swap(dev.cmd_list, dev.spare_list[k]);
    const uint64_t prev = dev.spare_fence[k];
    dev.spare_fence[k]  = v;
    if (dev.fence->GetCompletedValue() < prev) {
        ggml_d3d12_check(dev.fence->SetEventOnCompletion(prev, dev.fence_event), "ID3D12Fence::SetEventOnCompletion");
        WaitForSingleObject(dev.fence_event, INFINITE);
    }
    dev.t_wait_us += ggml_d3d12_time_us() - t0;
    dev.n_submits++;
    dev.recording          = false;
    dev.dispatches_in_list = 0;
}

/* Speed switches: default on Moore Threads cards and, where a second list has the name, on Intel (0 = off, other cards always 0);
   GGML_D3D12_<NAME> in the environment wins. BT_SHAPE and BT_KLOOP 2 = only for the weight types of ggml_d3d12_wide_tile_type */

#define GGML_D3D12_MTT_FUSE_BIAS        1
#define GGML_D3D12_MTT_FUSE_LN          1
#define GGML_D3D12_MTT_FUSE_GLU         1
#define GGML_D3D12_MTT_FUSE_PRENORM     0
#define GGML_D3D12_MTT_FUSE_POSTACT     0
#define GGML_D3D12_MTT_FUSE_ROPE        1
#define GGML_D3D12_MTT_FUSE_ACT         1
#define GGML_D3D12_MTT_FUSE_NORM        0
#define GGML_D3D12_MTT_FUSE_GDN         2
#define GGML_D3D12_MTT_FUSE_CONV        1
#define GGML_D3D12_MTT_FA_ONE           1
#define GGML_D3D12_MTT_HOIST            1
#define GGML_D3D12_MTT_MV_SPLIT_NC      3
#define GGML_D3D12_MTT_MV_SPLIT_NOSH    0
#define GGML_D3D12_MTT_MV_SPLIT_OR      1
#define GGML_D3D12_MTT_MMID_FAST        1
#define GGML_D3D12_MTT_IQ_NOSH          1
#define GGML_D3D12_MTT_BT_SHAPE         2
#define GGML_D3D12_MTT_BT_KLOOP         2
#define GGML_D3D12_MTT_BT_REUSE         1
#define GGML_D3D12_MTT_BT_MT_SHAPE      0
#define GGML_D3D12_MTT_BT_FP16          1
#define GGML_D3D12_MTT_BT_F32           0
#define GGML_D3D12_MTT_BT_Q5K           1
#define GGML_D3D12_MTT_BT_Q3K           1
#define GGML_D3D12_DP4A_BT_Q3K          0   // exp1618: AMD, not tested on such a GPU yet; Intel always 1
#define GGML_D3D12_MTT_MV_SPLIT_Q8      1
#define GGML_D3D12_MTT_TAIL_ALL         1

#define GGML_D3D12_INTEL_FUSE_BIAS      1
#define GGML_D3D12_INTEL_FUSE_LN        1
#define GGML_D3D12_INTEL_FUSE_GLU       1
#define GGML_D3D12_INTEL_FUSE_ROPE      1
#define GGML_D3D12_INTEL_FA_ONE         1
#define GGML_D3D12_INTEL_BT_FP16        1
#define GGML_D3D12_INTEL_TAIL_ALL       1
#define GGML_D3D12_INTEL_MMID_FAST      1   // exp1676: Iris Xe granite-3.0-1b-a400m Q4_K_M tg64 20.7 -> 46.6 t/s

static int ggml_d3d12_switch(const d3d12_device_ctx & dev, const char * env, int mtt, int intel = 0) {
    return env ? atoi(env) : dev.vendor_id == 0x1ED5 ? mtt : dev.vendor_id == 0x8086 ? intel : 0;
}
// exp1655, exp1657: MTT S80, weight types that read prompts faster with the 128 x 64 tile
static bool ggml_d3d12_wide_tile_type(ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ2_XXS;
}
static bool ggml_d3d12_split_type(d3d12_device_ctx & dev, ggml_type t);
// exp1735: the split matrix-vector kernel joins the extra bits of Q5_K / Q6_K to the 4-bit part, four weights at a time, before the sums; GGML_D3D12_MV_SPLIT_OR=0 turns it off
static bool ggml_d3d12_split_or(const d3d12_device_ctx & dev, ggml_type t) {
    static const char * env = getenv("GGML_D3D12_MV_SPLIT_OR");
    return (t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K) && ggml_d3d12_switch(dev, env, GGML_D3D12_MTT_MV_SPLIT_OR) != 0;
}

/* Shader compilation */

static const char * ggml_d3d12_profile(D3D_SHADER_MODEL sm) {
    switch (sm) {
        case D3D_SHADER_MODEL_6_0: return "cs_6_0";
        case D3D_SHADER_MODEL_6_1: return "cs_6_1";
        case D3D_SHADER_MODEL_6_2: return "cs_6_2";
        case D3D_SHADER_MODEL_6_3: return "cs_6_3";
        case D3D_SHADER_MODEL_6_4: return "cs_6_4";
        case D3D_SHADER_MODEL_6_5: return "cs_6_5";
        case D3D_SHADER_MODEL_6_6: return "cs_6_6";
        default:                   return "cs_6_7";
    }
}

// compiled DXIL is cached in d3d12-shader-cache next to ggml-d3d12.dll; GGML_D3D12_NO_SHADER_CACHE disables it.
// Unwritable folders just skip the cache.
static uint64_t ggml_d3d12_fnv(uint64_t h, const void * data, size_t size) {
    const unsigned char * b = (const unsigned char *) data;
    for (size_t i = 0; i < size; i++) {
        h = (h ^ b[i]) * 0x100000001b3ULL;
    }
    return h;
}

static std::wstring ggml_d3d12_hash_file(const std::wstring & dir, uint64_t h) {
    std::wstring name = L"\\0000000000000000.dxil";
    for (int i = 16; i > 0; i--, h >>= 4) {
        name[i] = L"0123456789abcdef"[h & 0xf];
    }
    return dir + name;
}

static std::wstring ggml_d3d12_shader_cache_dir() {
    HMODULE module = nullptr;
    wchar_t path[MAX_PATH];
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR) &ggml_d3d12_shader_cache_dir, &module) ||
        GetModuleFileNameW(module, path, MAX_PATH) - 1 >= MAX_PATH - 1) {   // 0 = error, MAX_PATH = truncated
        return L"";
    }
    std::wstring dir = path;
    dir = dir.substr(0, dir.find_last_of(L"\\/") + 1) + L"d3d12-shader-cache";
    CreateDirectoryW(dir.c_str(), nullptr);
    return dir;
}

static std::vector<uint8_t> ggml_d3d12_read_file(const std::wstring & file) {
    std::vector<uint8_t> data;
    FILE * f = file.empty() ? nullptr : _wfopen(file.c_str(), L"rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        long size = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (size > 0) {
            data.resize((size_t) size);
            if (fread(data.data(), 1, data.size(), f) != data.size()) {
                data.clear();
            }
        }
        fclose(f);
    }
    // a DXIL container starts with DXBC
    if (data.size() < 32 || memcmp(data.data(), "DXBC", 4) != 0) {
        data.clear();
    }
    return data;
}

// write to a per-process temp name and rename, so concurrent processes never see a partial file
static void ggml_d3d12_write_file(const std::wstring & file, const void * data, size_t size) {
    if (file.empty()) {
        return;
    }
    const std::wstring tmp = file + L"." + std::to_wstring(GetCurrentProcessId()) + L".tmp";
    FILE * f = _wfopen(tmp.c_str(), L"wb");
    if (!f) {
        return;
    }
    const bool ok = fwrite(data, 1, size, f) == size;
    fclose(f);
    if (!ok || !MoveFileExW(tmp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileW(tmp.c_str());
    }
}

// The file name is a hash of the PREPROCESSED source and the compiler arguments except the -D ones (their effect is in
// the preprocessed text); "#line" lines, blank lines and leading/trailing blanks are dropped. An edit to a comment or to
// the #if block of other variants then recompiles only the variants whose code really changed. A file under the older
// raw-source name was compiled from this exact source, so it is copied to the new name on first use: older caches stay
// valid. Each old -> new pair is kept in keys-dxc2.txt in the cache folder, so a variant is preprocessed only once.
// Do not add a global salt: a full recompile is slow on weak CPUs.
static std::string ggml_d3d12_preprocess(IDxcCompiler3 * compiler, const char * source, const std::vector<std::wstring> & args) {
    std::vector<LPCWSTR> argv;
    for (const auto & a : args) {
        argv.push_back(a.c_str());
    }
    argv.push_back(L"-P");
    DxcBuffer src = {};
    src.Ptr       = source;
    src.Size      = strlen(source);
    src.Encoding  = DXC_CP_UTF8;
    com_ptr<IDxcResult>   result;
    com_ptr<IDxcBlobUtf8> text;
    HRESULT status = E_FAIL;
    if (FAILED(compiler->Compile(&src, argv.data(), (UINT32) argv.size(), nullptr, IID_PPV_ARGS(result.put()))) ||
        FAILED(result->GetStatus(&status)) || FAILED(status) ||
        FAILED(result->GetOutput(DXC_OUT_HLSL, IID_PPV_ARGS(text.put()), nullptr)) || !text) {
        return "";
    }
    return std::string(text->GetStringPointer(), text->GetStringLength());
}

// the new-name file, filled from the old-name one if needed; the old one if the folder cannot be written
static std::wstring ggml_d3d12_cache_pick(const std::wstring & file, const std::wstring & old_file) {
    if (GetFileAttributesW(file.c_str()) == INVALID_FILE_ATTRIBUTES) {
        const std::vector<uint8_t> dxil = ggml_d3d12_read_file(old_file);
        if (!dxil.empty()) {
            ggml_d3d12_write_file(file, dxil.data(), dxil.size());
            if (GetFileAttributesW(file.c_str()) == INVALID_FILE_ATTRIBUTES) {
                return old_file;
            }
        }
    }
    return file;
}

static std::wstring ggml_d3d12_shader_cache_file(IDxcCompiler3 * compiler, const char * source,
                                                 const std::vector<std::wstring> & args) {
    static const bool disabled = getenv("GGML_D3D12_NO_SHADER_CACHE") != nullptr;
    const std::wstring dir = disabled ? L"" : ggml_d3d12_shader_cache_dir();
    if (dir.empty()) {
        return L"";
    }
    uint64_t h = ggml_d3d12_fnv(0xcbf29ce484222325ULL, source, strlen(source));
    for (const auto & a : args) {
        h = ggml_d3d12_fnv(h, a.c_str(), (a.size() + 1) * sizeof(wchar_t));
    }
    // h covers source and arguments: it keys the in-memory result and the stored pairs
    static std::mutex                        memo_mutex;
    static std::map<uint64_t, std::wstring>  memo;
    static std::map<uint64_t, uint64_t>      stored;   // keys-dxc2.txt
    static bool                              stored_read = false;
    const std::wstring keys_file = dir + L"\\keys-dxc2.txt";
    const std::wstring old_file  = ggml_d3d12_hash_file(dir, h);
    {
        std::lock_guard<std::mutex> lock(memo_mutex);
        auto it = memo.find(h);
        if (it != memo.end()) {
            return it->second;
        }
        if (!stored_read) {
            stored_read = true;
            if (FILE * f = _wfopen(keys_file.c_str(), L"rb")) {
                char line[64];
                while (fgets(line, sizeof(line), f)) {
                    // only complete "<16 hex> <16 hex>\n" lines: a line another process is appending is skipped
                    if (strlen(line) != 34 || line[16] != ' ' || line[33] != '\n' ||
                        strspn(line, "0123456789abcdef") != 16 || strspn(line + 17, "0123456789abcdef") != 16) {
                        continue;
                    }
                    stored[strtoull(line, nullptr, 16)] = strtoull(line + 17, nullptr, 16);
                }
                fclose(f);
            }
        }
        auto st = stored.find(h);
        if (st != stored.end()) {
            return memo[h] = ggml_d3d12_cache_pick(ggml_d3d12_hash_file(dir, st->second), old_file);
        }
    }
    std::wstring      file = old_file;   // preprocessing failed: keep the raw-source name
    const std::string pp   = ggml_d3d12_preprocess(compiler, source, args);
    if (!pp.empty()) {
        uint64_t k = ggml_d3d12_fnv(0xcbf29ce484222325ULL, "dxc-2", 5);
        for (const auto & a : args) {
            if (a.rfind(L"-D", 0) != 0) {
                k = ggml_d3d12_fnv(k, a.c_str(), (a.size() + 1) * sizeof(wchar_t));
            }
        }
        const char * p   = pp.data();
        const char * end = p + pp.size();
        while (p < end) {
            const char * e = (const char *) memchr(p, '\n', end - p);
            const char * next = e ? e + 1 : end;
            if (!e) {
                e = end;
            }
            while (p < e && (*p == ' ' || *p == '\t')) {
                p++;
            }
            while (e > p && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\0')) {
                e--;
            }
            if (e > p && !(e - p >= 5 && memcmp(p, "#line", 5) == 0)) {
                k = ggml_d3d12_fnv(k, p, e - p);
                k = ggml_d3d12_fnv(k, "\n", 1);
            }
            p = next;
        }
        if (FILE * f = _wfopen(keys_file.c_str(), L"ab")) {   // one short append: parallel processes do not mix lines
            fprintf(f, "%016llx %016llx\n", (unsigned long long) h, (unsigned long long) k);
            fclose(f);
        }
        file = ggml_d3d12_cache_pick(ggml_d3d12_hash_file(dir, k), old_file);
    } else {
        static std::once_flag warned;
        std::call_once(warned, [] { GGML_LOG_WARN("ggml_d3d12: shader preprocessing failed, cache keyed by the raw source\n"); });
    }
    std::lock_guard<std::mutex> lock(memo_mutex);
    return memo[h] = file;
}

// counts shaders compiled from source (cache hits are not counted) and says so at most once a second,
// so a long first run shows it is compiling rather than hung
static std::mutex g_compile_mutex;
static size_t     g_compile_done  = 0;
static size_t     g_compile_total = 0;   // cache misses queued so far, for "N of M"

static void ggml_d3d12_note_queued(size_t n) {
    std::lock_guard<std::mutex> lock(g_compile_mutex);
    g_compile_total += n;
}

static void ggml_d3d12_note_compile() {
    static std::chrono::steady_clock::time_point t_print;
    std::lock_guard<std::mutex> lock(g_compile_mutex);
    const auto now = std::chrono::steady_clock::now();
    const size_t n = ++g_compile_done;
    g_compile_total = std::max(g_compile_total, n);
    if (n == 1) {
        t_print = now;
    } else if (now - t_print >= std::chrono::seconds(1)) {
        t_print = now;
        // straight to stderr: llama-cli hides every log below error level once it has started
        fprintf(stderr, "\nggml_d3d12: compiling shaders, %zu of %zu\n", n, g_compile_total);
        fflush(stderr);
    }
}

// DXC arguments for one shader; they are also part of its cache key
static std::vector<std::wstring> ggml_d3d12_compile_args(const std::vector<std::string> & defines, D3D_SHADER_MODEL min_sm) {
    const bool use_16bit = std::find(defines.begin(), defines.end(), "USE_16BIT") != defines.end();
    D3D_SHADER_MODEL sm  = std::max(min_sm, use_16bit ? D3D_SHADER_MODEL_6_2 : D3D_SHADER_MODEL_6_0);

    std::vector<std::wstring> args = { L"-E", L"main", L"-T", ggml_d3d12_utf8_to_wide(ggml_d3d12_profile(sm)),
                                       L"-O3" };
    // a pipeline may set its own WG_SIZE in its defines
    if (std::none_of(defines.begin(), defines.end(), [](const std::string & d) { return d.rfind("WG_SIZE=", 0) == 0; })) {
        args.push_back(L"-DWG_SIZE=" + std::to_wstring(D3D12_WG_SIZE));
    }
    if (use_16bit) {
        args.push_back(L"-enable-16bit-types");
    }
#ifdef GGML_D3D12_DEBUG
    args.push_back(L"-Zi");
    args.push_back(L"-Qembed_debug");
#endif
    for (const auto & d : defines) {
        args.push_back(L"-D" + ggml_d3d12_utf8_to_wide(d));
    }
    return args;
}

// builds one pipeline from the disk cache or by compiling; thread safe when each thread passes its own compiler
static d3d12_pipeline ggml_d3d12_build_pipeline(d3d12_device_ctx &               dev,
                                               IDxcCompiler3 *                  compiler,
                                               const std::string &              key,
                                               const char *                     source,
                                               const std::vector<std::string> & defines,
                                               D3D_SHADER_MODEL                 min_sm) {
    const double t_compile0 = ggml_d3d12_time_us();

    const bool use_16bit = std::find(defines.begin(), defines.end(), "USE_16BIT") != defines.end();
    D3D_SHADER_MODEL sm  = std::max(min_sm, use_16bit ? D3D_SHADER_MODEL_6_2 : D3D_SHADER_MODEL_6_0);
    GGML_ASSERT(sm <= dev.caps.shader_model);

    const std::vector<std::wstring> args = ggml_d3d12_compile_args(defines, min_sm);
    std::vector<LPCWSTR> argv;
    for (const auto & a : args) {
        argv.push_back(a.c_str());
    }

#ifdef GGML_D3D12_FXC_FA
    // exp164: flash attention pass 1 (prompt) compiled by FXC (d3dcompiler_47.dll, cs_5_1 DXBC) instead of DXC,
    // to tell DXC codegen apart from everything else in the D3D12 path. No disk cache for these.
    if (key.rfind("flash_attn", 0) == 0 && key.find("-DDECODE") == std::string::npos && key.find("-DCOMBINE") == std::string::npos) {
        static HMODULE fxc_module = LoadLibraryW(L"d3dcompiler_47.dll");
        GGML_ASSERT(fxc_module && "d3dcompiler_47.dll not found");
        auto d3d_compile = (pD3DCompile) (void *) GetProcAddress(fxc_module, "D3DCompile");
        GGML_ASSERT(d3d_compile);
        std::vector<std::string> names, values;
        bool has_wg = false;
        for (const auto & d : defines) {
            const size_t eq = d.find('=');
            names.push_back(eq == std::string::npos ? d : d.substr(0, eq));
            values.push_back(eq == std::string::npos ? "1" : d.substr(eq + 1));
            has_wg = has_wg || names.back() == "WG_SIZE";
        }
        if (!has_wg) {
            names.push_back("WG_SIZE");
            values.push_back(std::to_string(D3D12_WG_SIZE));
        }
        std::vector<D3D_SHADER_MACRO> macros;
        for (size_t i = 0; i < names.size(); i++) {
            macros.push_back({ names[i].c_str(), values[i].c_str() });
        }
        macros.push_back({ nullptr, nullptr });
        com_ptr<ID3DBlob> code, errs;
        HRESULT hr = d3d_compile(source, strlen(source), "flash_attn", macros.data(), nullptr, "main", "cs_5_1",
                                 D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, code.put(), errs.put());
        if (FAILED(hr)) {
            GGML_LOG_ERROR("ggml_d3d12: FXC compilation failed for %s:\n%s\n", key.c_str(),
                           errs ? (const char *) errs->GetBufferPointer() : "(no output)");
            GGML_ABORT("ggml_d3d12: FXC compilation failed");
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc = {};
        pso_desc.pRootSignature                    = dev.root_sig.get();
        pso_desc.CS.pShaderBytecode                = code->GetBufferPointer();
        pso_desc.CS.BytecodeLength                 = code->GetBufferSize();
        d3d12_pipeline pipeline;
        pipeline.name = key + " fxc";
        ggml_d3d12_check(dev.device->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(pipeline.pso.put())),
                         "CreateComputePipelineState (FXC)");
        std::lock_guard<std::mutex> lock(dev.pipelines_mutex);
        dev.n_compiles++;
        dev.t_compile_us += ggml_d3d12_time_us() - t_compile0;
        return pipeline;
    }
#endif
    const std::wstring   cache_file = ggml_d3d12_shader_cache_file(compiler, source, args);
    for (int attempt = 0;; attempt++) {
        std::vector<uint8_t> dxil   = attempt == 0 ? ggml_d3d12_read_file(cache_file) : std::vector<uint8_t>();
        const bool           cached = !dxil.empty();
        if (!cached) {
            DxcBuffer src = {};
            src.Ptr       = source;
            src.Size      = strlen(source);
            src.Encoding  = DXC_CP_UTF8;

            com_ptr<IDxcResult> result;
            ggml_d3d12_check(compiler->Compile(&src, argv.data(), (UINT32) argv.size(), nullptr, IID_PPV_ARGS(result.put())),
                             "IDxcCompiler3::Compile");

            com_ptr<IDxcBlobUtf8> errors;
            result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(errors.put()), nullptr);
            HRESULT status = S_OK;
            result->GetStatus(&status);
            if (FAILED(status)) {
                GGML_LOG_ERROR("ggml_d3d12: shader compilation failed for %s:\n%s\n", key.c_str(),
                               errors && errors->GetStringLength() ? errors->GetStringPointer() : "(no output)");
                GGML_ABORT("ggml_d3d12: shader compilation failed");
            }
#ifdef GGML_D3D12_DEBUG
            if (errors && errors->GetStringLength()) {
                GGML_LOG_WARN("ggml_d3d12: shader %s warnings:\n%s\n", key.c_str(), errors->GetStringPointer());
            }
#endif

            com_ptr<IDxcBlob> object;
            ggml_d3d12_check(result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(object.put()), nullptr), "IDxcResult::GetOutput");
            const uint8_t * bytes = (const uint8_t *) object->GetBufferPointer();
            dxil.assign(bytes, bytes + object->GetBufferSize());
            ggml_d3d12_write_file(cache_file, dxil.data(), dxil.size());
            ggml_d3d12_note_compile();
        }

        D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc = {};
        pso_desc.pRootSignature                    = dev.root_sig.get();
        pso_desc.CS.pShaderBytecode                = dxil.data();
        pso_desc.CS.BytecodeLength                 = dxil.size();

        d3d12_pipeline pipeline;
        pipeline.name = key;
        HRESULT hr    = dev.device->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(pipeline.pso.put()));
        if (FAILED(hr) && cached) {
            // a stale or damaged cache entry: drop it and compile from source
            GGML_LOG_WARN("ggml_d3d12: cached shader rejected for %s, recompiling\n", key.c_str());
            DeleteFileW(cache_file.c_str());
            continue;
        }
        if (FAILED(hr)) {
            GGML_LOG_ERROR("ggml_d3d12: CreateComputePipelineState failed for %s (HRESULT 0x%08lx). "
                           "If dxil.dll is missing next to dxcompiler.dll the shader is unsigned and rejected.\n",
                           key.c_str(), (unsigned long) hr);
            GGML_ABORT("ggml_d3d12: pipeline creation failed");
        }
        D3D12_LOG_DEBUG("compiled pipeline %s\n", key.c_str());
        std::lock_guard<std::mutex> lock(dev.pipelines_mutex);
        dev.n_compiles++;
        dev.t_compile_us += ggml_d3d12_time_us() - t_compile0;
        return pipeline;
    }
}

// defines: list of "NAME" or "NAME=VALUE"
static d3d12_pipeline & ggml_d3d12_get_pipeline(d3d12_device_ctx &               dev,
                                                const char *                     shader_name,
                                                const char *                     source,
                                                const std::vector<std::string> & defines,
                                                D3D_SHADER_MODEL                 min_sm = D3D_SHADER_MODEL_6_0) {
    std::string key = shader_name;
    for (const auto & d : defines) {
        key += " -D" + d;
    }
    if (min_sm > D3D_SHADER_MODEL_6_0) {
        key += " sm" + std::to_string((int) min_sm);
    }

    auto it = dev.pipelines.find(key);
    if (it != dev.pipelines.end()) {
        return it->second;
    }
    if (dev.collecting) {
        // collect pass: queue the pipeline once; the pass records no dispatches, so a placeholder is enough
        static d3d12_pipeline placeholder;
        const bool queued = std::any_of(dev.pipeline_jobs.begin(), dev.pipeline_jobs.end(),
                                        [&](const d3d12_device_ctx::pipeline_job & j) { return j.key == key; });
        if (!queued) {
            dev.pipeline_jobs.push_back({ key, source, defines, min_sm });
        }
        return placeholder;
    }
    d3d12_pipeline pipeline = ggml_d3d12_build_pipeline(dev, dev.compiler.get(), key, source, defines, min_sm);
    return dev.pipelines.emplace(key, std::move(pipeline)).first->second;
}

// exp1626: the precompiled product kernel for the matrix units (ggml-d3d12-matrix.hpp), null if there is none or the driver refuses it
static d3d12_pipeline * ggml_d3d12_get_matrix_pipeline(d3d12_device_ctx & dev, ggml_type type, bool src1_f16) {
    if (!dev.caps.matrix) {
        return nullptr;
    }
    for (const auto & k : d3d12_matrix_kernels) {
        if (k.type != type || (k.src1_f16 != 0) != src1_f16) {
            continue;
        }
        const std::string key = std::string("mul_mat_matrix ") + ggml_type_name(type) + (src1_f16 ? " f16" : " f32");
        std::lock_guard<std::mutex> lock(dev.pipelines_mutex);
        auto it = dev.pipelines.find(key);
        if (it == dev.pipelines.end()) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {};
            desc.pRootSignature     = dev.root_sig.get();
            desc.CS.pShaderBytecode = k.code;
            desc.CS.BytecodeLength  = k.size;
            d3d12_pipeline p;
            p.name = key;
            const HRESULT hr = dev.device->CreateComputePipelineState(&desc, IID_PPV_ARGS(p.pso.put()));
            if (FAILED(hr)) {
                GGML_LOG_WARN("ggml_d3d12: %s refused by the driver (0x%08lx), matrix units off\n", key.c_str(), (unsigned long) hr);
                dev.caps.matrix = false;
                return nullptr;
            }
            it = dev.pipelines.emplace(key, std::move(p)).first;
        }
        return &it->second;
    }
    return nullptr;
}

// user-mode driver version as a.b.c.d, the number Device Manager shows
static std::string ggml_d3d12_driver_version(IDXGIAdapter1 * adapter) {
    LARGE_INTEGER v;
    if (FAILED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &v))) {
        return "unknown";
    }
    char buf[64];
    snprintf(buf, sizeof(buf), "%u.%u.%u.%u", (unsigned) HIWORD(v.HighPart), (unsigned) LOWORD(v.HighPart),
             (unsigned) HIWORD(v.LowPart), (unsigned) LOWORD(v.LowPart));
    return buf;
}

// builds the queued pipelines on worker threads, each with its own compiler instance
static void ggml_d3d12_build_pipeline_jobs(d3d12_device_ctx & dev) {
    std::vector<d3d12_device_ctx::pipeline_job> jobs;
    jobs.swap(dev.pipeline_jobs);
    if (jobs.empty()) {
        return;
    }
    size_t n_missing = 0;
    for (const auto & j : jobs) {
        const std::wstring cf = ggml_d3d12_shader_cache_file(dev.compiler.get(), j.source,
                                                             ggml_d3d12_compile_args(j.defines, j.min_sm));
        n_missing += GetFileAttributesW(cf.c_str()) == INVALID_FILE_ATTRIBUTES;
    }
    ggml_d3d12_note_queued(n_missing);
    auto           create    = (DxcCreateInstanceProc) (void *) GetProcAddress(dev.dxc_module, "DxcCreateInstance");
    const size_t   n_threads = std::min<size_t>(jobs.size(), std::max(1u, std::thread::hardware_concurrency()));
    std::atomic<size_t> next{ 0 };
    auto worker = [&]() {
        com_ptr<IDxcCompiler3> compiler;
        ggml_d3d12_check(create(CLSID_DxcCompiler, IID_PPV_ARGS(compiler.put())), "DxcCreateInstance");
        for (size_t i; (i = next++) < jobs.size();) {
            const auto &   j = jobs[i];
            d3d12_pipeline p = ggml_d3d12_build_pipeline(dev, compiler.get(), j.key, j.source, j.defines, j.min_sm);
            std::lock_guard<std::mutex> lock(dev.pipelines_mutex);
            dev.pipelines.emplace(j.key, std::move(p));
        }
    };
    std::vector<std::thread> threads;
    for (size_t t = 1; t < n_threads; t++) {
        threads.emplace_back(worker);
    }
    worker();
    for (auto & th : threads) {
        th.join();
    }
}

/* Dispatch encoding */

static inline void ggml_d3d12_workgroups_2d(uint32_t total_wg, uint32_t & wg_x, uint32_t & wg_y) {
    wg_y = std::max(1u, CEIL_DIV(total_wg, (uint32_t) D3D12_MAX_WG_PER_DIM));
    wg_x = CEIL_DIV(total_wg, wg_y);
}

static inline uint32_t ggml_d3d12_u32_from_f32(float value) {
    uint32_t u;
    memcpy(&u, &value, sizeof(u));
    return u;
}

struct d3d12_binding {
    D3D12_GPU_VIRTUAL_ADDRESS va;
    uint32_t                  elem_offset;   // misalignment in elements, passed to the kernel
};

static D3D12_GPU_VIRTUAL_ADDRESS ggml_d3d12_tensor_va(const ggml_tensor * t) {
    auto * buf_ctx = (ggml_backend_d3d12_buffer_context *) t->buffer->context;
    return buf_ctx->va;
}

// Bind at the largest 256-byte aligned offset at or before the tensor such that the distance is a
// whole number of type blocks, so the kernel can index the remainder in elements.
static d3d12_binding ggml_d3d12_bind_tensor(const ggml_tensor * t) {
    const size_t offset    = ggml_d3d12_tensor_offset(t);
    const size_t type_size = ggml_type_size(t->type);
    size_t       aligned   = offset & ~((size_t) D3D12_BINDING_ALIGNMENT - 1);
    while ((offset - aligned) % type_size != 0) {
        GGML_ASSERT(aligned >= D3D12_BINDING_ALIGNMENT);
        aligned -= D3D12_BINDING_ALIGNMENT;
    }
    d3d12_binding b;
    b.va          = ggml_d3d12_tensor_va(t) + aligned;
    b.elem_offset = (uint32_t) ((offset - aligned) / type_size);
    return b;
}

// the whole allocation a tensor lives in: a view can alias any part of its source, so the source is the range
// every buffer reports the same base address (d3d12_ptr_base): the GPU address of the buffer keeps them apart (exp1591; GGML_D3D12_OLD_RANGES=1: not)
static void * ggml_backend_d3d12_buffer_get_base(ggml_backend_buffer_t buffer);
static void ggml_d3d12_tensor_range(const ggml_tensor * t, const char *& lo, const char *& hi) {
    static const bool old = [] { const char * e = getenv("GGML_D3D12_OLD_RANGES"); return e && atoi(e) != 0; }();
    const ggml_tensor * b = t->view_src ? t->view_src : t;
    lo = (const char *) b->data;
    if (!old && b->buffer && b->buffer->iface.get_base == ggml_backend_d3d12_buffer_get_base) {
        lo += ggml_d3d12_tensor_va(b);
    }
    hi = lo + ggml_nbytes(b);
}

static bool ggml_d3d12_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * alo; const char * ahi; const char * blo; const char * bhi;
    ggml_d3d12_tensor_range(a, alo, ahi);
    ggml_d3d12_tensor_range(b, blo, bhi);
    return alo < bhi && blo < ahi;
}

// decides whether the dispatches of nodes[0..n) need a UAV barrier before them: only when they touch memory
// that a dispatch since the last barrier already used, with at least one of the two uses being a write
static void ggml_d3d12_group_barrier(d3d12_device_ctx & dev, ggml_tensor * const * nodes, int n) {
    if (dev.no_barrier) {
        dev.barrier_pending = false;
        return;
    }
    const ggml_tensor * ts[32];
    bool                wr[32];
    int                 nt = 0;
    int                 nk = 0;
    for (; nk < n && nt + 1 + GGML_MAX_SRC <= 32; nk++) {
        const int k = nk;
        ts[nt] = nodes[k];
        wr[nt] = true;
        nt++;
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (nodes[k]->src[j]) {
                ts[nt] = nodes[k]->src[j];
                wr[nt] = false;
                nt++;
            }
        }
    }
    bool need = dev.all_barriers || dev.untracked || n > 4 || dev.touched.size() + nt > 64;   // a long fused group: just take it
    // nodes that did not fit in ts are not recorded below, so the group after this one must take a barrier
    dev.untracked = nk < n;
    for (int k = 0; k < nt && !need; k++) {
        if (ts[k]->data == nullptr) {
            continue;
        }
        const char * lo;
        const char * hi;
        ggml_d3d12_tensor_range(ts[k], lo, hi);
        for (const auto & r : dev.touched) {
            if (lo < r.hi && r.lo < hi && (wr[k] || r.write)) {
                need = true;
                break;
            }
        }
    }
    // the ranges are forgotten here, so the barrier must stay pending until a dispatch records it, even when
    // this group dispatches nothing and the next group finds no conflict
    if (need) {
        dev.touched.clear();
        dev.barrier_owed = true;
    }
    dev.barrier_pending = dev.barrier_owed;
    dev.group_first     = dev.touched.size();
    for (int k = 0; k < nt; k++) {
        if (ts[k]->data != nullptr) {
            const char * lo;
            const char * hi;
            ggml_d3d12_tensor_range(ts[k], lo, hi);
            dev.touched.push_back({ lo, hi, wr[k] });
        }
    }
}

// records one dispatch on the open compute command list (params get nwg_x appended)
static void ggml_d3d12_dispatch(d3d12_device_ctx &                       dev,
                                d3d12_pipeline &                         pipeline,
                                std::vector<uint32_t>                    params,
                                const std::vector<D3D12_GPU_VIRTUAL_ADDRESS> & uavs,
                                uint32_t                                 total_wg) {
    GGML_ASSERT(dev.recording);
    GGML_ASSERT(uavs.size() <= D3D12_MAX_ROOT_UAVS);
    if (dev.collecting) {
        return;
    }

    uint32_t wg_x, wg_y;
    ggml_d3d12_workgroups_2d(total_wg, wg_x, wg_y);
    params.push_back(wg_x);
    GGML_ASSERT(params.size() * sizeof(uint32_t) <= D3D12_PARAM_SLOT_SIZE);

    if (dev.param_next_slot >= D3D12_PARAM_SLOT_COUNT || dev.dispatches_in_list >= dev.submit_batch) {
        // arena exhausted or batch full: flush what we have and start a new list
        if (dev.param_next_slot >= D3D12_PARAM_SLOT_COUNT) {
            dev.n_flush_arena++;
            ggml_d3d12_submit_and_wait(dev);
        } else {
            dev.n_flush_batch++;
            if (dev.sync_flush || dev.profile || dev.dred) {
                ggml_d3d12_submit_and_wait(dev);   // timestamps and DRED names are read per list
            } else {
                ggml_d3d12_submit_async(dev);
            }
        }
        ggml_d3d12_begin(dev, true);
    }
    dev.dispatches_in_list++;
    const uint32_t slot = dev.param_next_slot++;
    if (dev.uav_table) {
        GGML_ASSERT(params.size() <= D3D12_ROOT_CONST_COUNT);
    } else {
        memcpy(dev.param_ptr + (size_t) slot * D3D12_PARAM_SLOT_SIZE, params.data(), params.size() * sizeof(uint32_t));
    }

    if (dev.barrier_pending) {
        dev.n_barriers++;
        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.UAV.pResource          = nullptr;
        dev.cmd_list->ResourceBarrier(1, &barrier);
        dev.barrier_owed = false;
    }
    // the next dispatch of the same group reads what this one writes
    dev.barrier_pending = !dev.no_barrier;
    dev.cmd_list->SetPipelineState(pipeline.pso.get());
    if (dev.uav_table) {
        // exp165: params as root constants, so the driver can keep them in registers as D3D11 does with its constant
        // buffers (the root CBV points into an upload heap that the shader reads from memory)
        dev.cmd_list->SetComputeRoot32BitConstants(0, (UINT) params.size(), params.data(), 0);
    } else {
        dev.cmd_list->SetComputeRootConstantBufferView(0, dev.param_va + (uint64_t) slot * D3D12_PARAM_SLOT_SIZE);
    }
    if (dev.uav_table) {
        D3D12_CPU_DESCRIPTOR_HANDLE cpu = dev.uav_heap->GetCPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE gpu = dev.uav_heap->GetGPUDescriptorHandleForHeapStart();
        cpu.ptr += (SIZE_T) slot * D3D12_MAX_ROOT_UAVS * dev.uav_inc;
        gpu.ptr += (UINT64) slot * D3D12_MAX_ROOT_UAVS * dev.uav_inc;
        for (size_t i = 0; i < D3D12_MAX_ROOT_UAVS; i++) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC ud = {};
            ud.Format                      = DXGI_FORMAT_R32_TYPELESS;
            ud.ViewDimension               = D3D12_UAV_DIMENSION_BUFFER;
            ud.Buffer.Flags                = D3D12_BUFFER_UAV_FLAG_RAW;
            ID3D12Resource * res           = nullptr;
            if (i < uavs.size()) {
                auto it = dev.va_map.upper_bound(uavs[i]);
                GGML_ASSERT(it != dev.va_map.begin());
                --it;
                GGML_ASSERT(uavs[i] < it->first + it->second.second);
                res                        = it->second.first;
                ud.Buffer.FirstElement     = (uavs[i] - it->first) / 4;
                ud.Buffer.NumElements      = (UINT) std::min<uint64_t>((it->first + it->second.second - uavs[i]) / 4, 0xffffffffu);
            }
            dev.device->CreateUnorderedAccessView(res, nullptr, &ud, { cpu.ptr + i * dev.uav_inc });
        }
        dev.cmd_list->SetComputeRootDescriptorTable(1, gpu);
    } else {
        for (size_t i = 0; i < uavs.size(); i++) {
            dev.cmd_list->SetComputeRootUnorderedAccessView((UINT) (1 + i), uavs[i]);
        }
    }
    const bool timed = dev.profile && dev.query_count < D3D12_QUERY_CAPACITY / 2;
    if (timed) {
        dev.cmd_list->EndQuery(dev.query_heap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * dev.query_count);
    }
    if (dev.dred) {
        // the shader name alone does not say which tensor failed, so keep the root constants too
        std::string rec = pipeline.name + " wg=" + std::to_string(total_wg) + " params=";
        for (size_t i = 0; i < params.size(); i++) {
            rec += (i ? "," : "") + std::to_string(params[i]);
        }
        // and the bound addresses, to place a DRED page fault address inside or past one of them
        rec += " uav=";
        for (size_t i = 0; i < uavs.size(); i++) {
            char va[24];
            snprintf(va, sizeof(va), "%s0x%llx", i ? "," : "", (unsigned long long) uavs[i]);
            rec += va;
        }
        dev.dispatch_names.push_back(rec);
    }
    dev.cmd_list->Dispatch(wg_x, wg_y, 1);
    dev.n_dispatches++;

    // the end stamp goes after the barrier: before it, the stamp only measured dispatch issue
    if (timed) {
        dev.cmd_list->EndQuery(dev.query_heap.get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * dev.query_count + 1);
        dev.query_names.push_back(pipeline.name);
        dev.query_count++;
    }
}

// memset [offset, offset+size) bytes of a buffer with a replicated byte value; standalone submission
static void ggml_d3d12_buffer_memset(d3d12_device_ctx & dev, D3D12_GPU_VIRTUAL_ADDRESS va, size_t offset, size_t size, uint8_t value) {
    if (size == 0) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(dev.mutex);
    dev.spec_valid = false;   // exp411
    const uint32_t val32 = (uint32_t) value * 0x01010101u;

    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "memset", hlsl_memset,
                                                        { "BYTES_PER_THREAD=" + std::to_string(D3D12_MEMSET_BYTES_PER_THREAD) });
    ggml_d3d12_begin(dev, true);
    // chunk so that offsets inside a chunk fit in 32 bits; chunks start at 256-byte aligned addresses
    const size_t chunk_max = 1ull << 30;
    size_t done = 0;
    while (done < size) {
        const size_t   abs_off   = offset + done;
        const size_t   base      = abs_off & ~((size_t) D3D12_BINDING_ALIGNMENT - 1);
        const uint32_t rel_off   = (uint32_t) (abs_off - base);
        const uint32_t n         = (uint32_t) std::min(size - done, chunk_max);
        const uint32_t span      = rel_off + n;   // bytes covered from `base`
        const uint32_t threads   = CEIL_DIV(span, (uint32_t) D3D12_MEMSET_BYTES_PER_THREAD);
        ggml_d3d12_dispatch(dev, pipeline, { rel_off, n, val32 }, { va + base }, CEIL_DIV(threads, (uint32_t) D3D12_WG_SIZE));
        done += n;
    }
    ggml_d3d12_submit_and_wait(dev);
}

/* Op encoders */

static std::string ggml_d3d12_type_define(ggml_type type, const char * prefix) {
    std::string s = prefix;
    switch (type) {
        case GGML_TYPE_F32: s += "_F32"; break;
        case GGML_TYPE_F16: s += "_F16"; break;
        case GGML_TYPE_I32: s += "_I32"; break;
        case GGML_TYPE_BF16: s += "_BF16"; break;
        default: GGML_ABORT("ggml_d3d12: unsupported type %s", ggml_type_name(type));
    }
    return s;
}

static bool ggml_d3d12_mul_mat_vec_type(ggml_type t);
static void ggml_d3d12_get_rows_quant(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst, bool cpyq);

static uint32_t ggml_d3d12_quantize_dst_qk(ggml_type t);
static void ggml_d3d12_quantize_rows(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst);

// CPY of f32 / f16 rows into a quantised type that set_rows_q.hlsl writes: contiguous dst, same shape, whole blocks per row
static bool ggml_d3d12_cpy_quantize_type(const ggml_tensor * src, const ggml_tensor * dst) {
    const uint32_t qk = ggml_d3d12_quantize_dst_qk(dst->type);
    // f32 only, like the Vulkan backend: f16 -> q4_1 differed from the CPU at rounding ties (exp213/214)
    return qk != 0 && src->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(src, dst) && ggml_is_contiguous(dst) && src->nb[0] == ggml_type_size(src->type) &&
           src->ne[0] % qk == 0 && ggml_nbytes(dst) < (1ull << 31);
}

// CPY of a quantised (or bf16) source to f32: dequant through get_rows_q (rows in blocks) / the typed kernel
static bool ggml_d3d12_cpy_dequant_type(const ggml_tensor * src, const ggml_tensor * dst) {
    return dst->type == GGML_TYPE_F32 && ggml_is_quantized(src->type) && ggml_d3d12_mul_mat_vec_type(src->type) &&
           ggml_are_same_shape(src, dst) && dst->nb[0] == 4 && src->ne[0] % ggml_blck_size(src->type) == 0 &&
           src->nb[1] % ggml_type_size(src->type) == 0 && src->nb[2] % ggml_type_size(src->type) == 0 &&
           src->nb[3] % ggml_type_size(src->type) == 0 && ggml_nrows(dst) <= UINT32_MAX / 32;
}

// a same-type copy that the typed cpy kernel cannot express (bf16, i16, i8, quantised blocks, f16 without 16-bit ops)
static bool ggml_d3d12_cpy_raw_type(const d3d12_caps & caps, const ggml_tensor * src, const ggml_tensor * dst) {
    const ggml_type t = src->type;
    if (t != dst->type || t == GGML_TYPE_F32 || t == GGML_TYPE_I32 || (t == GGML_TYPE_F16 && caps.native_16bit)) {
        return false;
    }
    if (ggml_blck_size(t) > 1) {
        // blocks contiguous along dim 0 in both tensors
        return src->nb[0] == ggml_type_size(t) && dst->nb[0] == ggml_type_size(t);
    }
    return true;
}

static void ggml_d3d12_cpy_raw(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const size_t   ts   = ggml_type_size(src->type);
    const int64_t  blck = ggml_blck_size(src->type);
    const std::string ch = ts % 4 == 0 ? "CH4" : ts % 2 == 0 ? "CH2" : "CH1";
    const std::vector<std::string> defines = { ch, "TS=" + std::to_string(ts) };
    const std::string name = "cpy_raw_" + ch + "_" + std::to_string(ts);
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, name.c_str(), hlsl_cpy_raw, defines);

    const d3d12_binding bsrc = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bdst = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne   = (uint32_t) (ggml_nelements(dst) / blck);

    std::vector<uint32_t> params = {
        ne, bsrc.elem_offset, bdst.elem_offset,
        (uint32_t) (src->nb[0] / ts), (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (dst->nb[0] / ts), (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        (uint32_t) (src->ne[0] / blck), (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) (dst->ne[0] / blck), (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bsrc.va, bdst.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_cpy(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_d3d12_cpy_quantize_type(src, dst)) {
        ggml_d3d12_quantize_rows(dev, src, nullptr, dst);
        return;
    }
    if (ggml_d3d12_cpy_dequant_type(src, dst)) {
        ggml_d3d12_get_rows_quant(dev, src, nullptr, dst, true);
        return;
    }
    if (ggml_d3d12_cpy_raw_type(dev.caps, src, dst)) {
        ggml_d3d12_cpy_raw(dev, src, dst);
        return;
    }
    std::vector<std::string> defines = { ggml_d3d12_type_define(src->type, "SRC"), ggml_d3d12_type_define(dst->type, "DST") };
    if (src->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16) {
        defines.push_back("USE_16BIT");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "cpy", hlsl_cpy, defines);

    const d3d12_binding bsrc = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bdst = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne   = (uint32_t) ggml_nelements(dst);
    const size_t        ts   = ggml_type_size(src->type);
    const size_t        td   = ggml_type_size(dst->type);

    std::vector<uint32_t> params = {
        ne, bsrc.elem_offset, bdst.elem_offset,
        (uint32_t) (src->nb[0] / ts), (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (dst->nb[0] / td), (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bsrc.va, bdst.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_binary_op(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    const char * op_define = nullptr;
    switch (dst->op) {
        case GGML_OP_ADD: op_define = "OP_ADD"; break;
        case GGML_OP_SUB: op_define = "OP_SUB"; break;
        case GGML_OP_MUL: op_define = "OP_MUL"; break;
        case GGML_OP_DIV: op_define = "OP_DIV"; break;
        default: GGML_ABORT("ggml_d3d12: unexpected binary op");
    }
    std::vector<std::string> defines = { ggml_d3d12_type_define(dst->type, "TYPE"), op_define };
    if (dst->type == GGML_TYPE_F16) {
        defines.push_back("USE_16BIT");
    }
    // In-place operations on permuted views must write back at the input strides.
    if (!ggml_is_contiguous(dst)) {
        GGML_ASSERT(ggml_are_same_stride(src0, dst));
        defines.push_back("DST_SRC0_STRIDES");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "binary", hlsl_binary, defines);

    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const size_t        t0 = ggml_type_size(src0->type);
    const size_t        t1 = ggml_type_size(src1->type);

    std::vector<uint32_t> params = {
        ne, b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[0] / t0), (uint32_t) (src0->nb[1] / t0), (uint32_t) (src0->nb[2] / t0), (uint32_t) (src0->nb[3] / t0),
        (uint32_t) (src1->nb[0] / t1), (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        (uint32_t) src1->ne[0], (uint32_t) src1->ne[1], (uint32_t) src1->ne[2], (uint32_t) src1->ne[3],
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_scale(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "scale", hlsl_scale, {});

    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const size_t        ts = ggml_type_size(src->type);
    const size_t        td = ggml_type_size(dst->type);

    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        ne, (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 0)),   // scale
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 1)),   // bias
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// SET_ROWS into q8_0 (quantized KV cache): two dispatches, rows of even and odd dst row numbers
// block size of the quantised types that set_rows_q.hlsl can write, 0 for any other type
static uint32_t ggml_d3d12_quantize_dst_qk(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ4_NL: return 32;
        case GGML_TYPE_Q2_0: return 64;
        case GGML_TYPE_Q1_0: return 128;
        default: return 0;
    }
}

// quantise rows of src into dst: SET_ROWS (idx != null) or CPY (idx == null: row i goes to row i)
static void ggml_d3d12_quantize_rows(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst) {
    std::string define = "QT_";
    define += ggml_type_name(dst->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    std::vector<std::string> defines = { define };
    if (src->type == GGML_TYPE_F16) {
        defines.push_back("SRC_F16");
        defines.push_back("USE_16BIT");
    }
    if (idx == nullptr) {
        defines.push_back("IDENT");
    } else if (idx->type == GGML_TYPE_I64) {
        defines.push_back("I64_IDX");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "set_rows_q", hlsl_set_rows_q, defines);

    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bi = ggml_d3d12_bind_tensor(idx ? idx : src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const size_t        ti = idx ? ggml_type_size(idx->type) : 4;
    const size_t        td = ggml_type_size(dst->type);
    const uint32_t      n_rows = (uint32_t) (src->ne[1] * src->ne[2] * src->ne[3]);

    std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        idx ? (uint32_t) (idx->nb[0] / ti) : 0u, idx ? (uint32_t) (idx->nb[1] / ti) : 0u, idx ? (uint32_t) (idx->nb[2] / ti) : 0u,
        (uint32_t) (dst->nb[1] / td), (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        idx ? (uint32_t) idx->ne[1] : 1u, idx ? (uint32_t) idx->ne[2] : 1u, 0,
    };
    for (uint32_t parity = 0; parity < 2; parity++) {
        params.back() = parity;
        ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bi.va, bd.va }, CEIL_DIV(n_rows, (uint32_t) D3D12_WG_SIZE));
    }
}

static void ggml_d3d12_set_rows(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst) {
    if (ggml_is_empty(src) || ggml_is_empty(idx)) {
        return;
    }
    if (ggml_d3d12_quantize_dst_qk(dst->type)) {
        ggml_d3d12_quantize_rows(dev, src, idx, dst);
        return;
    }
    std::vector<std::string> defines = { dst->type == GGML_TYPE_BF16 ? "DST_BF16" : ggml_d3d12_type_define(dst->type, "DST") };
    if (src->type == GGML_TYPE_F16) {
        defines.push_back("SRC_F16");
    }
    if (dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16 || src->type == GGML_TYPE_F16) {
        defines.push_back("USE_16BIT");
    }
    if (idx->type == GGML_TYPE_I64) {
        defines.push_back("I64_IDX");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "set_rows", hlsl_set_rows, defines);

    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bi = ggml_d3d12_bind_tensor(idx);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const size_t        ti = ggml_type_size(idx->type);
    const size_t        td = ggml_type_size(dst->type);
    const uint32_t      ne = (uint32_t) ggml_nelements(src);

    std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (idx->nb[0] / ti), (uint32_t) (idx->nb[1] / ti), (uint32_t) (idx->nb[2] / ti),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        (uint32_t) idx->ne[1], (uint32_t) idx->ne[2],
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bi.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static bool ggml_d3d12_mul_mat_vec_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
            return true;
        default:
            return false;
    }
}

// exp1575: one-column IQ2 / IQ3 products without a shift per weight and sign; GGML_D3D12_IQ_NOSH=1 (compare) or 2 (mad) turns it on
static void ggml_d3d12_iq_nosh(const d3d12_device_ctx & dev, std::vector<std::string> & defines, ggml_type t) {
    static const char * mode_var = getenv("GGML_D3D12_IQ_NOSH");
    const int mode = ggml_d3d12_switch(dev, mode_var, GGML_D3D12_MTT_IQ_NOSH);
    const bool        iq   = t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S;
    if ((mode == 1 || mode == 2) && iq && std::count(defines.begin(), defines.end(), std::string("ONE_COL"))) {
        defines.push_back("IQ_NOSH=" + std::to_string(mode));
    }
}

// exp838: IQ lookup tables in groupshared for the matvec kernel - on by default on Moore Threads, GGML_D3D12_IQ_GS 0 / 1 forces it
static bool ggml_d3d12_iq_gs(const d3d12_device_ctx & dev, ggml_type t) {
    static const char * env = getenv("GGML_D3D12_IQ_GS");
    const bool on = env ? atoi(env) != 0 : dev.vendor_id == 0x1ED5;
    return on && (t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ2_XXS ||
                  t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ4_NL);
}

// one matrix of a fused mul_mat_vec dispatch: dst = src0 * src1 (+ add, broadcast like ggml_add)
struct d3d12_mat_slot {
    ggml_tensor * src0;
    ggml_tensor * dst;   // the MUL_MAT node, or the fused ADD node
    ggml_tensor * add;   // addend of the fused ADD, or null
};

// exp848: tiled prompt kernel, grid IQ types decoded by 4 threads per row - on by default on Moore Threads, GGML_D3D12_IQ_SPLIT 0 / 1 forces it
static bool ggml_d3d12_iq_split(const d3d12_device_ctx & dev, ggml_type t) {
    static const char * env = getenv("GGML_D3D12_IQ_SPLIT");
    const bool on = env ? atoi(env) != 0 : dev.vendor_id == 0x1ED5;
    return on && (t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ2_XXS ||
                  t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ1_S);
}

// types the tiled prompt kernel dequantizes (mul_mat_tiled.hlsl)
static bool ggml_d3d12_tiled_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K:
        // these reuse dot_row from dequant_row.hlsli
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
            return true;
        case GGML_TYPE_BF16: {
            // exp1099: BF16 prompt products on the tiled kernel (GGML_D3D12_TILED_BF16=0 keeps them on the mat-vec kernel)
            static const bool on = [] { const char * e = getenv("GGML_D3D12_TILED_BF16"); return e ? atoi(e) != 0 : true; }();
            return on;
        }
        default:
            return false;
    }
}

// Is this product worth the tiled kernel, and can that kernel express it? Long prompts only: for a
// handful of columns the matvec kernel wins, because a tile of 32 columns would be mostly padding.
static bool ggml_d3d12_use_tiled(const d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                 ggml_tensor * dst) {
    const uint32_t t_cols = (uint32_t) src0->type < (uint32_t) GGML_TYPE_COUNT ? dev.tiled_type_cols[src0->type] : 0;   // exp368
    const uint32_t gate   = t_cols != 0 ? t_cols : dev.tiled_min_cols;
    return gate != 0 && (uint32_t) dst->ne[1] >= gate &&
           ggml_d3d12_tiled_type(src0->type) && src0->ne[0] % 32 == 0 &&
           (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) && dst->type == GGML_TYPE_F32;
}

// exp682: float weights whose K is not a multiple of 32 (K % 4 != 0 by default, every K with GGML_D3D12_TILED_TAIL=2) and enough columns for the tiled kernel
static bool ggml_d3d12_use_tiled_tail(const d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    static const char * env = getenv("GGML_D3D12_TILED_TAIL");
    const int mode = env ? atoi(env) : (dev.vendor_id == 0x1ED5 && GGML_D3D12_MTT_TAIL_ALL) || (dev.vendor_id == 0x8086 && GGML_D3D12_INTEL_TAIL_ALL) ? 2 : 1;
    if (mode == 0 || src0->ne[0] % 32 == 0 || (mode == 1 && src0->ne[0] % 4 == 0)) {
        return false;
    }
    const uint32_t t_cols = (uint32_t) src0->type < (uint32_t) GGML_TYPE_COUNT ? dev.tiled_type_cols[src0->type] : 0;
    const uint32_t gate   = t_cols != 0 ? t_cols : dev.tiled_min_cols;
    return gate != 0 && (uint32_t) dst->ne[1] >= gate && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
           (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) && dst->type == GGML_TYPE_F32;
}

// src1 precision request (ggml_prec_set_src, upstream 494d0f47b): may src1 be quantized to 8 bits (the DP4a path)?
static bool ggml_d3d12_src1_prec_allows_q8(const ggml_tensor * dst) {
    if (dst->op == GGML_OP_ADD) {   // fused MUL_MAT + ADD: the request sits on the MUL_MAT
        dst = dst->src[0]->op == GGML_OP_MUL_MAT ? dst->src[0] : dst->src[1];
    }
    const ggml_prec prec = ggml_prec_get_src(dst, 1);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// dst = src0 * src1 with a TILE_M x TILE_N tile of dst per workgroup; see mul_mat_tiled.hlsl
// What the F16 big tile does in the same dispatch: in front of the product the norm of its columns (exp1590, exp1592: src1 is then the input
// of the norm), behind it bias (one value per row) and res (same shape as dst, exp1567), then a GLU over the two halves of its rows (exp1589)
// or an activation (exp1592). The result goes to out.
struct d3d12_tile_fuse {
    ggml_tensor * bias = nullptr, * res = nullptr, * out = nullptr;
    const char *  act = nullptr;   // shader define of the GLU or the activation
    ggml_tensor * norm_w = nullptr, * norm_b = nullptr, * norm_b2 = nullptr;
    bool          center = false;  // NORM instead of RMS_NORM
    float         norm_eps = 0.0f;
    ggml_tensor * rope = nullptr;  // exp1597: the ROPE over the rows of the product
};
// exp1731: 16-bit sums are not allowed when the graph asks for F32 or BF16 accumulation (same rule as ggml-vulkan)
static bool ggml_d3d12_acc_prec_allows_f16(const ggml_tensor * dst) {
    if (dst->op == GGML_OP_ADD) {   // fused MUL_MAT + ADD: the request sits on the MUL_MAT
        dst = dst->src[0]->op == GGML_OP_MUL_MAT ? dst->src[0] : dst->src[1];
    }
    const ggml_prec prec = ggml_prec_get_acc(dst);
    return prec != GGML_PREC_F32 && prec != GGML_PREC_BF16;
}

static void ggml_d3d12_mul_mat_tiled(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                     ggml_tensor * dst, const d3d12_tile_fuse & fuse = {}) {
    ggml_tensor * bias = fuse.bias, * res = fuse.res, * out = fuse.out, * norm_w = fuse.norm_w;
    std::string define = "SRC0_";
    define += ggml_type_name(src0->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    std::vector<std::string> defines = { define };
    if (src1->type == GGML_TYPE_F16) {
        defines.push_back("SRC1_F16");
    }
    if (src0->ne[0] % 32 != 0) {
        defines.push_back("K_TAIL");   // exp682: last K tile guarded (F32 / F16 weights only, see ggml_d3d12_use_tiled_tail)
    }
    // exp504: 128 x 64 tile with 8 x 4 values per thread for Q4_0 / Q8_0 from 64 columns
    static const char * bt_env = getenv("GGML_D3D12_BIGTILE");
    const bool bt_on = bt_env ? atoi(bt_env) != 0 : GGML_D3D12_BIGTILE != 0;
    // tile shape per vendor: 64x32 4x2 on Moore Threads, 128x64 8x4 elsewhere (GGML_D3D12_BT_SHAPE 0 / 1 forces one)
    static const char * bts_env = getenv("GGML_D3D12_BT_SHAPE");
    const int           bt_shape = dev.vendor_id != 0x1ED5 && !bts_env ? 1 : ggml_d3d12_switch(dev, bts_env, GGML_D3D12_MTT_BT_SHAPE);
    const bool          bt_wide  = bt_shape == 2 ? ggml_d3d12_wide_tile_type(src0->type) : bt_shape != 0;
    // exp1560: Moore Threads tile with more threads and the same work per thread (test switch), so one staged block of
    // weights serves more columns: GGML_D3D12_BT_MT_SHAPE 1 = 64 x 64 (512 threads), 2 = 64 x 128 (1024), 3 = 128 x 32 (512)
    static const char * mts_env = getenv("GGML_D3D12_BT_MT_SHAPE");
    const int           mts     = !bt_wide ? ggml_d3d12_switch(dev, mts_env, GGML_D3D12_MTT_BT_MT_SHAPE) : 0;
    const uint32_t      bt_tm   = bt_wide || mts == 3 ? 128u : 64u;
    // exp900: GGML_D3D12_BT_TN 32 / 64 / 128 widens the Moore Threads tile (BT_RN = TN / 16), test switch
    static const int    btn_env = [] { const char * e = getenv("GGML_D3D12_BT_TN"); return e ? atoi(e) : 0; }();
    const uint32_t      mt_tn   = (btn_env == 64 || btn_env == 128) ? (uint32_t) btn_env : 32u;
    const uint32_t      bt_tn   = bt_wide ? 64u : mts == 1 ? 64u : mts == 2 ? 128u : mt_tn;
    const uint32_t      bt_rm   = bt_wide ? 8u : 4u;
    const uint32_t      bt_rn   = bt_wide ? 4u : mts != 0 ? 2u : mt_tn / 16u;
    // exp622: with the DP4a kernel the K-quants Q4_K / Q6_K take the big tile too (it has loaders for them; the fp32 big tile has not)
    bool dp4a_ok = false;
#ifdef GGML_D3D12_BT_DP4A
    dp4a_ok = dev.vendor_id != 0x1ED5 && dev.caps.shader_model >= D3D_SHADER_MODEL_6_4 && ggml_d3d12_src1_prec_allows_q8(dst);
#endif
    // exp832: without DP4a (Moore Threads) Q4_K / Q6_K take the fp32 big tile (GGML_D3D12_BT_KQ 0 / 1 forces it)
    static const char * kq_env = getenv("GGML_D3D12_BT_KQ");
    const bool kq_fp32 = !dp4a_ok && (kq_env ? atoi(kq_env) != 0 : dev.vendor_id == 0x1ED5);
    // exp882: IQ3_XXS / IQ3_S / IQ4_XS loaders in the fp32 big tile (GGML_D3D12_BT_IQ 0 / 1 forces it); exp1565: both tile shapes
    static const char * btiq_env = getenv("GGML_D3D12_BT_IQ");
    const bool iq_fp32 = !dp4a_ok && (btiq_env ? atoi(btiq_env) != 0 : dev.vendor_id == 0x1ED5);
    // exp897: IQ2_XXS / IQ2_XS / IQ2_S / Q2_K loaders, same tile shape (GGML_D3D12_BT_IQ2 0 / 1 forces them)
    static const char * btiq2_env = getenv("GGML_D3D12_BT_IQ2");
    const bool iq2_fp32 = !dp4a_ok && (btiq2_env ? atoi(btiq2_env) != 0 : dev.vendor_id == 0x1ED5);
    // exp895: on Moore Threads the big tile from 16 columns (16..31-token chat prompts: one partly filled tile instead of the old tiled kernel)
    static const char * btmin_env = getenv("GGML_D3D12_BT_MIN");
    const uint32_t bt_min = btmin_env ? (uint32_t) std::max(1, atoi(btmin_env)) : dev.vendor_id == 0x1ED5 ? 16u : bt_tn;
    // exp1103: Q5_K in the DP4a big tile (GGML_D3D12_BT_Q5K=0 turns it off)
    static const char * q5k_env = getenv("GGML_D3D12_BT_Q5K");
    const bool q5k_dp4a = dp4a_ok && bt_wide && (q5k_env ? atoi(q5k_env) != 0 : true);
    // exp1606: Q5_K in the fp32 big tile too
    const bool q5k_fp32 = kq_fp32 && ggml_d3d12_switch(dev, q5k_env, GGML_D3D12_MTT_BT_Q5K) != 0;
    // exp1617: Q3_K in the fp32 big tile
    static const char * q3k_env = getenv("GGML_D3D12_BT_Q3K");
    const bool q3k_fp32 = kq_fp32 && ggml_d3d12_switch(dev, q3k_env, GGML_D3D12_MTT_BT_Q3K) != 0;
    const bool q3k_dp4a = dp4a_ok && bt_wide && (q3k_env ? atoi(q3k_env) : dev.vendor_id == 0x8086 || GGML_D3D12_DP4A_BT_Q3K) != 0;   // exp1618: Iris Xe 341 -> 172 / 212 ms
    // exp1177: F16 weights in the fp32 big tile when k is a multiple of 32 (no K_TAIL there); GGML_D3D12_BT_F16=0 turns it off
    static const char * btf16_env = getenv("GGML_D3D12_BT_F16");
    const bool f16_big = (btf16_env ? atoi(btf16_env) != 0 : true) && src0->type == GGML_TYPE_F16 && src0->ne[0] % 32 == 0;
    // exp1560: F32 weights in the big tile, any k. GGML_D3D12_BT_F32: 0 = old kernel (default), 1 = full precision,
    // 2 = tiles packed to f16 (test only). F32 columns only; exp1565: both tile shapes.
    static const char * btf32_env = getenv("GGML_D3D12_BT_F32");
    const int  f32_mode = ggml_d3d12_switch(dev, btf32_env, GGML_D3D12_MTT_BT_F32);
    const bool f32_big  = f32_mode != 0 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32;
    const bool big = bt_on && (uint32_t) dst->ne[1] >= bt_min &&
                     (f16_big || f32_big || src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q8_0 || ((q5k_dp4a || q5k_fp32) && src0->type == GGML_TYPE_Q5_K) || ((q3k_dp4a || q3k_fp32) && src0->type == GGML_TYPE_Q3_K) ||
                      ((dp4a_ok && bt_wide) || kq_fp32) && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) ||
                      iq_fp32 && (src0->type == GGML_TYPE_IQ3_XXS || src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ4_XS) ||
                      iq2_fp32 && (src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS || src0->type == GGML_TYPE_IQ2_S ||
                                   src0->type == GGML_TYPE_Q2_K));
    bool use_dp4a = false;
    // exp1565: table lookups per weight group: the wide tile stages these types with two threads per row
    const bool bt_iq = src0->type == GGML_TYPE_IQ3_XXS || src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_IQ2_XXS ||
                       src0->type == GGML_TYPE_IQ2_XS || src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_Q2_K;
    if (big) {
        defines.push_back("BIG_TILE");
        defines.push_back("BT_TM=" + std::to_string(bt_tm));
        defines.push_back("BT_TN=" + std::to_string(bt_tn));
        defines.push_back("BT_RM=" + std::to_string(bt_rm));
        defines.push_back("BT_RN=" + std::to_string(bt_rn));
#ifdef GGML_D3D12_BT_LAYOUT
        defines.push_back("BT_LAYOUT=" + std::to_string(GGML_D3D12_BT_LAYOUT));
#else
        defines.push_back("BT_LAYOUT=0");
#endif
#ifdef GGML_D3D12_BT_ASPLIT
        defines.push_back("BT_ASPLIT=" + std::to_string(bt_wide && bt_iq ? 2 : dev.vendor_id == 0x1ED5 && !bt_wide ? GGML_D3D12_BT_ASPLIT_MT : GGML_D3D12_BT_ASPLIT));
#endif
#ifdef GGML_D3D12_BT_AMODE
        defines.push_back("BT_AMODE=" + std::to_string(GGML_D3D12_BT_AMODE));
#endif
#ifdef GGML_D3D12_BT_BVEC
        defines.push_back("BT_BVEC=" + std::to_string(GGML_D3D12_BT_BVEC));
#endif
#ifdef GGML_D3D12_BT_HALF
        defines.push_back("BT_HALF=" + std::to_string(f32_big && f32_mode != 2 ? 0 : GGML_D3D12_BT_HALF));
#endif
#ifdef GGML_D3D12_BT_DP4A
        use_dp4a = dev.vendor_id != 0x1ED5 && dev.caps.shader_model >= D3D_SHADER_MODEL_6_4 &&
                   src0->type != GGML_TYPE_F16;   // exp621: not on Moore Threads (dot4add 0.23x fp32)
        if (use_dp4a) {
            defines.push_back("BT_DP4A=1");   // integer-dot kernel, needs SM 6.4
#ifdef GGML_D3D12_BT_AL
            defines.push_back("BT_AL=1");   // exp648: aligned loads for the weights staging
#endif
        }
#endif
    }
    GGML_ASSERT((!bias && !res && !fuse.act && !norm_w && !fuse.rope) || (out && big && !use_dp4a));
    if (fuse.rope) {
        defines.push_back("BT_ROPE=" + std::to_string(fuse.rope->ne[0] / 2));
    }
    if (norm_w) {
        defines.push_back("BT_PRENORM");
        if (fuse.center) {
            defines.push_back("BT_CENTER");
        }
        if (fuse.norm_b) {
            defines.push_back("BT_NORM_B");
        }
        if (fuse.norm_b2) {
            defines.push_back("BT_NORM_B2");
        }
    }
    if (fuse.act) {
        defines.push_back(fuse.act);
    }
    if (bias) {
        defines.push_back("BT_BIAS");
    }
    if (res) {
        defines.push_back("BT_RES");
    }
    // exp1563 test switches for the fp32 big tile: k loop kept as a loop, Q4_K / Q6_K words kept in registers
    static const char * bt_kloop_env = getenv("GGML_D3D12_BT_KLOOP");
    static const char * bt_reuse_env = getenv("GGML_D3D12_BT_REUSE");
    if (big && !use_dp4a) {
        const int kloop = ggml_d3d12_switch(dev, bt_kloop_env, GGML_D3D12_MTT_BT_KLOOP);
        if (kloop == 1 || (kloop == 2 && bt_wide)) {
            defines.push_back("BT_KLOOP=1");
        }
        if (ggml_d3d12_switch(dev, bt_reuse_env, GGML_D3D12_MTT_BT_REUSE) != 0 && (src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K)) {
            defines.push_back("BT_REUSE=1");
        }
    }
    // exp1598 test switch: the products of the fp32 big tile in real 16 bit (S80: 1.49x the fp32 rate, exp893)
    static const char * bt_fp16_var = getenv("GGML_D3D12_BT_FP16");
    const bool bt_fp16 = ggml_d3d12_switch(dev, bt_fp16_var, GGML_D3D12_MTT_BT_FP16, GGML_D3D12_INTEL_BT_FP16) != 0;
    if (big && !use_dp4a && bt_fp16 && ggml_d3d12_acc_prec_allows_f16(dst) && dev.caps.native_16bit && !(f32_big && f32_mode != 2)) {
        defines.push_back("BT_FP16");
        defines.push_back("USE_16BIT");
    }
    if (!big && ggml_d3d12_iq_split(dev, src0->type)) {
        defines.push_back("IQ_SPLIT_ON");   // exp848
    }
    // exp1165: classic kernel with 128 rows per workgroup for the A_STAGE4 types except Q6_K, as in the DX11 kernel (exp1164:
    // SmolVLA F16 weights 928 -> DX11 452 us per dispatch on Iris Xe). GGML_D3D12_TILE_M=64 restores the old tile.
    // exp1170: F32 stays on the old 64-row path without A_STAGE4 (exp1169, Iris Xe: 1314 us vs 1402 at 64 + A_STAGE4, 1632 at 128).
    // exp1197: on AMD (R9700) the 128-row tile costs SmolVLA 22 % (147 -> 178 ms per call) and evo1 ~6 %, so AMD keeps 64 rows.
    static const char * tm_env_s = getenv("GGML_D3D12_TILE_M");
    const int tm_env = tm_env_s ? atoi(tm_env_s) : (dev.vendor_id == 0x1002 ? 64 : 128);
    const uint32_t tile_m = !big && tm_env == 128 && (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_Q8_0 ||
                                                      src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_K) ? 128u : 64u;
    if (tile_m != 64) {
        defines.push_back("TILE_M=" + std::to_string(tile_m));
    }
    // exp1172: F16 weights whose rows all start 4-byte aligned are staged with one Load4 per 8 values instead of 8 unaligned
    // dword loads (offset and every stride an even number of halves)
    if (src0->type == GGML_TYPE_F16 && (big || tile_m == 128) && getenv("GGML_D3D12_NO_F16_AL") == nullptr &&
        ggml_d3d12_bind_tensor(src0).elem_offset % 2 == 0 && src0->nb[1] % 4 == 0 && src0->nb[2] % 4 == 0 && src0->nb[3] % 4 == 0) {
        defines.push_back("F16_AL");
    }
    // exp1626: the same 128 x 64 tile on the matrix units
    const bool plain = !bias && !res && !fuse.act && !norm_w && !fuse.rope;
    const bool matrix_ok = big && bt_wide && plain && src0->ne[0] % 32 == 0 && ggml_d3d12_src1_prec_allows_q8(dst);
    d3d12_pipeline * matrix = matrix_ok ? ggml_d3d12_get_matrix_pipeline(dev, src0->type, src1->type == GGML_TYPE_F16) : nullptr;
    // GGML_D3D12_MATRIX_EMU=1 (tests only): the same kernel with plain loops, on any card
    static const char * emu_env = getenv("GGML_D3D12_MATRIX_EMU");
    if (matrix_ok && !matrix && emu_env && atoi(emu_env) != 0 && src0->type != GGML_TYPE_F32) {
        std::vector<std::string> d = { define, "BIG_TILE", "BT_TM=128", "BT_TN=64", "BT_RM=8", "BT_RN=4", "BT_LAYOUT=1", "BT_ASPLIT=1", "BT_AMODE=2",
                                       "BT_BVEC=1", "BT_HALF=1", "BT_LINALG", "LA_EMU", "LA_M=64", "LA_N=32", "LA_WS=64" };
        if (src1->type == GGML_TYPE_F16) {
            d.push_back("SRC1_F16");
        }
        matrix = &ggml_d3d12_get_pipeline(dev, "mul_mat_matrix_emu", hlsl_mul_mat_tiled, d);
    }
    d3d12_pipeline & pipeline = matrix ? *matrix : ggml_d3d12_get_pipeline(dev, "mul_mat_tiled", hlsl_mul_mat_tiled, defines,
                                                        use_dp4a ? D3D_SHADER_MODEL_6_4 : D3D_SHADER_MODEL_6_0);

    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(out ? out : dst);
    const size_t        t0 = ggml_type_size(src0->type);
    const size_t        t1 = ggml_type_size(src1->type);

    const uint32_t broadcast2 = (uint32_t) (src1->ne[2] / src0->ne[2]);
    const uint32_t broadcast3 = (uint32_t) (src1->ne[3] / src0->ne[3]);

    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) src0->ne[0],
        (uint32_t) (src0->nb[1] / t0), (uint32_t) (src0->nb[2] / t0), (uint32_t) (src0->nb[3] / t0),
        (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        (uint32_t) dst->ne[2], broadcast2, broadcast3,
        (uint32_t) (dst->ne[2] * dst->ne[3]),
    };

    std::vector<D3D12_GPU_VIRTUAL_ADDRESS> uavs = { b1.va, b0.va, bd.va };
    if (bias || res) {
        const d3d12_binding ba = bias ? ggml_d3d12_bind_tensor(bias) : bd;
        const d3d12_binding br = res ? ggml_d3d12_bind_tensor(res) : bd;
        params.insert(params.end(), { bias ? ba.elem_offset : 0u, res ? br.elem_offset : 0u });
        uavs.insert(uavs.end(), { ba.va, br.va });
    }
    if (norm_w) {
        uavs.resize(5, bd.va);   // u3 and u4 stay unused without bias and res
        const d3d12_binding bw  = ggml_d3d12_bind_tensor(norm_w);
        const d3d12_binding bb  = fuse.norm_b ? ggml_d3d12_bind_tensor(fuse.norm_b) : bw;
        const d3d12_binding bb2 = fuse.norm_b2 ? ggml_d3d12_bind_tensor(fuse.norm_b2) : bw;
        params.insert(params.end(), { bw.elem_offset, bb.elem_offset, bb2.elem_offset, ggml_d3d12_u32_from_f32(fuse.norm_eps) });
        uavs.insert(uavs.end(), { bw.va, bb.va, bb2.va });
    }
    if (fuse.rope) {
        uavs.resize(8, bd.va);
        const d3d12_binding bp = ggml_d3d12_bind_tensor(fuse.rope->src[1]);
        params.insert(params.end(), { bp.elem_offset, (uint32_t) (fuse.rope->ne[0] * fuse.rope->ne[1]),
                                      ggml_d3d12_u32_from_f32(powf(ggml_get_op_params_f32(fuse.rope, 5), -2.0f / fuse.rope->ne[0])) });
        uavs.push_back(bp.va);
    }

    // tile sizes must match TILE_M and TILE_N in mul_mat_tiled.hlsl
    const uint32_t tiles_m  = CEIL_DIV((uint32_t) dst->ne[0], big ? bt_tm : tile_m);
    const uint32_t tiles_n  = CEIL_DIV((uint32_t) dst->ne[1], big ? bt_tn : 32u);
    const uint32_t batches  = (uint32_t) (dst->ne[2] * dst->ne[3]);
    ggml_d3d12_dispatch(dev, pipeline, params, uavs, tiles_m * tiles_n * batches);
}

// up to 3 matrices sharing src1 in one dispatch; every matrix owns a range of workgroups
// float weights with k % 4 != 0: the vectorised kernels cannot read them, one scalar thread per dst element does
static bool ggml_d3d12_mul_mat_scalar_needed(const ggml_tensor * src0) {
    return !ggml_is_quantized(src0->type) && src0->ne[0] % 4 != 0;
}

static void ggml_d3d12_mul_mat_scalar(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    std::vector<std::string> defines = { src0->type == GGML_TYPE_F32 ? "SRC0_F32" : src0->type == GGML_TYPE_F16 ? "SRC0_F16" : "SRC0_BF16" };
    if (src1->type == GGML_TYPE_F16) {
        defines.push_back("SRC1_F16");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "mul_mat_scalar", hlsl_mul_mat_scalar, defines);
    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        t0 = ggml_type_size(src0->type);
    const size_t        t1 = ggml_type_size(src1->type);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) src0->ne[0], (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) (src0->nb[1] / t0), (uint32_t) (src0->nb[2] / t0), (uint32_t) (src0->nb[3] / t0),
        (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        (uint32_t) (dst->ne[2] / src0->ne[2]), (uint32_t) (dst->ne[3] / src0->ne[3]),
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// decode matvec threads per row cap (see dev.mm_tpr_max); Moore Threads uses 8 for rows of K 3584..4096 (K/32 112..128), exp600
static uint32_t ggml_d3d12_tpr_cap(const d3d12_device_ctx & dev, uint32_t units, ggml_type t) {
    const bool iq = t == GGML_TYPE_IQ1_S || t == GGML_TYPE_IQ1_M || t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS ||
                    t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_NL ||
                    t == GGML_TYPE_IQ4_XS;
    if (iq && dev.mm_tpr_iq != 0) {
        return std::min(dev.mm_tpr_iq, dev.mm_tpr_max);   // exp867
    }
    return (dev.vendor_id == 0x1ED5 && units >= 112 && units <= 128 && dev.mm_tpr_max == 32) ? 8u : dev.mm_tpr_max;
}

// exp1564: glu = 1 (SWIGLU) or 2 (GEGLU): mats = { gate, up }, both with the GLU node as dst; split kernel only (see ggml_d3d12_fusable_glu)
// exp1576: Q6_K output layer for one token: all words from the top 2 bits of the weights, then only the words close to the best one exactly
// (mul_mat_head.hlsl). The other words keep a slightly wrong value far below the best, so this is not for perplexity or log probabilities.
// GGML_D3D12_HEAD2=N turns it on, N = margin in spreads of all values (5 is a good value; 1 or higher)
static bool ggml_d3d12_mul_mat_head(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    static const float margin = [] { const char * e = getenv("GGML_D3D12_HEAD2"); return e ? (float) atof(e) : 0.0f; }();
    if (margin < 1.0f || src0->type != GGML_TYPE_Q6_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ggml_nrows(dst) != 1 || ggml_nrows(src1) != 1 ||
        dst->ne[0] < 65536 || dst->ne[0] > 256 * 2048 || src0->ne[2] != 1 || src0->ne[3] != 1 || src0->ne[0] % 256 != 0 || src1->nb[0] != 4 || dst->nb[0] != 4) {
        return false;
    }
    const uint32_t cap = 4096, list = 1024;   // as in mul_mat_head.hlsl
    if (!dev.collecting && !dev.head_scratch) {
        dev.head_scratch = ggml_d3d12_create_buffer(dev, (list + 3 * cap) * 4, D3D12_HEAP_TYPE_DEFAULT, L"ggml_d3d12 head scratch");
        GGML_ASSERT(dev.head_scratch);
    }
    const D3D12_GPU_VIRTUAL_ADDRESS scratch = dev.head_scratch ? dev.head_scratch->GetGPUVirtualAddress() : 0;
    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0), b1 = ggml_d3d12_bind_tensor(src1), bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      rows = (uint32_t) dst->ne[0];
    std::vector<uint32_t> params = { b0.elem_offset, b1.elem_offset, bd.elem_offset, rows, (uint32_t) src0->ne[0], (uint32_t) (src0->nb[1] / ggml_type_size(src0->type)), 0u };
    memcpy(&params[6], &margin, sizeof(margin));
    const uint32_t groups[4] = { CEIL_DIV(rows, 32u), CEIL_DIV(rows, 2048u), CEIL_DIV(rows, 2048u), cap / 16 };
    for (int stage = 0; stage < 4; stage++) {
        d3d12_pipeline & p = ggml_d3d12_get_pipeline(dev, "mul_mat_head", hlsl_mul_mat_head, { "STAGE=" + std::to_string(stage), stage == 3 ? "WG_SIZE=128" : "WG_SIZE=256" });
        if (stage > 0) {
            dev.barrier_pending = !dev.no_barrier;   // every stage reads what the one before wrote
        }
        ggml_d3d12_dispatch(dev, p, params, { b0.va, b1.va, bd.va, scratch }, groups[stage]);
    }
    return true;
}

// the RMS_NORM + MUL that the last group of a product runs (FUSE_NORM in mul_mat_vec.hlsl)
struct d3d12_norm_tail {
    ggml_tensor * w   = nullptr;
    ggml_tensor * dst = nullptr;
    float         eps = 0.0f;
};

static void ggml_d3d12_mul_mat_group(d3d12_device_ctx & dev, ggml_tensor * src1, const std::vector<d3d12_mat_slot> & mats, int glu = 0, const d3d12_norm_tail & tail = {}) {
    GGML_ASSERT(!mats.empty() && mats.size() <= 3);
    ggml_tensor * src0 = mats[0].src0;
    if (mats.size() == 1 && mats[0].add == nullptr && ggml_d3d12_use_tiled_tail(dev, src0, src1, mats[0].dst)) {
        ggml_d3d12_mul_mat_tiled(dev, src0, src1, mats[0].dst);
        return;
    }
    if (mats.size() == 1 && mats[0].add == nullptr && ggml_d3d12_mul_mat_head(dev, src0, src1, mats[0].dst)) {
        return;
    }
    if (ggml_d3d12_mul_mat_scalar_needed(src0)) {
        GGML_ASSERT(mats.size() == 1 && mats[0].add == nullptr);
        ggml_d3d12_mul_mat_scalar(dev, src0, src1, mats[0].dst);
        return;
    }
    // a single unfused product with many columns goes to the tiled kernel instead
    if (mats.size() == 1 && mats[0].add == nullptr &&
        ggml_d3d12_use_tiled(dev, src0, src1, mats[0].dst)) {
        ggml_d3d12_mul_mat_tiled(dev, src0, src1, mats[0].dst);
        return;
    }
    std::string define = "SRC0_";
    define += ggml_type_name(src0->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    // threads per row: one unit of work (4 floats or one 32-wide block) per thread, power of two, at most WG_SIZE
    const uint32_t units = (uint32_t) (ggml_is_quantized(src0->type) ? src0->ne[0] / 32 : src0->ne[0] / 4);
    uint32_t       tpr   = 1;
    while (tpr < units && tpr < D3D12_WG_SIZE && tpr < ggml_d3d12_tpr_cap(dev, units, src0->type)) {
        tpr *= 2;
    }
    bool fuse_add = false;
    for (const auto & m : mats) {
        fuse_add = fuse_add || m.add != nullptr;
    }
    // single-column (decode) products skip the per-element column loop (+50% decode on the MTT S80).
    // Not for F32 weights: on the S80 that variant failed MUL_MAT f32 k=256 bs=[3,2] nr=[1,2] (ERR 0.3,
    // deterministic) while F16 and the quant types passed the same shape; cause not found yet.
    // exp796: on the MTT S80 the generic column loop made a 2-token batch of a Q4_K_M 9B cost 5x one token (319 vs 66 ms);
    // 2..15 columns of types without the MULTI_COL kernel run as single-column dispatches instead (108 ms).
    // GGML_D3D12_MV_PERCOL=N sets the column limit on any GPU (0 = off).
    static const int percol_env = [] { const char * e = getenv("GGML_D3D12_MV_PERCOL"); return e ? atoi(e) : -1; }();
    const uint32_t percol_max = percol_env >= 0 ? (uint32_t) percol_env : 15u;   // exp850: all GPUs (RX R9700 3.3-3.5x at 4-8 tokens, exp845)
    // exp1572: the MTT S80 kernel (SPLIT_S, below) also for 2..8 columns; GGML_D3D12_MV_SPLIT_NC=1 same group shape as one column, 2 = one row per thread,
    // 3 = 2 only for 2 and 3 columns (guessing 1 or 2 words ahead; with 4 columns the older kernels are faster, exp1683, exp1699)
    static const char * split_nc_env_var = getenv("GGML_D3D12_MV_SPLIT_NC");
    int split_nc_env = ggml_d3d12_switch(dev, split_nc_env_var, GGML_D3D12_MTT_MV_SPLIT_NC);
    if (split_nc_env == 3) {
        split_nc_env = mats[0].dst->ne[1] <= 3 ? 2 : 0;
    }
    const bool     split_nc = split_nc_env != 0 && dev.vendor_id == 0x1ED5 && mats[0].dst->ne[1] > 1 && mats[0].dst->ne[1] <= 8 && src1->type == GGML_TYPE_F32 &&
                              ggml_d3d12_split_type(dev, src0->type);
    const bool     mc_type  = (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q8_0) && dev.mv_multi && !split_nc;
    const bool     per_col  = mats[0].dst->ne[1] > 1 && (uint32_t) mats[0].dst->ne[1] <= percol_max && !mc_type;
    const bool     one_col  = (mats[0].dst->ne[1] == 1 || per_col) && src0->type != GGML_TYPE_F32;
    // exp872: 2..4 columns of IQ3 types in one dispatch, each weight decoded once for every column (MTP verify batches);
    // GGML_D3D12_MV_NC=0 turns it off
    static const int nc_env = [] { const char * e = getenv("GGML_D3D12_MV_NC"); return e ? atoi(e) : 1; }();
    const uint32_t ncols_fixed = nc_env != 0 && per_col && mats[0].dst->ne[1] <= 8 && src1->type == GGML_TYPE_F32 &&   // exp885: up to 8
                                 (split_nc || src0->type == GGML_TYPE_IQ3_XXS || src0->type == GGML_TYPE_IQ3_S ||
                                  // exp875: the generated column-loop copies of the other single-column kernels
                                  src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
                                  src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_IQ2_S ||
                                  src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS) ? (uint32_t) mats[0].dst->ne[1] : 0u;
    const uint32_t max_cols = ncols_fixed ? ncols_fixed : one_col ? 1 : 4;
    // exp361: 2..4 columns with the word-window kernels (each weight word decoded once, FMA into up to 4 columns)
    const bool multi_col = dev.mv_multi && !one_col && mats[0].dst->ne[1] > 1 &&
                           (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q8_0) &&
                           src0->ne[0] % 32 == 0 && src1->type == GGML_TYPE_F32;
    std::vector<std::string> defines = { define, "TPR=" + std::to_string(tpr), "N_MATS=" + std::to_string(mats.size()) };
    if (one_col || multi_col) {
        defines.push_back("ONE_COL");
    }
    if (multi_col) {
        defines.push_back("MULTI_COL");
    }
    if (ncols_fixed) {
        defines.push_back("NCOLS=" + std::to_string(ncols_fixed));
    }
    // On the AMD Vega iGPU every N_MATS=2 kernel without FUSE_ADD hung the GPU (DEVICE_HUNG, 2026-09-19); taking
    // the FUSE_ADD variant for groups (add_flag 0 skips the add at run time) avoids it. Why the variant matters is
    // not known. It is not free - about 7% of tg128 on an Intel Iris Xe - so it is limited to AMD integrated GPUs;
    // the R9700, the S80 and the Intel pass MUL_MAT_VEC_FUSION and generate correctly without it.
    if (fuse_add || (mats.size() > 1 && dev.vendor_id == 0x1002 && dev.caps.uma)) {
        defines.push_back("FUSE_ADD");
    }
    if (src1->type == GGML_TYPE_F16) {
        defines.push_back("SRC1_F16");
    }
    if (ggml_d3d12_iq_gs(dev, src0->type)) {
        defines.push_back("IQ_GS");
    }
    ggml_d3d12_iq_nosh(dev, defines, src0->type);
    // exp972/exp973: Q6_K matvec that loads every quant byte once (dequant_row.hlsli), single column and NCOLS; GGML_D3D12_Q6K_V2=0 = old code
    static const bool q6k_v2 = [] { const char * e = getenv("GGML_D3D12_Q6K_V2"); return !e || atoi(e) != 0; }();
    if (q6k_v2 && src0->type == GGML_TYPE_Q6_K && one_col && !multi_col && src1->type == GGML_TYPE_F32) {
        defines.push_back("Q6K_V2");
    }
    // exp861: GGML_D3D12_MV_RPT=2 -> each thread also computes the row WG_SIZE/tpr further on (Strata-style 2 rows per thread)
    static const int rpt_env = [] { const char * e = getenv("GGML_D3D12_MV_RPT"); return e ? atoi(e) : 1; }();
    const bool rpt2 = rpt_env == 2 && one_col && !multi_col && !fuse_add && !ncols_fixed &&
                      !std::count(defines.begin(), defines.end(), std::string("FUSE_ADD")) &&
                      (uint32_t) mats[0].dst->ne[0] >= 2 * (D3D12_WG_SIZE / tpr);
    if (rpt2) {
        defines.push_back("RPT2");
    }
    // exp1536 (measured in exp1534/exp1535): the MTT S80 is busy only from ~50000 threads on, whole-number operations and shifts are slow there.
    // Kernel with the blocks of a row split over SPLIT_S groups of 128 threads and SPLIT_M rows per thread that share the src1 values.
    // GGML_D3D12_MV_SPLIT=0 turns it off, 2 turns it on for every GPU
    static const int split_env = [] { const char * e = getenv("GGML_D3D12_MV_SPLIT"); return e ? atoi(e) : 1; }();
    const bool split = (split_env == 2 || (split_env == 1 && dev.vendor_id == 0x1ED5)) && one_col && !multi_col && (!ncols_fixed || split_nc) && !rpt2 && src1->type == GGML_TYPE_F32 &&
                       ggml_d3d12_split_type(dev, src0->type);
    uint32_t split_m = 0;
    if (split) {
        uint64_t rows = 0;
        for (const auto & m : mats) {
            rows += (uint64_t) m.dst->ne[0];
        }
        const bool narrow = (rows <= 2048 && !glu) || (ncols_fixed && split_nc_env == 2 && !glu);
        split_m = narrow ? 1u : 2u;
        const uint32_t split_s = narrow ? 4u : 2u;
        if (ncols_fixed) {
            defines.push_back("SPLIT_NC=" + std::to_string(ncols_fixed));
        }
        defines.push_back("SPLIT_S=" + std::to_string(split_s));
        // exp1573: the same kernel without shifts per block; GGML_D3D12_MV_SPLIT_NOSH=1 turns it on
        static const char * nosh_var = getenv("GGML_D3D12_MV_SPLIT_NOSH");
        const bool nosh = ggml_d3d12_switch(dev, nosh_var, GGML_D3D12_MTT_MV_SPLIT_NOSH) != 0;
        if (nosh) {
            defines.push_back("SPLIT_NOSH");
        }
        if (!ncols_fixed && ggml_d3d12_split_or(dev, src0->type)) {
            defines.push_back("SPLIT_OR");
        }
        defines.push_back("SPLIT_M=" + std::to_string(split_m));
        defines.push_back("WG_SIZE=" + std::to_string(128 * split_s));
    }
    GGML_ASSERT((!glu && !tail.dst) || split);
    if (tail.dst) {
        defines.push_back("FUSE_NORM");
    }
    if (glu) {
        defines.push_back("FUSE_GLU=" + std::to_string(glu));
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "mul_mat_vec", hlsl_mul_mat_vec, defines);
    const uint32_t rows_per_wg = glu ? 16u : split ? 16u * split_m : (D3D12_WG_SIZE / tpr) * (rpt2 ? 2u : 1u);

    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const size_t        t0 = ggml_type_size(src0->type);   // block size in bytes for quant types
    const size_t        t1 = ggml_type_size(src1->type);
    ggml_tensor * dst0 = mats[0].dst;

    std::vector<uint32_t> params = {
        b1.elem_offset, (uint32_t) dst0->ne[1], (uint32_t) src0->ne[0],
        (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        (uint32_t) src0->ne[2], (uint32_t) src0->ne[3],
        (uint32_t) (src1->ne[2] / src0->ne[2]), (uint32_t) (src1->ne[3] / src0->ne[3]),
        0,   // col0, set per chunk below
        0, 0 // wg_start_1, wg_start_2
    };
    const size_t col0_idx = 10;
    std::vector<D3D12_GPU_VIRTUAL_ADDRESS> uavs = { b1.va };
    uint32_t total_wg = 0;
    for (size_t i = 0; i < 3; i++) {
        if (i == 1 && tail.dst) {
            const uint32_t n_tickets = 1024;
            if (!dev.collecting && !dev.tickets) {
                dev.tickets = ggml_d3d12_create_buffer(dev, n_tickets * 4, D3D12_HEAP_TYPE_DEFAULT, L"ggml_d3d12 tickets");   // new buffers are zero
                GGML_ASSERT(dev.tickets);
            }
            const d3d12_binding bw = ggml_d3d12_bind_tensor(tail.w), bn = ggml_d3d12_bind_tensor(tail.dst);
            params.insert(params.end(), { bw.elem_offset, bn.elem_offset, dev.next_ticket++ % n_tickets, ggml_d3d12_u32_from_f32(tail.eps) });
            params.insert(params.end(), 10, 0u);
            uavs.insert(uavs.end(), { bw.va, bn.va, dev.tickets ? dev.tickets->GetGPUVirtualAddress() : 0 });
            continue;
        }
        if (i >= mats.size()) {
            for (int j = 0; j < 14; j++) {
                params.push_back(0);
            }
            continue;
        }
        const d3d12_mat_slot & m  = mats[i];
        const d3d12_binding    b0 = ggml_d3d12_bind_tensor(m.src0);
        const d3d12_binding    bd = ggml_d3d12_bind_tensor(m.dst);
        const d3d12_binding    ba = m.add ? ggml_d3d12_bind_tensor(m.add) : bd;
        if (i > 0) {
            params[10 + i] = glu ? 0xFFFFFFFFu : total_wg;   // glu: every group computes both matrices
        }
        params.insert(params.end(), {
            b0.elem_offset, bd.elem_offset, (uint32_t) m.dst->ne[0],
            (uint32_t) (m.src0->nb[1] / t0), (uint32_t) (m.src0->nb[2] / t0), (uint32_t) (m.src0->nb[3] / t0),
            m.add ? 1u : 0u, ba.elem_offset,
            m.add ? (uint32_t) m.add->ne[1] : 1u, m.add ? (uint32_t) m.add->ne[2] : 1u, m.add ? (uint32_t) m.add->ne[3] : 1u,
            m.add ? (uint32_t) (m.add->nb[1] / 4) : 0u, m.add ? (uint32_t) (m.add->nb[2] / 4) : 0u, m.add ? (uint32_t) (m.add->nb[3] / 4) : 0u,
        });
        uavs.insert(uavs.end(), { b0.va, bd.va, ba.va });
        if (!glu || i == 0) {
            total_wg += CEIL_DIV((uint32_t) m.dst->ne[0], rows_per_wg) * (uint32_t) (m.dst->ne[2] * m.dst->ne[3]);
        }
    }
    // columns are processed 4 at a time; every chunk re-reads src0 (fine for decode, slow for long prompts)
    for (uint32_t col0 = 0; col0 < (uint32_t) dst0->ne[1]; col0 += max_cols) {
        params[col0_idx] = col0;
        ggml_d3d12_dispatch(dev, pipeline, params, uavs, total_wg);
    }
}

// MUL_MAT_ID: dst[:, slot, token] = as[:, :, ids[slot, token]]^T * src1[:, slot % ne11, token]
// mul_mat_id for long prompts: group the (token, slot) pairs by expert, then one tiled product per expert
// tile. The same plan as mm_ids_helper + mmq in the CUDA backend. Returns false when not eligible.
static bool ggml_d3d12_mul_mat_id_tiled(d3d12_device_ctx & dev, ggml_tensor * as, ggml_tensor * src1, ggml_tensor * ids,
                                        ggml_tensor * dst) {
    const uint32_t n_used    = (uint32_t) ids->ne[0];
    const uint32_t n_tokens  = (uint32_t) ids->ne[1];
    const uint32_t n_experts = (uint32_t) as->ne[2];
    // MAX_EXPERTS in mul_mat_id_prep.hlsl
    if (dev.tiled_mmid_min_cols == 0 || n_tokens < dev.tiled_mmid_min_cols || n_experts > 1024 || as->ne[3] != 1 ||
        !ggml_d3d12_tiled_type(as->type) || as->ne[0] % 32 != 0 || src1->type != GGML_TYPE_F32 ||
        dst->nb[0] != sizeof(float)) {
        return false;
    }
    const uint32_t n_pairs   = n_used * n_tokens;
    const uint32_t max_tiles = CEIL_DIV(n_pairs, 32u) + std::min(n_experts + 1, n_pairs);
    const uint32_t list_base = 1 + 3 * max_tiles;
    const size_t   need      = (size_t) (list_base + n_pairs) * 4;
    if (!dev.collecting && need > dev.mmid_scratch_size) {
        // commands already recorded may still use the old buffer: run them before it is replaced
        ggml_d3d12_submit_and_wait(dev);
        ggml_d3d12_begin(dev, true);
        if (dev.uav_table && dev.mmid_scratch) {
            dev.va_map.erase(dev.mmid_scratch->GetGPUVirtualAddress());
        }
        const size_t size = std::max(need, dev.mmid_scratch_size * 2);
        dev.mmid_scratch  = ggml_d3d12_create_buffer(dev, size, D3D12_HEAP_TYPE_DEFAULT, L"ggml_d3d12 mmid scratch");
        GGML_ASSERT(dev.mmid_scratch);
        dev.mmid_scratch_size = size;
    }
    const D3D12_GPU_VIRTUAL_ADDRESS scratch_va = dev.mmid_scratch ? dev.mmid_scratch->GetGPUVirtualAddress() : 0;

    const d3d12_binding bi = ggml_d3d12_bind_tensor(ids);
    d3d12_pipeline & prep = ggml_d3d12_get_pipeline(dev, "mul_mat_id_prep", hlsl_mul_mat_id_prep, {});
    // the scratch is not a tensor, so the range tracking does not see that the previous tiled mul_mat_id may still
    // read it; prep rewrites the lists in a different order each time (atomics), so wait for that reader first
    // (granite MoE: gate and up products follow each other with no tensor conflict, PPL wrong and varying)
    dev.barrier_pending = !dev.no_barrier;
    ggml_d3d12_dispatch(dev, prep, { bi.elem_offset, (uint32_t) (ids->nb[1] / 4), n_used, n_tokens, n_experts, list_base },
                        { bi.va, scratch_va }, 1);

    std::string define = "SRC0_";
    define += ggml_type_name(as->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    std::vector<std::string> tdefs = { define, "MMID" };
    if (ggml_d3d12_iq_split(dev, as->type)) {
        tdefs.push_back("IQ_SPLIT_ON");   // exp848
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "mul_mat_tiled", hlsl_mul_mat_tiled, tdefs);

    const d3d12_binding b0 = ggml_d3d12_bind_tensor(as);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        t0 = ggml_type_size(as->type);

    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) dst->ne[0], 0u, (uint32_t) as->ne[0],
        (uint32_t) (as->nb[1] / t0), (uint32_t) (as->nb[2] / t0), 0u,
        (uint32_t) (src1->nb[1] / 4), (uint32_t) (src1->nb[2] / 4), 0u,
        1u, 1u, 1u, 1u,
        n_used, (uint32_t) src1->ne[1], (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), list_base,
    };
    // TILE_M in mul_mat_tiled.hlsl; workgroups past the real tile count do nothing
    const uint32_t tiles_m = CEIL_DIV((uint32_t) dst->ne[0], 64u);
    ggml_d3d12_dispatch(dev, pipeline, params, { b1.va, b0.va, bd.va, scratch_va }, tiles_m * max_tiles);
    return true;
}

static void ggml_d3d12_mul_mat_id_scalar(d3d12_device_ctx & dev, ggml_tensor * as, ggml_tensor * src1, ggml_tensor * ids,
                                          ggml_tensor * dst) {
    std::vector<std::string> defines = { as->type == GGML_TYPE_F32 ? "SRC0_F32" : as->type == GGML_TYPE_F16 ? "SRC0_F16" : "SRC0_BF16" };
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "mul_mat_id_scalar", hlsl_mul_mat_id_scalar, defines);
    const d3d12_binding b0 = ggml_d3d12_bind_tensor(as);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bi = ggml_d3d12_bind_tensor(ids);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        t0 = ggml_type_size(as->type);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset, bi.elem_offset,
        (uint32_t) as->ne[0], (uint32_t) dst->ne[0], (uint32_t) ids->ne[0],
        (uint32_t) (as->nb[1] / t0), (uint32_t) (as->nb[2] / t0),
        (uint32_t) (src1->nb[1] / 4), (uint32_t) (src1->nb[2] / 4), (uint32_t) src1->ne[1],
        (uint32_t) (ids->nb[1] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va, bi.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_mul_mat_id(d3d12_device_ctx & dev, ggml_tensor * as, ggml_tensor * src1, ggml_tensor * ids,
                                  ggml_tensor * dst) {
    if (ggml_d3d12_mul_mat_scalar_needed(as)) {
        ggml_d3d12_mul_mat_id_scalar(dev, as, src1, ids, dst);
        return;
    }
    std::string define = "SRC0_";
    define += ggml_type_name(as->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    const uint32_t units = (uint32_t) (ggml_is_quantized(as->type) ? as->ne[0] / 32 : as->ne[0] / 4);
    uint32_t       tpr   = 1;
    while (tpr < units && tpr < D3D12_WG_SIZE && tpr < ggml_d3d12_tpr_cap(dev, units, as->type)) {
        tpr *= 2;
    }
    if (ggml_d3d12_mul_mat_id_tiled(dev, as, src1, ids, dst)) {
        return;
    }
    std::vector<std::string> defines = { define, "TPR=" + std::to_string(tpr), "N_MATS=1", "MMID" };
    // exp1575: these products always ran the general column loop. GGML_D3D12_MMID_FAST=1 takes the one-column kernels,
    // 2 also the split kernel of the MTT S80 (see ggml_d3d12_mul_mat_vec)
    static const char * fast_env_var = getenv("GGML_D3D12_MMID_FAST");
    const int fast_env = ggml_d3d12_switch(dev, fast_env_var, GGML_D3D12_MTT_MMID_FAST, GGML_D3D12_INTEL_MMID_FAST);
    const bool     fast  = fast_env != 0 && as->type != GGML_TYPE_F32 && src1->type == GGML_TYPE_F32;
    const bool     split = fast && fast_env == 2 && dev.vendor_id == 0x1ED5 &&
                           (as->type == GGML_TYPE_Q4_K || as->type == GGML_TYPE_Q4_0 || as->type == GGML_TYPE_Q5_K || as->type == GGML_TYPE_Q6_K);
    const uint32_t split_m = as->ne[1] * ggml_nelements(ids) <= 2048 ? 1u : 2u;
    if (fast) {
        defines.push_back("ONE_COL");
        if (as->type == GGML_TYPE_Q6_K) {
            defines.push_back("Q6K_V2");
        }
    }
    if (split) {
        static const char * nosh_var = getenv("GGML_D3D12_MV_SPLIT_NOSH");
        const bool nosh = ggml_d3d12_switch(dev, nosh_var, GGML_D3D12_MTT_MV_SPLIT_NOSH) != 0;
        if (nosh) {
            defines.push_back("SPLIT_NOSH");
        }
        const uint32_t split_s = split_m == 1 ? 4u : 2u;
        defines.push_back("SPLIT_S=" + std::to_string(split_s));
        defines.push_back("SPLIT_M=" + std::to_string(split_m));
        defines.push_back("WG_SIZE=" + std::to_string(128 * split_s));
    }
    if (ggml_d3d12_iq_gs(dev, as->type)) {
        defines.push_back("IQ_GS");
    }
    ggml_d3d12_iq_nosh(dev, defines, as->type);
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "mul_mat_vec", hlsl_mul_mat_vec, defines);

    const d3d12_binding b0 = ggml_d3d12_bind_tensor(as);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bi = ggml_d3d12_bind_tensor(ids);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        t0 = ggml_type_size(as->type);
    const size_t        t1 = ggml_type_size(src1->type);

    std::vector<uint32_t> params = {
        b1.elem_offset, 1u, (uint32_t) as->ne[0],
        (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        1u, 1u, 1u, 1u,
        0u,                              // col0
        (uint32_t) ids->ne[1], 0u,       // wg_start_1 carries the token count for MMID, wg_start_2 unused
    };
    // matrix slot 0 describes the expert matrices; slots 1 and 2 stay empty
    params.insert(params.end(), {
        b0.elem_offset, bd.elem_offset, (uint32_t) as->ne[1],
        (uint32_t) (as->nb[1] / t0), (uint32_t) (as->nb[2] / t0), (uint32_t) (as->nb[3] / t0),
        0u, bd.elem_offset, 1u, 1u, 1u, 0u, 0u, 0u,
    });
    for (int i = 0; i < 28; i++) {
        params.push_back(0);
    }
    params.insert(params.end(), {
        bi.elem_offset, (uint32_t) (ids->nb[1] / 4), (uint32_t) ids->ne[0], (uint32_t) src1->ne[1],
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
    });

    const uint32_t rows_per_wg = split ? 16u * split_m : D3D12_WG_SIZE / tpr;
    const uint32_t total_wg    = CEIL_DIV((uint32_t) as->ne[1], rows_per_wg) *
                                 (uint32_t) (ids->ne[0] * ids->ne[1]);
    ggml_d3d12_dispatch(dev, pipeline, params, { b1.va, b0.va, bd.va, bd.va, bi.va }, total_wg);
}

static void ggml_d3d12_mul_mat(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    ggml_d3d12_mul_mat_group(dev, src1, { { src0, dst, nullptr } });
}

// can `add_node` (an ADD consuming `mm`) be folded into the matvec that produces `mm`? returns the addend
static ggml_tensor * ggml_d3d12_fusable_addend(const ggml_tensor * mm, const ggml_tensor * add_node) {
    if (add_node->src[0] != mm && add_node->src[1] != mm) {
        return nullptr;
    }
    ggml_tensor * other = add_node->src[0] == mm ? add_node->src[1] : add_node->src[0];
    if (other == mm || other->type != GGML_TYPE_F32 || other->nb[0] != sizeof(float) || other->ne[0] != mm->ne[0]) {
        return nullptr;
    }
    // ggml_add broadcasts src1 onto src0: when mm is src1, the shapes must match outright
    if (add_node->src[1] == mm && !ggml_are_same_shape(mm, other)) {
        return nullptr;
    }
    for (int d = 1; d < 4; d++) {
        if (other->ne[d] != 1 && other->ne[d] != mm->ne[d]) {
            return nullptr;
        }
    }
    if (add_node->type != GGML_TYPE_F32 || !ggml_is_contiguous(add_node)) {
        return nullptr;
    }
    return other;
}

// exp1567: MUL_MAT at node i with F16 weights in the big tile, followed by the ADD of a bias and / or the ADD of a residual: returns the nodes
// that one dispatch covers (1 = nothing fused). GGML_D3D12_FUSE_BIAS=1 turns it on.
static int ggml_d3d12_tiled_addends(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i, ggml_tensor *& bias, ggml_tensor *& res) {
    static const char * on_var = getenv("GGML_D3D12_FUSE_BIAS");
    const bool on = ggml_d3d12_switch(dev, on_var, GGML_D3D12_MTT_FUSE_BIAS, GGML_D3D12_INTEL_FUSE_BIAS) != 0;
    static const bool other = getenv("GGML_D3D12_BIGTILE") || getenv("GGML_D3D12_BT_F16") || getenv("GGML_D3D12_BT_MIN");   // tile choice forced by hand
    ggml_tensor * mm = cgraph->nodes[i];
    if (!on || other || !GGML_D3D12_BIGTILE || dev.no_fuse || mm->src[0]->type != GGML_TYPE_F16 || mm->src[0]->ne[0] % 32 != 0 || mm->ne[1] < (dev.vendor_id == 0x1ED5 ? 16 : 128)) {
        return 1;
    }
    const auto separate = [&](const ggml_tensor * out) {
        return !ggml_d3d12_ranges_overlap(out, mm->src[0]) && !ggml_d3d12_ranges_overlap(out, mm->src[1]);
    };
    int n = 1;
    if (ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD })) {
        ggml_tensor * add = cgraph->nodes[i + 1];
        ggml_tensor * b   = ggml_d3d12_fusable_addend(mm, add);
        if (b && ggml_nrows(b) == 1 && separate(add) && !ggml_d3d12_ranges_overlap(add, b)) {
            bias = b;
            n    = 2;
        }
    }
    if (n == 1 ? ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD }) : ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_ADD })) {
        ggml_tensor * prev = cgraph->nodes[i + n - 1];
        ggml_tensor * add  = cgraph->nodes[i + n];
        ggml_tensor * r    = ggml_d3d12_fusable_addend(prev, add);
        // the residual may be the memory of the sum itself: every element is read by the thread that writes it
        if (r && ggml_are_same_shape(r, add) && ggml_is_contiguous(r) && separate(add) && (r->data == add->data || !ggml_d3d12_ranges_overlap(add, r)) &&
            (!bias || !ggml_d3d12_ranges_overlap(add, bias))) {
            res = r;
            n++;
        }
    }
    return n;
}

// exp1577: one product + ADD (mats, up to node j - 1) with the RMS_NORM + MUL of the sum right behind it: returns 2 when the split kernel can do
// all of it, GGML_D3D12_FUSE_NORM=1 turns it on. The result may lie on the inputs of the product: every group is done reading them by then
static ggml_tensor * ggml_d3d12_rms_norm_mul_weight(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i);
// exp1608: weight types of the split matrix-vector kernel; Q8_0 with GGML_D3D12_MV_SPLIT_Q8=1
static bool ggml_d3d12_split_type(d3d12_device_ctx & dev, ggml_type t) {
    static const char * q8_var = getenv("GGML_D3D12_MV_SPLIT_Q8");
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
           (t == GGML_TYPE_Q8_0 && ggml_d3d12_switch(dev, q8_var, GGML_D3D12_MTT_MV_SPLIT_Q8) != 0);
}
// exp1624: columns of t (a result of the split matrix-vector kernel) when one dispatch covers all of them: 1, or 2..8 with GGML_D3D12_MV_SPLIT_NC=1 or 2. 0 = no.
// Not with 3: the joined gate/up product of several columns needs the wide group shape, which is slower (exp1663)
static bool ggml_d3d12_split_cols(d3d12_device_ctx & dev, const ggml_tensor * t) {
    static const char * nc_var = getenv("GGML_D3D12_MV_SPLIT_NC");
    static const bool   other  = getenv("GGML_D3D12_MV_NC") || getenv("GGML_D3D12_MV_PERCOL");   // column kernels chosen by hand
    const int           nc     = ggml_d3d12_switch(dev, nc_var, GGML_D3D12_MTT_MV_SPLIT_NC);
    return ggml_nrows(t) == 1 || (!other && dev.vendor_id == 0x1ED5 && t->ne[1] <= 8 && ggml_nrows(t) == t->ne[1] && (nc == 1 || nc == 2));
}

static int ggml_d3d12_fusable_norm(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int j, const ggml_tensor * src1, const std::vector<d3d12_mat_slot> & mats, d3d12_norm_tail & tail) {
    static const char * on_var = getenv("GGML_D3D12_FUSE_NORM");
    const bool on = ggml_d3d12_switch(dev, on_var, GGML_D3D12_MTT_FUSE_NORM) != 0;
    static const int  split_env = [] { const char * e = getenv("GGML_D3D12_MV_SPLIT"); return e ? atoi(e) : 1; }();
    static const bool rpt2      = [] { const char * e = getenv("GGML_D3D12_MV_RPT"); return e && atoi(e) == 2; }();
    if (!on || rpt2 || dev.no_fuse || !(split_env == 2 || (split_env == 1 && dev.vendor_id == 0x1ED5)) || mats.size() != 1 || !mats[0].add || j + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor *   sum  = mats[0].dst;
    ggml_tensor *   norm = cgraph->nodes[j];
    const ggml_type t    = mats[0].src0->type;
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != sum || !ggml_d3d12_split_cols(dev, sum) || src1->type != GGML_TYPE_F32 || !ggml_d3d12_split_type(dev, t) ||
        (norm->flags & sum->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_is_contiguous(sum) || sum->ne[0] > 65536) {
        return 0;
    }
    ggml_tensor * w   = ggml_d3d12_rms_norm_mul_weight(dev, cgraph, j);
    ggml_tensor * mul = cgraph->nodes[j + 1];
    if (!w || ggml_nrows(w) != 1 || !ggml_is_contiguous(mul) || ggml_d3d12_ranges_overlap(mul, sum) || ggml_d3d12_ranges_overlap(mul, w)) {
        return 0;
    }
    tail = { w, mul, ggml_get_op_params_f32(norm, 0) };
    return 2;
}

// exp1564: a gate and an up product (nodes i, i + 1) whose only reader is the SWIGLU / GEGLU at node i + 2: one dispatch writes the GLU result.
// Only for the split matrix-vector kernel (one column, Moore Threads). GGML_D3D12_FUSE_GLU=1 turns it on.
// Returns 0 (not fused), 1 (SWIGLU) or 2 (GEGLU) and then changes mats to { gate, up } with the GLU node as dst.
static int ggml_d3d12_fusable_glu(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i, int j, ggml_tensor * src1, std::vector<d3d12_mat_slot> & mats) {
    static const char * on_var = getenv("GGML_D3D12_FUSE_GLU");
    const bool on = ggml_d3d12_switch(dev, on_var, GGML_D3D12_MTT_FUSE_GLU, GGML_D3D12_INTEL_FUSE_GLU) != 0;
    static const int  split_env = [] { const char * e = getenv("GGML_D3D12_MV_SPLIT"); return e ? atoi(e) : 1; }();
    static const bool rpt2      = [] { const char * e = getenv("GGML_D3D12_MV_RPT"); return e && atoi(e) == 2; }();
    if (!on || rpt2 || dev.no_fuse || !(split_env == 2 || (split_env == 1 && dev.vendor_id == 0x1ED5)) || mats.size() != 2 || j != i + 2 ||
        mats[0].add || mats[1].add || j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_GLU) {
        return 0;
    }
    ggml_tensor *     glu = cgraph->nodes[j];
    const ggml_glu_op op  = ggml_get_glu_op(glu);
    const ggml_type   t   = mats[0].src0->type;
    if ((op != GGML_GLU_OP_SWIGLU && op != GGML_GLU_OP_GEGLU) || !glu->src[1] || !ggml_d3d12_split_cols(dev, glu) || glu->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
        !ggml_d3d12_split_type(dev, t) || !ggml_is_contiguous(glu) ||
        !ggml_are_same_shape(mats[0].dst, mats[1].dst) || ggml_d3d12_ranges_overlap(glu, src1) ||
        !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { i + 2 })) {
        return 0;
    }
    if (glu->src[0] == mats[1].dst && glu->src[1] == mats[0].dst) {
        std::swap(mats[0], mats[1]);
    } else if (glu->src[0] != mats[0].dst || glu->src[1] != mats[1].dst) {
        return 0;
    }
    mats[0].dst = mats[1].dst = glu;
    return op == GGML_GLU_OP_SWIGLU ? 1 : 2;
}

// exp1589: MUL_MAT at node i with F16 weights in the big tile, whose rows are gate|up, and the GLU over the two halves of its result right
// behind it: one dispatch writes the GLU result. Returns 0 (not fused), 1 (SWIGLU) or 2 (GEGLU). GGML_D3D12_FUSE_GLU=1 turns it on.
static int ggml_d3d12_tiled_glu(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    static const char * on_var = getenv("GGML_D3D12_FUSE_GLU");
    const bool on = ggml_d3d12_switch(dev, on_var, GGML_D3D12_MTT_FUSE_GLU, GGML_D3D12_INTEL_FUSE_GLU) != 0;
    static const bool other = getenv("GGML_D3D12_BIGTILE") || getenv("GGML_D3D12_BT_F16") || getenv("GGML_D3D12_BT_MIN");   // tile choice forced by hand
    ggml_tensor * mm = cgraph->nodes[i];
    if (!on || other || !GGML_D3D12_BIGTILE || dev.no_fuse || mm->src[0]->type != GGML_TYPE_F16 || mm->src[0]->ne[0] % 32 != 0 || mm->ne[0] % 2 != 0 ||
        mm->ne[1] < (dev.vendor_id == 0x1ED5 ? 16 : 128) || !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_GLU }, { i + 1 })) {   // not ggml_can_fuse: the GLU is half as wide
        return 0;
    }
    ggml_tensor *     glu = cgraph->nodes[i + 1];
    const ggml_glu_op op  = ggml_get_glu_op(glu);
    if ((op != GGML_GLU_OP_SWIGLU && op != GGML_GLU_OP_GEGLU) || glu->src[0] != mm || glu->src[1] || ggml_get_op_params_i32(glu, 1) != 0 ||
        glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || ggml_d3d12_ranges_overlap(glu, mm->src[0]) || ggml_d3d12_ranges_overlap(glu, mm->src[1])) {
        return 0;
    }
    return op == GGML_GLU_OP_SWIGLU ? 1 : 2;
}

// exp1597: MUL_MAT at node i with F16 weights in the big tile, whose rows are heads, and a plain NeoX ROPE over all of them, or in place over the
// first ones: the product turns the pairs before it writes them. Returns the nodes consumed (0 = not fused). GGML_D3D12_FUSE_ROPE=1 turns it on.
static bool ggml_d3d12_is_noop(const ggml_tensor * node);
static int ggml_d3d12_tiled_rope(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i, d3d12_tile_fuse & fuse) {
    static const char * on_var = getenv("GGML_D3D12_FUSE_ROPE");
    const bool on = ggml_d3d12_switch(dev, on_var, GGML_D3D12_MTT_FUSE_ROPE, GGML_D3D12_INTEL_FUSE_ROPE) != 0;
    static const bool other = getenv("GGML_D3D12_BIGTILE") || getenv("GGML_D3D12_BT_F16") || getenv("GGML_D3D12_BT_MIN");   // tile choice forced by hand
    ggml_tensor * mm = cgraph->nodes[i];
    if (!on || other || !GGML_D3D12_BIGTILE || dev.no_fuse || mm->src[0]->type != GGML_TYPE_F16 || mm->src[0]->ne[0] % 32 != 0 || mm->ne[2] != 1 || mm->ne[3] != 1 ||
        mm->ne[1] < (dev.vendor_id == 0x1ED5 ? 16 : 128) || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && j - i <= 4 && ggml_d3d12_is_noop(cgraph->nodes[j])) {
        j++;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_ROPE) {
        return 0;
    }
    int iv = j - 1;   // the heads: a view or reshape of the product
    while (iv > i && cgraph->nodes[iv] != cgraph->nodes[j]->src[0]) {
        iv--;
    }
    if (iv == i || cgraph->nodes[iv]->src[0] != mm) {
        return 0;
    }
    ggml_tensor * v = cgraph->nodes[iv], * rope = cgraph->nodes[j], * pos = rope->src[1];
    const int64_t hd = v->ne[0], m = mm->ne[0];
    if ((hd != 16 && hd != 32 && hd != 64) || m % hd != 0 || hd * v->ne[1] > m || v->ne[2] != mm->ne[1] || v->ne[3] != 1 || v->nb[0] != sizeof(float) ||
        v->nb[1] != hd * sizeof(float) || v->nb[2] != mm->nb[1] || v->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32 || rope->src[2] || !(rope->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) || pos->ne[0] < mm->ne[1] || ggml_get_op_params_i32(rope, 1) != hd || ggml_get_op_params_i32(rope, 2) != GGML_ROPE_TYPE_NEOX ||
        ggml_get_op_params_i32(rope, 15) != 0 || ggml_get_op_params_f32(rope, 6) != 1.0f || ggml_get_op_params_f32(rope, 7) != 0.0f || ggml_get_op_params_f32(rope, 8) != 1.0f) {
        return 0;
    }
    const auto same = [](const ggml_tensor * a, const ggml_tensor * b) {
        const d3d12_binding x = ggml_d3d12_bind_tensor(a), y = ggml_d3d12_bind_tensor(b);
        return x.va == y.va && x.elem_offset == y.elem_offset;
    };
    if (!same(v, mm)) {
        return 0;
    }
    if (same(rope, mm)) {   // in place: nothing runs between the two, so nobody can see the product before the turn
        if (rope->nb[1] != v->nb[1] || rope->nb[2] != v->nb[2]) {
            return 0;
        }
        fuse.out = mm;
    } else {
        if (hd * v->ne[1] != m || !ggml_is_contiguous(rope) || !ggml_node_has_n_uses(cgraph, i, 1) || ggml_node_get_use_count(cgraph, iv) != 1 || (v->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_d3d12_ranges_overlap(rope, mm->src[0]) || ggml_d3d12_ranges_overlap(rope, mm->src[1])) {
            return 0;
        }
        fuse.out = rope;
    }
    if (ggml_d3d12_ranges_overlap(fuse.out, pos)) {
        return 0;
    }
    fuse.rope = rope;
    return j - i + 1;
}

// Everything behind the product at node i that the F16 big tile takes along: a GLU, or bias and / or residual, or [bias and] an activation
// (exp1592, GGML_D3D12_FUSE_POSTACT=1). Returns the nodes of the dispatch (1 = the product alone) and fills fuse
static int ggml_d3d12_tiled_tail(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i, d3d12_tile_fuse & fuse) {
    static const char * act_on_var = getenv("GGML_D3D12_FUSE_POSTACT");
    const bool act_on = ggml_d3d12_switch(dev, act_on_var, GGML_D3D12_MTT_FUSE_POSTACT) != 0;
    static const bool other  = getenv("GGML_D3D12_BIGTILE") || getenv("GGML_D3D12_BT_F16") || getenv("GGML_D3D12_BT_MIN");   // tile choice forced by hand
    if (const int glu = ggml_d3d12_tiled_glu(dev, cgraph, i)) {
        fuse.act = glu == 1 ? "BT_SWIGLU" : "BT_GEGLU";
        fuse.out = cgraph->nodes[i + 1];
        return 2;
    }
    if (const int nr = ggml_d3d12_tiled_rope(dev, cgraph, i, fuse)) {
        return nr;
    }
    int n = ggml_d3d12_tiled_addends(dev, cgraph, i, fuse.bias, fuse.res);
    ggml_tensor * mm = cgraph->nodes[i];
    fuse.out = cgraph->nodes[i + n - 1];
    if (!act_on || other || !GGML_D3D12_BIGTILE || dev.no_fuse || fuse.res || mm->src[0]->type != GGML_TYPE_F16 || mm->src[0]->ne[0] % 32 != 0 ||
        mm->ne[1] < (dev.vendor_id == 0x1ED5 ? 16 : 128) ||
        !(n == 1 ? ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY }) : ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY }))) {
        return n;
    }
    ggml_tensor * act = cgraph->nodes[i + n];
    const char *  def = nullptr;
    switch (ggml_get_unary_op(act)) {
        case GGML_UNARY_OP_GELU_ERF: def = "BT_GELU_ERF"; break;
        case GGML_UNARY_OP_GELU:     def = "BT_GELU";     break;
        case GGML_UNARY_OP_RELU:     def = "BT_RELU";     break;
        case GGML_UNARY_OP_SILU:     def = "BT_SILU";     break;
        default: break;
    }
    if (!def || act->type != GGML_TYPE_F32 || !ggml_is_contiguous(act) || ggml_d3d12_ranges_overlap(act, mm->src[0]) || ggml_d3d12_ranges_overlap(act, mm->src[1]) ||
        (fuse.bias && ggml_d3d12_ranges_overlap(act, fuse.bias))) {
        return n;
    }
    fuse.act = def;
    fuse.out = act;
    return n + 1;
}

// exp1590, exp1592: RMS_NORM or NORM at node i, MUL by one row, up to two ADDs of one row, all read only by the big f16 product behind them: the
// product normalises its columns while it stages them, and takes its own tail along. Returns the nodes consumed (0 = not fused), mm_i = the
// node of the product. GGML_D3D12_FUSE_PRENORM=1 turns it on.
static int ggml_d3d12_tiled_prenorm(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i, d3d12_tile_fuse & fuse, int & mm_i) {
    static const char * on_var = getenv("GGML_D3D12_FUSE_PRENORM");
    const bool on = ggml_d3d12_switch(dev, on_var, GGML_D3D12_MTT_FUSE_PRENORM) != 0;
    static const bool other = getenv("GGML_D3D12_BIGTILE") || getenv("GGML_D3D12_BT_F16") || getenv("GGML_D3D12_BT_MIN");   // tile choice forced by hand
    if (!on || other || !GGML_D3D12_BIGTILE || dev.no_fuse) {
        return 0;
    }
    ggml_tensor * norm = cgraph->nodes[i];
    ggml_tensor * x    = norm->src[0];
    ggml_tensor * prev = norm;
    ggml_tensor * rows[3] = {};
    ggml_op       ops[5]  = { norm->op };
    int           j       = i + 1;
    for (; j < cgraph->n_nodes && j - i <= 3; j++) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op != (j == i + 1 ? GGML_OP_MUL : GGML_OP_ADD) || (t->src[0] != prev && t->src[1] != prev)) {
            break;
        }
        ggml_tensor * r = t->src[0] == prev ? t->src[1] : t->src[0];
        if (r == prev || t->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || r->nb[0] != sizeof(float) || ggml_nrows(r) != 1 || !ggml_are_same_shape(t, norm) || r->ne[0] != norm->ne[0]) {
            break;
        }
        rows[j - i - 1] = r;
        ops[j - i]      = t->op;
        prev            = t;
    }
    if (!rows[0] || j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_MUL_MAT || cgraph->nodes[j]->src[1] != prev || cgraph->nodes[j]->src[2] || cgraph->nodes[j]->src[3]) {
        return 0;
    }
    ggml_tensor * mm = cgraph->nodes[j];
    ggml_tensor * a  = mm->src[0];
    ops[j - i] = GGML_OP_MUL_MAT;
    int idx[5];
    for (int q = 0; q <= j - i; q++) {
        idx[q] = i + q;
    }
    if (a->type != GGML_TYPE_F16 || a->ne[0] % 32 != 0 || mm->ne[1] < (dev.vendor_id == 0x1ED5 ? 16 : 128) || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
        !ggml_d3d12_use_tiled(dev, a, x, mm) || !ggml_can_fuse_subgraph_ext(cgraph, idx, j - i + 1, ops, &j, 1)) {
        return 0;
    }
    d3d12_tile_fuse f;
    const int       n = ggml_d3d12_tiled_tail(dev, cgraph, j, f);
    for (const ggml_tensor * t : { (const ggml_tensor *) x, (const ggml_tensor *) a, (const ggml_tensor *) rows[0], (const ggml_tensor *) rows[1], (const ggml_tensor *) rows[2] }) {
        if (t && ggml_d3d12_ranges_overlap(f.out, t)) {
            return 0;
        }
    }
    fuse          = f;
    fuse.norm_w   = rows[0];
    fuse.norm_b   = rows[1];
    fuse.norm_b2  = rows[2];
    fuse.center   = norm->op == GGML_OP_NORM;
    fuse.norm_eps = ggml_get_op_params_f32(norm, 0);
    mm_i          = j;
    return j - i + n;
}

// encode the MUL_MAT at node i together with up to two following MUL_MATs that share src1, each with its
// optional bias/residual ADD; returns the number of graph nodes consumed
static int ggml_d3d12_encode_mul_mat_group(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * first = cgraph->nodes[i];
    ggml_tensor * src1  = first->src[1];
    if (ggml_d3d12_mul_mat_scalar_needed(first->src[0])) {
        ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 1);
        ggml_d3d12_mul_mat(dev, first->src[0], src1, first);
        return 1;
    }
    // long prompts: the tiled kernel alone, no grouping or ADD fusion (the matvec path made pp512 7x slower on the S80)
    if (ggml_d3d12_use_tiled(dev, first->src[0], src1, first)) {
        d3d12_tile_fuse fuse;
        const int       n = ggml_d3d12_tiled_tail(dev, cgraph, i, fuse);
        ggml_d3d12_group_barrier(dev, cgraph->nodes + i, n);
        ggml_d3d12_mul_mat_tiled(dev, first->src[0], src1, first, fuse);
        return n;
    }
    // exp1609: the same for float weights whose K is not a multiple of 32 (GGML_D3D12_TILED_TAIL=2): 4 columns per dispatch otherwise
    if (ggml_d3d12_use_tiled_tail(dev, first->src[0], src1, first)) {
        ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 1);
        ggml_d3d12_mul_mat_tiled(dev, first->src[0], src1, first);
        return 1;
    }
    std::vector<d3d12_mat_slot> mats;
    int j = i;
    // exp160: N_MATS=2 was slower than two single matvecs on Intel (exp159); RX tg -2% without fusion (exp170)
    const size_t max_mats = (dev.no_fuse || dev.vendor_id == 0x8086) ? 1 : 3;
    while (j < cgraph->n_nodes && mats.size() < max_mats) {
        ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT || node->src[2] || node->src[3] || node->src[1] != src1 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) != (first->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) ||
            node->src[0]->type != first->src[0]->type || node->src[0]->ne[0] != first->src[0]->ne[0] ||
            node->src[0]->ne[2] != first->src[0]->ne[2] || node->src[0]->ne[3] != first->src[0]->ne[3] ||
            node->src[0]->nb[0] != ggml_type_size(node->src[0]->type)) {
            break;
        }
        bool independent = true;
        for (const auto & m : mats) {
            independent = independent && node->src[0] != m.dst;
        }
        if (!independent) {
            break;
        }
        d3d12_mat_slot slot = { node->src[0], node, nullptr };
        int consumed = 1;
        if (!dev.no_fuse && ggml_can_fuse(cgraph, j, { GGML_OP_MUL_MAT, GGML_OP_ADD })) {
            ggml_tensor * addend = dev.gdn_skip.count(cgraph->nodes[j + 1]) ? nullptr : ggml_d3d12_fusable_addend(node, cgraph->nodes[j + 1]);
            // b += mul_mat(a, b): the fused kernel would overwrite src1 while other workgroups still read it
            bool ok = addend != nullptr && addend != node->src[1] && cgraph->nodes[j + 1]->data != node->src[1]->data;
            for (const auto & m : mats) {
                ok = ok && addend != m.dst && addend != m.src0;
            }
            if (ok) {
                slot.dst = cgraph->nodes[j + 1];
                slot.add = addend;
                consumed = 2;
            }
        }
        mats.push_back(slot);
        j += consumed;
    }
    if (mats.empty()) {
        // first node did not pass the group checks (e.g. non-contiguous dst): plain path
        ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 1);
        ggml_d3d12_mul_mat(dev, first->src[0], src1, first);
        return 1;
    }
    d3d12_norm_tail tail;
    if (const int n = ggml_d3d12_fusable_norm(dev, cgraph, j, src1, mats, tail)) {
        ggml_d3d12_group_barrier(dev, cgraph->nodes + i, j + n - i);
        ggml_d3d12_mul_mat_group(dev, src1, mats, 0, tail);
        return j + n - i;
    }
    if (const int glu = ggml_d3d12_fusable_glu(dev, cgraph, i, j, src1, mats)) {
        ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 3);
        ggml_d3d12_mul_mat_group(dev, src1, mats, glu);
        return 3;
    }
    ggml_d3d12_group_barrier(dev, cgraph->nodes + i, j - i);
    ggml_d3d12_mul_mat_group(dev, src1, mats);
    return j - i;
}

static const char * ggml_d3d12_float_type_define(ggml_type t, std::vector<std::string> & defines) {
    defines.push_back(t == GGML_TYPE_F16 ? "TYPE_F16" : "TYPE_F32");
    if (t == GGML_TYPE_F16) {
        defines.push_back("USE_16BIT");
    }
    return nullptr;
}

// rms_norm, optionally fused with a following MUL by `wgt` (then `dst` is the MUL node and `norm` the RMS_NORM node)
// or with a following SCALE by `post_scale` (then `dst` is the SCALE node);
// with `add` (needs `wgt`) the input is add->src[0] + add->src[1], written to `add` as well (fused ADD + RMS_NORM + MUL, `src` = add->src[0])
static void ggml_d3d12_rms_norm(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * norm, ggml_tensor * dst, ggml_tensor * wgt,
                                float post_scale = 1.0f, ggml_tensor * add = nullptr, ggml_tensor * gate = nullptr) {
    std::vector<std::string> defines;
    if (gate) {
        GGML_ASSERT(wgt && !add);
        defines.push_back("GATE_SILU");
    }
    if (wgt) {
        defines.push_back("FUSE_MUL");
    }
    if (add) {
        GGML_ASSERT(wgt && src == add->src[0]);
        defines.push_back("FUSE_ADD");
    }
    if (norm->op == GGML_OP_L2_NORM) {
        defines.push_back("L2_NORM");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "rms_norm", hlsl_rms_norm, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const d3d12_binding bw = wgt ? ggml_d3d12_bind_tensor(wgt) : bd;
    const d3d12_binding bb = add ? ggml_d3d12_bind_tensor(add->src[1]) : bd;
    const d3d12_binding ba = add ? ggml_d3d12_bind_tensor(add) : bd;
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset, (uint32_t) (src->nb[0] / 4),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(norm, 0)),
        bw.elem_offset,
        wgt ? (uint32_t) wgt->ne[1] : 1u, wgt ? (uint32_t) wgt->ne[2] : 1u, wgt ? (uint32_t) wgt->ne[3] : 1u,
        wgt ? (uint32_t) (wgt->nb[1] / 4) : 0u, wgt ? (uint32_t) (wgt->nb[2] / 4) : 0u, wgt ? (uint32_t) (wgt->nb[3] / 4) : 0u,
        ggml_d3d12_u32_from_f32(post_scale),
        add ? bb.elem_offset : 0u, add ? ba.elem_offset : 0u,
    };
    std::vector<D3D12_GPU_VIRTUAL_ADDRESS> uavs = { bs.va, bd.va };
    if (wgt) {
        uavs.push_back(bw.va);
    }
    if (add) {
        uavs.push_back(bb.va);
        uavs.push_back(ba.va);
    }
    if (gate) {
        const d3d12_binding bg = ggml_d3d12_bind_tensor(gate);
        params.insert(params.end(), { bg.elem_offset, (uint32_t) (gate->nb[1] / 4), (uint32_t) (gate->nb[2] / 4), (uint32_t) (gate->nb[3] / 4) });
        uavs.push_back(bg.va);
    }
    ggml_d3d12_dispatch(dev, pipeline, params, uavs, n_rows);
}

// ARGSORT and TOP_K share one kernel; TOP_K keeps the k largest (dst->ne[0]) in no particular order
static void ggml_d3d12_argsort(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    // exp970: small k over long rows (draft samplers: top_k 10 over a 248k vocab) in two passes, see topk_small.hlsl
    static const bool topk_small = [] { const char * e = getenv("GGML_D3D12_TOPK_SMALL"); return e ? atoi(e) != 0 : true; }();
    if (topk_small && dst->op == GGML_OP_TOP_K && src->ne[0] > 1024 && dst->ne[0] <= 32 && src->type == GGML_TYPE_F32) {
        const uint32_t ne0      = (uint32_t) src->ne[0];
        const uint32_t k        = (uint32_t) dst->ne[0];
        const uint32_t n_chunks = CEIL_DIV(ne0, (uint32_t) D3D12_WG_SIZE * 16);
        const uint32_t rows     = (uint32_t) ggml_nrows(src);
        if (n_chunks * k <= (uint32_t) D3D12_WG_SIZE * 32) {
            const size_t need = (size_t) rows * n_chunks * k * 8;
            if (!dev.collecting && need > dev.topk_scratch_size) {
                // commands already recorded may still use the old buffer: run them before it is replaced
                if (dev.dispatches_in_list > 0) {
                    ggml_d3d12_submit_and_wait(dev);
                    ggml_d3d12_begin(dev, true);
                }
                if (dev.uav_table && dev.topk_scratch) {
                    dev.va_map.erase(dev.topk_scratch->GetGPUVirtualAddress());
                }
                const size_t size = std::max(need, dev.topk_scratch_size * 2);
                dev.topk_scratch  = ggml_d3d12_create_buffer(dev, size, D3D12_HEAP_TYPE_DEFAULT, L"ggml_d3d12 topk scratch");
                GGML_ASSERT(dev.topk_scratch);
                dev.topk_scratch_size = size;
            }
            const D3D12_GPU_VIRTUAL_ADDRESS sc = dev.topk_scratch ? dev.topk_scratch->GetGPUVirtualAddress() : 0;
            // the scratch is not a tensor: the range tracking cannot see that an earlier TOP_K still reads it
            dev.barrier_pending = !dev.no_barrier;
            const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
            const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
            d3d12_pipeline & p1 = ggml_d3d12_get_pipeline(dev, "topk_small", hlsl_topk_small, {});
            d3d12_pipeline & p2 = ggml_d3d12_get_pipeline(dev, "topk_small", hlsl_topk_small, { "PASS2" });
            const std::vector<uint32_t> prm1 = { bs.elem_offset, 0u, ne0, k, n_chunks, rows, (uint32_t) src->ne[1], (uint32_t) src->ne[2],
                                                 (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4) };
            ggml_d3d12_dispatch(dev, p1, prm1, { bs.va, sc }, rows * n_chunks);
            const std::vector<uint32_t> prm2 = { 0u, bd.elem_offset, n_chunks * k, k, n_chunks, rows, (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
                                                 (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4) };
            ggml_d3d12_dispatch(dev, p2, prm2, { sc, bd.va }, rows);
            return;
        }
    }
    std::vector<std::string> defines;
    if (dst->op == GGML_OP_TOP_K || (ggml_sort_order) ggml_get_op_params_i32(dst, 0) == GGML_SORT_ORDER_DESC) {
        defines.push_back("SORT_DESC");
    }
    if (src->ne[0] > 1024) {
        // long rows: bitonic network on the index array, in dst (ARGSORT) or in a scratch buffer from which the
        // first k indices of every row are then copied to dst (TOP_K)
        const bool topk = dst->op == GGML_OP_TOP_K;
        std::vector<std::string> bdefs;
        if (!defines.empty()) {
            bdefs.push_back("SORT_DESC");
        }
        d3d12_pipeline & bp = ggml_d3d12_get_pipeline(dev, "argsort_bitonic", hlsl_argsort_bitonic, bdefs);
        const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
        const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
        const uint32_t ne0   = (uint32_t) src->ne[0];
        const uint32_t rows  = (uint32_t) ggml_nrows(src);
        uint32_t       np2   = 1;
        while (np2 < ne0) {
            np2 <<= 1;
        }
        D3D12_GPU_VIRTUAL_ADDRESS out_va = bd.va;
        uint32_t                  out_off = bd.elem_offset;
        if (topk) {
            const size_t need = (size_t) rows * ne0 * 4;
            if (!dev.collecting && need > dev.topk_scratch_size) {
                // commands already recorded may still use the old buffer: run them before it is replaced
                if (dev.dispatches_in_list > 0) {
                    ggml_d3d12_submit_and_wait(dev);
                    ggml_d3d12_begin(dev, true);
                }
                if (dev.uav_table && dev.topk_scratch) {
                    dev.va_map.erase(dev.topk_scratch->GetGPUVirtualAddress());
                }
                const size_t size = std::max(need, dev.topk_scratch_size * 2);
                dev.topk_scratch  = ggml_d3d12_create_buffer(dev, size, D3D12_HEAP_TYPE_DEFAULT, L"ggml_d3d12 topk scratch");
                GGML_ASSERT(dev.topk_scratch);
                dev.topk_scratch_size = size;
            }
            out_va  = dev.topk_scratch ? dev.topk_scratch->GetGPUVirtualAddress() : 0;
            out_off = 0;
            // the scratch is not a tensor: the range tracking cannot see that an earlier TOP_K still reads it
            dev.barrier_pending = !dev.no_barrier;
        }
        auto run = [&](uint32_t h, uint32_t flip, uint32_t mode, uint32_t total) {
            const std::vector<uint32_t> prm = { bs.elem_offset, out_off, (uint32_t) (src->nb[1] / 4), ne0,
                                                np2 / 2, h, flip, mode, total };
            ggml_d3d12_dispatch(dev, bp, prm, { bs.va, out_va }, CEIL_DIV(total, (uint32_t) D3D12_WG_SIZE));
        };
        run(1, 0, 0, rows * ne0);
        for (uint32_t k = 2; k <= np2; k <<= 1) {
            for (uint32_t h = k / 2; h >= 1; h >>= 1) {
                run(h, h == k / 2 ? 1u : 0u, 1, rows * (np2 / 2));
            }
        }
        if (topk) {
            // dst[r, i] = scratch[r, i] for i < k: a raw 4-byte copy of a k-wide view of the scratch rows
            const uint32_t k = (uint32_t) dst->ne[0];
            d3d12_pipeline & cp = ggml_d3d12_get_pipeline(dev, "cpy_raw_CH4_4", hlsl_cpy_raw, { "CH4", "TS=4" });
            const uint32_t n_out = (uint32_t) ggml_nelements(dst);
            const std::vector<uint32_t> prm = {
                n_out, 0u, bd.elem_offset,
                1u, ne0, ne0 * (uint32_t) src->ne[1], ne0 * (uint32_t) (src->ne[1] * src->ne[2]),
                (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
                k, (uint32_t) src->ne[1], (uint32_t) src->ne[2],
                k, (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
            };
            ggml_d3d12_dispatch(dev, cp, prm, { out_va, bd.va }, CEIL_DIV(n_out, (uint32_t) D3D12_WG_SIZE));
        }
        return;
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "argsort", hlsl_argsort, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(src);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset, (uint32_t) (src->nb[1] / 4), (uint32_t) src->ne[0], (uint32_t) dst->ne[0], 0, 0,
    };
    // every element is compared with its whole row: ne0^2 work per row, bounded per command list
    const uint64_t row_work = (uint64_t) src->ne[0] * (uint64_t) src->ne[0];
    const uint32_t chunk    = (uint32_t) std::max<uint64_t>(1, D3D12_FLASH_ATTN_WORK / row_work);
    const bool     big      = (uint64_t) n_rows * row_work > D3D12_FLASH_ATTN_WORK;
    for (uint32_t row0 = 0; row0 < n_rows; row0 += chunk) {
        params[5] = row0;
        params[6] = std::min(chunk, n_rows - row0);
        if (big && dev.dispatches_in_list > 0) {
            dev.n_flush_batch++;
            ggml_d3d12_submit_and_wait(dev);
            ggml_d3d12_begin(dev, true);
        }
        ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, params[6]);
    }
}

static void ggml_d3d12_repeat(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const size_t esz = ggml_type_size(dst->type);
    std::vector<std::string> defines;
    if (esz != 4) {
        defines.push_back("ELEM" + std::to_string(esz * 8));
    }
    const std::string name = esz == 4 ? "repeat" : "repeat_e" + std::to_string(esz * 8);
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, name.c_str(), hlsl_repeat, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / esz), (uint32_t) (src->nb[1] / esz), (uint32_t) (src->nb[2] / esz), (uint32_t) (src->nb[3] / esz),
        (uint32_t) (dst->nb[0] / esz), (uint32_t) (dst->nb[1] / esz), (uint32_t) (dst->nb[2] / esz), (uint32_t) (dst->nb[3] / esz),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_im2col(d3d12_device_ctx & dev, ggml_tensor * dst) {
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src    = dst->src[1];
    const int32_t *     op     = (const int32_t *) dst->op_params;
    const bool          is_2D  = op[6] == 1;

    std::vector<std::string> defines;
    if (dst->type == GGML_TYPE_F16) {
        defines = { "DST_F16", "USE_16BIT" };
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "im2col", hlsl_im2col, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[is_2D ? 3 : 2] / 4), (uint32_t) (src->nb[is_2D ? 2 : 1] / 4),
        is_2D ? (uint32_t) (src->nb[1] / 4) : 0u, (uint32_t) (src->nb[0] / 4),
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4], (uint32_t) op[5],
        (uint32_t) (is_2D ? src->ne[2] : src->ne[1]), (uint32_t) (is_2D ? src->ne[1] : 1), (uint32_t) src->ne[0],
        (uint32_t) (is_2D ? kernel->ne[1] : 1), (uint32_t) kernel->ne[0],
        (uint32_t) (is_2D ? dst->ne[2] : 1), (uint32_t) dst->ne[1], ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_im2col_3d(d3d12_device_ctx & dev, ggml_tensor * dst) {
    if (ggml_nelements(dst) == 0) {
        return;   // input with fewer than IC channels: N = ne[3] / IC = 0, nothing to compute
    }
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src    = dst->src[1];
    const int32_t *     op     = (const int32_t *) dst->op_params;
    const uint32_t      IC     = (uint32_t) op[9];

    std::vector<std::string> defines;
    if (dst->type == GGML_TYPE_F16) {
        defines = { "DST_F16", "USE_16BIT" };
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "im2col_3d", hlsl_im2col_3d, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      N  = (uint32_t) (src->ne[3] / IC);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[3] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[1] / 4),
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4],
        (uint32_t) op[5], (uint32_t) op[6], (uint32_t) op[7], (uint32_t) op[8],
        IC, (uint32_t) src->ne[2], (uint32_t) src->ne[1], (uint32_t) src->ne[0],
        (uint32_t) kernel->ne[2], (uint32_t) kernel->ne[1], (uint32_t) kernel->ne[0],
        (uint32_t) (dst->ne[3] / N), (uint32_t) dst->ne[2], (uint32_t) dst->ne[1], ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_upscale(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const int32_t mode_flags = ggml_get_op_params_i32(dst, 0);
    float sf0 = (float) dst->ne[0] / src->ne[0];
    float sf1 = (float) dst->ne[1] / src->ne[1];
    const float sf2 = (float) dst->ne[2] / src->ne[2];
    const float sf3 = (float) dst->ne[3] / src->ne[3];
    float pixel_offset = 0.5f;
    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        pixel_offset = 0.0f;
        sf0 = dst->ne[0] > 1 && src->ne[0] > 1 ? (float) (dst->ne[0] - 1) / (src->ne[0] - 1) : sf0;
        sf1 = dst->ne[1] > 1 && src->ne[1] > 1 ? (float) (dst->ne[1] - 1) / (src->ne[1] - 1) : sf1;
    }
    std::vector<std::string> defines;
    if ((mode_flags & 0xFF) == GGML_SCALE_MODE_BILINEAR && (mode_flags & GGML_SCALE_FLAG_ANTIALIAS)) {
        defines.push_back("ANTIALIAS");
    } else if ((mode_flags & 0xFF) == GGML_SCALE_MODE_BILINEAR) {
        defines.push_back("BILINEAR");
    }
    if ((mode_flags & 0xFF) == GGML_SCALE_MODE_BICUBIC) {
        defines.push_back("BICUBIC");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "upscale", hlsl_upscale, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / 4), (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], ne,
        ggml_d3d12_u32_from_f32(sf0), ggml_d3d12_u32_from_f32(sf1), ggml_d3d12_u32_from_f32(sf2), ggml_d3d12_u32_from_f32(sf3),
        ggml_d3d12_u32_from_f32(pixel_offset),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_pool_2d(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const int32_t * op = (const int32_t *) dst->op_params;
    std::vector<std::string> defines;
    if (src->type == GGML_TYPE_F16) {
        defines.push_back("SRC_F16");
    }
    if ((ggml_op_pool) op[0] == GGML_OP_POOL_MAX) {
        defines.push_back("POOL_MAX");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "pool_2d", hlsl_pool_2d, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) dst->ne[0], (uint32_t) dst->ne[1],
        (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4], (uint32_t) op[5], (uint32_t) op[6],
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// FILL: the memset kernel with the constant's bit pattern (f16: the half value twice per word)
static void ggml_d3d12_fill(d3d12_device_ctx & dev, ggml_tensor * dst) {
    const float c = ggml_get_op_params_f32(dst, 0);
    uint32_t pattern;
    if (dst->type == GGML_TYPE_F16) {
        const uint32_t h = ggml_fp32_to_fp16(c);
        pattern = h | (h << 16);
    } else {
        pattern = ggml_d3d12_u32_from_f32(c);
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "memset", hlsl_memset,
                                                        { "BYTES_PER_THREAD=" + std::to_string(D3D12_MEMSET_BYTES_PER_THREAD) });
    const size_t   offset = ggml_d3d12_tensor_offset(dst);
    const size_t   base   = offset & ~((size_t) D3D12_BINDING_ALIGNMENT - 1);
    const uint32_t rel    = (uint32_t) (offset - base);
    const uint32_t n      = (uint32_t) ggml_nbytes(dst);
    const uint32_t threads = CEIL_DIV(rel + n, (uint32_t) D3D12_MEMSET_BYTES_PER_THREAD);
    ggml_d3d12_dispatch(dev, pipeline, { rel, n, pattern }, { ggml_d3d12_tensor_va(dst) + base },
                        CEIL_DIV(threads, (uint32_t) D3D12_WG_SIZE));
}

// MEAN reuses the sum_rows kernel, which divides by the row length when MEAN is defined
static void ggml_d3d12_sum_rows(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst, bool mean = false) {
    std::vector<std::string> defines;
    if (mean) {
        defines.push_back("MEAN");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, mean ? "sum_rows_mean" : "sum_rows", hlsl_sum_rows, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(src);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], n_rows,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// SUM: every element of src into one scalar, a single workgroup walking the whole tensor
static void ggml_d3d12_sum(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "sum", hlsl_sum, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) ggml_nrows(src),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, 1);
}

// ARGMAX: index of the largest element of each row, one workgroup per row
static void ggml_d3d12_argmax(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "argmax", hlsl_argmax, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) src->ne[1];
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4),
        (uint32_t) src->ne[0], n_rows,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// ARANGE: no input tensor, dst[i] = start + step * i
static void ggml_d3d12_arange(d3d12_device_ctx & dev, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "arange", hlsl_arange, {});
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const float start = ggml_get_op_params_f32(dst, 0);
    const float step  = ggml_get_op_params_f32(dst, 2);
    const std::vector<uint32_t> params = {
        bd.elem_offset, ne, ggml_d3d12_u32_from_f32(start), ggml_d3d12_u32_from_f32(step),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// ROLL: cyclic shift along all four axes, one workgroup per destination row
static void ggml_d3d12_roll(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "roll", hlsl_roll, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], (uint32_t) dst->ne[3],
        (uint32_t) ggml_get_op_params_i32(dst, 0), (uint32_t) ggml_get_op_params_i32(dst, 1),
        (uint32_t) ggml_get_op_params_i32(dst, 2), (uint32_t) ggml_get_op_params_i32(dst, 3),
        n_rows,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// PAD: src copied into a larger dst at the left pads; outside, zero or a wrapped source element
static void ggml_d3d12_pad(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const bool circular = ggml_get_op_params_i32(dst, 8) != 0;
    std::vector<std::string> defines;
    if (circular) {
        defines.push_back("CIRCULAR");
    }
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, circular ? "pad_circular" : "pad", hlsl_pad, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    // Reduce circular offsets to one period before the shader's unsigned subtraction.
    auto left_pad = [&](int dim) {
        const int32_t pad = ggml_get_op_params_i32(dst, 2 * dim);
        const int64_t size = src->ne[dim];
        return (uint32_t) (circular && size > 0 ? (pad % size + size) % size : pad);
    };
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / 4), (uint32_t) (src->nb[1] / 4),
        (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], ne,
        left_pad(0), left_pad(1), left_pad(2), left_pad(3),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// PAD_REFLECT_1D: mirror the row into both margins, one workgroup per row
static void ggml_d3d12_pad_reflect_1d(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "pad_reflect_1d", hlsl_pad_reflect_1d, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) src->ne[0], (uint32_t) ggml_get_op_params_i32(dst, 0), n_rows,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// TIMESTEP_EMBEDDING: cos/sin ladder per input timestep, one workgroup per timestep
static void ggml_d3d12_timestep_embedding(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, "timestep_embedding", hlsl_timestep_embedding, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      dim        = (uint32_t) ggml_get_op_params_i32(dst, 0);
    const uint32_t      max_period = (uint32_t) ggml_get_op_params_i32(dst, 1);
    const uint32_t      ne00       = (uint32_t) src->ne[0];
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset, (uint32_t) (dst->nb[1] / 4),
        ne00, dim / 2, dim, ggml_d3d12_u32_from_f32(-logf((float) max_period)),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, ne00);
}

// SET / ACC: dst takes a copy of src0, then src1 lands in the view described by op_params.
// Two dispatches, because the copy has to be complete before the scatter overwrites part of it.
static void ggml_d3d12_set_acc(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                               ggml_tensor * dst, bool acc) {
    if (src0->data != dst->data) {
        ggml_d3d12_cpy(dev, src0, dst);
    }
    std::vector<std::string> defines;
    if (acc) {
        defines.push_back("ACC");
    }
    if (dst->type == GGML_TYPE_I32) {
        defines.push_back("RAW");
    }
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, acc ? "set_acc_add" : dst->type == GGML_TYPE_I32 ? "set_raw" : "set_acc", hlsl_set_acc, defines);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(src1);
    // the view strides and offset are byte counts in op_params; the kernel indexes in elements
    const std::vector<uint32_t> params = {
        b1.elem_offset, bd.elem_offset,
        (uint32_t) (src1->nb[1] / 4), (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) (ggml_get_op_params_i32(dst, 0) / 4), (uint32_t) (ggml_get_op_params_i32(dst, 1) / 4),
        (uint32_t) (ggml_get_op_params_i32(dst, 2) / 4), (uint32_t) (ggml_get_op_params_i32(dst, 3) / 4),
        (uint32_t) src1->ne[0], (uint32_t) src1->ne[1], (uint32_t) src1->ne[2],
        n_rows,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b1.va, bd.va }, n_rows);
}

// CUMSUM: inclusive prefix sum along each row
static void ggml_d3d12_cumsum(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "cumsum", hlsl_cumsum, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(src);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], n_rows,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// TRI: keep one triangle of each matrix, zero the rest
static void ggml_d3d12_tri(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "tri", hlsl_tri, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
        (uint32_t) ggml_get_op_params_i32(dst, 0),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// COUNT_EQUAL: number of positions where the two i32 tensors agree, into an i64 scalar
static void ggml_d3d12_count_equal(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                   ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "count_equal", hlsl_count_equal, {});
    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset * (uint32_t) ggml_type_size(dst->type),
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        (uint32_t) (src1->nb[1] / 4), (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        (uint32_t) ggml_nrows(src0),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, 1);
}

// LEAKY_RELU: negative inputs scaled by the slope in op_params
static void ggml_d3d12_leaky_relu(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    ggml_d3d12_float_type_define(dst->type, defines);
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "leaky_relu", hlsl_leaky_relu, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (dst->nb[1] / ts),
        (uint32_t) dst->ne[0], n_rows,
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// GROUP_NORM: one workgroup per (channel group, batch)
static void ggml_d3d12_group_norm(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "group_norm", hlsl_group_norm, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t n_channels = (uint32_t) src->ne[2];
    const uint32_t n_groups   = (uint32_t) ggml_get_op_params_i32(dst, 0);
    const uint32_t n_batches  = (uint32_t) src->ne[3];
    float eps;
    memcpy(&eps, (const int32_t *) dst->op_params + 1, sizeof(float));
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        n_channels, n_groups, CEIL_DIV(n_channels, n_groups), n_batches,
        ggml_d3d12_u32_from_f32(eps),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_groups * n_batches);
}

// DIAG: vector to diagonal matrix, one workgroup per destination row
static void ggml_d3d12_diag(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "diag", hlsl_diag, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// POOL_1D: sliding window along the row only
static void ggml_d3d12_pool_1d(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (src->type == GGML_TYPE_F16) {
        defines = { "SRC_F16", "USE_16BIT" };
    }
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, src->type == GGML_TYPE_F16 ? "pool_1d_f16" : "pool_1d",
                                hlsl_pool_1d, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const int32_t * opts   = (const int32_t *) dst->op_params;
    const uint32_t  n_rows = (uint32_t) ggml_nrows(src);
    const size_t    ts     = ggml_type_size(src->type);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (dst->nb[1] / 4),
        (uint32_t) src->ne[0], (uint32_t) dst->ne[0],
        (uint32_t) opts[1], (uint32_t) opts[2], (uint32_t) opts[3],
        (uint32_t) (opts[0] == GGML_OP_POOL_MAX ? 1 : 0),
        n_rows,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

static void ggml_d3d12_dsv4_hc_pre(d3d12_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * x = dst->src[0];
    ggml_tensor * w = dst->src[1];
    const bool gated = ggml_get_op_params_i32(dst, 1) != 0;

    std::vector<std::string> defines;
    if (gated) {
        defines.push_back("GATED");
    }
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, gated ? "dsv4_hc_pre_gated" : "dsv4_hc_pre", hlsl_dsv4_hc_pre, defines);
    const d3d12_binding bx = ggml_d3d12_bind_tensor(x);
    const d3d12_binding bw = ggml_d3d12_bind_tensor(w);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bx.elem_offset, bw.elem_offset, bd.elem_offset,
        (uint32_t) (x->nb[0] / 4), (uint32_t) (x->nb[1] / 4), (uint32_t) (x->nb[2] / 4),
        (uint32_t) (w->nb[0] / 4), (uint32_t) (w->nb[1] / 4), (uint32_t) (w->nb[2] / 4),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4),
        (uint32_t) x->ne[0], (uint32_t) x->ne[1],
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bx.va, bw.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// gate_raw != nullptr: the post weights are gate_out * sigmoid(gate_in * gate_raw) (fused chain), dst->src[2] is not read
static void ggml_d3d12_dsv4_hc_post(d3d12_device_ctx & dev, ggml_tensor * dst, ggml_tensor * gate_raw = nullptr,
                                    float gate_in = 1.0f, float gate_out = 1.0f) {
    ggml_tensor * x = dst->src[0];
    ggml_tensor * r = dst->src[1];
    ggml_tensor * p = gate_raw ? gate_raw : dst->src[2];
    ggml_tensor * c = dst->src[3];

    std::vector<std::string> defines;
    if (c) {
        defines.push_back("HAS_COMB");
    }
    if (gate_raw) {
        defines.push_back("GATE");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(
        dev, gate_raw ? (c ? "dsv4_hc_post_comb_gate" : "dsv4_hc_post_gate") : (c ? "dsv4_hc_post_comb" : "dsv4_hc_post"),
        hlsl_dsv4_hc_post, defines);
    const d3d12_binding bx = ggml_d3d12_bind_tensor(x);
    const d3d12_binding br = ggml_d3d12_bind_tensor(r);
    const d3d12_binding bp = ggml_d3d12_bind_tensor(p);
    // with no comb matrix the slot still has to be bound; the residual stands in and is never read
    const d3d12_binding bc = ggml_d3d12_bind_tensor(c ? c : r);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bx.elem_offset, br.elem_offset, bp.elem_offset, bc.elem_offset, bd.elem_offset,
        (uint32_t) (x->nb[0] / 4), (uint32_t) (x->nb[1] / 4),
        (uint32_t) (r->nb[0] / 4), (uint32_t) (r->nb[1] / 4), (uint32_t) (r->nb[2] / 4),
        (uint32_t) (p->nb[0] / 4), (uint32_t) (p->nb[1] / 4),
        (uint32_t) (c ? c->nb[0] / 4 : 0), (uint32_t) (c ? c->nb[1] / 4 : 0), (uint32_t) (c ? c->nb[2] / 4 : 0),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        (uint32_t) x->ne[0], (uint32_t) r->ne[1],
        ne, ggml_d3d12_u32_from_f32(gate_in), ggml_d3d12_u32_from_f32(gate_out),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bx.va, br.va, bp.va, bc.va, bd.va },
                        CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// exp1385: TOP_K_MASK, one workgroup per dst row (see hlsl/top_k_mask.hlsl)
static void ggml_d3d12_top_k_mask(d3d12_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * mask   = dst->src[0];
    ggml_tensor * top_k  = dst->src[1];
    ggml_tensor * score  = dst->src[2];
    ggml_tensor * blocks = dst->src[3];
    ggml_tensor * extra  = dst->src[4];

    const bool     f16  = dst->type == GGML_TYPE_F16;
    const uint32_t n_kv = (uint32_t) mask->ne[0];
    const uint32_t ts   = (uint32_t) ggml_type_size(dst->type);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);

    std::vector<std::string> defines;
    if (f16) {
        defines.push_back("F16");
        // whole-word fill when every dst row starts on a 4-byte boundary and holds whole words
        if (n_kv % 2 == 0 && bd.elem_offset % 2 == 0 && (dst->nb[1] % 4) == 0 && (dst->nb[2] % 4) == 0 && (dst->nb[3] % 4) == 0) {
            defines.push_back("ALIGNED");
        }
    }
    if (score) {
        defines.push_back("HAS_SCORE");
    }
    if (blocks) {
        defines.push_back("HAS_BLOCKS");
    }
    if (extra) {
        defines.push_back("HAS_EXTRA");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "top_k_mask", hlsl_top_k_mask, defines);

    const d3d12_binding bm  = ggml_d3d12_bind_tensor(mask);
    const d3d12_binding bk  = ggml_d3d12_bind_tensor(top_k);
    const d3d12_binding bs  = score  ? ggml_d3d12_bind_tensor(score)  : bm;
    const d3d12_binding bb  = blocks ? ggml_d3d12_bind_tensor(blocks) : bm;
    const d3d12_binding be  = extra  ? ggml_d3d12_bind_tensor(extra)  : bm;
    auto el = [](const ggml_tensor * t, int d) { return (uint32_t) (t->nb[d] / ggml_type_size(t->type)); };
    const uint32_t n_pick = (uint32_t) (blocks ? blocks->ne[1] : score ? score->ne[0] : mask->ne[0]);
    const std::vector<uint32_t> params = {
        bm.elem_offset, bk.elem_offset, bs.elem_offset, bb.elem_offset, be.elem_offset, bd.elem_offset,
        n_kv, (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) mask->ne[1], (uint32_t) mask->ne[2], (uint32_t) mask->ne[3],
        (uint32_t) top_k->ne[0], n_pick, (uint32_t) (blocks ? blocks->ne[0] : 1), (uint32_t) (extra ? extra->ne[0] : 0),
        el(mask, 1), el(mask, 2), el(mask, 3),
        (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        el(top_k, 0), el(top_k, 1), el(top_k, 2), el(top_k, 3),
        score ? el(score, 0) : 0u, score ? el(score, 1) : 0u, score ? el(score, 2) : 0u, score ? el(score, 3) : 0u,
        blocks ? el(blocks, 0) : 0u, blocks ? el(blocks, 1) : 0u,
        extra ? el(extra, 0) : 0u, extra ? el(extra, 1) : 0u, extra ? el(extra, 2) : 0u, extra ? el(extra, 3) : 0u,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bm.va, bk.va, bs.va, bb.va, be.va, bd.va }, (uint32_t) ggml_nrows(dst));
}

static void ggml_d3d12_dsv4_hc_comb(d3d12_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * m = dst->src[0];
    ggml_tensor * s = dst->src[1];
    ggml_tensor * b = dst->src[2];

    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "dsv4_hc_comb", hlsl_dsv4_hc_comb, {});
    const d3d12_binding bm = ggml_d3d12_bind_tensor(m);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(s);
    const d3d12_binding bb = ggml_d3d12_bind_tensor(b);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t n_tokens = (uint32_t) m->ne[1];
    const std::vector<uint32_t> params = {
        bm.elem_offset, bs.elem_offset, bb.elem_offset, bd.elem_offset,
        (uint32_t) (m->nb[0] / 4), (uint32_t) (m->nb[1] / 4),
        (uint32_t) (s->nb[0] / 4), (uint32_t) (b->nb[0] / 4),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
        (uint32_t) ggml_get_op_params_i32(dst, 1),
        n_tokens,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bm.va, bs.va, bb.va, bd.va },
                        CEIL_DIV(n_tokens, (uint32_t) D3D12_WG_SIZE));
}

// OPT_STEP_SGD / OPT_STEP_ADAMW: dst is a view of src0, so the update lands in src0's own buffer
static void ggml_d3d12_opt_step(d3d12_device_ctx & dev, ggml_tensor * dst, bool adamw) {
    ggml_tensor * w = dst->src[0];
    ggml_tensor * g = dst->src[1];
    ggml_tensor * m = adamw ? dst->src[2] : g;
    ggml_tensor * v = adamw ? dst->src[3] : g;
    ggml_tensor * p = adamw ? dst->src[4] : dst->src[2];

    std::vector<std::string> defines;
    if (adamw) {
        defines.push_back("ADAMW");
    }
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, adamw ? "opt_step_adamw" : "opt_step_sgd", hlsl_opt_step, defines);
    const d3d12_binding bw = ggml_d3d12_bind_tensor(w);
    const d3d12_binding bg = ggml_d3d12_bind_tensor(g);
    const d3d12_binding bm = ggml_d3d12_bind_tensor(m);
    const d3d12_binding bv = ggml_d3d12_bind_tensor(v);
    const d3d12_binding bp = ggml_d3d12_bind_tensor(p);
    const uint32_t ne = (uint32_t) ggml_nelements(w);
    const std::vector<uint32_t> params = {
        bw.elem_offset, bg.elem_offset, bm.elem_offset, bv.elem_offset, bp.elem_offset, ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bw.va, bg.va, bm.va, bv.va, bp.va },
                        CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_silu_back(d3d12_device_ctx & dev, ggml_tensor * dy, ggml_tensor * x, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "silu_back", hlsl_silu_back, {});
    const d3d12_binding bg = ggml_d3d12_bind_tensor(dy);
    const d3d12_binding bx = ggml_d3d12_bind_tensor(x);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = { bg.elem_offset, bx.elem_offset, bd.elem_offset, ne };
    ggml_d3d12_dispatch(dev, pipeline, params, { bg.va, bx.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_repeat_back(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "repeat_back", hlsl_repeat_back, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], (uint32_t) dst->ne[3],
        (uint32_t) (src->ne[0] / dst->ne[0]), (uint32_t) (src->ne[1] / dst->ne[1]),
        (uint32_t) (src->ne[2] / dst->ne[2]), (uint32_t) (src->ne[3] / dst->ne[3]),
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_rms_norm_back(d3d12_device_ctx & dev, ggml_tensor * dz, ggml_tensor * x, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "rms_norm_back", hlsl_rms_norm_back, {});
    const d3d12_binding bz = ggml_d3d12_bind_tensor(dz);
    const d3d12_binding bx = ggml_d3d12_bind_tensor(x);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bz.elem_offset, bx.elem_offset, bd.elem_offset,
        (uint32_t) (dz->nb[1] / 4), (uint32_t) (dz->nb[2] / 4), (uint32_t) (dz->nb[3] / 4),
        (uint32_t) (x->nb[1] / 4), (uint32_t) (x->nb[2] / 4), (uint32_t) (x->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bz.va, bx.va, bd.va }, n_rows);
}

static void ggml_d3d12_soft_max_back(d3d12_device_ctx & dev, ggml_tensor * dy, ggml_tensor * y, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "soft_max_back", hlsl_soft_max_back, {});
    const d3d12_binding bg = ggml_d3d12_bind_tensor(dy);
    const d3d12_binding by = ggml_d3d12_bind_tensor(y);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bg.elem_offset, by.elem_offset, bd.elem_offset, (uint32_t) dst->ne[0], n_rows,
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bg.va, by.va, bd.va }, n_rows);
}

// the loss is a single scalar, so the whole reduction runs in one workgroup
static void ggml_d3d12_cross_entropy_loss(d3d12_device_ctx & dev, ggml_tensor * s0, ggml_tensor * s1, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "cross_entropy_loss", hlsl_cross_entropy_loss, {});
    const d3d12_binding b0 = ggml_d3d12_bind_tensor(s0);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(s1);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset, (uint32_t) s0->ne[0], (uint32_t) ggml_nrows(s0),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, 1);
}

static void ggml_d3d12_cross_entropy_loss_back(d3d12_device_ctx & dev, ggml_tensor * dst) {
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, "cross_entropy_loss_back", hlsl_cross_entropy_loss_back, {});
    const d3d12_binding bg = ggml_d3d12_bind_tensor(dst->src[0]);
    const d3d12_binding b0 = ggml_d3d12_bind_tensor(dst->src[1]);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(dst->src[2]);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bg.elem_offset, b0.elem_offset, b1.elem_offset, bd.elem_offset, (uint32_t) dst->ne[0], n_rows,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bg.va, b0.va, b1.va, bd.va }, n_rows);
}

static void ggml_d3d12_get_rows_back(d3d12_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * src = dst->src[0];
    ggml_tensor * ids = dst->src[1];

    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "get_rows_back", hlsl_get_rows_back, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bi = ggml_d3d12_bind_tensor(ids);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) dst->ne[0], n_rows, (uint32_t) ggml_nelements(ids),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (dst->nb[1] / 4),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bi.va, bd.va }, n_rows);
}

static void ggml_d3d12_im2col_back(d3d12_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * src0 = dst->src[0];   // gradients of the im2col output
    ggml_tensor * src1 = dst->src[1];   // the convolution kernel, only its shape is used

    const int32_t s0 = ggml_get_op_params_i32(dst, 0);
    const int32_t s1 = ggml_get_op_params_i32(dst, 1);
    const int32_t p0 = ggml_get_op_params_i32(dst, 2);
    const int32_t p1 = ggml_get_op_params_i32(dst, 3);
    const int32_t d0 = ggml_get_op_params_i32(dst, 4);
    const int32_t d1 = ggml_get_op_params_i32(dst, 5);
    const bool is_2D = ggml_get_op_params_i32(dst, 6) == 1;

    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "im2col_back", hlsl_im2col_back, {});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    // in the 1D case the CPU pins ioh to 0 and ignores s1/p1/d1, so neutral values give the same result
    const std::vector<uint32_t> params = {
        (uint32_t) (is_2D ? dst->ne[3] : dst->ne[2]),
        (uint32_t) (is_2D ? dst->ne[2] : dst->ne[1]),
        (uint32_t) (is_2D ? dst->ne[1] : 1),
        (uint32_t) dst->ne[0],
        (uint32_t) (is_2D ? src1->ne[1] : 1),
        (uint32_t) src1->ne[0],
        (uint32_t) (is_2D ? src0->ne[2] : 1),
        (uint32_t) src0->ne[1],
        (uint32_t) s0, (uint32_t) (is_2D ? s1 : 1),
        (uint32_t) p0, (uint32_t) (is_2D ? p1 : 0),
        (uint32_t) d0, (uint32_t) (is_2D ? d1 : 1),
        bs.elem_offset, bd.elem_offset, ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_lightning_indexer(d3d12_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * q = dst->src[0];
    ggml_tensor * k = dst->src[1];
    ggml_tensor * w = dst->src[2];
    ggml_tensor * m = dst->src[3];

    std::vector<std::string> defines = { "USE_16BIT" };
    std::string name = "lightning_indexer";
    if (k->type != GGML_TYPE_F32) {
        std::string t = ggml_type_name(k->type);
        for (auto & ch : t) {
            ch = (char) toupper((unsigned char) ch);
        }
        defines.push_back("K_" + t);
        name += "_" + t;
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, name.c_str(), hlsl_lightning_indexer, defines);
    const d3d12_binding bq = ggml_d3d12_bind_tensor(q);
    const d3d12_binding bk = ggml_d3d12_bind_tensor(k);
    const d3d12_binding bw = ggml_d3d12_bind_tensor(w);
    const d3d12_binding bm = ggml_d3d12_bind_tensor(m);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t   kts = ggml_type_size(k->type);
    const uint32_t ne  = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bq.elem_offset, bk.elem_offset, bw.elem_offset, bm.elem_offset, bd.elem_offset,
        (uint32_t) (q->nb[1] / 4), (uint32_t) (q->nb[2] / 4), (uint32_t) (q->nb[3] / 4),
        (uint32_t) (k->nb[2] / kts), (uint32_t) (k->nb[3] / kts),
        (uint32_t) (w->nb[1] / 4), (uint32_t) (w->nb[3] / 4),
        (uint32_t) (m->nb[1] / 2), (uint32_t) (m->nb[3] / 2),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) q->ne[0], (uint32_t) q->ne[1], (uint32_t) q->ne[2], (uint32_t) k->ne[2],
        (uint32_t) m->ne[3],
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bq.va, bk.va, bw.va, bm.va, bd.va },
                        CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// RWKV_WKV6 / GATED_LINEAR_ATTN / RWKV_WKV7 all carry a per-sequence state through the tokens and
// lay dst out as C*T outputs followed by that state, so they share these shape helpers.
struct d3d12_wkv_shape {
    uint32_t cc;       // C
    uint32_t hs;       // head size
    uint32_t tps;      // tokens per sequence
    uint32_t s_off;    // C * T
    uint32_t n_jobs;   // n_seqs * C
};

static d3d12_wkv_shape ggml_d3d12_wkv_shape(const ggml_tensor * dst, const ggml_tensor * state) {
    const uint32_t T      = (uint32_t) dst->src[1]->ne[2];
    const uint32_t cc     = (uint32_t) dst->ne[0];
    const uint32_t heads  = (uint32_t) dst->src[1]->ne[1];
    const uint32_t n_seqs = (uint32_t) state->ne[1];
    return { cc, cc / heads, T / n_seqs, cc * T, n_seqs * cc };
}

static void ggml_d3d12_rwkv_wkv6(d3d12_device_ctx & dev, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "rwkv_wkv6", hlsl_rwkv_wkv6, {});
    const d3d12_binding bk = ggml_d3d12_bind_tensor(dst->src[0]);
    const d3d12_binding bv = ggml_d3d12_bind_tensor(dst->src[1]);
    const d3d12_binding br = ggml_d3d12_bind_tensor(dst->src[2]);
    const d3d12_binding bf = ggml_d3d12_bind_tensor(dst->src[3]);
    const d3d12_binding bt = ggml_d3d12_bind_tensor(dst->src[4]);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(dst->src[5]);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const d3d12_wkv_shape sh = ggml_d3d12_wkv_shape(dst, dst->src[5]);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bv.elem_offset, br.elem_offset, bf.elem_offset, bt.elem_offset,
        bs.elem_offset, bd.elem_offset,
        sh.cc, sh.hs, sh.tps, sh.s_off, sh.n_jobs,
    };
    ggml_d3d12_dispatch(dev, pipeline, params,
                        { bk.va, bv.va, br.va, bf.va, bt.va, bs.va, bd.va },
                        CEIL_DIV(sh.n_jobs, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_gated_linear_attn(d3d12_device_ctx & dev, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "gated_linear_attn", hlsl_gated_linear_attn, {});
    const d3d12_binding bk = ggml_d3d12_bind_tensor(dst->src[0]);
    const d3d12_binding bv = ggml_d3d12_bind_tensor(dst->src[1]);
    const d3d12_binding bq = ggml_d3d12_bind_tensor(dst->src[2]);
    const d3d12_binding bg = ggml_d3d12_bind_tensor(dst->src[3]);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(dst->src[4]);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const d3d12_wkv_shape sh = ggml_d3d12_wkv_shape(dst, dst->src[4]);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bv.elem_offset, bq.elem_offset, bg.elem_offset, bs.elem_offset, bd.elem_offset,
        sh.cc, sh.hs, sh.tps, sh.s_off,
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
        sh.n_jobs,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bk.va, bv.va, bq.va, bg.va, bs.va, bd.va },
                        CEIL_DIV(sh.n_jobs, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_rwkv_wkv7(d3d12_device_ctx & dev, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "rwkv_wkv7", hlsl_rwkv_wkv7, {});
    const d3d12_binding br = ggml_d3d12_bind_tensor(dst->src[0]);
    const d3d12_binding bw = ggml_d3d12_bind_tensor(dst->src[1]);
    const d3d12_binding bk = ggml_d3d12_bind_tensor(dst->src[2]);
    const d3d12_binding bv = ggml_d3d12_bind_tensor(dst->src[3]);
    const d3d12_binding ba = ggml_d3d12_bind_tensor(dst->src[4]);
    const d3d12_binding bb = ggml_d3d12_bind_tensor(dst->src[5]);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(dst->src[6]);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const d3d12_wkv_shape sh = ggml_d3d12_wkv_shape(dst, dst->src[6]);
    const std::vector<uint32_t> params = {
        br.elem_offset, bw.elem_offset, bk.elem_offset, bv.elem_offset, ba.elem_offset,
        bb.elem_offset, bs.elem_offset, bd.elem_offset,
        sh.cc, sh.hs, sh.tps, sh.s_off, sh.n_jobs,
    };
    ggml_d3d12_dispatch(dev, pipeline, params,
                        { br.va, bw.va, bk.va, bv.va, ba.va, bb.va, bs.va, bd.va },
                        CEIL_DIV(sh.n_jobs, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_conv_2d(d3d12_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines = { "KNL_F16", "USE_16BIT" };
    }
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, knl->type == GGML_TYPE_F16 ? "conv_2d_f16" : "conv_2d", hlsl_conv_2d, defines);
    const d3d12_binding bk = ggml_d3d12_bind_tensor(knl);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const int32_t * op = (const int32_t *) dst->op_params;
    const uint32_t  ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1], (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) src->ne[2],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4], (uint32_t) op[5],
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bk.va, bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_conv_3d(d3d12_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines = { "KNL_F16", "USE_16BIT" };
    }
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, knl->type == GGML_TYPE_F16 ? "conv_3d_f16" : "conv_3d", hlsl_conv_3d, defines);
    const d3d12_binding bk = ggml_d3d12_bind_tensor(knl);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const int32_t * op = (const int32_t *) dst->op_params;
    const uint32_t  ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1], (uint32_t) knl->ne[2],
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) op[9], (uint32_t) op[11],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4],
        (uint32_t) op[5], (uint32_t) op[6], (uint32_t) op[7], (uint32_t) op[8],
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bk.va, bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_conv_transpose_2d(d3d12_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src,
                                         ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines = { "KNL_F16", "USE_16BIT" };
    }
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, knl->type == GGML_TYPE_F16 ? "conv_transpose_2d_f16" : "conv_transpose_2d",
                                hlsl_conv_transpose_2d, defines);
    const d3d12_binding bk = ggml_d3d12_bind_tensor(knl);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t   ts = ggml_type_size(knl->type);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (knl->nb[1] / ts), (uint32_t) (knl->nb[2] / ts), (uint32_t) (knl->nb[3] / ts),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1], (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) knl->ne[3],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) ggml_get_op_params_i32(dst, 0),
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bk.va, bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_col2im_1d(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const bool f16  = src->type == GGML_TYPE_F16;
    const bool bf16 = src->type == GGML_TYPE_BF16;
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, bf16 ? "col2im_1d_bf16" : f16 ? "col2im_1d_f16" : "col2im_1d", hlsl_col2im_1d,
                                                        bf16 ? std::vector<std::string>{ "COL_BF16" } : f16 ? std::vector<std::string>{ "COL_F16", "USE_16BIT" } : std::vector<std::string>{});
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t k_oc = (uint32_t) src->ne[0];
    const uint32_t oc   = (uint32_t) ggml_get_op_params_i32(dst, 1);
    const uint32_t ne   = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        k_oc, (uint32_t) src->ne[1], k_oc / oc, (uint32_t) dst->ne[0],
        (uint32_t) ggml_get_op_params_i32(dst, 0), (uint32_t) ggml_get_op_params_i32(dst, 2),
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_conv_transpose_1d(d3d12_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src,
                                         ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "conv_transpose_1d", hlsl_conv_transpose_1d, {});
    const d3d12_binding bk = ggml_d3d12_bind_tensor(knl);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (knl->nb[1] / 4), (uint32_t) (knl->nb[2] / 4),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (dst->nb[1] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[2], (uint32_t) src->ne[0],
        (uint32_t) dst->ne[0], (uint32_t) ggml_get_op_params_i32(dst, 0),
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bk.va, bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_conv_2d_dw(d3d12_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines = { "KNL_F16", "USE_16BIT" };
    }
    // channels-last input (the test and ggml_conv_2d_dw_direct permute it): see the CWHN branch in the shader
    const bool cwhn = !ggml_is_contiguous(src);
    if (cwhn) {
        defines.push_back("CWHN");
    }
    const bool f16 = knl->type == GGML_TYPE_F16;
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, cwhn ? (f16 ? "conv_2d_dw_f16_cwhn" : "conv_2d_dw_cwhn") : (f16 ? "conv_2d_dw_f16" : "conv_2d_dw"),
                                hlsl_conv_2d_dw, defines);
    const d3d12_binding bk = ggml_d3d12_bind_tensor(knl);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const int32_t * opts   = (const int32_t *) dst->op_params;
    const uint32_t  ne     = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1],
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1],
        (uint32_t) src->ne[2],
        (uint32_t) opts[0], (uint32_t) opts[1], (uint32_t) opts[2],
        (uint32_t) opts[3], (uint32_t) opts[4], (uint32_t) opts[5],
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bk.va, bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// WIN_PART / WIN_UNPART: index remap between an image and its window tiling
static void ggml_d3d12_win_part(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst, bool unpart) {
    std::vector<std::string> defines;
    if (unpart) {
        defines.push_back("UNPART");
    }
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, unpart ? "win_unpart" : "win_part", hlsl_win_part, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    uint32_t w, windows_across;
    if (unpart) {
        w = (uint32_t) ggml_get_op_params_i32(dst, 0);
        // npx: how many windows span a padded row, which is the stride between window rows in src
        const uint32_t pad = (w - (uint32_t) dst->ne[1] % w) % w;
        windows_across = (pad + (uint32_t) dst->ne[1]) / w;
    } else {
        windows_across = (uint32_t) ggml_get_op_params_i32(dst, 0);
        w              = (uint32_t) ggml_get_op_params_i32(dst, 2);
    }
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        ne, windows_across, w,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// GET_REL_POS: f16 relative position lookup
static void ggml_d3d12_get_rel_pos(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, "get_rel_pos", hlsl_get_rel_pos, { "USE_16BIT" });
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) src->ne[0], (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// ADD_REL_POS: both biases added in one gather, so no copy pass is needed
static void ggml_d3d12_add_rel_pos(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                   ggml_tensor * src2, ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "add_rel_pos", hlsl_add_rel_pos, {});
    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding b2 = ggml_d3d12_bind_tensor(src2);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, b2.elem_offset, bd.elem_offset,
        (uint32_t) src1->ne[0], ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, b2.va, bd.va },
                        CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// SOLVE_TRI: forward substitution, one right-hand-side column per thread
static void ggml_d3d12_solve_tri(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                 ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "solve_tri", hlsl_solve_tri, {});
    const d3d12_binding ba = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding bb = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t n      = (uint32_t) src0->ne[0];
    const uint32_t k      = (uint32_t) src1->ne[0];
    const uint32_t n_jobs = (uint32_t) (src0->ne[2] * src0->ne[3]) * k;
    const std::vector<uint32_t> params = {
        ba.elem_offset, bb.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        n, k, (uint32_t) src0->ne[2], n_jobs,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { ba.va, bb.va, bd.va },
                        CEIL_DIV(n_jobs, (uint32_t) D3D12_WG_SIZE));
}

// OUT_PROD: contraction over src0's second dimension, one destination element per thread
static void ggml_d3d12_out_prod(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "out_prod", hlsl_out_prod, {});
    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        (uint32_t) (src1->nb[0] / 4), (uint32_t) (src1->nb[1] / 4),
        (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) src0->ne[1],
        (uint32_t) (dst->ne[2] / src0->ne[2]), (uint32_t) (dst->ne[3] / src0->ne[3]),
        ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va },
                        CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// SSM_SCAN: one thread per (sequence, head, dim); the token loop stays inside the thread
static void ggml_d3d12_ssm_scan(d3d12_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * s0  = dst->src[0];
    ggml_tensor * x   = dst->src[1];
    ggml_tensor * dt  = dst->src[2];
    ggml_tensor * A   = dst->src[3];
    ggml_tensor * B   = dst->src[4];
    ggml_tensor * C   = dst->src[5];
    ggml_tensor * ids = dst->src[6];

    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "ssm_scan", hlsl_ssm_scan, {});
    const d3d12_binding b0 = ggml_d3d12_bind_tensor(s0);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(x);
    const d3d12_binding b2 = ggml_d3d12_bind_tensor(dt);
    const d3d12_binding b3 = ggml_d3d12_bind_tensor(A);
    const d3d12_binding b4 = ggml_d3d12_bind_tensor(B);
    const d3d12_binding b5 = ggml_d3d12_bind_tensor(C);
    const d3d12_binding b6 = ggml_d3d12_bind_tensor(ids);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);

    const uint32_t nc = (uint32_t) s0->ne[0];
    const uint32_t nr = (uint32_t) s0->ne[1];
    const uint32_t nh = (uint32_t) x->ne[1];
    const uint32_t ng = (uint32_t) B->ne[1];
    const uint32_t nt = (uint32_t) x->ne[2];
    const uint32_t ns = (uint32_t) x->ne[3];
    const uint32_t n_jobs = ns * nh * nr;

    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, b2.elem_offset, b3.elem_offset,
        b4.elem_offset, b5.elem_offset, b6.elem_offset, bd.elem_offset,
        (uint32_t) (s0->nb[3] / 4),
        (uint32_t) (x->nb[2] / 4), (uint32_t) (x->nb[3] / 4),
        (uint32_t) (dt->nb[1] / 4), (uint32_t) (dt->nb[2] / 4),
        (uint32_t) (B->nb[2] / 4), (uint32_t) (B->nb[3] / 4),
        (uint32_t) (C->nb[2] / 4), (uint32_t) (C->nb[3] / 4),
        nc, nr, nh, ng, nt, ns,
        (uint32_t) ggml_get_op_params_i32(dst, 0),
        (uint32_t) ggml_nelements(x),          // s_off, in elements
        (uint32_t) (A->ne[0] == 1 ? 1 : 0),    // Mamba-2 has a scalar decay per head
        n_jobs,
    };
    ggml_d3d12_dispatch(dev, pipeline, params,
                        { b0.va, b1.va, b2.va, b3.va, b4.va, b5.va, b6.va, bd.va },
                        CEIL_DIV(n_jobs, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_add_id(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * ids,
                              ggml_tensor * dst) {
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "add_id", hlsl_add_id, {});
    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bi = ggml_d3d12_bind_tensor(ids);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src1->nb[1] / 4),
        (uint32_t) (ids->nb[1] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, bi.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// exp1567: with wgt (and bias) dst is the MUL (ADD) node: dst = norm(src) * wgt [+ bias]
static void ggml_d3d12_norm(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * norm, ggml_tensor * dst, ggml_tensor * wgt = nullptr, ggml_tensor * bias = nullptr) {
    std::vector<std::string> defines;
    if (wgt) {
        defines.push_back("FUSE_MUL");
    }
    if (bias) {
        defines.push_back("FUSE_ADD");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "norm", hlsl_norm, defines);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset, (uint32_t) (src->nb[0] / 4),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(norm, 0)),
    };
    std::vector<D3D12_GPU_VIRTUAL_ADDRESS> uavs = { bs.va, bd.va };
    if (wgt) {
        for (ggml_tensor * t : { wgt, bias ? bias : wgt }) {
            const d3d12_binding bt = ggml_d3d12_bind_tensor(t);
            params.insert(params.end(), { bt.elem_offset, (uint32_t) t->ne[1], (uint32_t) t->ne[2], (uint32_t) t->ne[3],
                                          (uint32_t) (t->nb[1] / 4), (uint32_t) (t->nb[2] / 4), (uint32_t) (t->nb[3] / 4) });
            uavs.push_back(bt.va);
        }
    }
    ggml_d3d12_dispatch(dev, pipeline, params, uavs, n_rows);
}

// the f32 weight of a MUL at node i + 1 that can be fused into the RMS_NORM at node i, else nullptr
static ggml_tensor * ggml_d3d12_rms_norm_mul_weight(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    if (dev.no_fuse || !ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
        return nullptr;
    }
    ggml_tensor * norm = cgraph->nodes[i];
    ggml_tensor * mul  = cgraph->nodes[i + 1];
    ggml_tensor * w    = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    bool ok = w != norm && w->type == GGML_TYPE_F32 && w->nb[0] == sizeof(float) && w->ne[0] == norm->ne[0] &&
              mul->type == GGML_TYPE_F32 && (mul->src[0] == norm || ggml_are_same_shape(norm, w));
    for (int d = 1; d < 4; d++) {
        ok = ok && (w->ne[d] == 1 || w->ne[d] == norm->ne[d]);
    }
    return ok ? w : nullptr;
}

// exp1434: ADD at node i whose result feeds the RMS_NORM + MUL at i + 1, i + 2 (the residual add before every pre-norm):
// one dispatch writes the sum (still read later as the residual) and the normalised product. SmolVLA on the MTT S80 pays
// ~0.1 ms per dispatch (exp1427-1431). GGML_D3D12_ADD_RMS=0 turns it off. Returns nodes consumed, 0 = not fused.
static int ggml_d3d12_encode_add_rms_norm(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_D3D12_ADD_RMS"); return e ? atoi(e) != 0 : true; }();
    if (!on || dev.no_fuse || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * add  = cgraph->nodes[i];
    ggml_tensor * norm = cgraph->nodes[i + 1];
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != add) {
        return 0;
    }
    ggml_tensor * a = add->src[0];
    ggml_tensor * b = add->src[1];
    if (add->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) ||
        ggml_is_empty(add)) {
        return 0;
    }
    ggml_tensor * w = ggml_d3d12_rms_norm_mul_weight(dev, cgraph, i + 1);
    if (!w) {
        return 0;
    }
    ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 3);
    ggml_d3d12_rms_norm(dev, a, norm, cgraph->nodes[i + 2], w, 1.0f, add);
    return 3;
}

static bool ggml_d3d12_is_noop(const ggml_tensor * node);

static int ggml_d3d12_fuse_gdn_level(const d3d12_device_ctx & dev) {   // 1: norms, decay and beta inside GATED_DELTA_NET (exp1574); 2: the ADD of the decay bias too (exp1595)
    static const char * level_var = getenv("GGML_D3D12_FUSE_GDN");
    const int level = ggml_d3d12_switch(dev, level_var, GGML_D3D12_MTT_FUSE_GDN);
    return level;
}
static bool ggml_d3d12_fuse_gdn(const d3d12_device_ctx & dev) {
    return ggml_d3d12_fuse_gdn_level(dev) != 0;
}

// exp1574: RMS_NORM + MUL(w) at nodes i, i + 1, then (views and) SILU(z) + MUL: the gated norm behind the linear attention in one
// dispatch. Returns the nodes consumed, 0 = not fused
static int ggml_d3d12_encode_norm_gate(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i, ggml_tensor * w) {
    int s = i + 2;
    while (s < cgraph->n_nodes && s < i + 5 && cgraph->nodes[s]->op != GGML_OP_UNARY && ggml_d3d12_is_noop(cgraph->nodes[s])) {
        s++;
    }
    if (!ggml_d3d12_fuse_gdn(dev) || s + 1 >= cgraph->n_nodes || cgraph->nodes[s]->op != GGML_OP_UNARY) {
        return 0;
    }
    ggml_tensor * norm = cgraph->nodes[i];
    ggml_tensor * nw   = cgraph->nodes[i + 1];
    ggml_tensor * silu = cgraph->nodes[s];
    ggml_tensor * mul  = cgraph->nodes[s + 1];
    ggml_tensor * z    = silu->src[0];
    if (mul->op != GGML_OP_MUL || mul->src[0] != nw || mul->src[1] != silu || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        !ggml_node_has_n_uses(cgraph, i + 1, 1) || !ggml_node_has_n_uses(cgraph, s, 1) || ((nw->flags | silu->flags) & GGML_TENSOR_FLAG_OUTPUT) ||
        (silu->flags & mul->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || z->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(z, mul) || !ggml_are_same_shape(norm, mul) || z->nb[0] != sizeof(float) || mul->nb[0] != sizeof(float)) {
        return 0;
    }
    // dst may share memory with an input only element by element
    const std::array<ggml_tensor *, 3> in = { norm->src[0], z, w };
    for (const ggml_tensor * t : in) {
        if (ggml_d3d12_ranges_overlap(t, mul) && !(t->data == mul->data && ggml_are_same_shape(t, mul) && ggml_are_same_stride(t, mul))) {
            return 0;
        }
    }
    ggml_tensor * const nodes[4] = { norm, nw, silu, mul };
    ggml_d3d12_group_barrier(dev, nodes, 4);
    ggml_d3d12_rms_norm(dev, norm->src[0], norm, mul, w, 1.0f, nullptr, z);
    return s + 2 - i;
}

// RMS_NORM at node i followed by a MUL with a broadcastable f32 weight: one dispatch; returns nodes consumed
static int ggml_d3d12_encode_rms_norm(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * norm = cgraph->nodes[i];
    if (ggml_tensor * w = ggml_d3d12_rms_norm_mul_weight(dev, cgraph, i)) {
        if (const int n = ggml_d3d12_encode_norm_gate(dev, cgraph, i, w)) {
            return n;
        }
        ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 2);
        ggml_d3d12_rms_norm(dev, norm->src[0], norm, cgraph->nodes[i + 1], w);
        return 2;
    }
    // RMS_NORM + SCALE without bias (the q/k norm before GATED_DELTA_NET)
    if (!dev.no_fuse && ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE })) {
        ggml_tensor * sc = cgraph->nodes[i + 1];
        if (ggml_get_op_params_f32(sc, 1) == 0.0f && sc->type == GGML_TYPE_F32 && ggml_are_same_shape(norm, sc)) {
            ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 2);
            ggml_d3d12_rms_norm(dev, norm->src[0], norm, sc, nullptr, ggml_get_op_params_f32(sc, 0));
            return 2;
        }
    }
    ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 1);
    ggml_d3d12_rms_norm(dev, norm->src[0], norm, norm, nullptr);
    return 1;
}

static void ggml_d3d12_soft_max(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * src2, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (src1) {
        defines.push_back("HAS_MASK");
        defines.push_back(src1->type == GGML_TYPE_F16 ? "MASK_F16" : "MASK_F32");
    }
    if (src2) {
        defines.push_back("HAS_SINK");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "soft_max", hlsl_soft_max, defines);

    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1 = src1 ? ggml_d3d12_bind_tensor(src1) : b0;
    const d3d12_binding b2 = src2 ? ggml_d3d12_bind_tensor(src2) : b0;
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        t1 = src1 ? ggml_type_size(src1->type) : 4;

    const float max_bias    = ggml_get_op_params_f32(dst, 1);
    const float n_head_log2 = (float) (1u << (uint32_t) floor(log2((double) src0->ne[2])));
    const float m0          = powf(2.0f, -(max_bias) / n_head_log2);
    const float m1          = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    const uint32_t n_rows   = (uint32_t) ggml_nrows(dst);

    std::vector<uint32_t> params = {
        b0.elem_offset, src1 ? b1.elem_offset : 0u, src2 ? b2.elem_offset : 0u, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        src1 ? (uint32_t) (src1->nb[1] / t1) : 0u, src1 ? (uint32_t) (src1->nb[2] / t1) : 0u, src1 ? (uint32_t) (src1->nb[3] / t1) : 0u,
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        src1 ? (uint32_t) src1->ne[2] : 1u, src1 ? (uint32_t) src1->ne[3] : 1u,
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
        ggml_d3d12_u32_from_f32(max_bias), ggml_d3d12_u32_from_f32(n_head_log2),
        ggml_d3d12_u32_from_f32(m0), ggml_d3d12_u32_from_f32(m1),
        n_rows,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, b2.va, bd.va }, n_rows);
}

static void ggml_d3d12_concat(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    // element sizes other than 4 bytes use an ELEMn variant: strides and offsets in units of the element size
    const uint32_t esz  = (uint32_t) ggml_type_size(dst->type);
    const int64_t  blck = ggml_blck_size(dst->type);   // > 1: quantised, one element is one block of esz bytes
    std::vector<std::string> defs;
    if (blck > 1) {
        defs.push_back("ELEMBLK=" + std::to_string(esz));
    } else if (esz != 4) {
        defs.push_back("ELEM" + std::to_string(esz * 8));
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, esz == 4 && blck == 1 ? "concat" : ((blck > 1 ? "concat_b" : "concat_e") + std::to_string(blck > 1 ? esz : esz * 8)).c_str(),
                                                        hlsl_concat, defs);

    const d3d12_binding b0  = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1  = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bd  = ggml_d3d12_bind_tensor(dst);
    const int32_t       dim = ggml_get_op_params_i32(dst, 0);
    const uint32_t      ne  = (uint32_t) (ggml_nelements(dst) / blck);

    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,   // already in elements of the tensor type
        (uint32_t) (src0->nb[0] / esz), (uint32_t) (src0->nb[1] / esz), (uint32_t) (src0->nb[2] / esz), (uint32_t) (src0->nb[3] / esz),
        (uint32_t) (src1->nb[0] / esz), (uint32_t) (src1->nb[1] / esz), (uint32_t) (src1->nb[2] / esz), (uint32_t) (src1->nb[3] / esz),
        (uint32_t) (dst->nb[0] / esz), (uint32_t) (dst->nb[1] / esz), (uint32_t) (dst->nb[2] / esz), (uint32_t) (dst->nb[3] / esz),
        ne, (uint32_t) (dst->ne[0] / blck), (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) dim, (uint32_t) (src0->ne[dim] / (dim == 0 ? blck : 1)),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// with silu set, dst is the SILU node that follows the SSM_CONV
static void ggml_d3d12_ssm_conv(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst,
                                bool silu = false) {
    std::vector<std::string> defines;
    if (silu) {
        defines.push_back("FUSE_SILU");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "ssm_conv", hlsl_ssm_conv, defines);

    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);

    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src1->nb[1] / 4),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        (uint32_t) src1->ne[0], (uint32_t) src0->ne[1], (uint32_t) dst->ne[1], ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}


// flash attention K/V types that are read as 32-element blocks (the name part of the K_/V_ define)
static const char * ggml_d3d12_fa_block_name(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0:   return "Q8_0";
        case GGML_TYPE_Q4_0:   return "Q4_0";
        case GGML_TYPE_Q4_1:   return "Q4_1";
        case GGML_TYPE_Q5_0:   return "Q5_0";
        case GGML_TYPE_Q5_1:   return "Q5_1";
        case GGML_TYPE_IQ4_NL: return "IQ4_NL";
        default:               return nullptr;
    }
}

static std::string ggml_d3d12_fa_kv_define(const char * prefix, ggml_type t) {
    if (const char * n = ggml_d3d12_fa_block_name(t)) {
        return std::string(prefix) + n;
    }
    return std::string(prefix) + (t == GGML_TYPE_F16 ? "F16" : t == GGML_TYPE_BF16 ? "BF16" : "F32");
}

static void ggml_d3d12_flash_attn_ext(d3d12_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * q     = dst->src[0];
    ggml_tensor * k     = dst->src[1];
    ggml_tensor * v     = dst->src[2];
    ggml_tensor * mask  = dst->src[3];
    ggml_tensor * sinks = dst->src[4];
    ggml_tensor * rows  = dst->src[5];   // ggml_flash_attn_ext_rows: K/V row list per q slice

    float       scale         = ggml_get_op_params_f32(dst, 0);
    const float max_bias      = ggml_get_op_params_f32(dst, 1);
    const float logit_softcap = ggml_get_op_params_f32(dst, 2);
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    std::vector<std::string> defines = {
        "DK=" + std::to_string(k->ne[0]), "DV=" + std::to_string(v->ne[0]),
        ggml_d3d12_fa_kv_define("K_", k->type), ggml_d3d12_fa_kv_define("V_", v->type),
    };
    if (mask) {
        defines.push_back("HAS_MASK");
    }
    if (sinks) {
        defines.push_back("HAS_SINKS");
    }
    if (logit_softcap != 0.0f) {
        defines.push_back("SOFTCAP");
    }
    if (rows) {
        defines.push_back("KV_ROWS");
    }
    const d3d12_binding bq = ggml_d3d12_bind_tensor(q);
    const d3d12_binding bk = ggml_d3d12_bind_tensor(k);
    const d3d12_binding bv = ggml_d3d12_bind_tensor(v);
    const d3d12_binding bm = mask ? ggml_d3d12_bind_tensor(mask) : bq;
    const d3d12_binding bs = sinks ? ggml_d3d12_bind_tensor(sinks) : bq;
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const d3d12_binding br = rows ? ggml_d3d12_bind_tensor(rows) : bq;
    const size_t        tk = ggml_type_size(k->type);
    const size_t        tv = ggml_type_size(v->type);

    // f16 rows start on 4-byte boundaries when the element offset and every stride are even
    auto f16_aligned = [](const d3d12_binding & b, const ggml_tensor * t) {
        return b.elem_offset % 2 == 0 && (t->nb[1] / 2) % 2 == 0 && (t->nb[2] / 2) % 2 == 0 && (t->nb[3] / 2) % 2 == 0;
    };
    if (k->type == GGML_TYPE_F16 && f16_aligned(bk, k)) {
        defines.push_back("K_ALIGNED");
    }
    if (v->type == GGML_TYPE_F16 && f16_aligned(bv, v)) {
        defines.push_back("V_ALIGNED");
    }
    // one query row (decode): a workgroup per (row, KV block) instead of a thread
    // exp509/exp510: on the Moore Threads S80 the prompt kernel (pass 1) took 26 ms per call (the registers of q and acc
    // spill at head size 256/512); the workgroup-per-(row, block) kernel takes 1.5 ms. GGML_D3D12_FA_PROMPT_DECODE=0/1
    // overrides the default (1 on every vendor since v0.3.5; exp559/exp563: RX and Intel gain too).
    // exp1223/exp1225/exp1228 (AMD R9700): the one-row kernel stays faster on prompts when GQ query heads share a workgroup or the head is large
    // (DK 256/512: prompt kernel -18 to -74 %; LFM2.5 DK 64 with GQ=4: -13 % pp4096). With DK <= 64 and an odd query/KV head ratio (GQ stays 1,
    // qwen2.5-0.5b: 14 query heads on 2 KV heads) the prompt kernel is +43 % pp512 / +24 % pp4096, so AMD uses it there.
    static const char * fa_env = getenv("GGML_D3D12_FA_PROMPT_DECODE");
    const bool     amd_prompt = dev.vendor_id == 0x1002 && k->ne[0] <= 64 && k->ne[2] > 0 && (q->ne[2] / k->ne[2]) % 2 != 0;
    const bool     prompt_decode = fa_env ? atoi(fa_env) != 0 : !amd_prompt;
    const bool     decode = (q->ne[1] == 1 || prompt_decode) && !dev.no_fuse;
    // exp539: GQ query heads that share one KV head (and one mask row) go into one workgroup; prompt rows on every vendor (GGML_D3D12_FA_GQ=1 turns it off)
    uint32_t gq = 1;
    if (decode && q->ne[1] > 1 && max_bias == 0.0f && (!mask || mask->ne[2] == 1) &&
        k->ne[2] == v->ne[2] && q->ne[3] == k->ne[3] && q->ne[3] == v->ne[3]) {
        static const char * gq_env = getenv("GGML_D3D12_FA_GQ");
        gq = gq_env ? (uint32_t) atoi(gq_env) : 4u;
        const uint32_t rk2_h = (uint32_t) (q->ne[2] / k->ne[2]);
        while (gq > 1 && (rk2_h % gq != 0 || (uint32_t) q->ne[2] % gq != 0)) {
            gq /= 2;
        }
        gq = std::max<uint32_t>(gq, 1u);
    }
    // exp633: QR consecutive query rows share every K/V row read (QR * gq = 8 rows per workgroup)
    uint32_t qr = 1;
    {
#ifndef GGML_D3D12_FA_QR_DEFAULT
#define GGML_D3D12_FA_QR_DEFAULT 0   // exp633 / exp636 / exp638 / exp641: Intel +65 % pp2048, RX +9 % qwen / -2 % LFM2.5: on by default for Intel only
#endif
        static const char * qr_env = getenv("GGML_D3D12_FA_QR");
        const bool          qr_on  = qr_env ? atoi(qr_env) != 0 : (dev.vendor_id == 0x8086 || GGML_D3D12_FA_QR_DEFAULT != 0);
        const uint32_t      qr_want = 8u / std::max<uint32_t>(gq, 1u);
        const uint64_t      nb_e    = CEIL_DIV((uint32_t) (rows ? rows->ne[0] : k->ne[1]), (uint32_t) D3D12_WG_SIZE);
        const uint64_t      rb_e    = nb_e * (uint64_t) (v->ne[0] + 1) * sizeof(float);
        if (qr_on && decode && gq <= 8 && 8u % std::max<uint32_t>(gq, 1u) == 0 && q->ne[1] > 1 && max_bias == 0.0f && (!mask || mask->ne[2] == 1) &&
            k->ne[2] == v->ne[2] && q->ne[3] == k->ne[3] && q->ne[3] == v->ne[3] && k->ne[0] <= 256 && (uint32_t) q->ne[1] % qr_want == 0 &&
            D3D12_FLASH_ATTN_TMP_MAX / rb_e >= (uint64_t) qr_want * (uint64_t) q->ne[2]) {
            qr = qr_want;
        }
    }
    const uint32_t blk    = decode ? D3D12_WG_SIZE : D3D12_FLASH_ATTN_BLK;
    if (decode) {
        defines.push_back("DECODE");
        if (gq > 1) {
            defines.push_back("GQ=" + std::to_string(gq));
        }
        if (qr > 1) {
            defines.push_back("QR=" + std::to_string(qr));
        }
    } else {
        defines.push_back("WG_SIZE=" + std::to_string(D3D12_FLASH_ATTN_WG));
        if (dev.vendor_id == 0x8086) {
            defines.push_back("Q_FROM_MEM");   // exp162: q not held in registers; Intel only (RX crashed, S80 pp -11%)
        }
    }
    // exp1582: all K/V entries in one block and no sink: pass 1 writes dst, no COMBINE dispatch (short contexts, robot action models)
    static const char * one_env = getenv("GGML_D3D12_FA_ONE");
    const bool          one_blk = ggml_d3d12_switch(dev, one_env, GGML_D3D12_MTT_FA_ONE, GGML_D3D12_INTEL_FA_ONE) != 0 && decode && !sinks && (uint32_t) (rows ? rows->ne[0] : k->ne[1]) <= blk;
    if (one_blk) {
        defines.push_back("ONE_BLOCK");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "flash_attn", hlsl_flash_attn, defines);

    const uint32_t n_head      = (uint32_t) q->ne[2];
    const float    n_head_log2 = (float) (1u << (uint32_t) floor(log2((double) n_head)));
    const float    m0          = powf(2.0f, -(max_bias) / n_head_log2);
    const float    m1          = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const uint32_t n_kv_cols = (uint32_t) (rows ? rows->ne[0] : k->ne[1]);   // KV_ROWS: mask columns

    std::vector<uint32_t> params = {
        bq.elem_offset, bk.elem_offset, bv.elem_offset, mask ? bm.elem_offset : 0u, sinks ? bs.elem_offset : 0u, bd.elem_offset,
        (uint32_t) (q->nb[1] / 4), (uint32_t) (q->nb[2] / 4), (uint32_t) (q->nb[3] / 4),
        (uint32_t) (k->nb[1] / tk), (uint32_t) (k->nb[2] / tk), (uint32_t) (k->nb[3] / tk),
        (uint32_t) (v->nb[1] / tv), (uint32_t) (v->nb[2] / tv), (uint32_t) (v->nb[3] / tv),
        mask ? (uint32_t) (mask->nb[1] / 2) : 0u, mask ? (uint32_t) (mask->nb[2] / 2) : 0u, mask ? (uint32_t) (mask->nb[3] / 2) : 0u,
        mask ? (uint32_t) mask->ne[2] : 1u, mask ? (uint32_t) mask->ne[3] : 1u,
        (uint32_t) q->ne[1], n_head, n_kv_cols,
        (uint32_t) (q->ne[2] / k->ne[2]), (uint32_t) (q->ne[3] / k->ne[3]),
        (uint32_t) (q->ne[2] / v->ne[2]), (uint32_t) (q->ne[3] / v->ne[3]),
        ggml_d3d12_u32_from_f32(scale), ggml_d3d12_u32_from_f32(max_bias), ggml_d3d12_u32_from_f32(logit_softcap),
        ggml_d3d12_u32_from_f32(n_head_log2), ggml_d3d12_u32_from_f32(m0), ggml_d3d12_u32_from_f32(m1),
        rows ? br.elem_offset : 0u, rows ? (uint32_t) (rows->nb[1] / sizeof(int32_t)) : 0u,
        blk, 0, 0, 0,   // blk_size, n_blocks, row0, n_rows
    };
    const size_t row0_idx = params.size() - 2;

    const uint32_t n_kv     = n_kv_cols;
    const uint32_t n_blocks = CEIL_DIV(n_kv, blk);
    params[row0_idx - 1]    = n_blocks;

    const uint64_t n_rows    = (uint64_t) ggml_nrows(dst);   // dst is [DV, n_head, n_q, n_batch]
    const uint64_t row_work  = std::max<uint64_t>(1, (uint64_t) n_kv * (uint64_t) (k->ne[0] + v->ne[0]));
    const uint64_t row_bytes = (uint64_t) n_blocks * (uint64_t) (v->ne[0] + 1) * sizeof(float);
    const uint64_t tmp_rows  = std::max<uint64_t>(1, D3D12_FLASH_ATTN_TMP_MAX / row_bytes);
    const bool     big       = n_rows * row_work > dev.fa_work;

    const size_t tmp_need = (size_t) (std::min(tmp_rows, n_rows) * row_bytes);
    if (dev.fa_tmp_size < tmp_need) {
        // the old buffer may still be referenced by recorded dispatches: run them before releasing it
        if (dev.dispatches_in_list > 0) {
            ggml_d3d12_submit_and_wait(dev);
            ggml_d3d12_begin(dev, true);
        }
        if (dev.uav_table && dev.fa_tmp) {
            dev.va_map.erase(dev.fa_tmp->GetGPUVirtualAddress());
        }
        size_t size = 1ull << 20;
        while (size < tmp_need) {
            size *= 2;
        }
        dev.fa_tmp      = ggml_d3d12_create_buffer(dev, size, D3D12_HEAP_TYPE_DEFAULT, L"ggml_d3d12_fa_tmp");
        dev.fa_tmp_size = size;
    }
    const D3D12_GPU_VIRTUAL_ADDRESS tmp_va = dev.fa_tmp->GetGPUVirtualAddress();

    std::vector<std::string> combine_defines = { "DV=" + std::to_string(v->ne[0]), "COMBINE", "WG_SIZE=" + std::to_string(D3D12_FLASH_ATTN_WG) };
    if (sinks) {
        combine_defines.push_back("HAS_SINKS");
    }
    // exp1384: pass 2 with a thread per (row, float4 of the output row); GGML_D3D12_FA_COMBINE_PAR=0 = one thread per row
    static const char * par_env = getenv("GGML_D3D12_FA_COMBINE_PAR");
    const bool          combine_par = par_env ? atoi(par_env) != 0 : true;
    if (combine_par) {
        combine_defines.push_back("COMBINE_PAR");
    }
    d3d12_pipeline * combine = one_blk ? nullptr : &ggml_d3d12_get_pipeline(dev, "flash_attn", hlsl_flash_attn, combine_defines);

    for (uint64_t row0 = 0, n = 0; row0 < n_rows; row0 += n) {
        n = std::min(n_rows - row0, std::max<uint64_t>(1, std::min(dev.fa_work / row_work, tmp_rows)));
        if (gq > 1) {
            n = std::max<uint64_t>(gq, n - n % gq);   // row0 and n stay multiples of gq (n_rows is a multiple of n_head)
        }
        if (qr > 1) {
            const uint64_t unit = (uint64_t) qr * n_head;   // exp633: chunks hold whole groups of qr query rows x all heads
            n = std::max<uint64_t>(unit, n - n % unit);
        }
        params[row0_idx]     = (uint32_t) row0;
        params[row0_idx + 1] = (uint32_t) n;
        if (big && dev.dispatches_in_list > 0) {
            // one bounded chunk per command list; the budget follows the submit time of the previous chunk
            // (target 15..60 ms, far below the Windows GPU timeout, short enough to keep the desktop responsive)
            dev.n_flush_batch++;
            const double t0 = ggml_d3d12_time_us();
            ggml_d3d12_submit_and_wait(dev);
            const double ms = (ggml_d3d12_time_us() - t0) / 1000.0;
            if (row0 > 0) {
                if (ms < 15.0) {
                    dev.fa_work = std::min<uint64_t>(dev.fa_work * 2, 1ull << 34);
                } else if (ms > 60.0) {
                    dev.fa_work = std::max<uint64_t>(dev.fa_work / 2, 1ull << 20);
                }
            }
            ggml_d3d12_begin(dev, true);
        }
        std::vector<D3D12_GPU_VIRTUAL_ADDRESS> uavs = { bq.va, bk.va, bv.va, bm.va, bs.va, bd.va, tmp_va };
        if (rows) {
            uavs.push_back(br.va);
        }
        ggml_d3d12_dispatch(dev, pipeline, params, uavs,
                            decode ? (uint32_t) (n / (gq * qr)) * n_blocks : CEIL_DIV((uint32_t) n * n_blocks, (uint32_t) D3D12_FLASH_ATTN_WG));
        if (combine) {
            ggml_d3d12_dispatch(dev, *combine, params, uavs,
                                CEIL_DIV((uint32_t) n * (combine_par ? (uint32_t) (v->ne[0] / 4) : 1u), (uint32_t) D3D12_FLASH_ATTN_WG));
        }
    }
}

// with cache set, the states go to that cache view (fused GATED_DELTA_NET + CPY), slot s at s * slot_stride elements
static void ggml_d3d12_gated_delta_net(d3d12_device_ctx & dev, ggml_tensor * dst, ggml_tensor * cache = nullptr,
                                       uint32_t slot_stride = 0) {
    ggml_tensor * q = dst->src[0];
    ggml_tensor * k = dst->src[1];
    ggml_tensor * v = dst->src[2];
    ggml_tensor * g = dst->src[3];
    ggml_tensor * b = dst->src[4];
    ggml_tensor * s = dst->src[5];

    const uint32_t S_v      = (uint32_t) v->ne[0];
    const uint32_t H        = (uint32_t) v->ne[1];
    const uint32_t n_tokens = (uint32_t) v->ne[2];
    const uint32_t n_seqs   = (uint32_t) v->ne[3];
    const uint32_t K        = (uint32_t) ggml_get_op_params_i32(dst, 0);

    std::vector<std::string> defines = { "S_V=" + std::to_string(S_v) };
    if (g->ne[0] == S_v) {
        defines.push_back("KDA");
    }
    if (cache) {
        defines.push_back("STATE_OUT");
    }
    // exp1622: pending words to run before the new ones; with keep the state after them is the state output
    const bool replay = dst->src[6] != nullptr;
    const bool keep   = replay && ggml_get_op_params_i32(dst, 2) != 0;
    if (replay) {
        defines.push_back("REPLAY");
    }
    const auto                         plan = dev.gdn_plan.find(dst);
    const d3d12_device_ctx::gdn_raw *  raw  = plan != dev.gdn_plan.end() ? &plan->second : nullptr;
    if (raw) {
        q = raw->q;
        k = raw->k;
        b = raw->b;
        defines.push_back("RAW_IN");
        if (raw->dt) {
            defines.push_back("DECAY_BIAS");
        }
    }
    // LANES threads per state row (one thread per row leaves the GPU idle: Qwen3.5-9B has 32 x 128 rows per sequence);
    // GGML_D3D12_GDN_LANES=1 = one thread per row
    static const char * lanes_env = getenv("GGML_D3D12_GDN_LANES");
    uint32_t lanes = lanes_env ? (uint32_t) std::max(1, atoi(lanes_env)) : 8u;
    while (lanes > 1 && ((lanes & (lanes - 1)) != 0 || S_v % (4 * lanes) != 0 || D3D12_WG_SIZE % lanes != 0)) {
        lanes /= 2;
    }
    if (lanes > 1) {
        defines.push_back("LANES=" + std::to_string(lanes));
    }
    GGML_ASSERT(!raw || lanes > 1);
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "gated_delta_net", hlsl_gated_delta_net, defines);

    const d3d12_binding bq = ggml_d3d12_bind_tensor(q);
    const d3d12_binding bk = ggml_d3d12_bind_tensor(k);
    const d3d12_binding bv = ggml_d3d12_bind_tensor(v);
    const d3d12_binding bg = ggml_d3d12_bind_tensor(raw ? raw->alpha : g);
    const d3d12_binding bb = ggml_d3d12_bind_tensor(b);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(s);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const uint32_t n_rows  = n_seqs * H * S_v;
    const d3d12_binding bst = cache ? ggml_d3d12_bind_tensor(cache) : bd;
    const uint32_t offset_st = cache ? bst.elem_offset : bd.elem_offset + S_v * H * n_tokens * n_seqs;
    if (!cache) {
        slot_stride = S_v * S_v * H * n_seqs;
    }

    std::vector<uint32_t> params = {
        bq.elem_offset, bk.elem_offset, bv.elem_offset, bg.elem_offset, bb.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (q->nb[1] / 4), (uint32_t) (q->nb[2] / 4), (uint32_t) (q->nb[3] / 4),
        (uint32_t) (k->nb[1] / 4), (uint32_t) (k->nb[2] / 4), (uint32_t) (k->nb[3] / 4),
        (uint32_t) (v->nb[1] / 4), (uint32_t) (v->nb[2] / 4), (uint32_t) (v->nb[3] / 4),
        (uint32_t) (g->nb[1] / 4), (uint32_t) (g->nb[2] / 4), (uint32_t) (g->nb[3] / 4),
        (uint32_t) (b->nb[1] / 4), (uint32_t) (b->nb[2] / 4), (uint32_t) (b->nb[3] / 4),
        H, n_tokens, (uint32_t) q->ne[1], (uint32_t) k->ne[1],
        (uint32_t) (v->ne[3] / q->ne[3]), (uint32_t) (v->ne[3] / k->ne[3]),
        (uint32_t) (s->nb[3] / 4), K,
        0, 0,   // t0, t1
        n_rows, ggml_d3d12_u32_from_f32(1.0f / sqrtf((float) S_v)),
        offset_st, slot_stride,
    };
    const d3d12_binding bw = raw ? ggml_d3d12_bind_tensor(raw->a) : bd;
    const d3d12_binding bt = raw && raw->dt ? ggml_d3d12_bind_tensor(raw->dt) : bd;
    if (raw) {
        // alpha is [H, n_tokens, n_seqs] where g is [1, H, n_tokens, n_seqs]
        params[16] = (uint32_t) (raw->alpha->nb[0] / 4);
        params[17] = (uint32_t) (raw->alpha->nb[1] / 4);
        params[18] = (uint32_t) (raw->alpha->nb[2] / 4);
        params.insert(params.end(), { bw.elem_offset, ggml_d3d12_u32_from_f32(raw->eps_q), ggml_d3d12_u32_from_f32(raw->post_q),
                                      ggml_d3d12_u32_from_f32(raw->eps_k), ggml_d3d12_u32_from_f32(raw->post_k) });
        if (raw->dt) {
            params.push_back(bt.elem_offset);
        }
    }
    std::array<d3d12_binding, 4> brep = {};   // pending k, v, gates + betas, number of words to replay per sequence
    if (replay) {
        GGML_ASSERT(!raw);
        for (int i = 0; i < 4; i++) {
            brep[i] = ggml_d3d12_bind_tensor(dst->src[6 + i]);
            params.push_back(brep[i].elem_offset);
        }
        for (int i = 6; i < 9; i++) {
            for (int d = 1; d < 4; d++) {
                params.push_back((uint32_t) (dst->src[i]->nb[d] / 4));
            }
        }
        params.push_back((uint32_t) ggml_get_op_params_i32(dst, 1));
        params.push_back(keep ? 1u : 0u);
    }
    const size_t t0_idx = 30;

    // with one snapshot the state carries over between token ranges, so long prompts are split to bound the
    // work per command list (same budget as flash attention)
    const uint64_t tok_work = std::max<uint64_t>(1, (uint64_t) n_rows * 3 * S_v);
    const uint32_t chunk    = K == 1 && !keep ? (uint32_t) std::max<uint64_t>(1, D3D12_FLASH_ATTN_WORK / tok_work) : n_tokens;
    const bool     big      = (uint64_t) n_tokens * tok_work > D3D12_FLASH_ATTN_WORK;
    for (uint32_t t0 = 0; t0 < n_tokens; t0 += chunk) {
        params[t0_idx]     = t0;
        params[t0_idx + 1] = std::min(n_tokens, t0 + chunk);
        if (big && dev.dispatches_in_list > 0) {
            dev.n_flush_batch++;
            ggml_d3d12_submit_and_wait(dev);
            ggml_d3d12_begin(dev, true);
        }
        std::vector<D3D12_GPU_VIRTUAL_ADDRESS> uavs = { bq.va, bk.va, bv.va, bg.va, bb.va, bs.va, bd.va };
        if (cache) {
            uavs.push_back(bst.va);
        }
        if (raw) {
            uavs.push_back(bw.va);
            if (raw->dt) {
                uavs.push_back(bt.va);
            }
        }
        if (replay) {
            for (const d3d12_binding & r : brep) {
                uavs.push_back(r.va);
            }
        }
        ggml_d3d12_dispatch(dev, pipeline, params, uavs, CEIL_DIV(n_rows * lanes, (uint32_t) D3D12_WG_SIZE));
    }
}

static void ggml_d3d12_rope(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * src2,
                            ggml_tensor * dst, bool backward = false) {
    std::vector<std::string> defines;
    if (dst->type == GGML_TYPE_BF16) {
        defines.push_back("TYPE_BF16");
        defines.push_back("USE_16BIT");
    } else {
        ggml_d3d12_float_type_define(dst->type, defines);
    }
    if (src2) {
        defines.push_back("FF_FUNC");
    }
    if (backward) {
        defines.push_back("BACKWARD");
    }
    d3d12_pipeline & pipeline =
        ggml_d3d12_get_pipeline(dev, backward ? "rope_back" : "rope", hlsl_rope, defines);

    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1 = ggml_d3d12_bind_tensor(src1);
    const d3d12_binding b2 = src2 ? ggml_d3d12_bind_tensor(src2) : b0;
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src0->type);

    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const int n_offs     = ((int32_t *) dst->op_params)[15];
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (int32_t *) dst->op_params + 5,  sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params + 6,  sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params + 7,  sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params + 8,  sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params + 9,  sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    int sections[4];
    memcpy(sections, (int32_t *) dst->op_params + 11, 4 * sizeof(int));
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(dst), corr_dims);

    const uint32_t n_threads = (uint32_t) (ggml_nelements(src0) / 2);
    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, src2 ? b2.elem_offset : 0u, bd.elem_offset,
        (uint32_t) (src0->nb[1] / ts), (uint32_t) (src0->nb[2] / ts), (uint32_t) (src0->nb[3] / ts),
        (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        n_threads, (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        (uint32_t) n_dims, (uint32_t) mode,
        ggml_d3d12_u32_from_f32(theta_scale), ggml_d3d12_u32_from_f32(attn_factor),
        ggml_d3d12_u32_from_f32(freq_scale), ggml_d3d12_u32_from_f32(ext_factor),
        ggml_d3d12_u32_from_f32(corr_dims[0]), ggml_d3d12_u32_from_f32(corr_dims[1]),
        (uint32_t) sections[0], (uint32_t) sections[1], (uint32_t) sections[2], (uint32_t) sections[3],
        (uint32_t) n_offs,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, b2.va, bd.va }, CEIL_DIV(n_threads, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_glu(d3d12_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    std::vector<std::string> defines;
    ggml_d3d12_float_type_define(dst->type, defines);
    defines.push_back(std::string("OP_") + ggml_glu_op_name(ggml_get_glu_op(dst)));
    if (!src1) {
        defines.push_back("NO_SPLIT");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "glu", hlsl_glu, defines);

    const d3d12_binding b0 = ggml_d3d12_bind_tensor(src0);
    const d3d12_binding b1 = src1 ? ggml_d3d12_bind_tensor(src1) : b0;
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        ts = ggml_type_size(dst->type);
    const ggml_tensor * s1 = src1 ? src1 : src0;
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        b0.elem_offset, src1 ? b1.elem_offset : 0u, bd.elem_offset,
        (uint32_t) (src0->nb[1] / ts), (uint32_t) (src0->nb[2] / ts), (uint32_t) (src0->nb[3] / ts),
        (uint32_t) (s1->nb[1] / ts), (uint32_t) (s1->nb[2] / ts), (uint32_t) (s1->nb[3] / ts),
        (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        ne, (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) ((int32_t *) dst->op_params)[1],
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 2)),
        ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 3)),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_unary(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    ggml_d3d12_float_type_define(dst->type, defines);
    defines.push_back(dst->op == GGML_OP_UNARY ? ggml_unary_op_name(ggml_get_unary_op(dst)) : ggml_op_name(dst->op));
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "unary", hlsl_unary, defines);

    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const bool          clamp = dst->op == GGML_OP_CLAMP;
    const bool          xielu = dst->op == GGML_OP_UNARY && ggml_get_unary_op(dst) == GGML_UNARY_OP_XIELU;
    const int           po    = xielu ? 1 : 0;   // XIELU keeps its four parameters at op_params 1..4

    std::vector<uint32_t> params = {
        ne, bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / ts), (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        clamp || xielu ? ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, po)) : 0u,
        clamp || xielu ? ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, po + 1)) : 0u,
        xielu ? ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 3)) : 0u,
        xielu ? ggml_d3d12_u32_from_f32(ggml_get_op_params_f32(dst, 4)) : 0u,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// GET_ROWS of a quantized source: the dequant paths of the matrix-vector kernel, TPR threads per row
static void ggml_d3d12_get_rows_quant(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst, bool cpyq = false) {
    const uint32_t tpr = std::min<uint32_t>(32, dev.mm_tpr_max);
    std::string    define = "SRC0_";
    define += ggml_type_name(src->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    std::vector<std::string> defs = { define, "TPR=" + std::to_string(tpr) };
    if (cpyq) {
        defs.push_back("CPYQ");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, cpyq ? "get_rows_q_cpy" : "get_rows_q", hlsl_get_rows_q, defs);
    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bi = ggml_d3d12_bind_tensor(cpyq ? dst : idx);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const size_t        td = ggml_type_size(dst->type);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);

    const std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        cpyq ? 0u : (uint32_t) (idx->nb[0] / 4), cpyq ? 0u : (uint32_t) (idx->nb[1] / 4), cpyq ? 0u : (uint32_t) (idx->nb[2] / 4),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) dst->ne[0], (uint32_t) (cpyq ? src->ne[1] : idx->ne[0]), (uint32_t) (cpyq ? src->ne[2] : idx->ne[1]), n_rows,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bi.va, bd.va }, CEIL_DIV(n_rows * tpr, (uint32_t) D3D12_WG_SIZE));
}

static void ggml_d3d12_get_rows(d3d12_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst) {
    if (ggml_is_quantized(src->type)) {
        ggml_d3d12_get_rows_quant(dev, src, idx, dst);
        return;
    }
    std::string define = "SRC_";
    define += ggml_type_name(src->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "get_rows", hlsl_get_rows, { define });

    const d3d12_binding bs = ggml_d3d12_bind_tensor(src);
    const d3d12_binding bi = ggml_d3d12_bind_tensor(idx);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const size_t        td = ggml_type_size(dst->type);
    const bool          quant   = ggml_is_quantized(src->type);
    const uint32_t      n_units = (uint32_t) (quant ? ggml_nrows(dst) * (dst->ne[0] / 32) : ggml_nelements(dst));

    std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (idx->nb[0] / 4), (uint32_t) (idx->nb[1] / 4), (uint32_t) (idx->nb[2] / 4),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) dst->ne[0], (uint32_t) idx->ne[0], (uint32_t) idx->ne[1], n_units,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bi.va, bd.va }, CEIL_DIV(n_units, (uint32_t) D3D12_WG_SIZE));
}

static bool ggml_d3d12_unary_supported(ggml_unary_op op) {
    switch (op) {
        case GGML_UNARY_OP_ABS: case GGML_UNARY_OP_SGN: case GGML_UNARY_OP_NEG: case GGML_UNARY_OP_STEP:
        case GGML_UNARY_OP_TANH: case GGML_UNARY_OP_ELU: case GGML_UNARY_OP_RELU: case GGML_UNARY_OP_SIGMOID:
        case GGML_UNARY_OP_GELU: case GGML_UNARY_OP_GELU_QUICK: case GGML_UNARY_OP_GELU_ERF: case GGML_UNARY_OP_SILU:
        case GGML_UNARY_OP_HARDSWISH: case GGML_UNARY_OP_HARDSIGMOID: case GGML_UNARY_OP_EXP: case GGML_UNARY_OP_SOFTPLUS:
        case GGML_UNARY_OP_EXPM1: case GGML_UNARY_OP_FLOOR: case GGML_UNARY_OP_CEIL: case GGML_UNARY_OP_ROUND:
        case GGML_UNARY_OP_TRUNC: case GGML_UNARY_OP_XIELU:
            return true;
        default:
            return false;
    }
}

static void ggml_d3d12_encode_node(d3d12_device_ctx & dev, ggml_tensor * node);

// a chain of f32 ADDs at node i whose operands are views of one tensor with the same strides (the MoE expert
// sum): one dispatch; returns the nodes consumed, 0 when the chain does not qualify
static int ggml_d3d12_encode_multi_add(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    const int     max_src = 16;
    ggml_tensor * first   = cgraph->nodes[i];
    ggml_tensor * base    = first->src[0]->view_src;
    if (dev.no_fuse || base == nullptr || base->type != GGML_TYPE_F32 || first->type != GGML_TYPE_F32) {
        return 0;
    }
    // an operand qualifies if it is an f32 view of base with the shape of dst and the strides of the first one
    auto same_view = [&](const ggml_tensor * v) {
        return v->view_src == base && v->type == GGML_TYPE_F32 && ggml_are_same_shape(v, first) &&
               v->nb[0] == sizeof(float) && v->nb[1] == first->src[0]->nb[1] && v->nb[2] == first->src[0]->nb[2] &&
               v->nb[3] == first->src[0]->nb[3] && v->view_offs % sizeof(float) == 0;
    };
    if (!same_view(first->src[0]) || !same_view(first->src[1])) {
        return 0;
    }
    std::vector<ggml_tensor *> views = { first->src[0], first->src[1] };
    int n = 1;
    while ((int) views.size() < max_src && i + n < cgraph->n_nodes) {
        ggml_tensor * next = cgraph->nodes[i + n];
        if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[i + n - 1] || !same_view(next->src[1]) ||
            !ggml_can_fuse(cgraph, i + n - 1, { GGML_OP_ADD, GGML_OP_ADD })) {
            break;
        }
        views.push_back(next->src[1]);
        n++;
    }
    if (n < 2) {
        return 0;   // a single ADD gains nothing
    }
    ggml_tensor * dst = cgraph->nodes[i + n - 1];
    ggml_d3d12_group_barrier(dev, cgraph->nodes + i, n);
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "multi_add", hlsl_multi_add, {});

    const d3d12_binding bs = ggml_d3d12_bind_tensor(base);
    const d3d12_binding bd = ggml_d3d12_bind_tensor(dst);
    const ggml_tensor * v0 = views[0];
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = {
        ne, bd.elem_offset, (uint32_t) views.size(), (uint32_t) dst->ne[0],
        (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], (uint32_t) (v0->nb[1] / 4), (uint32_t) (v0->nb[2] / 4),
        (uint32_t) (v0->nb[3] / 4), 0, 0, 0,
    };
    for (int k = 0; k < max_src; k++) {
        params.push_back(k < (int) views.size() ? bs.elem_offset + (uint32_t) (views[k]->view_offs / 4) : 0);
    }
    ggml_d3d12_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
    return n;
}

// the MoE router at node i: SOFT_MAX, RESHAPE, ARGSORT, VIEW (top-k ids), GET_ROWS [, RESHAPE, SUM_ROWS, CLAMP,
// DIV, RESHAPE] in one dispatch; returns the nodes consumed, 0 when the pattern does not match
static int ggml_d3d12_encode_topk_moe(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    static constexpr std::initializer_list<ggml_op> ops_norm = {
        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE,  GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
        GGML_OP_RESHAPE,  GGML_OP_SUM_ROWS, GGML_OP_CLAMP,   GGML_OP_DIV,  GGML_OP_RESHAPE,
    };
    static constexpr std::initializer_list<ggml_op> ops_plain = {
        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    };
    if (dev.no_fuse) {
        return 0;
    }
    int n = 0;
    if (ggml_can_fuse_subgraph(cgraph, i, ops_norm, { i + 3, i + 9 }) &&
        ggml_check_edges(cgraph, i, { { 1, 0, 0 }, { 2, 0, 0 }, { 3, 0, 2 }, { 4, 0, 1 }, { 4, 1, 3 }, { 5, 0, 4 },
                                      { 6, 0, 5 }, { 7, 0, 6 }, { 8, 0, 5 }, { 8, 1, 7 }, { 9, 0, 8 } })) {
        n = 10;
    } else if (ggml_can_fuse_subgraph(cgraph, i, ops_plain, { i + 3, i + 4 }) &&
               ggml_check_edges(cgraph, i, { { 1, 0, 0 }, { 2, 0, 0 }, { 3, 0, 2 }, { 4, 0, 1 }, { 4, 1, 3 } })) {
        n = 5;
    } else {
        return 0;
    }
    ggml_tensor * softmax = cgraph->nodes[i];
    ggml_tensor * logits  = softmax->src[0];
    ggml_tensor * ids     = cgraph->nodes[i + 3];
    ggml_tensor * weights = cgraph->nodes[i + n - 1];
    float scale, max_bias;
    memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));
    const uint32_t n_expert = (uint32_t) logits->ne[0];
    const uint32_t n_used   = (uint32_t) ids->ne[0];
    const uint32_t n_tokens = (uint32_t) logits->ne[1];
    if (scale != 1.0f || max_bias != 0.0f || softmax->src[1] || softmax->src[2] || logits->type != GGML_TYPE_F32 ||
        weights->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(logits) ||
        !ggml_is_contiguous(weights) || ggml_nrows(logits) != n_tokens || n_expert > 1024 || n_used > n_expert ||
        ids->nb[0] != sizeof(int32_t) || ids->ne[1] != (int64_t) n_tokens || ggml_nelements(weights) != (int64_t) n_used * n_tokens) {
        return 0;
    }
    std::vector<std::string> defines;
    float clamp_min = -INFINITY, clamp_max = INFINITY;
    if (n == 10) {
        defines.push_back("NORM");
        clamp_min = ggml_get_op_params_f32(cgraph->nodes[i + 7], 0);
        clamp_max = ggml_get_op_params_f32(cgraph->nodes[i + 7], 1);
    }
    ggml_d3d12_group_barrier(dev, cgraph->nodes + i, n);
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "topk_moe", hlsl_topk_moe, defines);
    const d3d12_binding bl = ggml_d3d12_bind_tensor(logits);
    const d3d12_binding bi = ggml_d3d12_bind_tensor(ids);
    const d3d12_binding bw = ggml_d3d12_bind_tensor(weights);
    const std::vector<uint32_t> params = {
        bl.elem_offset, bi.elem_offset, bw.elem_offset, n_expert, n_used, n_expert, (uint32_t) (ids->nb[1] / 4),
        n_used, n_tokens, ggml_d3d12_u32_from_f32(clamp_min), ggml_d3d12_u32_from_f32(clamp_max), 0u,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bl.va, bi.va, bw.va }, n_tokens);
    return n;
}

// exp802: sigmoid gating + expert bias + norm (upstream TOPK_MOE_SIGMOID_NORM_BIAS, used by LFM2): 11 nodes, one dispatch
static int ggml_d3d12_encode_topk_moe_sigmoid(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    static constexpr std::initializer_list<ggml_op> ops = {
        GGML_OP_UNARY,   GGML_OP_RESHAPE,  GGML_OP_ADD,  GGML_OP_ARGSORT, GGML_OP_VIEW,    GGML_OP_GET_ROWS,
        GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV,    GGML_OP_RESHAPE,
    };
    if (dev.no_fuse || ggml_get_unary_op(cgraph->nodes[i]) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, ops, { i + 4, i + 10 }) ||
        !ggml_check_edges(cgraph, i, { { 1, 0, 0 }, { 2, 0, 0 }, { 3, 0, 2 }, { 4, 0, 3 }, { 5, 0, 1 }, { 5, 1, 4 },
                                       { 6, 0, 5 }, { 7, 0, 6 }, { 8, 0, 7 }, { 9, 0, 6 }, { 9, 1, 8 }, { 10, 0, 9 } })) {
        return 0;
    }
    ggml_tensor * logits  = cgraph->nodes[i]->src[0];
    ggml_tensor * bias    = cgraph->nodes[i + 2]->src[1];
    ggml_tensor * ids     = cgraph->nodes[i + 4];
    ggml_tensor * weights = cgraph->nodes[i + 10];
    const uint32_t n_expert = (uint32_t) logits->ne[0];
    const uint32_t n_used   = (uint32_t) ids->ne[0];
    const uint32_t n_tokens = (uint32_t) logits->ne[1];
    if (logits->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(logits) || !ggml_is_contiguous(bias) || ggml_nrows(bias) != 1 ||
        bias->ne[0] != (int64_t) n_expert || !ggml_is_contiguous(weights) || ggml_nrows(logits) != n_tokens ||
        n_expert > 1024 || n_used > n_expert || ids->nb[0] != sizeof(int32_t) || ids->ne[1] != (int64_t) n_tokens ||
        ggml_nelements(weights) != (int64_t) n_used * n_tokens) {
        return 0;
    }
    const float clamp_min = ggml_get_op_params_f32(cgraph->nodes[i + 8], 0);
    const float clamp_max = ggml_get_op_params_f32(cgraph->nodes[i + 8], 1);
    ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 11);
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "topk_moe", hlsl_topk_moe, { "NORM", "SIGMOID" });
    const d3d12_binding bl = ggml_d3d12_bind_tensor(logits);
    const d3d12_binding bi = ggml_d3d12_bind_tensor(ids);
    const d3d12_binding bw = ggml_d3d12_bind_tensor(weights);
    const d3d12_binding bb = ggml_d3d12_bind_tensor(bias);
    const std::vector<uint32_t> params = {
        bl.elem_offset, bi.elem_offset, bw.elem_offset, n_expert, n_used, n_expert, (uint32_t) (ids->nb[1] / 4),
        n_used, n_tokens, ggml_d3d12_u32_from_f32(clamp_min), ggml_d3d12_u32_from_f32(clamp_max), bb.elem_offset,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bl.va, bi.va, bw.va, bb.va }, n_tokens);
    return 11;
}

static bool ggml_d3d12_is_noop(const ggml_tensor * node) {
    return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE ||
           node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_RESHAPE;
}

// exp1574: finds the GATED_DELTA_NET nodes whose q / k norm, decay and beta steps can be computed inside the kernel. These steps are then
// left out, so the values they start from must stay untouched until the GATED_DELTA_NET itself runs. Short batches only: the kernel
// repeats the norms for every state row.
static void ggml_d3d12_plan_gdn(d3d12_device_ctx & dev, const ggml_cgraph * cgraph) {
    dev.gdn_plan.clear();
    dev.gdn_skip.clear();
    if (!ggml_d3d12_fuse_gdn(dev) || dev.no_fuse) {
        return;
    }
    static const char * lanes_env = getenv("GGML_D3D12_GDN_LANES");
    for (int g = 0; g < cgraph->n_nodes; g++) {
        ggml_tensor * gdn = cgraph->nodes[g];
        if (gdn->op != GGML_OP_GATED_DELTA_NET || (gdn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || gdn->src[2]->ne[2] > 8 ||
            gdn->src[2]->ne[0] % 32 != 0 || gdn->src[3]->ne[0] != 1 || gdn->src[6] || lanes_env) {
            continue;
        }
        int  skipped[9], ns = 0;
        // a node in front of g with one use that nobody else reads: its index goes to skipped
        auto single = [&](const ggml_tensor * t, ggml_op op) {
            for (int i = g - 1; t && t->op == op && i >= 0 && i >= g - 64; i--) {
                if (cgraph->nodes[i] == t) {
                    const bool ok = ggml_node_get_use_count(cgraph, i) == 1 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && (t->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                                    t->type == GGML_TYPE_F32 && (op == GGML_OP_RESHAPE || !t->view_src);
                    if (ok) {
                        skipped[ns++] = i;
                    }
                    return ok;
                }
            }
            return false;
        };
        d3d12_device_ctx::gdn_raw r = {};
        auto norm = [&](ggml_tensor * sc, ggml_tensor *& x, float & eps, float & post) {
            if (!single(sc, GGML_OP_SCALE) || ggml_get_op_params_f32(sc, 1) != 0.0f || !single(sc->src[0], GGML_OP_RMS_NORM)) {
                return false;
            }
            x    = sc->src[0]->src[0];
            eps  = ggml_get_op_params_f32(sc->src[0], 0);
            post = ggml_get_op_params_f32(sc, 0);
            return x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float);
        };
        if (!norm(gdn->src[0], r.q, r.eps_q, r.post_q) || !norm(gdn->src[1], r.k, r.eps_k, r.post_k)) {
            continue;
        }
        // the order of the calls above and below: q scale, q norm, k scale, k norm, reshape, mul, softplus, sigmoid
        ggml_tensor * rs = gdn->src[3], * mul = rs->src[0], * bs = gdn->src[4];
        if (!single(rs, GGML_OP_RESHAPE) || !single(mul, GGML_OP_MUL) || !single(mul->src[0], GGML_OP_UNARY) || !single(bs, GGML_OP_UNARY)) {
            continue;
        }
        const int64_t H = gdn->src[2]->ne[1];
        r.alpha = mul->src[0]->src[0];
        r.a     = mul->src[1];
        r.b     = bs->src[0];
        if (ggml_get_unary_op(mul->src[0]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(bs) != GGML_UNARY_OP_SIGMOID || r.alpha->type != GGML_TYPE_F32 ||
            r.a->type != GGML_TYPE_F32 || r.b->type != GGML_TYPE_F32 || r.a->ne[0] != H || ggml_nrows(r.a) != 1 || r.a->nb[0] != sizeof(float) ||
            r.alpha->ne[0] != H || r.alpha->ne[1] != gdn->src[2]->ne[2] || r.alpha->ne[2] != gdn->src[2]->ne[3] || r.alpha->ne[3] != 1) {
            continue;
        }
        ggml_tensor * add = r.alpha;
        if (ggml_d3d12_fuse_gdn_level(dev) >= 2 && ns == 8 && add->op == GGML_OP_ADD && add->src[1]->type == GGML_TYPE_F32 && add->src[1]->ne[0] == H &&
            ggml_nrows(add->src[1]) == 1 && add->src[1]->nb[0] == sizeof(float) && add->src[0]->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(add->src[0], add) && single(add, GGML_OP_ADD)) {
            r.alpha = add->src[0];
            r.dt    = add->src[1];
        }
        // from the first reader that is left out up to the GATED_DELTA_NET nothing that still runs may write to a value, nor may the result land on it
        const std::array<std::pair<const ggml_tensor *, int>, 6> in = { { { r.q, skipped[1] }, { r.k, skipped[3] }, { r.alpha, skipped[r.dt ? 8 : 6] }, { r.a, skipped[6] }, { r.b, skipped[7] }, { r.dt ? r.dt : r.a, skipped[r.dt ? 8 : 6] } } };
        bool ok = ns == (r.dt ? 9 : 8);
        for (const auto & t : in) {
            for (int i = t.second + 1; i <= g && ok; i++) {
                const ggml_tensor * n = cgraph->nodes[i];
                ok = std::find(skipped, skipped + ns, i) != skipped + ns || ggml_d3d12_is_noop(n) || !ggml_d3d12_ranges_overlap(n, t.first);
            }
        }
        if (!ok) {
            continue;
        }
        dev.gdn_plan[gdn] = r;
        for (int i = 0; i < ns; i++) {
            dev.gdn_skip[cgraph->nodes[skipped[i]]] = true;
        }
    }
}

// exp1595: CONCAT(state, x) -> VIEW -> CPY(cache) and -> SSM_CONV for one new word (Qwen3.5: every linear attention layer): the SSM_CONV reads state and x
// itself and writes the new state, the CONCAT and the CPY are left out. The state may be read from the place the new one goes to: one thread owns a channel.
static void ggml_d3d12_plan_conv(d3d12_device_ctx & dev, const ggml_cgraph * cgraph) {
    static const char * on_var = getenv("GGML_D3D12_FUSE_CONV");
    const bool on = ggml_d3d12_switch(dev, on_var, GGML_D3D12_MTT_FUSE_CONV) != 0;
    dev.conv_plan.clear();
    if (!on || dev.no_fuse) {
        return;
    }
    const auto root    = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    const auto same    = [&](const ggml_tensor * a, const ggml_tensor * b) { return root(a)->buffer == root(b)->buffer && a->data == b->data; };
    const auto overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {   // of the tensors themselves, not of the cache they are views of
        return root(a)->buffer == root(b)->buffer && (const char *) a->data < (const char *) b->data + ggml_nbytes(b) && (const char *) b->data < (const char *) a->data + ggml_nbytes(a);
    };
    for (int c = 0; c < cgraph->n_nodes; c++) {
        ggml_tensor * conv = cgraph->nodes[c];
        if (conv->op != GGML_OP_SSM_CONV || !(conv->flags & GGML_TENSOR_FLAG_COMPUTE) || conv->type != GGML_TYPE_F32 || conv->ne[1] != 1 || conv->ne[2] != 1 || conv->ne[3] != 1) {
            continue;
        }
        const ggml_tensor * cat = conv->src[0], * w = conv->src[1];
        if (cat->op != GGML_OP_CONCAT || cat->type != GGML_TYPE_F32 || (cat->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_get_op_params_i32(cat, 0) != 0 || w->type != GGML_TYPE_F32) {
            continue;
        }
        d3d12_device_ctx::conv_raw r = { cat->src[0], cat->src[1], nullptr, false };
        const int64_t n_old = w->ne[0] - 1, nr = cat->ne[1];
        if (n_old < 1 || n_old > 7 || r.state->ne[0] != n_old || r.x->ne[0] != 1 || r.state->type != GGML_TYPE_F32 || r.x->type != GGML_TYPE_F32 || !ggml_is_contiguous(r.state) ||
            root(r.state)->data == nullptr || root(r.x)->data == nullptr) {
            continue;
        }
        int at = -1, cp = -1;
        for (int i = c - 1; i >= 0 && i >= c - 64 && at < 0; i--) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (n == cat) {
                at = i;
            } else if (n->op == GGML_OP_CPY && n->src[0]->op == GGML_OP_VIEW && n->src[0]->view_src == cat) {
                cp = i;
            }
        }
        if (at < 0 || cp < 0 || ggml_node_get_use_count(cgraph, at) != 2) {   // read by the SSM_CONV and by the view of the CPY only
            continue;
        }
        r.cpy = cgraph->nodes[cp];
        const ggml_tensor * last = r.cpy->src[0];
        if ((r.cpy->flags & GGML_TENSOR_FLAG_OUTPUT) || r.cpy->type != GGML_TYPE_F32 || !ggml_is_contiguous(r.cpy) || ggml_nelements(r.cpy) != n_old * nr || r.cpy->data == nullptr ||
            last->ne[0] != n_old || last->ne[1] != nr || last->nb[0] != cat->nb[0] || last->nb[1] != cat->nb[1] || last->view_offs != cat->nb[0]) {
            continue;
        }
        r.in_place = same(r.cpy, r.state);
        const bool          act = c + 1 < cgraph->n_nodes && cgraph->nodes[c + 1]->op == GGML_OP_UNARY && cgraph->nodes[c + 1]->src[0] == conv;
        const ggml_tensor * out[2] = { conv, act ? cgraph->nodes[c + 1] : conv };
        bool ok = (r.in_place || !overlap(r.cpy, r.state)) && !overlap(r.cpy, r.x) && !overlap(r.cpy, w);
        for (const ggml_tensor * o : out) {
            ok = ok && !overlap(o, r.state) && !overlap(o, r.x) && !overlap(o, r.cpy);
        }
        // the reads move from the CONCAT to the SSM_CONV, the write of the new state from the CPY to the SSM_CONV
        for (int i = at + 1; i < c && ok; i++) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (i == cp || ggml_d3d12_is_noop(n) || dev.gdn_skip.count(n)) {
                continue;
            }
            ok = !overlap(n, r.state) && !overlap(n, r.x) && !overlap(n, r.cpy);
            for (int k = 0; k < GGML_MAX_SRC && ok && i > cp; k++) {
                ok = !n->src[k] || !overlap(n->src[k], r.cpy);
            }
        }
        if (ok) {
            dev.conv_plan[conv]                = r;
            dev.gdn_skip[cgraph->nodes[at]]    = true;
            dev.gdn_skip[r.cpy]                = true;
        }
    }
}

// SSM_CONV [+ SILU] with a plan of ggml_d3d12_plan_conv; returns the number of nodes consumed
static int ggml_d3d12_encode_conv_state(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i, const d3d12_device_ctx::conv_raw & r) {
    ggml_tensor * node = cgraph->nodes[i], * dst = node;
    if (ggml_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }) && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU &&
        cgraph->nodes[i + 1]->type == GGML_TYPE_F32 && ggml_are_same_shape(node, cgraph->nodes[i + 1])) {
        dst = cgraph->nodes[i + 1];
    }
    ggml_tensor conv = *node, cpy = *r.cpy;
    conv.src[0] = r.state;
    conv.src[2] = r.x;
    cpy.src[0]  = r.state;
    ggml_tensor * tmp[3] = { &conv, &cpy, dst };
    ggml_d3d12_group_barrier(dev, tmp, dst == node ? 2 : 3);

    std::vector<std::string> defines = { "STATE_IO", "N_OLD=" + std::to_string(r.state->ne[0]) };
    if (r.in_place) {
        defines.push_back("IN_PLACE");
    }
    if (dst != node) {
        defines.push_back("FUSE_SILU");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "ssm_conv", hlsl_ssm_conv, defines);
    const d3d12_binding b0 = ggml_d3d12_bind_tensor(r.state), b1 = ggml_d3d12_bind_tensor(node->src[1]), bd = ggml_d3d12_bind_tensor(dst);
    const d3d12_binding bn = ggml_d3d12_bind_tensor(r.cpy), bx = ggml_d3d12_bind_tensor(r.x);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset, bn.elem_offset, bx.elem_offset,
        (uint32_t) (node->src[1]->nb[1] / 4), (uint32_t) (dst->nb[0] / 4), (uint32_t) (r.x->nb[1] / 4), ne,
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va, bn.va, bx.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
    return dst == node ? 1 : 2;
}

// the barrier of a GATED_DELTA_NET group: with a plan the kernel reads the values in front of the left out steps
static void ggml_d3d12_gdn_barrier(d3d12_device_ctx & dev, ggml_tensor * const * nodes, int n) {
    const auto plan = dev.gdn_plan.find(nodes[0]);
    if (plan == dev.gdn_plan.end()) {
        ggml_d3d12_group_barrier(dev, nodes, n);
        return;
    }
    ggml_tensor gdn = *nodes[0];
    gdn.src[0] = plan->second.q;
    gdn.src[1] = plan->second.k;
    gdn.src[3] = plan->second.alpha;
    gdn.src[4] = plan->second.b;
    gdn.src[6] = plan->second.a;
    gdn.src[7] = plan->second.dt;
    ggml_tensor * tmp[4] = { &gdn };
    GGML_ASSERT(n <= 4);
    std::copy(nodes + 1, nodes + n, tmp + 1);
    ggml_d3d12_group_barrier(dev, tmp, n);
}

// GATED_DELTA_NET + the CPY of its state snapshots into the recurrent cache (same conditions as
// ggml_cuda_try_gdn_cache_fusion): the kernel writes the states straight into the cache view; returns the number
// of nodes consumed, 0 when the pattern does not match
static int ggml_d3d12_encode_gdn_cache(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * gdn = cgraph->nodes[i];
    if (dev.no_fuse || gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * v         = gdn->src[2];
    const int64_t       S_v       = v->ne[0];
    const int64_t       H         = v->ne[1];
    const int64_t       n_tokens  = v->ne[2];
    const int64_t       n_seqs    = v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0);
    const int64_t       n_written = std::min<int64_t>(n_tokens, K);
    const size_t        tail_off  = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // the CPY is the first real node after the GATED_DELTA_NET
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_d3d12_is_noop(cgraph->nodes[j])) {
        j++;
    }
    if (j >= cgraph->n_nodes || j - i + 1 > 4) {
        return 0;
    }
    ggml_tensor * cpy = cgraph->nodes[j];
    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * src   = cpy->src[0];
    ggml_tensor *       cache = cpy->src[1];
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return 0;
    }
    if (cache->op != GGML_OP_VIEW || cache->type != GGML_TYPE_F32 || cache->data == nullptr || cache->ne[0] != D ||
        cache->ne[1] != n_seqs || cache->ne[2] != n_written || cache->ne[3] != 1 || cache->nb[0] != sizeof(float) ||
        cache->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }
    ggml_d3d12_gdn_barrier(dev, cgraph->nodes + i, j - i + 1);
    ggml_d3d12_gated_delta_net(dev, gdn, cache, K > 1 ? (uint32_t) (cache->nb[2] / sizeof(float)) : 0u);
    return j - i + 1;
}

// [SCALE ->] SIGMOID -> SCALE feeding DSV4_HC_POST src[2] (qwen4exp hc_combine; upstream CUDA fusion.cu: 4-op chain, and
// the 3-op chain of a8fd0643e when the inject was already scaled in hc_mix): one dispatch, the weights are computed in the
// kernel. exp1383. GGML_D3D12_NO_FUSE=1 encodes every node on its own. Returns the number of nodes consumed, 0 = no match.
static int ggml_d3d12_encode_hc_post_gate(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    static const char * hg_env = getenv("GGML_D3D12_HC_GATE");   // =0: no gate fusion (A/B)
    if (dev.no_fuse || (hg_env && atoi(hg_env) == 0)) {
        return 0;
    }
    const bool four = cgraph->nodes[i]->op == GGML_OP_SCALE;
    const int  n    = four ? 4 : 3;
    if (four) {
        if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i + 3 }) ||
            !ggml_check_edges(cgraph, i, { { 1, 0, 0 }, { 2, 0, 1 }, { 3, 2, 2 } })) {
            return 0;
        }
    } else {
        if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i + 2 }) ||
            !ggml_check_edges(cgraph, i, { { 1, 0, 0 }, { 2, 2, 1 } })) {
            return 0;
        }
    }
    const ggml_tensor * scale_in  = four ? cgraph->nodes[i] : nullptr;
    const ggml_tensor * sigmoid   = cgraph->nodes[four ? i + 1 : i];
    const ggml_tensor * scale_out = cgraph->nodes[i + n - 2];
    ggml_tensor *       hc_post   = cgraph->nodes[i + n - 1];
    ggml_tensor *       raw       = four ? scale_in->src[0] : sigmoid->src[0];
    if (ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || ggml_get_op_params_f32(scale_out, 1) != 0.0f ||
        (scale_in != nullptr && ggml_get_op_params_f32(scale_in, 1) != 0.0f) || raw->type != GGML_TYPE_F32 ||
        scale_out->type != GGML_TYPE_F32 || !ggml_are_same_shape(raw, scale_out) || hc_post->type != GGML_TYPE_F32) {
        return 0;
    }
    // the allocator may reuse the memory of the dead raw weights for hc_post's output: the fused kernel still reads them
    // while other threads write, so the two byte ranges must not overlap (upstream: ggml_cuda_check_fusion_memory_ranges)
    const char * ra = (const char *) raw->data;
    const char * da = (const char *) hc_post->data;
    if (ra < da + ggml_nbytes(hc_post) && da < ra + ggml_nbytes(raw)) {
        return 0;
    }
    ggml_d3d12_group_barrier(dev, cgraph->nodes + i, n);
    ggml_d3d12_dsv4_hc_post(dev, hc_post, raw, scale_in ? ggml_get_op_params_f32(scale_in, 0) : 1.0f,
                            ggml_get_op_params_f32(scale_out, 0));
    return n;
}

// exp1564: [ADD +] SILU / SIGMOID / SOFTPLUS + MUL as one dispatch: dst = act(a [+ c]) * b (gates of the linear attention, SILU + MUL MLPs).
// GGML_D3D12_FUSE_ACT=1 turns it on. Returns the nodes consumed, 0 = not fused.
static int ggml_d3d12_encode_act_mul(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    static const char * on_var = getenv("GGML_D3D12_FUSE_ACT");
    const bool on = ggml_d3d12_switch(dev, on_var, GGML_D3D12_MTT_FUSE_ACT) != 0;
    if (!on || dev.no_fuse) {
        return 0;
    }
    ggml_tensor * add = cgraph->nodes[i]->op == GGML_OP_ADD ? cgraph->nodes[i] : nullptr;
    const int     n   = add ? 3 : 2;
    if (add ? !ggml_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }) : !ggml_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL })) {
        return 0;
    }
    ggml_tensor *       un  = cgraph->nodes[i + n - 2];
    if (dev.gdn_skip.count(un)) {
        return 0;
    }
    ggml_tensor *       mul = cgraph->nodes[i + n - 1];
    ggml_tensor *       a   = add ? add->src[0] : un->src[0];
    ggml_tensor *       c   = add ? add->src[1] : nullptr;
    ggml_tensor *       b   = mul->src[0] == un ? mul->src[1] : mul->src[0];
    const ggml_unary_op op  = ggml_get_unary_op(un);
    if ((op != GGML_UNARY_OP_SILU && op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) || b == un || (add && un->src[0] != add) ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || (c && c->type != GGML_TYPE_F32) || un->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, mul) || !ggml_is_contiguous(mul)) {
        return 0;
    }
    // dst may share memory with an input only element by element
    const std::array<ggml_tensor *, 3> in = { a, b, c };
    for (const ggml_tensor * t : in) {
        if (t && ggml_d3d12_ranges_overlap(t, mul) && !(t->data == mul->data && ggml_are_same_shape(t, mul) && ggml_is_contiguous(t))) {
            return 0;
        }
    }
    std::vector<std::string> defines = { op == GGML_UNARY_OP_SILU ? "SILU" : op == GGML_UNARY_OP_SIGMOID ? "SIGMOID" : "SOFTPLUS" };
    if (c) {
        defines.push_back("HAS_ADD");
    }
    ggml_d3d12_group_barrier(dev, cgraph->nodes + i, n);
    d3d12_pipeline &    pipeline = ggml_d3d12_get_pipeline(dev, "act_mul", hlsl_act_mul, defines);
    const d3d12_binding ba = ggml_d3d12_bind_tensor(a);
    const d3d12_binding bb = ggml_d3d12_bind_tensor(b);
    const d3d12_binding bc = c ? ggml_d3d12_bind_tensor(c) : ba;
    const d3d12_binding bd = ggml_d3d12_bind_tensor(mul);
    const ggml_tensor * cc = c ? c : a;
    const uint32_t      ne = (uint32_t) ggml_nelements(mul);
    const std::vector<uint32_t> params = {
        ne, bd.elem_offset, (uint32_t) mul->ne[0], (uint32_t) mul->ne[1], (uint32_t) mul->ne[2],
        ba.elem_offset, (uint32_t) (a->nb[0] / 4), (uint32_t) (a->nb[1] / 4), (uint32_t) (a->nb[2] / 4), (uint32_t) (a->nb[3] / 4),
        bb.elem_offset, (uint32_t) (b->nb[0] / 4), (uint32_t) (b->nb[1] / 4), (uint32_t) (b->nb[2] / 4), (uint32_t) (b->nb[3] / 4),
        (uint32_t) b->ne[0], (uint32_t) b->ne[1], (uint32_t) b->ne[2], (uint32_t) b->ne[3],
        bc.elem_offset, (uint32_t) (cc->nb[0] / 4), (uint32_t) (cc->nb[1] / 4), (uint32_t) (cc->nb[2] / 4), (uint32_t) (cc->nb[3] / 4),
        (uint32_t) cc->ne[0], (uint32_t) cc->ne[1], (uint32_t) cc->ne[2], (uint32_t) cc->ne[3],
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { ba.va, bb.va, bc.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
    return n;
}

// exp1567: NORM + MUL [+ ADD] (a layer norm) as one dispatch; GGML_D3D12_FUSE_LN=1 turns it on. Returns the nodes consumed, 0 = not fused
static int ggml_d3d12_encode_layer_norm(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    static const char * on_var = getenv("GGML_D3D12_FUSE_LN");
    const bool on = ggml_d3d12_switch(dev, on_var, GGML_D3D12_MTT_FUSE_LN, GGML_D3D12_INTEL_FUSE_LN) != 0;
    if (!on || dev.no_fuse || !ggml_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL })) {
        return 0;
    }
    ggml_tensor * norm = cgraph->nodes[i];
    ggml_tensor * mul  = cgraph->nodes[i + 1];
    // the second operand of a MUL / ADD of `x`, when the shader can read it: f32, full rows, broadcast over dims 1..3
    const auto operand = [](const ggml_tensor * op, const ggml_tensor * x) -> ggml_tensor * {
        ggml_tensor * t = op->src[0] == x ? op->src[1] : op->src[0];
        bool ok = t != x && op->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == x->ne[0] &&
                  (op->src[0] == x || ggml_are_same_shape(x, t));
        for (int d = 1; d < 4; d++) {
            ok = ok && (t->ne[d] == 1 || t->ne[d] == x->ne[d]);
        }
        return ok ? t : nullptr;
    };
    // dst may share memory with an input only element by element
    const auto safe = [](const ggml_tensor * t, const ggml_tensor * dst) {
        return !ggml_d3d12_ranges_overlap(t, dst) || (t->data == dst->data && ggml_are_same_shape(t, dst) && ggml_are_same_stride(t, dst));
    };
    ggml_tensor * w = operand(mul, norm);
    if (norm->type != GGML_TYPE_F32 || norm->src[0]->type != GGML_TYPE_F32 || !w) {
        return 0;
    }
    if (ggml_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD })) {
        ggml_tensor * add = cgraph->nodes[i + 2];
        ggml_tensor * b   = operand(add, mul);
        if (b && safe(norm->src[0], add) && safe(w, add) && safe(b, add)) {
            ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 3);
            ggml_d3d12_norm(dev, norm->src[0], norm, add, w, b);
            return 3;
        }
    }
    if (!safe(norm->src[0], mul) || !safe(w, mul)) {
        return 0;
    }
    ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 2);
    ggml_d3d12_norm(dev, norm->src[0], norm, mul, w);
    return 2;
}

// MUL_MAT / MUL_MAT_ID with a weight scale (ggml_mul_mat_ext, ggml_mul_mat_id_ext; NVFP4 models): the product on its own, then dst *= scale.
// The scale of src1 only matters to kernels that quantize src1 with it; ours do not, and dividing and multiplying by it cancel out.
static bool ggml_d3d12_has_scale(const ggml_tensor * node) {
    return ggml_get_src_scale(node, 0) != nullptr || ggml_get_src_scale(node, 1) != nullptr;
}

static void ggml_d3d12_encode_scaled_product(d3d12_device_ctx & dev, ggml_tensor * node) {
    const bool    mmid  = node->op == GGML_OP_MUL_MAT_ID;
    ggml_tensor * scale = mmid ? node->src[3] : node->src[2];

    ggml_d3d12_group_barrier(dev, &node, 1);
    if (!mmid && !ggml_d3d12_mul_mat_scalar_needed(node->src[0]) &&
        (ggml_d3d12_use_tiled(dev, node->src[0], node->src[1], node) || ggml_d3d12_use_tiled_tail(dev, node->src[0], node->src[1], node))) {
        ggml_d3d12_mul_mat_tiled(dev, node->src[0], node->src[1], node);
    } else {
        ggml_d3d12_encode_node(dev, node);
    }
    if (!scale) {
        return;
    }
    // for the barrier: this step reads what the product wrote
    ggml_tensor   step = *node;
    ggml_tensor * ps   = &step;
    step.src[0] = node;
    step.src[1] = scale;
    step.src[3] = nullptr;
    if (!mmid) {
        step.src[2] = nullptr;
    }
    ggml_d3d12_group_barrier(dev, &ps, 1);

    std::vector<std::string> defines;
    if (mmid) {
        defines.push_back("MMID");
    }
    d3d12_pipeline & pipeline = ggml_d3d12_get_pipeline(dev, "mul_mat_scale", hlsl_mul_mat_scale, defines);

    const ggml_tensor * ids = mmid ? node->src[2] : scale;
    const d3d12_binding bd  = ggml_d3d12_bind_tensor(node);
    const d3d12_binding bs  = ggml_d3d12_bind_tensor(scale);
    const d3d12_binding bi  = ggml_d3d12_bind_tensor(ids);
    const uint32_t      ne  = (uint32_t) ggml_nelements(node);

    uint32_t s_ne[4], s_st[4];
    for (int d = 0; d < 4; d++) {
        s_ne[d] = (uint32_t) scale->ne[d];
        s_st[d] = (uint32_t) (scale->nb[d] / sizeof(float));
    }
    if (mmid) {
        const int64_t n_as   = node->src[0]->ne[2];
        const bool    per_ch = scale->ne[0] == node->ne[0] && scale->ne[1] == n_as;
        s_ne[0] = per_ch ? 1 : 0;
        s_st[1] = per_ch ? s_st[1] : ggml_nelements(scale) == n_as ? s_st[0] : 0;
    }
    std::vector<uint32_t> params = {
        bd.elem_offset, bs.elem_offset, bi.elem_offset,
        ne, (uint32_t) node->ne[0], (uint32_t) node->ne[1], (uint32_t) node->ne[2],
        (uint32_t) (node->nb[1] / sizeof(float)), (uint32_t) (node->nb[2] / sizeof(float)), (uint32_t) (node->nb[3] / sizeof(float)),
        s_ne[0], s_ne[1], s_ne[2], s_ne[3], s_st[0], s_st[1], s_st[2], s_st[3],
        (uint32_t) (ids->nb[0] / 4), (uint32_t) (ids->nb[1] / 4),
    };
    ggml_d3d12_dispatch(dev, pipeline, params, { bd.va, bs.va, bi.va }, CEIL_DIV(ne, (uint32_t) D3D12_WG_SIZE));
}

// encodes the node at index i, fused with following nodes when possible; returns the number of nodes consumed
static int ggml_d3d12_encode_nodes(d3d12_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    // a node that is not marked for compute belongs to a branch ggml_build_forward_select did not pick (the
    // mixed token/embd input): its inputs were never set, so running it reads garbage (device hung on the R9700)
    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 1;
    }
    if (!dev.gdn_skip.empty() && dev.gdn_skip.count(node)) {
        return 1;   // exp1574: computed inside the GATED_DELTA_NET kernel
    }
    if (!ggml_is_empty(node)) {
        if (node->op == GGML_OP_ADD) {
            const int n = ggml_d3d12_encode_multi_add(dev, cgraph, i);
            if (n > 0) {
                return n;
            }
            const int n2 = ggml_d3d12_encode_add_rms_norm(dev, cgraph, i);
            if (n2 > 0) {
                return n2;
            }
            const int n3 = ggml_d3d12_encode_act_mul(dev, cgraph, i);
            if (n3 > 0) {
                return n3;
            }
        }
        if (node->op == GGML_OP_SOFT_MAX) {
            const int n = ggml_d3d12_encode_topk_moe(dev, cgraph, i);
            if (n > 0) {
                return n;
            }
        }
        if (node->op == GGML_OP_SCALE || node->op == GGML_OP_UNARY) {
            const int n = ggml_d3d12_encode_hc_post_gate(dev, cgraph, i);
            if (n > 0) {
                return n;
            }
        }
        if (node->op == GGML_OP_UNARY) {
            const int n = ggml_d3d12_encode_topk_moe_sigmoid(dev, cgraph, i);
            if (n > 0) {
                return n;
            }
            const int n2 = ggml_d3d12_encode_act_mul(dev, cgraph, i);
            if (n2 > 0) {
                return n2;
            }
        }
        if (ggml_d3d12_has_scale(node)) {
            ggml_d3d12_encode_scaled_product(dev, node);
            return 1;
        }
        if (node->op == GGML_OP_MUL_MAT) {
            return ggml_d3d12_encode_mul_mat_group(dev, cgraph, i);
        }
        if (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_NORM) {
            d3d12_tile_fuse fuse;
            int             mm = 0;
            if (const int n = ggml_d3d12_tiled_prenorm(dev, cgraph, i, fuse, mm)) {
                ggml_d3d12_group_barrier(dev, cgraph->nodes + i, n);
                ggml_d3d12_mul_mat_tiled(dev, cgraph->nodes[mm]->src[0], node->src[0], cgraph->nodes[mm], fuse);
                return n;
            }
        }
        if (node->op == GGML_OP_RMS_NORM) {
            return ggml_d3d12_encode_rms_norm(dev, cgraph, i);
        }
        if (node->op == GGML_OP_NORM) {
            const int n = ggml_d3d12_encode_layer_norm(dev, cgraph, i);
            if (n > 0) {
                return n;
            }
        }
        if (node->op == GGML_OP_GATED_DELTA_NET) {
            const int n = ggml_d3d12_encode_gdn_cache(dev, cgraph, i);
            if (n > 0) {
                return n;
            }
        }
        if (node->op == GGML_OP_SSM_CONV) {
            const auto plan = dev.conv_plan.find(node);
            if (plan != dev.conv_plan.end()) {
                return ggml_d3d12_encode_conv_state(dev, cgraph, i, plan->second);
            }
        }
        if (node->op == GGML_OP_SSM_CONV && !dev.no_fuse && ggml_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY })) {
            ggml_tensor * act = cgraph->nodes[i + 1];
            if (ggml_get_unary_op(act) == GGML_UNARY_OP_SILU && act->type == GGML_TYPE_F32 && ggml_are_same_shape(node, act)) {
                ggml_d3d12_group_barrier(dev, cgraph->nodes + i, 2);
                ggml_d3d12_ssm_conv(dev, node->src[0], node->src[1], act, true);
                return 2;
            }
        }
    }
    // nodes that dispatch nothing must not take part in the barrier decision
    if (ggml_d3d12_is_noop(node)) {
        return 1;
    }
    ggml_d3d12_gdn_barrier(dev, &node, 1);
    ggml_d3d12_encode_node(dev, node);
    return 1;
}

static void ggml_d3d12_encode_node(d3d12_device_ctx & dev, ggml_tensor * node) {
    if (ggml_is_empty(node)) {
        return;
    }
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_RESHAPE:
            return;
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            ggml_d3d12_cpy(dev, node->src[0], node);
            return;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            ggml_d3d12_binary_op(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_SCALE:
            ggml_d3d12_scale(dev, node->src[0], node);
            return;
        case GGML_OP_SET_ROWS:
            ggml_d3d12_set_rows(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_MUL_MAT:
            ggml_d3d12_mul_mat(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_MUL_MAT_ID:
            ggml_d3d12_mul_mat_id(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_RMS_NORM:
            ggml_d3d12_rms_norm(dev, node->src[0], node, node, nullptr);
            return;
        case GGML_OP_SOFT_MAX:
            ggml_d3d12_soft_max(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_d3d12_flash_attn_ext(dev, node);
            return;
        case GGML_OP_CONCAT:
            ggml_d3d12_concat(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_NORM:
            ggml_d3d12_norm(dev, node->src[0], node, node);
            return;
        case GGML_OP_L2_NORM:
            ggml_d3d12_rms_norm(dev, node->src[0], node, node, nullptr);
            return;
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            ggml_d3d12_argsort(dev, node->src[0], node);
            return;
        case GGML_OP_REPEAT:
            ggml_d3d12_repeat(dev, node->src[0], node);
            return;
        case GGML_OP_IM2COL:
            ggml_d3d12_im2col(dev, node);
            return;
        case GGML_OP_UPSCALE:
            ggml_d3d12_upscale(dev, node->src[0], node);
            return;
        case GGML_OP_POOL_2D:
            ggml_d3d12_pool_2d(dev, node->src[0], node);
            return;
        case GGML_OP_FILL:
            ggml_d3d12_fill(dev, node);
            return;
        case GGML_OP_SUM_ROWS:
            ggml_d3d12_sum_rows(dev, node->src[0], node);
            return;
        case GGML_OP_MEAN:
            ggml_d3d12_sum_rows(dev, node->src[0], node, true);
            return;
        case GGML_OP_SUM:
            ggml_d3d12_sum(dev, node->src[0], node);
            return;
        case GGML_OP_ARGMAX:
            ggml_d3d12_argmax(dev, node->src[0], node);
            return;
        case GGML_OP_ARANGE:
            ggml_d3d12_arange(dev, node);
            return;
        case GGML_OP_ROLL:
            ggml_d3d12_roll(dev, node->src[0], node);
            return;
        case GGML_OP_PAD:
            ggml_d3d12_pad(dev, node->src[0], node);
            return;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_d3d12_pad_reflect_1d(dev, node->src[0], node);
            return;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_d3d12_timestep_embedding(dev, node->src[0], node);
            return;
        case GGML_OP_SET:
            ggml_d3d12_set_acc(dev, node->src[0], node->src[1], node, false);
            return;
        case GGML_OP_ACC:
            ggml_d3d12_set_acc(dev, node->src[0], node->src[1], node, true);
            return;
        case GGML_OP_CUMSUM:
            ggml_d3d12_cumsum(dev, node->src[0], node);
            return;
        case GGML_OP_TRI:
            ggml_d3d12_tri(dev, node->src[0], node);
            return;
        case GGML_OP_COUNT_EQUAL:
            ggml_d3d12_count_equal(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_LEAKY_RELU:
            ggml_d3d12_leaky_relu(dev, node->src[0], node);
            return;
        case GGML_OP_GROUP_NORM:
            ggml_d3d12_group_norm(dev, node->src[0], node);
            return;
        case GGML_OP_DIAG:
            ggml_d3d12_diag(dev, node->src[0], node);
            return;
        case GGML_OP_POOL_1D:
            ggml_d3d12_pool_1d(dev, node->src[0], node);
            return;
        case GGML_OP_WIN_PART:
            ggml_d3d12_win_part(dev, node->src[0], node, false);
            return;
        case GGML_OP_WIN_UNPART:
            ggml_d3d12_win_part(dev, node->src[0], node, true);
            return;
        case GGML_OP_GET_REL_POS:
            ggml_d3d12_get_rel_pos(dev, node->src[0], node);
            return;
        case GGML_OP_ADD_REL_POS:
            ggml_d3d12_add_rel_pos(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_SOLVE_TRI:
            ggml_d3d12_solve_tri(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_OUT_PROD:
            ggml_d3d12_out_prod(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_ADD_ID:
            ggml_d3d12_add_id(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_GATED_DELTA_NET:
            ggml_d3d12_gated_delta_net(dev, node);
            return;
        case GGML_OP_SSM_CONV:
            ggml_d3d12_ssm_conv(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_SSM_SCAN:
            ggml_d3d12_ssm_scan(dev, node);
            return;
        case GGML_OP_CONV_2D_DW:
            ggml_d3d12_conv_2d_dw(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_d3d12_conv_transpose_1d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_COL2IM_1D:
            ggml_d3d12_col2im_1d(dev, node->src[0], node);
            return;
        case GGML_OP_IM2COL_3D:
            ggml_d3d12_im2col_3d(dev, node);
            return;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_d3d12_conv_transpose_2d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CONV_2D:
            ggml_d3d12_conv_2d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CONV_3D:
            ggml_d3d12_conv_3d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_d3d12_lightning_indexer(dev, node);
            return;
        case GGML_OP_DSV4_HC_PRE:
            ggml_d3d12_dsv4_hc_pre(dev, node);
            return;
        case GGML_OP_DSV4_HC_POST:
            ggml_d3d12_dsv4_hc_post(dev, node);
            return;
        case GGML_OP_DSV4_HC_COMB:
            ggml_d3d12_dsv4_hc_comb(dev, node);
            return;
        case GGML_OP_TOP_K_MASK:
            ggml_d3d12_top_k_mask(dev, node);
            return;
        case GGML_OP_RWKV_WKV6:
            ggml_d3d12_rwkv_wkv6(dev, node);
            return;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_d3d12_gated_linear_attn(dev, node);
            return;
        case GGML_OP_RWKV_WKV7:
            ggml_d3d12_rwkv_wkv7(dev, node);
            return;
        case GGML_OP_ROPE:
            ggml_d3d12_rope(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_ROPE_BACK:
            ggml_d3d12_rope(dev, node->src[0], node->src[1], node->src[2], node, true);
            return;
        case GGML_OP_OPT_STEP_SGD:
            ggml_d3d12_opt_step(dev, node, false);
            return;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_d3d12_opt_step(dev, node, true);
            return;
        case GGML_OP_SILU_BACK:
            ggml_d3d12_silu_back(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_REPEAT_BACK:
            ggml_d3d12_repeat_back(dev, node->src[0], node);
            return;
        case GGML_OP_RMS_NORM_BACK:
            ggml_d3d12_rms_norm_back(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_d3d12_soft_max_back(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_d3d12_cross_entropy_loss(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_d3d12_cross_entropy_loss_back(dev, node);
            return;
        case GGML_OP_IM2COL_BACK:
            ggml_d3d12_im2col_back(dev, node);
            return;
        case GGML_OP_GET_ROWS_BACK:
            ggml_d3d12_get_rows_back(dev, node);
            return;
        case GGML_OP_GLU:
            ggml_d3d12_glu(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_UNARY:
        case GGML_OP_CLAMP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
            ggml_d3d12_unary(dev, node->src[0], node);
            return;
        case GGML_OP_GET_ROWS:
            ggml_d3d12_get_rows(dev, node->src[0], node->src[1], node);
            return;
        default:
            GGML_ABORT("ggml_d3d12: unsupported op %s", ggml_op_name(node->op));
    }
}

/* GGML Backend Interface */

static const char * ggml_backend_d3d12_name(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_d3d12_context *) backend->context;
    return ctx->name.c_str();
}

static void ggml_d3d12_print_stats(d3d12_device_ctx & dev) {
    fprintf(stderr, "ggml_d3d12 stats [%s]: graphs %llu, nodes %llu, dispatches %llu, submits %llu (mid-graph flushes: "
                    "batch %llu, arena %llu) | graph_compute %.1f ms = encode %.1f (shader compile %.1f in %llu pipelines) + submit calls %.1f + fence wait %.1f (barriers %llu of %llu dispatches) | "
                    "set_tensor %llu calls %.1f MB %.1f ms | get_tensor %llu calls %.1f MB %.1f ms, %llu of them copied behind their graph\n",
            dev.name.c_str(), (unsigned long long) dev.n_graphs, (unsigned long long) dev.n_nodes,
            (unsigned long long) dev.n_dispatches, (unsigned long long) dev.n_submits,
            (unsigned long long) dev.n_flush_batch, (unsigned long long) dev.n_flush_arena,
            dev.t_graph_us / 1000.0, (dev.t_graph_us - dev.t_graph_submit_us - dev.t_graph_wait_us) / 1000.0,
            dev.t_compile_us / 1000.0, (unsigned long long) dev.n_compiles,
            dev.t_graph_submit_us / 1000.0, dev.t_graph_wait_us / 1000.0,
            (unsigned long long) dev.n_barriers, (unsigned long long) dev.n_dispatches,
            (unsigned long long) dev.n_set_tensor, dev.bytes_set / 1e6, dev.t_set_us / 1000.0,
            (unsigned long long) dev.n_get_tensor, dev.bytes_get / 1e6, dev.t_get_us / 1000.0, (unsigned long long) dev.n_tail_hit);
    for (const auto & r : dev.rejected) {
        fprintf(stderr, "ggml_d3d12 rejected [%s]: %6llu x %s\n", dev.name.c_str(), (unsigned long long) r.second, r.first.c_str());
    }
    if (dev.profile && !dev.prof.empty()) {
        std::vector<std::pair<std::string, std::pair<double, uint64_t>>> rows(dev.prof.begin(), dev.prof.end());
        std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) { return a.second.first > b.second.first; });
        double total = 0;
        for (const auto & r : rows) {
            total += r.second.first;
        }
        fprintf(stderr, "ggml_d3d12 gpu time by pipeline (total %.1f ms over %llu graphs):\n", total / 1000.0,
                (unsigned long long) dev.n_graphs);
        for (const auto & r : rows) {
            fprintf(stderr, "  %9.1f ms %5.1f%% %8llu x %7.1f us  %s\n", r.second.first / 1000.0,
                    100.0 * r.second.first / total, (unsigned long long) r.second.second,
                    r.second.first / (double) r.second.second, r.first.c_str());
        }
    }
    fflush(stderr);
}

static void ggml_backend_d3d12_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_d3d12_context *) backend->context;
    delete ctx;
    delete backend;
}

static void ggml_backend_d3d12_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size);

// exp1628: 0 = only the last graph node, as in exp411
static bool ggml_d3d12_many_reads() {
    static const char * e  = getenv("GGML_D3D12_MANY_READBACKS");
    static const bool   on = getenv("GGML_D3D12_NO_TAIL_READBACK") == nullptr && (e ? atoi(e) != 0 : true);
    return on;
}

// graphs of the same shape at the same place read back the same places; a wrong guess costs one copy, never a wrong value
static uint64_t ggml_d3d12_graph_key(const ggml_cgraph * cgraph) {
    if (cgraph->n_nodes == 0) {
        return 0;
    }
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    mix((uint64_t) cgraph->n_nodes);
    for (const ggml_tensor * t : { cgraph->nodes[0], cgraph->nodes[cgraph->n_nodes - 1] }) {
        mix((uint64_t) (uintptr_t) t->buffer);
        mix((uint64_t) (uintptr_t) t->data);
        mix((uint64_t) t->op);
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            mix((uint64_t) t->ne[i]);
        }
    }
    return h ? h : 1;
}

// places copied behind the last graph that nobody read: not copied again
static void ggml_d3d12_forget_unused(d3d12_device_ctx & dev) {
    auto it = dev.graph_reads.find(dev.graph_key);
    if (it == dev.graph_reads.end()) {
        return;
    }
    auto & v = it->second;
    v.erase(std::remove_if(v.begin(), v.end(), [](const d3d12_device_ctx::host_read & r) { return !r.used; }), v.end());
}

static ggml_status ggml_backend_d3d12_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto *             ctx = (ggml_backend_d3d12_context *) backend->context;
    d3d12_device_ctx & dev = *ctx->dev;
    D3D12_LOG_DEBUG("graph_compute(%d nodes)\n", cgraph->n_nodes);

    std::lock_guard<std::recursive_mutex> lock(dev.mutex);
    const double t0 = ggml_d3d12_time_us();
    const double submit0 = dev.t_submit_us, wait0 = dev.t_wait_us;
    // exp515-519/523: on the Moore Threads S80 a prompt graph is 30-40 % slower when a command list holds more than 32 dispatches
    // (pp512 43.4 t/s up to 32, 26-37 above); decode keeps the default because every extra submit costs ~0.11 ms per token.
    // GGML_D3D12_SUBMIT_BATCH overrides.
    {
        static const bool user_batch = getenv("GGML_D3D12_SUBMIT_BATCH") != nullptr;
        if (dev.vendor_id == 0x1ED5 && !user_batch) {
            uint32_t n_cols = 1;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT) {
                    n_cols = (uint32_t) cgraph->nodes[i]->src[1]->ne[1];
                    break;
                }
            }
            dev.submit_batch = n_cols > 1 ? 16 : D3D12_DEFAULT_SUBMIT_BATCH;
        }
    }
    ggml_d3d12_forget_unused(dev);
    dev.spec_valid = false;   // exp411: a copy of the last graph's output is stale from here on
    ggml_d3d12_begin(dev, true);
    dev.touched.clear();
    dev.group_first = 0;
    ggml_d3d12_plan_gdn(dev, cgraph);
    ggml_d3d12_plan_conv(dev, cgraph);
    if (dev.n_graphs < 4 || cgraph->n_nodes != dev.last_graph_nodes) {
        // a graph of a new shape: find the pipelines it needs first and compile the missing ones in parallel
        dev.collecting = true;
        for (int i = 0; i < cgraph->n_nodes;) {
            i += ggml_d3d12_encode_nodes(dev, cgraph, i);
        }
        dev.collecting = false;
        ggml_d3d12_build_pipeline_jobs(dev);
    }
    dev.last_graph_nodes = cgraph->n_nodes;
    for (int i = 0; i < cgraph->n_nodes;) {
        i += ggml_d3d12_encode_nodes(dev, cgraph, i);
    }
    // exp411: when the last node holds what the host read last time, copy it behind this list (one wait for both)
    static const bool no_tail = getenv("GGML_D3D12_NO_TAIL_READBACK") != nullptr;
    if (ggml_d3d12_many_reads()) {
        dev.tail_reads.clear();
        if (dev.graph_reads.size() > 1024) {
            dev.graph_reads.clear();
        }
        dev.graph_key = ggml_d3d12_graph_key(cgraph);
        auto it = dev.graph_reads.find(dev.graph_key);
        if (it != dev.graph_reads.end()) {
            dev.tail_reads = it->second;
            dev.tail_ready = !dev.tail_reads.empty();
            for (auto & r : dev.tail_reads) {
                r.used = false;
            }
        }
    } else if (!no_tail && dev.want_res != nullptr && cgraph->n_nodes > 0) {
        const ggml_tensor *   last = cgraph->nodes[cgraph->n_nodes - 1];
        ggml_backend_buffer_t buf  = last->view_src ? last->view_src->buffer : last->buffer;
        if (buf != nullptr && buf->iface.get_tensor == ggml_backend_d3d12_buffer_get_tensor) {
            auto *       bctx = (ggml_backend_d3d12_buffer_context *) buf->context;
            const size_t off  = ggml_d3d12_tensor_offset(last);
            if (bctx->res.get() == dev.want_res && dev.want_off >= off && dev.want_off + dev.want_size <= off + ggml_nbytes(last)) {
                dev.tail_res  = dev.want_res;
                dev.tail_off  = dev.want_off;
                dev.tail_size = dev.want_size;
            }
        }
    }
    ggml_d3d12_submit_and_wait(dev);
    dev.n_graphs++;
    dev.n_nodes += cgraph->n_nodes;
    dev.t_graph_us += ggml_d3d12_time_us() - t0;
    dev.t_graph_submit_us += dev.t_submit_us - submit0;
    dev.t_graph_wait_us += dev.t_wait_us - wait0;
    return GGML_STATUS_SUCCESS;
}

// exp1566: called by the scheduler for every split before the graph is allocated
static void ggml_backend_d3d12_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_UNUSED(params);
    auto * ctx = (ggml_backend_d3d12_context *) backend->context;
    const d3d12_device_ctx & dev = *ctx->dev;
    static const char * on_var = getenv("GGML_D3D12_HOIST");
    const bool on = ggml_d3d12_switch(dev, on_var, GGML_D3D12_MTT_HOIST) != 0;
    if (on && !ctx->dev->no_fuse) {
        const int moved = ggml_d3d12_hoist_mul_mats(cgraph);
        D3D12_LOG_DEBUG("graph_optimize: %d of %d nodes moved\n", moved, cgraph->n_nodes);
        GGML_UNUSED(moved);
    }
}

static ggml_backend_i ggml_backend_d3d12_i = {
    /* .get_name                = */ ggml_backend_d3d12_name,
    /* .free                    = */ ggml_backend_d3d12_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_d3d12_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ ggml_backend_d3d12_graph_optimize,
};

static ggml_guid_t ggml_backend_d3d12_guid(void) {
    static ggml_guid guid = { 0xd3, 0xd1, 0x2b, 0xac, 0x4e, 0x6d, 0x47, 0x1a,
                              0x9c, 0x0f, 0x8a, 0x21, 0x5b, 0x77, 0xe0, 0x39 };
    return &guid;
}

/* GGML Backend Buffer Interface */

static void ggml_backend_d3d12_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_d3d12_buffer_context *) buffer->context;
    if (ctx->dev) {
        // other backends of this device may be computing or allocating on other threads: va_map and the fields below are
        // shared. The lock ends before delete ctx, which may drop the last reference to the device (and its mutex).
        std::lock_guard<std::recursive_mutex> lock(ctx->dev->mutex);
        // small uploads into this buffer may still be queued: run them before the memory goes away, or the next list
        // writes to a deleted resource (MTT S80: device removed)
        if (ctx->dev->small_open) {
            ggml_d3d12_small_flush(*ctx->dev);
            ggml_d3d12_wait_value(*ctx->dev, ctx->dev->small_fence);
        }
        if (ctx->dev->uav_table && ctx->va) {
            ctx->dev->va_map.erase(ctx->va);
        }
        ctx->dev->spec_valid = false;   // exp411
        ctx->dev->want_res   = nullptr;
        ctx->dev->graph_reads.clear();   // exp1628: they name the buffer that goes away
        ctx->dev->tail_reads.clear();
        ctx->dev->graph_key  = 0;
    }
    delete ctx;
}

static void * ggml_backend_d3d12_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return d3d12_ptr_base;
}

static void ggml_backend_d3d12_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_d3d12_buffer_context *) buffer->context;
    ggml_d3d12_buffer_memset(*ctx->dev, ctx->va, ggml_d3d12_tensor_offset(tensor) + offset, size, value);
}

static void ggml_backend_d3d12_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto *             ctx = (ggml_backend_d3d12_buffer_context *) buffer->context;
    d3d12_device_ctx & dev = *ctx->dev;
    if (size == 0) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(dev.mutex);
    dev.spec_valid = false;   // exp411

    // exp408: a small upload (graph input) is copied into the ring and queued, no submit and no CPU wait of its own
    static const bool no_small = getenv("GGML_D3D12_NO_SMALL_UPLOAD") != nullptr;
    if (!no_small && size <= D3D12_SMALL_MAX && !dev.recording) {
        const double t0s = ggml_d3d12_time_us();
        if (!dev.small_buf) {
            dev.small_buf = ggml_d3d12_create_buffer(dev, D3D12_SMALL_RING, D3D12_HEAP_TYPE_UPLOAD, L"ggml_d3d12_small_upload");
            GGML_ASSERT(dev.small_buf);
            D3D12_RANGE no_read = { 0, 0 };
            void *      p       = nullptr;
            ggml_d3d12_check(dev.small_buf->Map(0, &no_read, &p), "ID3D12Resource::Map (small upload)");
            dev.small_ptr = (uint8_t *) p;
            ggml_d3d12_check(dev.device->CreateCommandAllocator(ggml_d3d12_list_type(dev), IID_PPV_ARGS(dev.small_alloc.put())),
                             "CreateCommandAllocator (small)");
            ggml_d3d12_check(dev.device->CreateCommandList(0, ggml_d3d12_list_type(dev), dev.small_alloc.get(), nullptr,
                                                           IID_PPV_ARGS(dev.small_list.put())), "CreateCommandList (small)");
            dev.small_list->Close();
        }
        const size_t need = (size + 255) & ~(size_t) 255;
        if (dev.small_off + need > D3D12_SMALL_RING) {
            // ring full: execute what is queued and wait until the GPU has read all of it
            ggml_d3d12_small_flush(dev);
            ggml_d3d12_wait_value(dev, dev.small_fence);
            dev.small_off = 0;
        }
        if (!dev.small_open) {
            // the allocator may be reset only after the previous small list ran
            ggml_d3d12_wait_value(dev, dev.small_fence);
            ggml_d3d12_check(dev.small_alloc->Reset(), "ID3D12CommandAllocator::Reset (small)");
            ggml_d3d12_check(dev.small_list->Reset(dev.small_alloc.get(), nullptr), "ID3D12GraphicsCommandList::Reset (small)");
            dev.small_open = true;
        }
        memcpy(dev.small_ptr + dev.small_off, data, size);
        dev.small_list->CopyBufferRegion(ctx->res.get(), ggml_d3d12_tensor_offset(tensor) + offset, dev.small_buf.get(), dev.small_off, size);
        dev.small_off += need;
        dev.n_set_tensor++;
        dev.bytes_set += size;
        dev.t_set_us += ggml_d3d12_time_us() - t0s;
        return;
    }

    if (!dev.upload_buf) {
        dev.upload_buf = ggml_d3d12_create_buffer(dev, D3D12_STAGING_SIZE, D3D12_HEAP_TYPE_UPLOAD, L"ggml_d3d12_upload");
        GGML_ASSERT(dev.upload_buf);
        D3D12_RANGE no_read = { 0, 0 };
        ggml_d3d12_check(dev.upload_buf->Map(0, &no_read, &dev.upload_ptr), "ID3D12Resource::Map (upload)");
    }

    const double t0         = ggml_d3d12_time_us();
    const size_t dst_offset = ggml_d3d12_tensor_offset(tensor) + offset;
    size_t       done       = 0;
    while (done < size) {
        const size_t n = std::min(size - done, (size_t) D3D12_STAGING_SIZE);
        memcpy(dev.upload_ptr, (const char *) data + done, n);
        ggml_d3d12_begin(dev, false);
        dev.cmd_list->CopyBufferRegion(ctx->res.get(), dst_offset + done, dev.upload_buf.get(), 0, n);
        ggml_d3d12_submit_and_wait(dev);
        done += n;
    }
    dev.n_set_tensor++;
    dev.bytes_set += size;
    dev.t_set_us += ggml_d3d12_time_us() - t0;
}

static void ggml_backend_d3d12_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto *             ctx = (ggml_backend_d3d12_buffer_context *) buffer->context;
    d3d12_device_ctx & dev = *ctx->dev;
    if (size == 0) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(dev.mutex);

    if (!dev.readback_buf) {
        dev.readback_buf = ggml_d3d12_create_buffer(dev, D3D12_STAGING_SIZE, D3D12_HEAP_TYPE_READBACK, L"ggml_d3d12_readback");
        GGML_ASSERT(dev.readback_buf);
    }

    const double t0         = ggml_d3d12_time_us();
    const size_t src_offset = ggml_d3d12_tensor_offset(tensor) + offset;
    const bool   many       = ggml_d3d12_many_reads();
    if (many && dev.graph_key != 0) {
        auto & reads = dev.graph_reads[dev.graph_key];
        for (size_t i = 0; i < reads.size(); i++) {
            auto & r = reads[i];
            if (r.res != ctx->res.get() || src_offset < r.off || src_offset + size > r.off + r.size) {
                continue;
            }
            r.used = true;
            if (!dev.spec_valid || i >= dev.tail_reads.size()) {
                break;   // learned after this graph ran, or written since: read it the slow way
            }
            const size_t rel   = r.dst + src_offset - r.off;
            void *       ptr   = nullptr;
            D3D12_RANGE  range = { rel, rel + size };
            ggml_d3d12_check(dev.readback_buf->Map(0, &range, &ptr), "ID3D12Resource::Map (readback, tail)");
            memcpy(data, (const char *) ptr + rel, size);
            D3D12_RANGE no_write = { 0, 0 };
            dev.readback_buf->Unmap(0, &no_write);
            dev.n_get_tensor++;
            dev.n_tail_hit++;
            dev.bytes_get += size;
            dev.t_get_us += ggml_d3d12_time_us() - t0;
            return;
        }
    }
    if (!many && dev.spec_valid && ctx->res.get() == dev.spec_res && src_offset >= dev.spec_off &&
        src_offset + size <= dev.spec_off + dev.spec_size) {
        // exp411: this region was copied behind the graph list already
        const size_t rel   = src_offset - dev.spec_off;
        void *       ptr   = nullptr;
        D3D12_RANGE  range = { rel, rel + size };
        ggml_d3d12_check(dev.readback_buf->Map(0, &range, &ptr), "ID3D12Resource::Map (readback, tail)");
        memcpy(data, (const char *) ptr + rel, size);
        D3D12_RANGE no_write = { 0, 0 };
        dev.readback_buf->Unmap(0, &no_write);
        dev.n_get_tensor++;
        dev.n_tail_hit++;
        dev.bytes_get += size;
        dev.t_get_us += ggml_d3d12_time_us() - t0;
        return;
    }
    // miss: the readback below overwrites readback_buf, and the next graphs copy this region behind their list
    size_t dst0 = 0;   // exp1628: behind the copies of the graph's other reads, so that these stay valid
    if (many) {
        if (dev.graph_key != 0) {
            auto & reads = dev.graph_reads[dev.graph_key];
            size_t end   = 0;
            bool   known = false;
            for (const auto & r : reads) {
                end   = std::max(end, (r.dst + r.size + 255) & ~(size_t) 255);
                known = known || (r.res == ctx->res.get() && src_offset >= r.off && src_offset + size <= r.off + r.size);
            }
            if (!known && size <= (size_t) (16u << 20) && end + size <= (size_t) (32u << 20) && reads.size() < 16) {
                reads.push_back({ ctx->res.get(), src_offset, size, end, true });
            }
        }
        if (size <= (size_t) (32u << 20)) {
            dst0 = 32u << 20;
        } else {
            dev.spec_valid = false;
        }
    } else {
        dev.spec_valid = false;
    }
    if (!many && size <= (size_t) (16u << 20)) {
        dev.want_res  = ctx->res.get();
        dev.want_off  = src_offset;
        dev.want_size = size;
    }
    size_t       done       = 0;
    while (done < size) {
        const size_t n = std::min(size - done, (size_t) D3D12_STAGING_SIZE - dst0);
        ggml_d3d12_begin(dev, false);
        dev.cmd_list->CopyBufferRegion(dev.readback_buf.get(), dst0, ctx->res.get(), src_offset + done, n);
        ggml_d3d12_submit_and_wait(dev);

        void *      ptr   = nullptr;
        D3D12_RANGE range = { dst0, dst0 + n };
        ggml_d3d12_check(dev.readback_buf->Map(0, &range, &ptr), "ID3D12Resource::Map (readback)");
        memcpy((char *) data + done, (const char *) ptr + dst0, n);
        D3D12_RANGE no_write = { 0, 0 };
        dev.readback_buf->Unmap(0, &no_write);
        done += n;
    }
    dev.n_get_tensor++;
    dev.bytes_get += size;
    dev.t_get_us += ggml_d3d12_time_us() - t0;
}

static void ggml_backend_d3d12_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_d3d12_buffer_context *) buffer->context;
    ggml_d3d12_buffer_memset(*ctx->dev, ctx->va, 0, ctx->size, value);
}

static ggml_backend_buffer_i ggml_backend_d3d12_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_d3d12_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_d3d12_buffer_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ ggml_backend_d3d12_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_d3d12_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_d3d12_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_d3d12_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

/* GGML Backend Buffer Type Interface */

static const char * ggml_backend_d3d12_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    auto * dev = (d3d12_device_ctx *) buft->context;
    return dev->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_d3d12_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * dev = (d3d12_device_ctx *) buft->context;
    std::lock_guard<std::recursive_mutex> lock(dev->mutex);

    const size_t alloc_size = std::max((size_t) D3D12_BINDING_ALIGNMENT,
                                       (size + D3D12_BINDING_ALIGNMENT - 1) & ~((size_t) D3D12_BINDING_ALIGNMENT - 1))
                              // One binding alignment of slack past the end. Quant blocks whose size is
                              // not a multiple of 4 (iq4_nl and q4_0 are 18 bytes, q5_0 22, q5_1 24) end
                              // mid-word, and ByteAddressBuffer.Load only reads 4-byte aligned words, so
                              // reading the last block's tail necessarily touches a few bytes past it.
                              // Root UAVs carry no size, so that read is unbounded rather than clamped:
                              // the Radeon tolerates it, the MTT S80 faults and the device is removed.
                              // Verified by removing this slack, which brings the fault straight back.
                              + D3D12_BINDING_ALIGNMENT;
    D3D12_LOG_DEBUG("alloc_buffer(%zu bytes)\n", alloc_size);

    com_ptr<ID3D12Resource> res = ggml_d3d12_create_buffer(*dev, alloc_size, D3D12_HEAP_TYPE_DEFAULT, L"ggml_d3d12_tensor_buf");
    if (!res) {
        return nullptr;
    }
    auto * ctx = new ggml_backend_d3d12_buffer_context();
    ctx->res  = res;
    ctx->va   = res->GetGPUVirtualAddress();
    ctx->size = alloc_size;
    ctx->dev = ggml_d3d12_shared_dev(dev);
    return ggml_backend_buffer_init(buft, ggml_backend_d3d12_buffer_interface, ctx, size);
}

static size_t ggml_backend_d3d12_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return D3D12_BINDING_ALIGNMENT;
}

static size_t ggml_backend_d3d12_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    auto * dev = (d3d12_device_ctx *) buft->context;
    return dev->max_alloc;
}

/* GGML Backend Device Interface */

static const char * ggml_backend_d3d12_device_get_name(ggml_backend_dev_t dev) {
    auto * ctx = (d3d12_device_ctx *) dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_d3d12_device_get_description(ggml_backend_dev_t dev) {
    auto * ctx = (d3d12_device_ctx *) dev->context;
    return ctx->desc.c_str();
}

static void ggml_backend_d3d12_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    auto * ctx = (d3d12_device_ctx *) dev->context;
    *total     = ctx->caps.uma ? ctx->shared_mem : ctx->dedicated_mem;
    *free      = *total;
    com_ptr<IDXGIAdapter3> adapter3;
    if (SUCCEEDED(ctx->adapter->QueryInterface(IID_PPV_ARGS(adapter3.put())))) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
        // LOCAL is the segment that carries the budget on both kinds of adapter: dedicated VRAM on a
        // discrete card, and the share of system memory the driver grants on a UMA one. NON_LOCAL is
        // the system-memory fallback of a discrete card and reads back as a zero budget on UMA, which
        // made an integrated GPU report no free memory at all.
        const DXGI_MEMORY_SEGMENT_GROUP group = DXGI_MEMORY_SEGMENT_GROUP_LOCAL;
        if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, group, &info))) {
            *free = info.Budget > info.CurrentUsage ? (size_t) (info.Budget - info.CurrentUsage) : 0;
            if (info.Budget > 0) {
                *total = (size_t) info.Budget;
            }
        }
    }
}

static enum ggml_backend_dev_type ggml_backend_d3d12_device_get_type(ggml_backend_dev_t dev) {
    auto * ctx = (d3d12_device_ctx *) dev->context;
    return ctx->caps.uma ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_d3d12_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_d3d12_device_get_name(dev);
    props->description = ggml_backend_d3d12_device_get_description(dev);
    props->type        = ggml_backend_d3d12_device_get_type(dev);
    ggml_backend_d3d12_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
    };
}

static ggml_backend_t ggml_backend_d3d12_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    auto * dev_ctx = (d3d12_device_ctx *) dev->context;

    auto * ctx = new ggml_backend_d3d12_context();
    ctx->dev   = ggml_d3d12_shared_dev(dev_ctx);
    ctx->name  = dev_ctx->name;

    auto * backend = new ggml_backend();
    *backend       = {
        /* .guid      = */ ggml_backend_d3d12_guid(),
        /* .interface = */ ggml_backend_d3d12_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };
    return backend;
}

static ggml_backend_buffer_type_t ggml_backend_d3d12_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto * ctx = (d3d12_device_ctx *) dev->context;
    return &ctx->buft;
}

static bool ggml_backend_d3d12_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_d3d12_buffer_type_get_name && buft->device == dev;
}

// weight scale of a product: full precision, f32 result. GGML_D3D12_NO_MM_SCALE=1 leaves such products to the CPU
static bool ggml_d3d12_scale_ok(const ggml_tensor * op) {
    static const bool no_scale = getenv("GGML_D3D12_NO_MM_SCALE") != nullptr;
    const ggml_tensor * scale = ggml_get_src_scale(op, 0);
    if (!scale && !ggml_get_src_scale(op, 1)) {
        return true;
    }
    return !no_scale && op->type == GGML_TYPE_F32 && ggml_nelements(op) <= UINT32_MAX && (!scale || scale->type == GGML_TYPE_F32);
}

static bool ggml_d3d12_supports_op(d3d12_device_ctx * ctx, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    if (!ctx->disable_ops.empty() && op->op != GGML_OP_NONE && op->op != GGML_OP_VIEW &&
        op->op != GGML_OP_RESHAPE && op->op != GGML_OP_PERMUTE && op->op != GGML_OP_TRANSPOSE) {
        const std::string name = std::string(",") + ggml_op_name(op->op) + ",";
        // ALL keeps SET_ROWS, otherwise the KV cache cannot be allocated on this device at all
        const bool all = ctx->disable_ops == ",ALL," && op->op != GGML_OP_SET_ROWS;
        if (all || ctx->disable_ops.find(name) != std::string::npos) {
            return false;
        }
    }

    auto type_ok = [&](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_I32 || (t == GGML_TYPE_F16 && ctx->caps.native_16bit);
    };

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_RESHAPE:
            return true;
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            return (type_ok(op->type) && type_ok(src0->type)) ||
                   (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_BF16 && ggml_nelements(op) <= UINT32_MAX) ||
                   (op->type == GGML_TYPE_BF16 && src0->type == GGML_TYPE_F32 && ctx->caps.native_16bit && ggml_nelements(op) <= UINT32_MAX) ||
                   ggml_d3d12_cpy_dequant_type(src0, op) || ggml_d3d12_cpy_quantize_type(src0, op) ||
                   (ggml_d3d12_cpy_raw_type(ctx->caps, src0, op) && ggml_nelements(op) <= UINT32_MAX);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   src0->type == op->type && src1->type == op->type &&
                   (ggml_is_contiguous(op) || ggml_are_same_stride(src0, op));
        case GGML_OP_SCALE:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32;
        case GGML_OP_SET_ROWS:
            if (ggml_d3d12_quantize_dst_qk(op->type)) {
                // rows are quantized in place: contiguous dst, contiguous source rows
                return (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) && (src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32) &&
                       ggml_is_contiguous(op) && src0->nb[0] == ggml_type_size(src0->type) && op->ne[0] % ggml_d3d12_quantize_dst_qk(op->type) == 0 &&
                       ggml_nbytes(op) < (1ull << 31);
            }
            // f32 or f16 rows into f32, f16 or bf16; the 16-bit types need native 16-bit shader ops
            return (op->type == GGML_TYPE_F32 || ((op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16) && ctx->caps.native_16bit)) &&
                   (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   (src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);
        case GGML_OP_MUL_MAT:
            {
                // weight / activation scales (ggml_mul_mat_ext: src[2] / src[3]; NVFP4 and F8_E4M3 always have one): exp1633
                if (!ggml_d3d12_scale_ok(op)) {
                    return false;
                }
                if (ggml_prec_get_src(op, 1) == GGML_PREC_F32 || ggml_prec_get_src(op, 1) == GGML_PREC_BF16) {
                    return false;   // src1 must not go through F16 / int8 (upstream 494d0f47b; same rule as ggml-vulkan)
                }
                // mat-vec kernel, any column count in chunks of 4; contiguous rows required
                const bool quant = ggml_is_quantized(src0->type);
                return ggml_d3d12_mul_mat_vec_type(src0->type) &&
                       (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) && op->type == GGML_TYPE_F32 &&
                       src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == ggml_type_size(src1->type) &&
                       (quant ? src0->ne[0] % 256 == 0 || (src0->ne[0] % 32 == 0 && ggml_blck_size(src0->type) == 32)
                              : (src0->ne[0] % 4 == 0 || (src0->nb[1] % ggml_type_size(src0->type) == 0 && src0->nb[2] % ggml_type_size(src0->type) == 0 &&
                                              src0->nb[3] % ggml_type_size(src0->type) == 0 &&
                                              src1->nb[1] % ggml_type_size(src1->type) == 0 && src1->nb[2] % ggml_type_size(src1->type) == 0 &&
                                              src1->nb[3] % ggml_type_size(src1->type) == 0 && ggml_nelements(op) <= UINT32_MAX)));
            }
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            // the rank kernel is quadratic in the row length: long rows (e.g. vocab sorts) stay on the CPU
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
                   ggml_is_contiguous_rows(src0) &&
                   (src0->ne[0] <= 1024 ||
                    (src0->ne[0] <= (1 << 22) && ggml_nrows(src0) * src0->ne[0] <= UINT32_MAX &&
                     (op->op == GGML_OP_ARGSORT || ggml_nrows(src0) * src0->ne[0] * 4 <= (1u << 30))));
        case GGML_OP_REPEAT:
            return src0->type == op->type && !ggml_is_quantized(op->type) && op->type != GGML_TYPE_I64 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_IM2COL:
            return src1->type == GGML_TYPE_F32 && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   ggml_is_contiguous(op) && ggml_nelements(op) <= UINT32_MAX && ggml_nelements(src1) <= UINT32_MAX;
        case GGML_OP_IM2COL_3D:
            {
                // IC comes from op_params, not from a shape, so it has to be sane before N is derived from it
                const int32_t ic = ggml_get_op_params_i32(op, 9);
                if (ggml_nelements(op) == 0) {
                    return true;   // N = 0 (fewer than IC input channels): an empty result, like Vulkan
                }
                return src1->type == GGML_TYPE_F32 && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                       src1->nb[0] == sizeof(float) && ggml_is_contiguous(op) &&
                       ic > 0 && src1->ne[3] % ic == 0 &&
                       ggml_nelements(op) <= UINT32_MAX && ggml_nelements(src1) <= UINT32_MAX;
            }
        case GGML_OP_POOL_2D: {
            const ggml_op_pool pool = (ggml_op_pool) ggml_get_op_params_i32(op, 0);
            return op->type == GGML_TYPE_F32 && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                   (pool == GGML_OP_POOL_AVG || pool == GGML_OP_POOL_MAX) && ggml_is_contiguous(op) &&
                   src0->nb[0] == ggml_type_size(src0->type) && ggml_nelements(op) <= UINT32_MAX;
        }
        case GGML_OP_UPSCALE: {
            const int32_t mode_flags = ggml_get_op_params_i32(op, 0);
            const int32_t mode       = mode_flags & 0xFF;
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   (mode == GGML_SCALE_MODE_NEAREST || mode == GGML_SCALE_MODE_BILINEAR || mode == GGML_SCALE_MODE_BICUBIC) &&
                   ggml_nelements(op) <= UINT32_MAX && ggml_nelements(src0) <= UINT32_MAX;
        }
        case GGML_OP_FILL:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && ggml_is_contiguous(op) &&
                   ggml_nbytes(op) < (1ull << 30);
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(src0);
        case GGML_OP_SUM:
            // one scalar out; the kernel accumulates in f32 where the CPU uses f64
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_scalar(op) &&
                   ggml_is_contiguous_rows(src0) && ggml_nelements(src0) <= UINT32_MAX;
        case GGML_OP_ARGMAX:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous_rows(src0) && ggml_is_contiguous(op);
        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_ROLL:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_are_same_shape(src0, op);
        case GGML_OP_PAD:
            // dst is addressed by a flat index, as the CPU does; src keeps its strides
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_PAD_REFLECT_1D:
            // reflection may not read past the far edge of the source row
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_get_op_params_i32(op, 0) < src0->ne[0] && ggml_get_op_params_i32(op, 1) < src0->ne[0];
        case GGML_OP_TIMESTEP_EMBEDDING:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_SOLVE_TRI:
            // A, B and X are indexed with n and k directly, so their rows must be packed
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(op);
        case GGML_OP_OUT_PROD:
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_GET_REL_POS:
            return src0->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16 && ctx->caps.native_16bit &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_ADD_REL_POS:
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
                   ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_GROUP_NORM:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_are_same_shape(src0, op);
        case GGML_OP_DIAG:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_POOL_1D: {
            const ggml_op_pool pool = (ggml_op_pool) ggml_get_op_params_i32(op, 0);
            return op->type == GGML_TYPE_F32 && (src0->type == GGML_TYPE_F32 ||
                   (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   (pool == GGML_OP_POOL_AVG || pool == GGML_OP_POOL_MAX) &&
                   src0->nb[0] == ggml_type_size(src0->type) && op->nb[0] == sizeof(float);
        }
        case GGML_OP_CUMSUM:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_TRI:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_COUNT_EQUAL:
            // the count goes into the low word of the i64 result, so it must fit in 32 bits
            return src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32 &&
                   op->type == GGML_TYPE_I64 && ggml_is_scalar(op) &&
                   ggml_are_same_shape(src0, src1) && ggml_is_contiguous_rows(src0) &&
                   ggml_is_contiguous_rows(src1) && ggml_nelements(src0) <= UINT32_MAX;
        case GGML_OP_LEAKY_RELU:
            return src0->type == op->type &&
                   (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   src0->nb[0] == ggml_type_size(op->type) && op->nb[0] == ggml_type_size(op->type);
        case GGML_OP_SET:
        case GGML_OP_ACC:
            // the CPU asserts the same: src0 and dst are contiguous and the same shape
            return ((src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) ||
                    (op->op == GGML_OP_SET && src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32 &&
                     op->type == GGML_TYPE_I32)) &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) && ggml_are_same_shape(src0, op) &&
                   src1->nb[0] == sizeof(float);
        case GGML_OP_ADD_ID:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_I32 && ggml_is_contiguous(src1) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_MUL_MAT_ID:
            {
                if (!ggml_d3d12_scale_ok(op)) {
                    return false;
                }
                if (ggml_prec_get_src(op, 1) == GGML_PREC_F32 || ggml_prec_get_src(op, 1) == GGML_PREC_BF16) {
                    return false;   // src1 must not go through F16 / int8 (upstream 494d0f47b; same rule as ggml-vulkan)
                }
                const ggml_tensor * ids = op->src[2];
                const bool quant = ggml_is_quantized(src0->type);
                return ggml_d3d12_mul_mat_vec_type(src0->type) && src1->type == GGML_TYPE_F32 &&
                       op->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
                       src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == sizeof(float) &&
                       (quant ? src0->ne[0] % 256 == 0 || (src0->ne[0] % 32 == 0 && ggml_blck_size(src0->type) == 32)
                              : (src0->ne[0] % 4 == 0 || (src0->nb[1] % ggml_type_size(src0->type) == 0 && src0->nb[2] % ggml_type_size(src0->type) == 0 &&
                                              src1->nb[1] % 4 == 0 && src1->nb[2] % 4 == 0 && ids->nb[1] % 4 == 0 &&
                                              op->nb[1] % 4 == 0 && op->nb[2] % 4 == 0 && ggml_nelements(op) <= UINT32_MAX)));
            }
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   (!src1 || src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) &&
                   (!op->src[2] || op->src[2]->type == GGML_TYPE_F32);
        case GGML_OP_GATED_DELTA_NET:
            {
                // replay of pending words (op param 1 = n_pend, src[6..8] + n_rep, speculative decoding): exp1622
                static const bool no_replay = getenv("GGML_D3D12_NO_GDN_REPLAY") != nullptr;
                if (op->src[6]) {
                    for (int i = 6; i < 9; i++) {
                        if (no_replay || op->src[i]->type != GGML_TYPE_F32 || op->src[i]->nb[0] != sizeof(float)) {
                            return false;
                        }
                    }
                    if (op->src[9]->type != GGML_TYPE_I32) {
                        return false;
                    }
                }
                // f32 everywhere, rows of S_v (a multiple of 4, <= 512) elements, q/k head size equal to S_v
                const ggml_tensor * v = op->src[2];
                bool ok = op->type == GGML_TYPE_F32 && v->ne[0] % 4 == 0 && v->ne[0] <= 512 &&
                          op->src[0]->ne[0] == v->ne[0] && op->src[1]->ne[0] == v->ne[0] &&
                          ggml_nelements(op) <= UINT32_MAX;
                for (int i = 0; i < 6; i++) {
                    ok = ok && op->src[i]->type == GGML_TYPE_F32 && op->src[i]->nb[0] == sizeof(float);
                }
                return ok;
            }
        case GGML_OP_SSM_CONV:
            // same layout requirements as the CPU kernel
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) &&
                   src0->nb[1] == src0->ne[0] * sizeof(float) && src1->nb[1] == src1->ne[0] * sizeof(float) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_OPT_STEP_ADAMW:
            {
                // the update is indexed flat, so every operand must be contiguous and the same shape
                const bool adamw = op->op == GGML_OP_OPT_STEP_ADAMW;
                const ggml_tensor * p = adamw ? op->src[4] : op->src[2];
                bool ok = src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                          p && p->type == GGML_TYPE_F32 &&
                          ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(p) &&
                          ggml_are_same_shape(src0, src1) &&
                          ggml_nelements(p) == (adamw ? 7 : 2) && ggml_nelements(src0) <= UINT32_MAX;
                if (ok && adamw) {
                    for (int i = 2; i <= 3; i++) {
                        ok = ok && op->src[i] && op->src[i]->type == GGML_TYPE_F32 &&
                             ggml_is_contiguous(op->src[i]) && ggml_are_same_shape(src0, op->src[i]);
                    }
                }
                return ok;
            }
        case GGML_OP_SILU_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(op) &&
                   ggml_are_same_shape(src1, op) && ggml_are_same_shape(src1, src0) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_REPEAT_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   // dst is what repeats up to src0, the same direction the CPU asserts
                   ggml_can_repeat(op, src0) && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_RMS_NORM_BACK:
            // rows are addressed by nb[1..3], so only the rows themselves have to be packed
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_are_same_shape(src0, op) && ggml_are_same_shape(src0, src1);
        case GGML_OP_SOFT_MAX_BACK:
            {
                // the kernel indexes rows flat, and it has no ALiBi slope
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
                return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                       max_bias == 0.0f &&
                       ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(op) &&
                       ggml_are_same_shape(src0, op) && ggml_are_same_shape(src1, op);
            }
        case GGML_OP_CROSS_ENTROPY_LOSS:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_scalar(op) &&
                   ggml_are_same_shape(src0, src1);
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2] && op->src[2]->type == GGML_TYPE_F32 && ggml_is_scalar(src0) &&
                   ggml_is_contiguous(src1) && ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op) &&
                   ggml_are_same_shape(src1, op->src[2]) && ggml_are_same_shape(src1, op);
        case GGML_OP_IM2COL_BACK:
            // src1 is only read for its shape, so its type does not matter here
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_get_op_params_i32(op, 0) > 0 && ggml_get_op_params_i32(op, 1) > 0 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(op) && src0->nb[0] == sizeof(float) &&
                   src0->ne[0] == op->ne[0] && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_TOP_K_MASK: {
            // exp1385: dst is a fresh f16/f32 tensor like the mask; the f16 cells are written through 32-bit atomics (any n_kv)
            const ggml_tensor * tk = op->src[1];
            const ggml_tensor * sc = op->src[2];
            const ggml_tensor * bl = op->src[3];
            const ggml_tensor * ex = op->src[4];
            return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) && src0->type == op->type &&
                   src0->nb[0] == ggml_type_size(src0->type) && op->nb[0] == ggml_type_size(op->type) &&
                   tk->type == GGML_TYPE_I32 && (!sc || sc->type == GGML_TYPE_F32) && (!bl || bl->type == GGML_TYPE_I32) &&
                   (!ex || ex->type == GGML_TYPE_I32) && ggml_nelements(op) <= UINT32_MAX && ggml_nbytes(op) <= UINT32_MAX &&
                   ggml_nbytes(src0) <= UINT32_MAX && ggml_nbytes(tk) <= UINT32_MAX && (!sc || ggml_nbytes(sc) <= UINT32_MAX) &&
                   (!bl || ggml_nbytes(bl) <= UINT32_MAX) && (!ex || ggml_nbytes(ex) <= UINT32_MAX);
        }
        case GGML_OP_DSV4_HC_PRE:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->ne[0] == src0->ne[0] && op->ne[1] == src0->ne[2] &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_DSV4_HC_POST:
            {
                const ggml_tensor * p = op->src[2];
                const ggml_tensor * c = op->src[3];
                return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                       p->type == GGML_TYPE_F32 && (!c || c->type == GGML_TYPE_F32) &&
                       op->ne[0] == src0->ne[0] && op->ne[1] == src1->ne[1] && op->ne[2] == src0->ne[1] &&
                       ggml_nelements(op) <= UINT32_MAX;
            }
        case GGML_OP_DSV4_HC_COMB:
            // the kernel fixes hc at 4, exactly as the CPU reference does
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 && op->ne[0] == 4 && op->ne[1] == 4 &&
                   op->ne[2] == src0->ne[1] && src1->ne[0] >= 3 && ggml_get_op_params_i32(op, 1) > 0 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                // the mask is f16 whatever K is, so this op always needs 16 bit loads
                const ggml_tensor * w = op->src[2];
                const ggml_tensor * m = op->src[3];
                return ctx->caps.native_16bit && op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                       (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_BF16 ||
                        ((src1->type == GGML_TYPE_Q8_0 || src1->type == GGML_TYPE_Q4_0 || src1->type == GGML_TYPE_Q4_1 ||
                          src1->type == GGML_TYPE_Q5_0 || src1->type == GGML_TYPE_Q5_1 || src1->type == GGML_TYPE_IQ4_NL) &&
                         src1->ne[0] % 32 == 0)) &&
                       w->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F16 &&
                       op->nb[0] == sizeof(float) && src0->nb[0] == sizeof(float) &&
                       src1->nb[0] == ggml_type_size(src1->type) && w->nb[0] == sizeof(float) &&
                       m->nb[0] == sizeof(ggml_fp16_t) &&
                       op->ne[0] == src1->ne[2] && op->ne[1] == src0->ne[2] && op->ne[2] == 1 &&
                       op->ne[3] == src0->ne[3] && m->ne[3] > 0 &&
                       ggml_nelements(op) <= UINT32_MAX;
            }
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                // every tensor is indexed flat, exactly as the CPU kernels do
                const int n_src  = op->op == GGML_OP_RWKV_WKV7 ? 7 : (op->op == GGML_OP_RWKV_WKV6 ? 6 : 5);
                const ggml_tensor * state = op->src[n_src - 1];
                const int64_t T      = op->src[1]->ne[2];
                const int64_t heads  = op->src[1]->ne[1];
                const int64_t n_seqs = state->ne[1];
                bool ok = op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
                for (int i = 0; i < n_src; i++) {
                    ok = ok && op->src[i] && op->src[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[i]);
                }
                ok = ok && heads > 0 && n_seqs > 0 && op->ne[0] % heads == 0 && T % n_seqs == 0 &&
                     ggml_nelements(op) <= UINT32_MAX;
                return ok;
            }
        case GGML_OP_CONV_2D:
            return op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   src0->ne[2] == src1->ne[2] && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_CONV_3D:
            {
                // C and OC come from op_params rather than a shape, so check them against the tensors
                const int32_t c_in  = ggml_get_op_params_i32(op, 9);
                const int32_t c_out = ggml_get_op_params_i32(op, 11);
                return op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                       (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                       ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                       c_in > 0 && c_out > 0 && src0->ne[3] == (int64_t) c_in * c_out &&
                       src1->ne[3] % c_in == 0 && op->ne[3] % c_out == 0 &&
                       ggml_nelements(op) <= UINT32_MAX;
            }
        case GGML_OP_CONV_TRANSPOSE_2D:
            // Cin is walked across both inputs, so the kernel's ne[3] must match src1's ne[2]
            return op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(float) && src0->ne[3] == src1->ne[2] &&
                   ggml_get_op_params_i32(op, 0) > 0 && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_COL2IM_1D:
            // f32, bf16 (raw word access), or f16 with native 16-bit access
            return op->type == src0->type && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_get_op_params_i32(op, 1) > 0 && ggml_get_op_params_i32(op, 0) > 0 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_CONV_TRANSPOSE_1D:
            // the gather walks Cin across both inputs, so the kernel's Cin count must match src1's rows
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   src0->ne[2] == src1->ne[1] && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_CONV_2D_DW:
            {
                // WHCN (all contiguous) or CWHN (channels-last: element stride C, packed rows and batches, kernel [C, KW, KH])
                const bool types_ok = op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                                      (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                                      ggml_nelements(op) <= UINT32_MAX;
                if (ggml_is_contiguous(src1)) {
                    return types_ok && ggml_is_contiguous(src0) && ggml_is_contiguous(op);
                }
                auto cwhn_packed = [](const ggml_tensor * t, int64_t c) {
                    const size_t ts = ggml_type_size(t->type);
                    return t->nb[2] == ts && t->nb[0] == c * ts && t->nb[1] == t->ne[0] * t->nb[0] &&
                           (t->ne[3] == 1 || t->nb[3] == t->ne[1] * t->nb[1]);
                };
                const int64_t ch = src1->ne[2];
                const size_t  ks = ggml_type_size(src0->type);
                return types_ok && ggml_is_contiguous_channels(src1) && cwhn_packed(src1, ch) && cwhn_packed(op, ch) &&
                       src0->ne[3] == ch && src0->nb[3] == ks && src0->nb[0] == ch * ks && src0->nb[1] == src0->ne[0] * src0->nb[0];
            }
        case GGML_OP_SSM_SCAN:
            {
                // one thread per (sequence, head, dim); the rows it indexes directly must be packed
                const ggml_tensor * dt  = op->src[2];
                const ggml_tensor * A   = op->src[3];
                const ggml_tensor * B   = op->src[4];
                const ggml_tensor * C   = op->src[5];
                const ggml_tensor * ids = op->src[6];
                const int64_t nc = src0->ne[0];
                const int64_t nr = src0->ne[1];
                const int64_t nh = src1->ne[1];
                const int64_t ng = B->ne[1];
                bool ok = op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                          dt->type == GGML_TYPE_F32 && A->type == GGML_TYPE_F32 && B->type == GGML_TYPE_F32 &&
                          C->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32;
                ok = ok && ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) && dt->nb[0] == sizeof(float) &&
                     src1->nb[1] == nr * sizeof(float) && A->nb[1] == A->ne[0] * sizeof(float) &&
                     B->nb[1] == nc * sizeof(float) && C->nb[1] == nc * sizeof(float);
                // every stride is passed in float units, and the flat job index is 32 bit
                ok = ok && ng != 0 && nh % ng == 0 && ggml_nelements(op) <= UINT32_MAX;
                return ok;
            }
        case GGML_OP_CONCAT:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                    op->type == GGML_TYPE_I8 || op->type == GGML_TYPE_I16 || op->type == GGML_TYPE_I64 ||
                    op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 || op->type == GGML_TYPE_Q5_1 ||
                    op->type == GGML_TYPE_Q8_0) && src0->type == op->type &&
                   src1->type == op->type && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                // K/V row lists (ggml_flash_attn_ext_rows): contiguous I32 [n_cols, n_slices]
                if (op->src[5] != nullptr && (op->src[5]->type != GGML_TYPE_I32 || !ggml_is_contiguous(op->src[5]))) {
                    return false;
                }
                // attention bias, dense or indexed (ggml_flash_attn_ext_set_bias: src[6] bias, src[7] indices) is not implemented
                if (ggml_flash_attn_ext_has_bias(op)) {
                    return false;
                }
                // f32/f16 KV, f16 mask, head sizes up to 576 and multiples of 4; contiguous rows and a contiguous dst
                const ggml_tensor * k = op->src[1];
                const ggml_tensor * v = op->src[2];
                const ggml_tensor * m = op->src[3];
                const ggml_tensor * s = op->src[4];
                auto kv_ok = [](const ggml_tensor * t) {
                    if (ggml_d3d12_fa_block_name(t->type)) {
                        return t->ne[0] <= 576 && t->ne[0] % 32 == 0 && t->nb[1] % ggml_type_size(t->type) == 0 &&
                               t->nb[2] % ggml_type_size(t->type) == 0 && t->nb[3] % ggml_type_size(t->type) == 0;
                    }
                    return (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) && t->nb[0] == ggml_type_size(t->type) &&
                           t->ne[0] <= 576 && t->ne[0] % 4 == 0;
                };
                return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src0->nb[0] == sizeof(float) &&
                       kv_ok(k) && kv_ok(v) && (!m || (m->type == GGML_TYPE_F16 && m->nb[0] == 2)) &&
                       (!s || s->type == GGML_TYPE_F32) && ggml_is_contiguous(op);
            }
        case GGML_OP_ROPE:
        // ROPE_BACK is the same rotation with the sine negated, and DeepSeek-V4-Flash uses it in its
        // forward graph, so it is not a training-only op
        case GGML_OP_ROPE_BACK:
            return (op->type == GGML_TYPE_F32 || ((op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16) && ctx->caps.native_16bit)) &&
                   src0->type == op->type && src1->type == GGML_TYPE_I32 && src0->ne[0] % 2 == 0 &&
                   (!op->src[2] || op->src[2]->type == GGML_TYPE_F32);
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU: case GGML_GLU_OP_GEGLU: case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_GEGLU_ERF: case GGML_GLU_OP_GEGLU_QUICK: case GGML_GLU_OP_SWIGLU_CLAMP:
                    return (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                           src0->type == op->type && (!src1 || src1->type == op->type);
                case GGML_GLU_OP_SWIGLU_OAI:
                    return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && (!src1 || src1->type == GGML_TYPE_F32);
                default:
                    return false;
            }
        case GGML_OP_UNARY:
            // the kernel writes dst densely: refuse in-place on a non-contiguous view
            return ggml_d3d12_unary_supported(ggml_get_unary_op(op)) && src0->type == op->type && ggml_is_contiguous(op) &&
                   (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_F16 && ctx->caps.native_16bit));
        case GGML_OP_CLAMP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
            return src0->type == op->type && ggml_is_contiguous(op) &&
                   (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_F16 && ctx->caps.native_16bit));
        case GGML_OP_GET_ROWS:
            if (src1->type != GGML_TYPE_I32) {
                return false;
            }
            switch (src0->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:
                    return op->type == GGML_TYPE_F32;
                case GGML_TYPE_I32:
                    return op->type == GGML_TYPE_I32;
                default:
                    // quantized sources go through the dequant paths of the matrix-vector kernel
                    return ggml_is_quantized(src0->type) && ggml_d3d12_mul_mat_vec_type(src0->type) &&
                           op->type == GGML_TYPE_F32 && op->ne[0] % ggml_blck_size(src0->type) == 0;
            }
        default:
            return false;
    }
}

static bool ggml_backend_d3d12_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    auto *     ctx = (d3d12_device_ctx *) dev->context;
    const bool ok  = ggml_d3d12_supports_op(ctx, op);
    if (!ok && ctx->stats) {
        std::string key = ggml_op_desc(op);
        for (int i = 0; i < GGML_MAX_SRC && op->src[i]; i++) {
            key += (i == 0 ? " " : ",");
            key += ggml_type_name(op->src[i]->type);
        }
        key += std::string(" -> ") + ggml_type_name(op->type);
        std::lock_guard<std::mutex> lock(ctx->rejected_mutex);
        ctx->rejected[key]++;
    }
    return ok;
}

static struct ggml_backend_device_i ggml_backend_d3d12_device_i = {
    /* .get_name             = */ ggml_backend_d3d12_device_get_name,
    /* .get_description      = */ ggml_backend_d3d12_device_get_description,
    /* .get_memory           = */ ggml_backend_d3d12_device_get_memory,
    /* .get_type             = */ ggml_backend_d3d12_device_get_type,
    /* .get_props            = */ ggml_backend_d3d12_device_get_props,
    /* .init_backend         = */ ggml_backend_d3d12_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_d3d12_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_d3d12_device_supports_op,
    /* .supports_buft        = */ ggml_backend_d3d12_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

/* Registry: adapter enumeration and device initialization */

struct ggml_backend_d3d12_reg_context {
    std::vector<std::shared_ptr<d3d12_device_ctx>> devs;
    std::vector<ggml_backend_device>               devices;
};

static ggml_backend_d3d12_reg_context * g_reg_ctx = nullptr;

static void ggml_d3d12_atexit() {
    if (!g_reg_ctx) {
        return;
    }
    for (auto & dev : g_reg_ctx->devs) {
        if (dev->stats) {
            ggml_d3d12_print_stats(*dev);
        }
    }
}

static std::shared_ptr<d3d12_device_ctx> ggml_d3d12_shared_dev(d3d12_device_ctx * dev) {
    for (auto & d : g_reg_ctx->devs) {
        if (d.get() == dev) {
            return d;
        }
    }
    GGML_ABORT("ggml_d3d12: unknown device context");
}

// Loads a DLL from the folder this backend DLL sits in, then from the normal search path. An application
// that loads the backend from a folder of its own (LM Studio, for one) does not put that folder on the DLL
// search path, so dxcompiler.dll and dxil.dll next to ggml-d3d12.dll would otherwise not be found.
static HMODULE ggml_d3d12_load_beside(const wchar_t * name) {
    HMODULE self = nullptr;
    wchar_t path[MAX_PATH];
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR) &ggml_d3d12_load_beside, &self)) {
        const DWORD n = GetModuleFileNameW(self, path, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
            std::wstring file = path;
            file = file.substr(0, file.find_last_of(L"\\/") + 1) + name;
            if (HMODULE h = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)) {
                return h;
            }
        }
    }
    return LoadLibraryW(name);
}

// exp1626: Shader Model 6.10 (matrix units) needs the D3D12Core.dll of Agility SDK 1.621 or newer. A DLL cannot name it for the whole process, but
// it can make its own device with it: ID3D12SDKConfiguration1::CreateDeviceFactory (no developer mode needed). The interfaces are declared here
// because older SDK headers do not have them.
struct ggml_d3d12_sdk_config1 : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SetSDKVersion(UINT version, LPCSTR path) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateDeviceFactory(UINT version, LPCSTR path, REFIID riid, void ** factory) = 0;
    virtual void    STDMETHODCALLTYPE FreeUnusedSDKs() = 0;
};
struct ggml_d3d12_device_factory : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE InitializeFromGlobalState() = 0;
    virtual HRESULT STDMETHODCALLTYPE ApplyToGlobalState() = 0;
    virtual HRESULT STDMETHODCALLTYPE SetFlags(UINT flags) = 0;
    virtual UINT    STDMETHODCALLTYPE GetFlags() = 0;
    virtual HRESULT STDMETHODCALLTYPE GetConfigurationInterface(REFCLSID clsid, REFIID iid, void ** out) = 0;
    virtual HRESULT STDMETHODCALLTYPE EnableExperimentalFeatures(UINT n, const IID * ids, void * data, UINT * sizes) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateDevice(IUnknown * adapter, D3D_FEATURE_LEVEL level, REFIID riid, void ** device) = 0;
};

// null unless GGML_D3D12_MATRIX=1 and <folder of this DLL>\D3D12\D3D12Core.dll is there and works
static ggml_d3d12_device_factory * ggml_d3d12_new_runtime() {
    static ggml_d3d12_device_factory * factory = []() -> ggml_d3d12_device_factory * {
        const char * env = getenv("GGML_D3D12_MATRIX");
        if (!env || atoi(env) == 0) {
            return nullptr;
        }
        HMODULE self = nullptr;
        char    path[MAX_PATH];
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR) &ggml_d3d12_new_runtime, &self)) {
            return nullptr;
        }
        const DWORD n = GetModuleFileNameA(self, path, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) {
            return nullptr;
        }
        std::string dir = path;
        dir = dir.substr(0, dir.find_last_of("\\/") + 1) + "D3D12\\";
        if (GetFileAttributesA((dir + "D3D12Core.dll").c_str()) == INVALID_FILE_ATTRIBUTES) {
            GGML_LOG_WARN("ggml_d3d12: GGML_D3D12_MATRIX: %sD3D12Core.dll not found, matrix units off\n", dir.c_str());
            return nullptr;
        }
        static const GUID clsid_config = { 0x7cda6aca, 0xa03e, 0x49c8, { 0x94, 0x58, 0x03, 0x34, 0xd2, 0x0e, 0x07, 0xce } };
        static const GUID iid_config1  = { 0x8aaf9303, 0xad25, 0x48b9, { 0x9a, 0x57, 0xd9, 0xc3, 0x7e, 0x00, 0x9d, 0x9f } };
        static const GUID iid_factory  = { 0x61f307d3, 0xd34e, 0x4e7c, { 0x83, 0x74, 0x3b, 0xa4, 0xde, 0x23, 0xcc, 0xcb } };
        typedef HRESULT (WINAPI * get_interface_t)(REFCLSID, REFIID, void **);
        auto get_interface = (get_interface_t) (void *) GetProcAddress(GetModuleHandleW(L"d3d12.dll"), "D3D12GetInterface");
        ggml_d3d12_sdk_config1 *    config = nullptr;
        ggml_d3d12_device_factory * fac    = nullptr;
        HRESULT hr = get_interface ? get_interface(clsid_config, iid_config1, (void **) &config) : E_NOINTERFACE;
        if (SUCCEEDED(hr)) {
            hr = config->CreateDeviceFactory(621, dir.c_str(), iid_factory, (void **) &fac);
            config->Release();
        }
        if (FAILED(hr)) {
            GGML_LOG_WARN("ggml_d3d12: GGML_D3D12_MATRIX: this Windows cannot load %sD3D12Core.dll (0x%08lx), matrix units off\n", dir.c_str(), (unsigned long) hr);
            return nullptr;
        }
        return fac;
    }();
    return factory;
}

// does the driver multiply 64 x 32 by 32 x 32 values of F16 into F32 in a wave of 64 lanes?
static bool ggml_d3d12_has_matrix(ID3D12Device * device, const d3d12_caps & caps) {
    D3D12_FEATURE_DATA_SHADER_MODEL sm = { (D3D_SHADER_MODEL) 0x6a };
    if (!ggml_d3d12_new_runtime() || caps.wave_min > 64 || caps.wave_max < 64 || !caps.native_16bit ||
        FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) || (int) sm.HighestShaderModel < 0x6a) {
        return false;
    }
    // D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT: operation 1 = wave product; wave size, types of A, B and accumulator (7 = F16, 8 = F32), M, K, N, flags
    struct { UINT op, wave, a, b, acc, m, k, n, flags, group_flags; } q = { 1, 64, 7, 7, 8, 64, 32, 32, 0, 0 };
    return SUCCEEDED(device->CheckFeatureSupport((D3D12_FEATURE) 78, &q, sizeof(q))) && (q.flags & 1) != 0;
}

static bool ggml_d3d12_init_device(d3d12_device_ctx & dev, ggml_backend_dev_t ggml_dev) {
    HRESULT hr;

    // capabilities
    D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_7 };
    while (FAILED(dev.device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) &&
           sm.HighestShaderModel > D3D_SHADER_MODEL_6_0) {
        sm.HighestShaderModel = (D3D_SHADER_MODEL) (sm.HighestShaderModel - 1);
    }
    dev.caps.shader_model = sm.HighestShaderModel;
    if (const char * env = getenv("GGML_D3D12_SM")) {
        // e.g. GGML_D3D12_SM=60 caps the shader model used for kernels
        int v = atoi(env);
        if (v >= 60 && v <= 67) {
            D3D_SHADER_MODEL capped = (D3D_SHADER_MODEL) (0x60 + (v - 60));
            dev.caps.shader_model   = std::min(dev.caps.shader_model, capped);
        }
    }
    if (dev.caps.shader_model < D3D_SHADER_MODEL_6_0) {
        GGML_LOG_WARN("ggml_d3d12: %s does not support shader model 6.0, skipping\n", dev.desc.c_str());
        return false;
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1 = {};
    if (SUCCEEDED(dev.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof(o1)))) {
        dev.caps.wave_ops = o1.WaveOps;
        dev.caps.wave_min = o1.WaveLaneCountMin;
        dev.caps.wave_max = o1.WaveLaneCountMax;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4 = {};
    if (SUCCEEDED(dev.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof(o4)))) {
        dev.caps.native_16bit = o4.Native16BitShaderOpsSupported && dev.caps.shader_model >= D3D_SHADER_MODEL_6_2;
    }
    dev.caps.matrix = ggml_d3d12_has_matrix(dev.device.get(), dev.caps);
    if (ggml_d3d12_new_runtime()) {
        GGML_LOG_INFO("ggml_d3d12: %s: matrix units %s\n", dev.desc.c_str(), dev.caps.matrix ? "on" : "not offered by this driver");
    }
    D3D12_FEATURE_DATA_ARCHITECTURE arch = {};
    if (SUCCEEDED(dev.device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch, sizeof(arch)))) {
        dev.caps.uma = arch.UMA;
    }
    if (const char * env = getenv("GGML_D3D12_MAX_ALLOC_MB")) {
        dev.max_alloc = (size_t) atoll(env) * 1024 * 1024;
    }
    if (const char * env = getenv("GGML_D3D12_SUBMIT_BATCH")) {
        dev.submit_batch = std::max(1, atoi(env));
    }
    if (getenv("GGML_D3D12_NO_FUSE") != nullptr) {
        dev.no_fuse = true;
    }
    if (getenv("GGML_D3D12_SYNC_FLUSH") != nullptr) {
        dev.sync_flush = true;
    }
    if (getenv("GGML_D3D12_ALL_BARRIERS") != nullptr) {
        dev.all_barriers = true;
    }
    if (const char * env = getenv("GGML_D3D12_MM_TPR")) {
        dev.mm_tpr_max = (uint32_t) std::max(1, atoi(env));
    } else if (dev.vendor_id == 0x1ED5) {
        dev.mm_tpr_max = 8; // exp857: 8 beats exp568's 32 on the S80 (exp853 Qwen3.8 IQ3_XXS tg32 +9.3 %, exp856 Q4_K_M +2.8 %, MoE +1.5 %)
    } else if (dev.vendor_id == 0x8086) {
        dev.mm_tpr_max = 4; // exp589/591/597: Intel Iris Xe decode (tg64) +70-87 % with 4 threads per row
    } else if (dev.vendor_id == 0x1002 && !dev.caps.uma) {
        dev.mm_tpr_max = 32; // exp867: RX R9700 Qwen3.5-9B Q4_K_M tg64 +2 % vs 256 (exp864)
        dev.mm_tpr_iq  = 8;  // exp867: RX R9700 glm-4-9b IQ2_M tg64 79.5 vs 68.0 t/s (exp858)
    }
    if (const char * env = getenv("GGML_D3D12_TILED")) {
        // column count from which the tiled prompt kernel takes over; 1 means "always when eligible"
        dev.tiled_min_cols = (uint32_t) std::max(0, atoi(env));
        dev.tiled_mmid_min_cols = dev.tiled_min_cols;   // as before exp361: GGML_D3D12_TILED sets both gates
    }
    if (const char * env = getenv("GGML_D3D12_TILED_MMID")) {
        dev.tiled_mmid_min_cols = (uint32_t) std::max(0, atoi(env));
    }
    if (const char * env = getenv("GGML_D3D12_MV_MULTI")) {
        dev.mv_multi = atoi(env) != 0;
    }
    // exp368: dense tiled gate per device x weight type, same table as DX11 exp365 (Intel: tiled from 5 columns for Q4_0, Q8_0, Q4_K, Q6_K;
    // AMD: Q6_K from 5; other types and devices keep the default 16). GGML_D3D12_TILED (any value) switches the table off.
    if (getenv("GGML_D3D12_TILED") == nullptr) {
        if (dev.vendor_id == 0x8086) {
            for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
                dev.tiled_type_cols[t] = 5;
            }
            dev.tiled_type_cols[GGML_TYPE_Q6_K] = 9;   // exp899: matvec 2..8 columns wins up to 8 (exp890)
        } else if (dev.vendor_id == 0x1002) {
            dev.tiled_type_cols[GGML_TYPE_Q6_K] = 9;   // exp912: matvec 2..8 columns wins up to 8 (exp911)
        }
    }
    if (const char * env = getenv("GGML_D3D12_DISABLE_OPS")) {
        dev.disable_ops = std::string(",") + env + ",";
        // the runner cannot pass commas, so dots separate names too; ALL refuses every op (CPU only)
        for (char & c : dev.disable_ops) {
            if (c == '.') { c = ','; }
        }
    }
#ifdef GGML_D3D12_FORCE_NO_BARRIER
    if (true) {
#else
    if (getenv("GGML_D3D12_NO_BARRIER") != nullptr) {
#endif
        // timing experiments only: without UAV barriers dependent dispatches overlap and results are garbage
        dev.no_barrier = true;
        GGML_LOG_WARN("ggml_d3d12: GGML_D3D12_NO_BARRIER set, results will be wrong\n");
    }
    // queue, allocator, command list, fence
    D3D12_COMMAND_QUEUE_DESC qdesc = {};
    qdesc.Type                     = ggml_d3d12_list_type(dev);
    qdesc.Priority                 = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
    qdesc.Flags                    = D3D12_COMMAND_QUEUE_FLAG_NONE;
    hr = dev.device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(dev.queue.put()));
    if (FAILED(hr)) { GGML_LOG_ERROR("ggml_d3d12: CreateCommandQueue failed 0x%08lx\n", (unsigned long) hr); return false; }
    hr = dev.device->CreateCommandAllocator(ggml_d3d12_list_type(dev), IID_PPV_ARGS(dev.allocator.put()));
    if (FAILED(hr)) { GGML_LOG_ERROR("ggml_d3d12: CreateCommandAllocator failed 0x%08lx\n", (unsigned long) hr); return false; }
    hr = dev.device->CreateCommandList(0, ggml_d3d12_list_type(dev), dev.allocator.get(), nullptr, IID_PPV_ARGS(dev.cmd_list.put()));
    if (FAILED(hr)) { GGML_LOG_ERROR("ggml_d3d12: CreateCommandList failed 0x%08lx\n", (unsigned long) hr); return false; }
    dev.cmd_list->Close();
    for (int k = 0; k < D3D12_SPARE_LISTS; k++) {
        hr = dev.device->CreateCommandAllocator(ggml_d3d12_list_type(dev), IID_PPV_ARGS(dev.spare_alloc[k].put()));
        if (FAILED(hr)) { GGML_LOG_ERROR("ggml_d3d12: CreateCommandAllocator failed 0x%08lx\n", (unsigned long) hr); return false; }
        hr = dev.device->CreateCommandList(0, ggml_d3d12_list_type(dev), dev.spare_alloc[k].get(), nullptr, IID_PPV_ARGS(dev.spare_list[k].put()));
        if (FAILED(hr)) { GGML_LOG_ERROR("ggml_d3d12: CreateCommandList failed 0x%08lx\n", (unsigned long) hr); return false; }
        dev.spare_list[k]->Close();
        dev.spare_list[k]->SetName(L"ggml_d3d12_list");
    }
    // the names come back in the DRED breadcrumbs
    dev.queue->SetName(L"ggml_d3d12_queue");
    dev.cmd_list->SetName(L"ggml_d3d12_list");
    hr = dev.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(dev.fence.put()));
    if (FAILED(hr)) { GGML_LOG_ERROR("ggml_d3d12: CreateFence failed 0x%08lx\n", (unsigned long) hr); return false; }
    dev.fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    GGML_ASSERT(dev.fence_event);

    // root signature: b0 = params CBV, u0..u11 = raw buffer UAVs
    D3D12_ROOT_PARAMETER root_params[1 + D3D12_MAX_ROOT_UAVS] = {};
    root_params[0].ParameterType             = D3D12_ROOT_PARAMETER_TYPE_CBV;
    root_params[0].Descriptor.ShaderRegister = 0;
    root_params[0].Descriptor.RegisterSpace  = 0;
    root_params[0].ShaderVisibility          = D3D12_SHADER_VISIBILITY_ALL;
    for (int i = 0; i < D3D12_MAX_ROOT_UAVS; i++) {
        root_params[1 + i].ParameterType             = D3D12_ROOT_PARAMETER_TYPE_UAV;
        root_params[1 + i].Descriptor.ShaderRegister = i;
        root_params[1 + i].Descriptor.RegisterSpace  = 0;
        root_params[1 + i].ShaderVisibility          = D3D12_SHADER_VISIBILITY_ALL;
    }
    D3D12_ROOT_SIGNATURE_DESC rs_desc = {};
    rs_desc.NumParameters             = 1 + D3D12_MAX_ROOT_UAVS;
    rs_desc.pParameters               = root_params;
    // exp163/exp167 (see uav_table): Intel, exp919: Moore Threads too; GGML_D3D12_UAV_TABLE=0/1 overrides
    dev.uav_table = dev.vendor_id == 0x8086 || dev.vendor_id == 0x1ED5;
    if (const char * env = getenv("GGML_D3D12_UAV_TABLE")) {
        dev.uav_table = atoi(env) != 0;
    }
    D3D12_DESCRIPTOR_RANGE uav_range            = {};
    uav_range.RangeType                         = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uav_range.NumDescriptors                    = D3D12_MAX_ROOT_UAVS;
    uav_range.BaseShaderRegister                = 0;
    uav_range.RegisterSpace                     = 0;
    uav_range.OffsetInDescriptorsFromTableStart = 0;
    if (dev.uav_table) {
        root_params[1]                                     = {};
        root_params[1].ParameterType                       = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        root_params[1].DescriptorTable.NumDescriptorRanges = 1;
        root_params[1].DescriptorTable.pDescriptorRanges   = &uav_range;
        root_params[1].ShaderVisibility                    = D3D12_SHADER_VISIBILITY_ALL;
        rs_desc.NumParameters                              = 2;
        root_params[0]                          = {};
        root_params[0].ParameterType            = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        root_params[0].Constants.ShaderRegister = 0;
        root_params[0].Constants.RegisterSpace  = 0;
        root_params[0].Constants.Num32BitValues = D3D12_ROOT_CONST_COUNT;
        root_params[0].ShaderVisibility         = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.Type                       = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors             = D3D12_PARAM_SLOT_COUNT * D3D12_MAX_ROOT_UAVS;
        hd.Flags                      = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        hr = dev.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(dev.uav_heap.put()));
        if (FAILED(hr)) { GGML_LOG_ERROR("ggml_d3d12: CreateDescriptorHeap failed 0x%08lx\n", (unsigned long) hr); return false; }
        dev.uav_inc = dev.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        GGML_LOG_INFO("ggml_d3d12: UAVs through a descriptor table, params as %d root constants\n", D3D12_ROOT_CONST_COUNT);
    }
    rs_desc.Flags                     = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    com_ptr<ID3DBlob> rs_blob, rs_err;
    hr = D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, rs_blob.put(), rs_err.put());
    if (FAILED(hr)) {
        GGML_LOG_ERROR("ggml_d3d12: D3D12SerializeRootSignature failed: %s\n",
                       rs_err ? (const char *) rs_err->GetBufferPointer() : "");
        return false;
    }
    hr = dev.device->CreateRootSignature(0, rs_blob->GetBufferPointer(), rs_blob->GetBufferSize(), IID_PPV_ARGS(dev.root_sig.put()));
    if (FAILED(hr)) { GGML_LOG_ERROR("ggml_d3d12: CreateRootSignature failed 0x%08lx\n", (unsigned long) hr); return false; }

    // parameter arena
    dev.param_buf = ggml_d3d12_create_buffer(dev, (size_t) D3D12_PARAM_SLOT_SIZE * D3D12_PARAM_SLOT_COUNT,
                                             D3D12_HEAP_TYPE_UPLOAD, L"ggml_d3d12_params");
    if (!dev.param_buf) { return false; }
    D3D12_RANGE no_read = { 0, 0 };
    void * ptr = nullptr;
    hr = dev.param_buf->Map(0, &no_read, &ptr);
    if (FAILED(hr)) { GGML_LOG_ERROR("ggml_d3d12: Map (params) failed 0x%08lx\n", (unsigned long) hr); return false; }
    dev.param_ptr = (uint8_t *) ptr;
    dev.param_va  = dev.param_buf->GetGPUVirtualAddress();

    // shader compiler: dxcompiler.dll + dxil.dll next to this DLL, next to the executable or on PATH.
    // dxil.dll goes first so that dxcompiler finds it already loaded instead of searching for it itself.
    const bool have_dxil = GetModuleHandleA("dxil.dll") || ggml_d3d12_load_beside(L"dxil.dll");
    dev.dxc_module = ggml_d3d12_load_beside(L"dxcompiler.dll");
    if (!dev.dxc_module) {
        GGML_LOG_ERROR("ggml_d3d12: dxcompiler.dll not found (place dxcompiler.dll and dxil.dll next to ggml-d3d12.dll)\n");
        return false;
    }
    auto create = (DxcCreateInstanceProc) (void *) GetProcAddress(dev.dxc_module, "DxcCreateInstance");
    if (!create || FAILED(create(CLSID_DxcCompiler, IID_PPV_ARGS(dev.compiler.put()))) ||
        FAILED(create(CLSID_DxcUtils, IID_PPV_ARGS(dev.utils.put())))) {
        GGML_LOG_ERROR("ggml_d3d12: failed to create DXC compiler instance\n");
        return false;
    }
    if (!have_dxil) {
        GGML_LOG_WARN("ggml_d3d12: dxil.dll not found; shaders will be unsigned and most drivers reject them\n");
    }

    // stats and GPU timestamp profiling (needs the queue)
    dev.stats   = getenv("GGML_D3D12_STATS") != nullptr;
#ifdef GGML_D3D12_FORCE_PROFILE
    dev.profile = true;   // diagnostic builds only (box app mode passes no env)
#else
    dev.profile = getenv("GGML_D3D12_PROFILE") != nullptr;
#endif
    if (dev.profile) {
        dev.stats = true;
        D3D12_QUERY_HEAP_DESC qh = {};
        qh.Type                  = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qh.Count                 = D3D12_QUERY_CAPACITY;
        if (FAILED(dev.device->CreateQueryHeap(&qh, IID_PPV_ARGS(dev.query_heap.put()))) ||
            FAILED(dev.queue->GetTimestampFrequency(&dev.timestamp_freq))) {
            GGML_LOG_WARN("ggml_d3d12: timestamp queries unavailable, profiling disabled\n");
            dev.profile = false;
        } else {
            dev.query_readback = ggml_d3d12_create_buffer(dev, (size_t) D3D12_QUERY_CAPACITY * sizeof(uint64_t),
                                                          D3D12_HEAP_TYPE_READBACK, L"ggml_d3d12_queries");
            dev.profile = (bool) dev.query_readback;
        }
    }
    if (dev.stats) {
        static bool registered = false;
        if (!registered) {
            registered = true;
            atexit(ggml_d3d12_atexit);
        }
    }

    // buffer type
    dev.buft = {
        /* .iface = */ {
            /* .get_name       = */ ggml_backend_d3d12_buffer_type_get_name,
            /* .alloc_buffer   = */ ggml_backend_d3d12_buffer_type_alloc_buffer,
            /* .alloc_buffer_n = */ NULL,
            /* .get_alignment  = */ ggml_backend_d3d12_buffer_type_get_alignment,
            /* .get_max_size   = */ ggml_backend_d3d12_buffer_type_get_max_size,
            /* .get_alloc_size = */ NULL,
            /* .get_alloc_size_n = */ NULL,
            /* .is_host        = */ NULL,
        },
        /* .device  = */ ggml_dev,
        /* .context = */ &dev,
    };

    GGML_LOG_WARN("ggml_d3d12: %s = %s | Direct3D 12 | driver %s | SM %d.%d | 16-bit %s | wave %u-%u | %s | %zu MiB | build %s %s\n",
                  dev.name.c_str(), dev.desc.c_str(), ggml_d3d12_driver_version(dev.adapter.get()).c_str(),
                  dev.caps.shader_model >> 4, dev.caps.shader_model & 0xf,
                  dev.caps.native_16bit ? "yes" : "no", dev.caps.wave_min, dev.caps.wave_max,
                  dev.caps.uma ? "UMA" : "discrete", (dev.caps.uma ? dev.shared_mem : dev.dedicated_mem) / (1024 * 1024),
                  __DATE__, __TIME__);
    return true;
}

static void ggml_d3d12_enumerate(ggml_backend_d3d12_reg_context & reg_ctx, ggml_backend_reg_t reg) {
    UINT factory_flags = 0;
    if (getenv("GGML_D3D12_DEBUG") != nullptr) {
        com_ptr<ID3D12Debug> debug;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(debug.put())))) {
            debug->EnableDebugLayer();
            factory_flags |= DXGI_CREATE_FACTORY_DEBUG;
            GGML_LOG_INFO("ggml_d3d12: debug layer enabled\n");
        } else {
            GGML_LOG_WARN("ggml_d3d12: debug layer requested but unavailable (install the Graphics Tools feature)\n");
        }
    }
    const bool allow_warp = getenv("GGML_D3D12_WARP") != nullptr;
    const bool verbose    = getenv("GGML_D3D12_DEBUG") != nullptr;

    // DRED has to be turned on before the device is created, and it is per process, not per device.
    // A build with GGML_D3D12_DRED_DEFAULT has it on without the variable, for first runs on new hardware.
#ifdef GGML_D3D12_DRED_DEFAULT
    const bool dred_on = true;
#else
    const bool dred_on = getenv("GGML_D3D12_DRED") != nullptr;
#endif
    if (dred_on) {
        com_ptr<ID3D12DeviceRemovedExtendedDataSettings> dred;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(dred.put())))) {
            dred->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            dred->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            GGML_LOG_INFO("ggml_d3d12: DRED enabled\n");
        } else {
            GGML_LOG_WARN("ggml_d3d12: DRED requested but unavailable\n");
        }
    }

    com_ptr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory2(factory_flags, IID_PPV_ARGS(factory.put())))) {
        GGML_LOG_WARN("ggml_d3d12: CreateDXGIFactory2 failed\n");
        return;
    }
    com_ptr<IDXGIFactory6> factory6;
    factory->QueryInterface(IID_PPV_ARGS(factory6.put()));

    std::vector<com_ptr<IDXGIAdapter1>> adapters;
    if (getenv("GGML_D3D12_DISABLE") != nullptr) {
        GGML_LOG_WARN("ggml_d3d12: GGML_D3D12_DISABLE set, exposing no devices\n");
        return;
    }
    for (UINT i = 0;; i++) {
        com_ptr<IDXGIAdapter1> adapter;
        HRESULT hr;
        if (factory6) {
            hr = factory6->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(adapter.put()));
        } else {
            hr = factory->EnumAdapters1(i, adapter.put());
        }
        if (hr == DXGI_ERROR_NOT_FOUND || FAILED(hr)) {
            break;
        }
        adapters.push_back(adapter);
    }
    // GGML_D3D12_ONLY=<text>: expose only the adapters whose name contains <text>. With an iGPU and a dGPU in one
    // box, llama.cpp runs on the dGPU alone and test-backend-ops -b D3D120 tests only the first adapter; this picks
    // which GPU gets exercised without changing the command line.
    if (const char * only = getenv("GGML_D3D12_ONLY")) {
        std::vector<com_ptr<IDXGIAdapter1>> kept;
        for (auto & adapter : adapters) {
            DXGI_ADAPTER_DESC1 desc = {};
            adapter->GetDesc1(&desc);
            if (ggml_d3d12_wide_to_utf8(desc.Description).find(only) != std::string::npos) {
                kept.push_back(adapter);
            }
        }
        adapters = std::move(kept);
    }

    // first pass: create the D3D12 devices, so device contexts are stable before ggml devices point at them
    size_t n_skipped = 0;
    for (auto & adapter : adapters) {
        DXGI_ADAPTER_DESC1 desc = {};
        adapter->GetDesc1(&desc);
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && !allow_warp) {
            if (verbose) {
                GGML_LOG_INFO("ggml_d3d12: skipped %s - software adapter, set GGML_D3D12_WARP=1 to use it\n",
                              ggml_d3d12_wide_to_utf8(desc.Description).c_str());
            }
            n_skipped++;
            continue;
        }
        auto dev = std::make_shared<d3d12_device_ctx>();
        HRESULT hr_dev = E_FAIL;
        if (auto * runtime = ggml_d3d12_new_runtime()) {
            hr_dev = runtime->CreateDevice(adapter.get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(dev->device.put()));
        }
        if (FAILED(hr_dev)) {
            hr_dev = D3D12CreateDevice(adapter.get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(dev->device.put()));
        }
        if (FAILED(hr_dev)) {
            if (verbose) {
                GGML_LOG_INFO("ggml_d3d12: skipped %s - no D3D12 feature level 11_0 device (0x%08x)\n",
                              ggml_d3d12_wide_to_utf8(desc.Description).c_str(), (unsigned) hr_dev);
            }
            n_skipped++;
            continue;
        }
        dev->adapter       = adapter;
        dev->dred          = dred_on;
        dev->desc          = ggml_d3d12_wide_to_utf8(desc.Description);
        dev->vendor_id     = desc.VendorId;
        dev->dedicated_mem = desc.DedicatedVideoMemory;
        dev->shared_mem    = desc.SharedSystemMemory;
        dev->name          = GGML_D3D12_NAME + std::to_string(reg_ctx.devs.size());
        reg_ctx.devs.push_back(dev);
    }

    // the one case worth a warning without any switch being set: the user has adapters but ends up with
    // no device and no reason why. GGML_D3D12_DEBUG=1 then names each one and says what was wrong with it.
    if (reg_ctx.devs.empty() && n_skipped > 0) {
        GGML_LOG_WARN("ggml_d3d12: no usable device - %zu adapter(s) rejected, set GGML_D3D12_DEBUG=1 for the reason\n",
                      n_skipped);
    }

    reg_ctx.devices.reserve(reg_ctx.devs.size());
    std::vector<std::shared_ptr<d3d12_device_ctx>> kept;
    for (auto & dev : reg_ctx.devs) {
        ggml_backend_device ggml_dev = {
            /* .iface   = */ ggml_backend_d3d12_device_i,
            /* .reg     = */ reg,
            /* .context = */ dev.get(),
        };
        reg_ctx.devices.push_back(ggml_dev);
        if (!ggml_d3d12_init_device(*dev, &reg_ctx.devices.back())) {
            reg_ctx.devices.pop_back();
            continue;
        }
        kept.push_back(dev);
    }
    reg_ctx.devs = std::move(kept);
    // renumber after drops
    for (size_t i = 0; i < reg_ctx.devs.size(); i++) {
        reg_ctx.devs[i]->name = GGML_D3D12_NAME + std::to_string(i);
    }
}

static const char * ggml_backend_d3d12_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_D3D12_NAME;
}

static size_t ggml_backend_d3d12_reg_get_device_count(ggml_backend_reg_t reg) {
    auto * ctx = (ggml_backend_d3d12_reg_context *) reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_d3d12_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto * ctx = (ggml_backend_d3d12_reg_context *) reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return &ctx->devices[index];
}

static const struct ggml_backend_reg_i ggml_backend_d3d12_reg_i = {
    /* .get_name         = */ ggml_backend_d3d12_reg_get_name,
    /* .get_device_count = */ ggml_backend_d3d12_reg_get_device_count,
    /* .get_device       = */ ggml_backend_d3d12_reg_get_device,
    /* .get_proc_address = */ NULL,
};

ggml_backend_reg_t ggml_backend_d3d12_reg() {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    // leaked on purpose: D3D12 objects must not be torn down during static destruction
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_d3d12_reg_i,
        /* .context     = */ nullptr,
    };
    if (g_reg_ctx == nullptr) {
        g_reg_ctx   = new ggml_backend_d3d12_reg_context();
        reg.context = g_reg_ctx;
        ggml_d3d12_enumerate(*g_reg_ctx, &reg);
    }
    return &reg;
}

ggml_backend_t ggml_backend_d3d12_init(int device) {
    ggml_backend_reg_t reg = ggml_backend_d3d12_reg();
    if (device < 0 || (size_t) device >= ggml_backend_reg_dev_count(reg)) {
        return nullptr;
    }
    return ggml_backend_d3d12_device_init_backend(ggml_backend_reg_dev_get(reg, device), nullptr);
}

GGML_BACKEND_DL_IMPL(ggml_backend_d3d12_reg)

#ifdef GGML_D3D12_VK_ALIAS
// Drop-in for applications linked against ggml-vulkan.dll (LM Studio's engine imports only this symbol):
// built with -DGGML_D3D12_VK_ALIAS and renamed to ggml-vulkan.dll, this DLL serves D3D12 in Vulkan's place.
extern "C" {
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_vk_reg(void) {
    return ggml_backend_d3d12_reg();
}
}
#endif
