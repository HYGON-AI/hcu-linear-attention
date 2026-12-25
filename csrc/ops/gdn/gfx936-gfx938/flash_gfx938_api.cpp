// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 pure-C ABI implementation (`flash_qla_c_api.h`).
//
// Responsibilities:
//   - Complete ABI-compatible validation, workspace sizing, and workspace binding
//   - Auto-CP topology planning (reusing pure-host `autocp_plan.h`) & HIP-graph-safe H2D upload
//   - TLS workspace caching for `flash_qla_fwd_paged_auto(_strided)`
//   - Clean dispatch into the 3 decoupled kernel modules:
//       * `include/gfx938/decode_gfx938.h`
//       * `include/gfx938/prefill_gfx938.h`
//       * `include/gfx938/bwd_gfx938.h`

#include "ops/gdn/gfx936-gfx938/gdn_internal_api.h"

#include "common/autocp_plan.h"
#include "ops/gdn/gfx936-gfx938/arch_dispatch.h"
#include "ops/gdn/gfx936-gfx938/bwd_gfx938.h"
#include "ops/gdn/gfx936-gfx938/decode_gfx938.h"
#include "ops/gdn/gfx936-gfx938/prefill_gfx938.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <vector>

namespace flashqla::gfx938 {
namespace {

constexpr std::size_t kUploadRingSlots = 16u;
constexpr std::size_t kUploadRingSlotBytes = 16384u;

std::mutex g_upload_ring_mu;
unsigned char* g_upload_ring_buf = nullptr;
std::atomic<std::size_t> g_upload_ring_cursor{0u};
std::atomic<bool> g_hip_cache_touched{false};

unsigned char* ensure_upload_ring() {
    if (g_upload_ring_buf != nullptr) return g_upload_ring_buf;
    std::lock_guard<std::mutex> lk(g_upload_ring_mu);
    if (g_upload_ring_buf == nullptr) {
        void* ptr = nullptr;
        if (hipHostMalloc(&ptr, kUploadRingSlots * kUploadRingSlotBytes, hipHostMallocDefault) == hipSuccess) {
            g_upload_ring_buf = static_cast<unsigned char*>(ptr);
            g_hip_cache_touched.store(true, std::memory_order_release);
        }
    }
    return g_upload_ring_buf;
}

void release_upload_ring() {
    std::lock_guard<std::mutex> lk(g_upload_ring_mu);
    if (g_upload_ring_buf != nullptr) {
        (void)hipHostFree(g_upload_ring_buf);
        g_upload_ring_buf = nullptr;
    }
    g_upload_ring_cursor.store(0u, std::memory_order_relaxed);
}

inline std::size_t align256(std::size_t n) {
    return (n == 0u) ? 0u : ((n + 255u) & ~std::size_t{255u});
}

inline bool checked_align256(std::size_t n, std::size_t* out) {
    if (n > std::numeric_limits<std::size_t>::max() - 255u) return false;
    *out = align256(n);
    return true;
}

inline bool checked_add_sz(std::size_t a, std::size_t b, std::size_t* out) {
    if (a > std::numeric_limits<std::size_t>::max() - b) return false;
    *out = a + b;
    return true;
}

inline bool checked_mul_bytes(
    std::initializer_list<std::size_t> factors,
    std::size_t elem_bytes,
    std::size_t* out) {
    std::size_t acc = elem_bytes;
    for (const std::size_t f : factors) {
        if (f == 0u) {
            *out = 0u;
            return true;
        }
        if (acc > std::numeric_limits<std::size_t>::max() / f) {
            return false;
        }
        acc *= f;
    }
    *out = acc;
    return true;
}

inline bool ranges_overlap(const void* a, std::size_t an, const void* b, std::size_t bn) {
    if (!a || !b || an == 0u || bn == 0u) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    return (xa < xb) ? ((xb - xa) < an) : ((xa - xb) < bn);
}

inline bool ptr_aligned16(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline float resolve_api_scale(float scale, bool default_zero_scale) {
    return (default_zero_scale && scale == 0.0F) ? kInvSqrt128 : scale;
}

inline bool is_valid_varlen_host_bounds(int num_sequences, int num_tokens, int total_chunks) {
    if (num_sequences <= 0 || num_tokens < num_sequences || total_chunks < num_sequences) {
        return false;
    }
    const std::int64_t min_tokens =
        32LL * static_cast<std::int64_t>(total_chunks) -
        31LL * static_cast<std::int64_t>(num_sequences);
    return min_tokens <= static_cast<std::int64_t>(num_tokens);
}

inline bool can_share_cp_h0_cache(int num_query_heads, int num_value_heads, int total_chunks) {
    if (num_query_heads <= 0 || num_value_heads <= 0 || total_chunks <= 0 ||
        (num_value_heads % num_query_heads) != 0 ||
        static_cast<std::int64_t>(num_value_heads) > 4LL * static_cast<std::int64_t>(num_query_heads)) {
        return false;
    }
    return (static_cast<std::uint64_t>(static_cast<unsigned>(total_chunks)) *
            static_cast<std::uint64_t>(static_cast<unsigned>(num_value_heads))) < (1ULL << 24);
}

int compute_varlen_chunk_offsets_host(
    const std::int64_t* host_cu_seqlens,
    int num_sequences,
    int num_tokens,
    std::int64_t* host_chunk_offsets_out,
    int* total_chunks_out) {
    if (!host_cu_seqlens || !total_chunks_out || num_sequences <= 0 || num_tokens < num_sequences) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (host_cu_seqlens[0] < 0) return FLASH_QLA_STATUS_INVALID_VALUE;
    if (host_chunk_offsets_out) host_chunk_offsets_out[0] = 0;
    std::int64_t running = 0;
    for (int s = 0; s < num_sequences; ++s) {
        const std::int64_t beg = host_cu_seqlens[s];
        const std::int64_t end = host_cu_seqlens[s + 1];
        if (end <= beg || end > static_cast<std::int64_t>(num_tokens)) {
            return FLASH_QLA_STATUS_INVALID_VALUE;
        }
        const std::int64_t chunks = (end - beg + 31LL) >> 5;
        if (running > static_cast<std::int64_t>(std::numeric_limits<int>::max()) - chunks) {
            return FLASH_QLA_STATUS_INVALID_VALUE;
        }
        running += chunks;
        if (host_chunk_offsets_out) host_chunk_offsets_out[s + 1] = running;
    }
    if (running <= 0 || running > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    *total_chunks_out = static_cast<int>(running);
    return FLASH_QLA_STATUS_SUCCESS;
}

// ============================================================================
// Small device helper kernels (pure HIP, zero arch-specific ISA)
// ============================================================================
__global__ __launch_bounds__(64, 4)
void build_varlen_chunk_offsets_kernel(
    const std::int64_t* __restrict__ cu_seqlens,
    int num_sequences,
    int total_chunks_cap,
    std::int64_t* __restrict__ chunk_offsets_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const std::int64_t cap64 = static_cast<std::int64_t>(total_chunks_cap);
    std::int64_t running = 0;
    chunk_offsets_out[0] = 0;
    for (int s = 0; s < num_sequences; ++s) {
        const std::int64_t len = cu_seqlens[s + 1] - cu_seqlens[s];
        const std::int64_t chunks = (len > 0) ? ((len + 31LL) >> 5) : 0LL;
        running += chunks;
        chunk_offsets_out[s + 1] = (running <= cap64) ? running : cap64;
    }
}

__global__ __launch_bounds__(64, 4)
void build_fast_cp_meta_kernel(
    std::int64_t* __restrict__ meta_out,
    int raw_seqs,
    int c_per_seq,
    int k,
    int off_seg_cu,
    int off_seg_co,
    int off_seg_to_raw,
    int off_raw_to_seg,
    int off_raw_cu,
    int off_raw_co) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const std::int64_t seq_tokens = static_cast<std::int64_t>(c_per_seq) * 32LL;
    const int q = c_per_seq / k;
    const int r = c_per_seq % k;
    meta_out[off_seg_cu] = 0;
    meta_out[off_seg_co] = 0;
    meta_out[off_raw_cu] = 0;
    meta_out[off_raw_co] = 0;
    meta_out[off_raw_to_seg] = 0;
    std::int64_t cur_raw_tok = 0;
    std::int64_t cur_raw_chk = 0;
    std::int64_t cur_seg_tok = 0;
    std::int64_t cur_seg_chk = 0;
    int seg_idx = 0;
    for (int s = 0; s < raw_seqs; ++s) {
        cur_raw_tok += seq_tokens;
        cur_raw_chk += c_per_seq;
        meta_out[off_raw_cu + s + 1] = cur_raw_tok;
        meta_out[off_raw_co + s + 1] = cur_raw_chk;
        for (int j = 0; j < k; ++j) {
            const int sc = q + ((j < r) ? 1 : 0);
            cur_seg_chk += sc;
            cur_seg_tok += static_cast<std::int64_t>(sc) * 32LL;
            meta_out[off_seg_co + seg_idx + 1] = cur_seg_chk;
            meta_out[off_seg_cu + seg_idx + 1] = cur_seg_tok;
            meta_out[off_seg_to_raw + seg_idx] = s;
            ++seg_idx;
        }
        meta_out[off_raw_to_seg + s + 1] = static_cast<std::int64_t>(s + 1) * k;
    }
}

// Device-side LPT (longest-document-first) permutation for packed varlen workloads
// (1-wave/256-thr, <= 1024 docs, 8 KiB LDS, 0 host sync, HIP-Graph safe).
// Sorts keys `(doc_len_chunks, -doc_id)` descending via bitonic network in LDS.
__global__ __launch_bounds__(256, 2)
void build_varlen_lpt_order_kernel(
    const std::int64_t* __restrict__ cu_seqlens,
    int num_sequences,
    std::int32_t* __restrict__ doc_order_out) {
    __shared__ std::uint64_t s_key[kMaxLptVarlenDocs];
    const int tid = static_cast<int>(threadIdx.x);
    int n_pow2 = 1;
    while (n_pow2 < num_sequences && n_pow2 < kMaxLptVarlenDocs) {
        n_pow2 <<= 1;
    }
    // Key layout (uint64 descending):
    //   [63:16] = valid ? (chunk_count + 1) : 0
    //   [15:0]  = valid ? (0xFFFF - doc_id) : 0  (stable tie-break: smaller doc_id first)
    for (int i = tid; i < n_pow2; i += 256) {
        std::uint64_t key = 0ull;
        if (i < num_sequences) {
            const std::int64_t span = cu_seqlens[i + 1] - cu_seqlens[i];
            const std::uint64_t chunks =
                (span > 0LL) ? static_cast<std::uint64_t>((span + 31LL) >> 5) : 0ull;
            const std::uint64_t clamped_chunks = (chunks < 0x0000FFFFFFFFFFFFull)
                ? (chunks + 1ull) : 0x0000FFFFFFFFFFFFull;
            key = (clamped_chunks << 16) | static_cast<std::uint64_t>(0xFFFFu - static_cast<std::uint32_t>(i));
        }
        s_key[i] = key;
    }
    __syncthreads();

    const int half_n = n_pow2 >> 1;
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int pair = tid; pair < half_n; pair += 256) {
                const int lo_mask = j - 1;
                const int idx0 = ((pair & ~lo_mask) << 1) | (pair & lo_mask);
                const int idx1 = idx0 | j;
                const std::uint64_t a = s_key[idx0];
                const std::uint64_t b = s_key[idx1];
                // Descending overall order: within each bitonic block `k`, even blocks sort desc, odd asc.
                const bool desc = ((idx0 & k) == 0);
                if (desc ? (a < b) : (a > b)) {
                    s_key[idx0] = b;
                    s_key[idx1] = a;
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < num_sequences; i += 256) {
        const std::uint32_t inv_id = static_cast<std::uint32_t>(s_key[i] & 0xFFFFull);
        doc_order_out[i] = static_cast<std::int32_t>(0xFFFFu - inv_id);
    }
}

__global__ __launch_bounds__(256, 2)
void zero_varlen_padded_rows_kernel(
    const std::int64_t* __restrict__ cu_seqlens,
    int num_sequences,
    int num_tokens,
    int num_value_heads,
    std::uint16_t* __restrict__ o_ptr,
    std::uint16_t* __restrict__ a_ptr,
    float* __restrict__ g_ptr) {
    const std::int64_t active_beg = (num_sequences > 0) ? cu_seqlens[0] : 0LL;
    const std::int64_t active_end = (num_sequences > 0) ? cu_seqlens[num_sequences] : 0LL;
    if (active_beg <= 0LL && active_end >= static_cast<std::int64_t>(num_tokens)) {
        return;
    }
    const std::int64_t gid =
        static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
        static_cast<std::int64_t>(threadIdx.x);
    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);
    const std::int64_t nvh = static_cast<std::int64_t>(num_value_heads);

    for (std::int64_t t = 0; t < static_cast<std::int64_t>(num_tokens); ++t) {
        if (t >= active_beg && t < active_end) continue;
        const std::int64_t o_elems = nvh * 128LL;
        if (o_ptr != nullptr) {
            std::uint16_t* row = o_ptr + t * o_elems;
            for (std::int64_t i = gid; i < o_elems; i += stride) row[i] = 0u;
        }
        if (a_ptr != nullptr) {
            const std::int64_t a_elems = nvh * 32LL;
            std::uint16_t* row = a_ptr + t * a_elems;
            for (std::int64_t i = gid; i < a_elems; i += stride) row[i] = 0u;
        }
        if (g_ptr != nullptr) {
            float* row = g_ptr + t * nvh;
            for (std::int64_t i = gid; i < nvh; i += stride) row[i] = 0.0F;
        }
    }
}

// ============================================================================
// Auto-CP Topology Planning (reuses common/autocp_plan.h for arbitrary varlen
// and fast analytical split for dense / uniform-chunk long-sequence prefill)
// ============================================================================
struct FastCpTopology {
    bool enabled = false;
    int raw_seqs = 0;
    int total_tokens = 0;
    int total_chunks = 0;
    int num_segments = 0;
    std::vector<std::int64_t> seg_cu;
    std::vector<std::int64_t> seg_offsets;
    std::vector<std::int64_t> seg_to_raw64;
    std::vector<std::int64_t> raw_to_seg64;
    std::vector<std::int64_t> raw_cu;
    std::vector<std::int64_t> raw_offsets;
    std::vector<std::int64_t> packed_words;
    std::size_t off_seg_cu = 0u;
    std::size_t off_seg_co = 0u;
    std::size_t off_seg_to_raw = 0u;
    std::size_t off_raw_to_seg = 0u;
    std::size_t off_raw_cu = 0u;
    std::size_t off_raw_co = 0u;
};

FastCpTopology build_fast_cp_topology(
    int batch_size, int num_tokens, int num_sequences, int total_chunks,
    int is_varlen, int num_value_heads, int persistent_blocks, int auto_cp,
    bool varlen_uniform_chunks) {
    FastCpTopology t{};
    if (auto_cp == 0) return t;
    int raw_seqs = 0;
    int seq_tokens = 0;
    if (is_varlen == 0) {
        if (batch_size <= 0 || num_sequences != batch_size ||
            num_tokens < 64 || (num_tokens & 31) != 0) {
            return t;
        }
        const int c_per_seq = num_tokens >> 5;
        if (static_cast<std::int64_t>(batch_size) * c_per_seq != total_chunks) return t;
        raw_seqs = batch_size;
        seq_tokens = num_tokens;
    } else {
        if (batch_size != 1 || num_sequences <= 0 ||
            num_tokens < 64 || (num_tokens & 31) != 0 ||
            (num_tokens >> 5) != total_chunks) {
            return t;
        }
        if (num_sequences == 1) {
            raw_seqs = 1;
            seq_tokens = num_tokens;
        } else {
            if (!varlen_uniform_chunks || (total_chunks % num_sequences) != 0) return t;
            const int c_seq = total_chunks / num_sequences;
            if (c_seq < 2) return t;
            raw_seqs = num_sequences;
            seq_tokens = c_seq << 5;
        }
    }
    const int c_per_seq = seq_tokens >> 5;
    const int k = choose_fast_cp_split_gfx938(raw_seqs, c_per_seq, num_value_heads, persistent_blocks);
    if (k < 2) return t;

    t.enabled = true;
    t.raw_seqs = raw_seqs;
    t.total_tokens = raw_seqs * seq_tokens;
    t.total_chunks = total_chunks;
    t.num_segments = raw_seqs * k;
    t.seg_cu.push_back(0);
    t.seg_offsets.push_back(0);
    t.raw_cu.push_back(0);
    t.raw_offsets.push_back(0);
    t.raw_to_seg64.push_back(0);

    const int q = c_per_seq / k;
    const int r = c_per_seq % k;
    for (int s = 0; s < raw_seqs; ++s) {
        t.raw_cu.push_back(t.raw_cu.back() + seq_tokens);
        t.raw_offsets.push_back(t.raw_offsets.back() + c_per_seq);
        for (int j = 0; j < k; ++j) {
            const int sc = q + ((j < r) ? 1 : 0);
            t.seg_offsets.push_back(t.seg_offsets.back() + sc);
            t.seg_cu.push_back(t.seg_cu.back() + static_cast<std::int64_t>(sc) * 32LL);
            t.seg_to_raw64.push_back(s);
        }
        t.raw_to_seg64.push_back(static_cast<std::int64_t>(s + 1) * k);
    }
    t.packed_words.reserve(
        t.seg_cu.size() + t.seg_offsets.size() +
        t.seg_to_raw64.size() + t.raw_to_seg64.size() +
        t.raw_cu.size() + t.raw_offsets.size());
    t.off_seg_cu = t.packed_words.size();
    t.packed_words.insert(t.packed_words.end(), t.seg_cu.begin(), t.seg_cu.end());
    t.off_seg_co = t.packed_words.size();
    t.packed_words.insert(t.packed_words.end(), t.seg_offsets.begin(), t.seg_offsets.end());
    t.off_seg_to_raw = t.packed_words.size();
    t.packed_words.insert(t.packed_words.end(), t.seg_to_raw64.begin(), t.seg_to_raw64.end());
    t.off_raw_to_seg = t.packed_words.size();
    t.packed_words.insert(t.packed_words.end(), t.raw_to_seg64.begin(), t.raw_to_seg64.end());
    t.off_raw_cu = t.packed_words.size();
    t.packed_words.insert(t.packed_words.end(), t.raw_cu.begin(), t.raw_cu.end());
    t.off_raw_co = t.packed_words.size();
    t.packed_words.insert(t.packed_words.end(), t.raw_offsets.begin(), t.raw_offsets.end());
    return t;
}

// Persistent device-side Auto-CP metadata cache: eliminates per-call H2D hipMemcpyAsync
// (which triggers ~150-350 us Compute->SDMA->Compute cross-engine barriers on ROCm/HCU).
// Read-only immutable entries; bypasses caching during HIP Graph Capture and falls back to
// workspace `cp_meta_ws` + pinned ring upload.
struct CachedCpMetaEntry {
    int device = -1;
    std::uint64_t hash = 0u;
    std::vector<std::int64_t> host_words;
    std::int64_t* dev_ptr = nullptr;
};

constexpr std::size_t kMaxCpMetaEntries = 64u;
std::mutex g_cp_meta_mu;
CachedCpMetaEntry g_cp_meta_table[kMaxCpMetaEntries]{};
std::size_t g_cp_meta_count = 0u;
std::atomic<std::uint64_t> g_cp_meta_gen{1u};

std::int64_t* acquire_cached_cp_meta(
    int dev,
    const std::int64_t* words,
    std::size_t num_words,
    hipStream_t stream) {
    if (!words || num_words == 0u || num_words > 4096u) return nullptr;
    if (dev < 0) {
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) return nullptr;
    }
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0u; i < num_words; ++i) {
        h ^= static_cast<std::uint64_t>(words[i]);
        h *= 1099511628211ULL;
    }
    const std::size_t bytes = num_words * sizeof(std::int64_t);

    std::lock_guard<std::mutex> lock(g_cp_meta_mu);
    for (std::size_t i = 0u; i < g_cp_meta_count; ++i) {
        if (g_cp_meta_table[i].device == dev &&
            g_cp_meta_table[i].hash == h &&
            g_cp_meta_table[i].host_words.size() == num_words &&
            std::memcmp(g_cp_meta_table[i].host_words.data(), words, bytes) == 0) {
            return g_cp_meta_table[i].dev_ptr;
        }
    }
    if (g_cp_meta_count >= kMaxCpMetaEntries) return nullptr;
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap_status) == hipSuccess &&
        cap_status == hipStreamCaptureStatusActive) {
        return nullptr;
    }
    void* dev_raw = nullptr;
    if (hipMalloc(&dev_raw, bytes) != hipSuccess || dev_raw == nullptr) {
        return nullptr;
    }
    if (hipMemcpy(dev_raw, words, bytes, hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipFree(dev_raw);
        return nullptr;
    }
    auto* dev_i64 = static_cast<std::int64_t*>(dev_raw);
    auto& slot = g_cp_meta_table[g_cp_meta_count++];
    slot.device = dev;
    slot.hash = h;
    slot.host_words.assign(words, words + num_words);
    slot.dev_ptr = dev_i64;
    g_hip_cache_touched.store(true, std::memory_order_release);
    return dev_i64;
}

void release_cached_cp_meta() {
    std::lock_guard<std::mutex> lock(g_cp_meta_mu);
    for (std::size_t i = 0u; i < g_cp_meta_count; ++i) {
        if (g_cp_meta_table[i].dev_ptr != nullptr) {
            (void)hipFree(g_cp_meta_table[i].dev_ptr);
            g_cp_meta_table[i].dev_ptr = nullptr;
        }
        g_cp_meta_table[i].host_words.clear();
        g_cp_meta_table[i].device = -1;
        g_cp_meta_table[i].hash = 0u;
    }
    g_cp_meta_count = 0u;
    g_cp_meta_gen.fetch_add(1u, std::memory_order_release);
}

// ============================================================================
// Forward Workspace Layout, Paged State Resolution, Validation & Launch
// ============================================================================
struct FwdPagedStateConfig {
    const void* state_indices_ptr = nullptr;
    int state_indices_is_i32 = 0;
    int paged_state_flags = 0;
    std::int64_t state_slot_stride_elems = 0;
    std::int64_t num_state_slots = 0;
};

struct ResolvedFwdPagedState {
    bool paged_init = false;
    bool paged_ht = false;
    bool init_bf16 = false;
    bool ht_bf16 = false;
    int state_flags = 0;
    std::int64_t eff_slot_stride = 0;
    std::int64_t slot_limit = 0;
    std::size_t init_bytes = 0;
    std::size_t ht_bytes = 0;
};

struct ApiFwdWorkspaceLayout {
    bool use_external_cp_h0 = false;
    FastCpTopology cp{};
    std::size_t qk_bytes = 0;
    std::size_t vo_bytes = 0;
    std::size_t gb_bytes = 0;
    std::size_t a_bytes = 0;
    std::size_t h_bytes = 0;
    std::size_t state_bytes = 0;
    std::size_t cu_bytes = 0;
    std::size_t ext_cp_h0_req_bytes = 0;
    std::size_t cp_seed_bytes = 0;
    std::size_t cp_meta_bytes = 0;
    std::size_t varlen_co_bytes = 0;
    std::size_t lpt_order_bytes = 0;
    std::size_t temp_a_bytes = 0;
    std::size_t temp_g_bytes = 0;
    std::size_t l2_q_norm_bytes = 0;
    std::size_t l2_k_norm_bytes = 0;
    std::size_t prefill_extra_bytes = 0;
    std::size_t total_bytes = 0;
};

FwdProblem to_fwd_problem(
    const FlashQlaFwdParams& p,
    int use_qk_l2norm,
    float l2norm_eps,
    bool default_zero_scale) {
    FwdProblem out{};
    out.batch_size = p.batch_size;
    out.num_tokens = p.num_tokens;
    out.num_sequences = p.num_sequences;
    out.num_query_heads = p.num_query_heads;
    out.num_value_heads = p.num_value_heads;
    out.total_chunks = p.total_chunks;
    out.is_varlen = p.is_varlen;
    out.state_v_first = p.state_v_first;
    out.persistent_blocks = p.persistent_blocks;
    out.auto_cp = p.auto_cp;
    out.num_xcds = p.num_xcds;
    out.use_qk_l2norm = use_qk_l2norm;
    out.scale = resolve_api_scale(p.scale, default_zero_scale);
    out.l2norm_eps = l2norm_eps;
    return out;
}

bool compute_api_fwd_layout(
    const FlashQlaFwdParams& params,
    int use_qk_l2norm,
    const float* external_cp_h0,
    std::size_t external_cp_h0_bytes,
    ApiFwdWorkspaceLayout* out,
    bool default_zero_scale = false,
    bool varlen_uniform_chunks = false) {
    if (!out || params.persistent_blocks < 0 ||
        (params.auto_cp != 0 && params.auto_cp != 1) ||
        params.num_xcds < 0 ||
        (use_qk_l2norm != 0 && use_qk_l2norm != 1)) {
        return false;
    }
    *out = {};
    if (params.batch_size <= 0 || params.num_tokens <= 0 || params.num_sequences <= 0 ||
        params.num_query_heads <= 0 || params.num_value_heads <= 0 ||
        (params.num_value_heads % params.num_query_heads) != 0 || params.total_chunks <= 0 ||
        (params.is_varlen != 0 && params.is_varlen != 1) ||
        (params.state_v_first != 0 && params.state_v_first != 1) ||
        !std::isfinite(params.scale)) {
        return false;
    }
    if (params.is_varlen == 0) {
        const std::int64_t chunks_per_seq = (static_cast<std::int64_t>(params.num_tokens) + 31LL) >> 5;
        if (params.num_sequences != params.batch_size ||
            static_cast<std::int64_t>(params.total_chunks) !=
                static_cast<std::int64_t>(params.batch_size) * chunks_per_seq) {
            return false;
        }
    } else if (params.batch_size != 1 ||
               !is_valid_varlen_host_bounds(
                   params.num_sequences, params.num_tokens, params.total_chunks)) {
        return false;
    }
    if ((params.a_ptr == nullptr) != (params.g_ptr == nullptr)) {
        return false;
    }

    const std::size_t data_batches = params.is_varlen != 0 ? 1u : static_cast<std::size_t>(params.batch_size);
    const std::size_t tokens = static_cast<std::size_t>(params.num_tokens);
    const std::size_t seqs = static_cast<std::size_t>(params.num_sequences);
    const std::size_t chunks = static_cast<std::size_t>(params.total_chunks);
    const std::size_t nqh = static_cast<std::size_t>(params.num_query_heads);
    const std::size_t nvh = static_cast<std::size_t>(params.num_value_heads);

    if (!checked_mul_bytes({data_batches, tokens, nqh, 128u}, 2u, &out->qk_bytes) ||
        !checked_mul_bytes({data_batches, tokens, nvh, 128u}, 2u, &out->vo_bytes) ||
        !checked_mul_bytes({data_batches, tokens, nvh}, sizeof(float), &out->gb_bytes) ||
        !checked_mul_bytes({data_batches, tokens, nvh, 32u}, 2u, &out->a_bytes) ||
        !checked_mul_bytes({chunks, nvh, 16384u}, 2u, &out->h_bytes) ||
        !checked_mul_bytes({seqs, nvh, 16384u}, sizeof(float), &out->state_bytes) ||
        !checked_mul_bytes({seqs + 1u}, sizeof(std::int64_t), &out->cu_bytes)) {
        return false;
    }

    if (external_cp_h0 != nullptr && !ptr_aligned16(external_cp_h0)) {
        return false;
    }

    if (params.auto_cp != 0 && params.persistent_blocks > 0) {
        out->cp = build_fast_cp_topology(
            params.batch_size, params.num_tokens, params.num_sequences, params.total_chunks,
            params.is_varlen, params.num_value_heads, params.persistent_blocks, params.auto_cp,
            varlen_uniform_chunks);
        if (out->cp.enabled) {
            const std::size_t meta_words =
                out->cp.seg_cu.size() + out->cp.seg_offsets.size() +
                out->cp.seg_to_raw64.size() + out->cp.raw_to_seg64.size() +
                out->cp.raw_cu.size() + out->cp.raw_offsets.size();
            if (!checked_mul_bytes({meta_words}, sizeof(std::int64_t), &out->cp_meta_bytes)) {
                return false;
            }
            std::size_t seg_state_bytes = 0u;
            if (!checked_mul_bytes({static_cast<std::size_t>(out->cp.num_segments), nvh, 16384u},
                                   sizeof(float), &seg_state_bytes)) {
                return false;
            }
            if (external_cp_h0 != nullptr &&
                can_share_cp_h0_cache(params.num_query_heads, params.num_value_heads, params.total_chunks)) {
                std::size_t req_cp_aligned = 0u;
                if (!checked_align256(seg_state_bytes, &req_cp_aligned) ||
                    external_cp_h0_bytes < req_cp_aligned) {
                    return false;
                }
                out->use_external_cp_h0 = true;
                out->ext_cp_h0_req_bytes = req_cp_aligned;
            } else {
                out->cp_seed_bytes = seg_state_bytes;
            }
        }
    }

    if (params.is_varlen != 0 && params.chunk_offsets_ptr == nullptr) {
        out->varlen_co_bytes = out->cu_bytes;
    }
    if (params.is_varlen != 0 && params.num_sequences >= 2 &&
        params.num_sequences <= kMaxLptVarlenDocs && !out->cp.enabled) {
        out->lpt_order_bytes = static_cast<std::size_t>(params.num_sequences) * sizeof(std::int32_t);
    }
    if (params.a_ptr == nullptr && params.g_ptr == nullptr) {
        out->temp_a_bytes = out->a_bytes;
        out->temp_g_bytes = out->gb_bytes;
    }
    if (use_qk_l2norm != 0) {
        out->l2_q_norm_bytes = out->qk_bytes;
        out->l2_k_norm_bytes = out->qk_bytes;
    }

    const FwdProblem prob = to_fwd_problem(params, use_qk_l2norm, 1.0e-6F, default_zero_scale);
    out->prefill_extra_bytes = prefill::query_prefill_extra_workspace_bytes(prob);

    const std::size_t parts[] = {
        out->cp_seed_bytes,
        out->cp_meta_bytes,
        out->varlen_co_bytes,
        out->lpt_order_bytes,
        out->temp_a_bytes,
        out->temp_g_bytes,
        out->l2_q_norm_bytes,
        out->l2_k_norm_bytes,
        out->prefill_extra_bytes,
    };
    std::size_t total = 0u;
    for (const std::size_t part : parts) {
        std::size_t aligned = 0u;
        if (!checked_align256(part, &aligned) || !checked_add_sz(total, aligned, &total)) {
            return false;
        }
    }
    out->total_bytes = total;
    return true;
}

bool resolve_fwd_paged_state(
    const FlashQlaFwdParams& p,
    const ApiFwdWorkspaceLayout& layout,
    const FwdPagedStateConfig* cfg,
    ResolvedFwdPagedState* out) {
    if (!out) return false;
    *out = {};
    out->init_bytes = layout.state_bytes;
    out->ht_bytes = layout.state_bytes;
    if (!cfg) return true;
    const int valid_flag_mask =
        FLASH_QLA_FWD_STATE_FLAG_PAGED_INIT |
        FLASH_QLA_FWD_STATE_FLAG_PAGED_HT |
        FLASH_QLA_FWD_STATE_FLAG_INIT_BF16 |
        FLASH_QLA_FWD_STATE_FLAG_HT_BF16 |
        FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS;
    if ((cfg->state_indices_is_i32 != 0 && cfg->state_indices_is_i32 != 1) ||
        (cfg->paged_state_flags & ~valid_flag_mask) != 0 ||
        cfg->num_state_slots < 0) {
        return false;
    }
    const int addr_flags = cfg->paged_state_flags &
        (FLASH_QLA_FWD_STATE_FLAG_PAGED_INIT | FLASH_QLA_FWD_STATE_FLAG_PAGED_HT);
    const bool init_bf16 = (cfg->paged_state_flags & FLASH_QLA_FWD_STATE_FLAG_INIT_BF16) != 0;
    const bool ht_bf16 = (cfg->paged_state_flags & FLASH_QLA_FWD_STATE_FLAG_HT_BF16) != 0;
    const bool varlen_uniform =
        (cfg->paged_state_flags & FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS) != 0;
    if (p.initial_state_ptr != nullptr && p.ht_ptr != nullptr &&
        p.initial_state_ptr == p.ht_ptr && init_bf16 != ht_bf16) {
        return false;
    }
    const std::int64_t min_stride = static_cast<std::int64_t>(p.num_value_heads) * 16384LL;
    if (cfg->state_slot_stride_elems != 0 &&
        (cfg->state_slot_stride_elems < min_stride || (cfg->state_slot_stride_elems & 1LL) != 0)) {
        return false;
    }
    if (cfg->state_indices_ptr != nullptr) {
        const std::uintptr_t idx_mask = (cfg->state_indices_is_i32 != 0) ? 3u : 7u;
        if ((reinterpret_cast<std::uintptr_t>(cfg->state_indices_ptr) & idx_mask) != 0u) {
            return false;
        }
    }
    const bool auto_paged = (cfg->state_indices_ptr != nullptr) ||
                            (cfg->state_slot_stride_elems > 0) ||
                            (cfg->num_state_slots > 0);
    const bool paged_init = (p.initial_state_ptr != nullptr) &&
        ((addr_flags == 0) ? auto_paged : ((addr_flags & FLASH_QLA_FWD_STATE_FLAG_PAGED_INIT) != 0));
    const bool paged_ht = (p.ht_ptr != nullptr) &&
        ((addr_flags == 0) ? auto_paged : ((addr_flags & FLASH_QLA_FWD_STATE_FLAG_PAGED_HT) != 0));
    if (paged_init && (reinterpret_cast<std::uintptr_t>(p.initial_state_ptr) & (init_bf16 ? 3u : 7u)) != 0u) {
        return false;
    }
    if (paged_ht && (reinterpret_cast<std::uintptr_t>(p.ht_ptr) & (ht_bf16 ? 3u : 7u)) != 0u) {
        return false;
    }
    const std::int64_t eff_stride =
        (cfg->state_slot_stride_elems > 0) ? cfg->state_slot_stride_elems : min_stride;
    const std::int64_t eff_slots =
        (cfg->num_state_slots > 0) ? cfg->num_state_slots : static_cast<std::int64_t>(p.num_sequences);
    const std::size_t init_elem_bytes = init_bf16 ? 2u : sizeof(float);
    const std::size_t ht_elem_bytes = ht_bf16 ? 2u : sizeof(float);
    if (init_bf16 && !paged_init) out->init_bytes = layout.state_bytes / 2u;
    if (ht_bf16 && !paged_ht) out->ht_bytes = layout.state_bytes / 2u;
    if (paged_init) {
        std::size_t init_pool_bytes = 0u;
        if (!checked_mul_bytes({static_cast<std::size_t>(eff_slots), static_cast<std::size_t>(eff_stride)},
                               init_elem_bytes, &init_pool_bytes)) {
            return false;
        }
        out->init_bytes = init_pool_bytes;
    }
    if (paged_ht) {
        std::size_t ht_pool_bytes = 0u;
        if (!checked_mul_bytes({static_cast<std::size_t>(eff_slots), static_cast<std::size_t>(eff_stride)},
                               ht_elem_bytes, &ht_pool_bytes)) {
            return false;
        }
        out->ht_bytes = ht_pool_bytes;
    }
    out->paged_init = paged_init;
    out->paged_ht = paged_ht;
    out->init_bf16 = init_bf16;
    out->ht_bf16 = ht_bf16;
    out->eff_slot_stride = (paged_init || paged_ht) ? eff_stride : 0;
    out->slot_limit = (paged_init || paged_ht)
        ? ((cfg->num_state_slots > 0) ? cfg->num_state_slots : std::numeric_limits<std::int64_t>::max())
        : 0;
    out->state_flags =
        (cfg->state_indices_is_i32 != 0 ? kFwdStateFlagIdxI32 : 0) |
        (paged_init ? kFwdStateFlagPagedInit : 0) |
        (paged_ht ? kFwdStateFlagPagedHt : 0) |
        (init_bf16 ? kFwdStateFlagInitBf16 : 0) |
        (ht_bf16 ? kFwdStateFlagHtBf16 : 0) |
        (varlen_uniform ? kFwdStateFlagVarlenUniformChunks : 0);
    return true;
}

int validate_fwd_common(
    const FlashQlaFwdParams* params,
    int use_qk_l2norm,
    float l2norm_eps,
    const float* cp_h0_ptr,
    std::size_t cp_h0_bytes,
    ApiFwdWorkspaceLayout* layout_out,
    bool default_zero_scale = false,
    const FwdPagedStateConfig* paged_cfg = nullptr,
    ResolvedFwdPagedState* resolved_paged_out = nullptr,
    const ApiFwdWorkspaceLayout* precomputed_layout = nullptr) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    if ((use_qk_l2norm != 0 && use_qk_l2norm != 1) ||
        !std::isfinite(l2norm_eps) || l2norm_eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (!params->q_ptr || !params->k_ptr || !params->v_ptr ||
        !params->raw_g_ptr || !params->beta_ptr || !params->o_ptr) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if ((params->a_ptr == nullptr) != (params->g_ptr == nullptr)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (params->is_varlen != 0 && !params->cu_seqlens_ptr) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (use_qk_l2norm != 0 &&
        (((reinterpret_cast<std::uintptr_t>(params->q_ptr) |
           reinterpret_cast<std::uintptr_t>(params->k_ptr)) & 3u) != 0u)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    ApiFwdWorkspaceLayout layout_storage{};
    const ApiFwdWorkspaceLayout* layout_ptr = precomputed_layout;
    if (layout_ptr == nullptr) {
        const bool varlen_uniform_chunks =
            (paged_cfg != nullptr) &&
            ((paged_cfg->paged_state_flags & FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS) != 0);
        if (!compute_api_fwd_layout(
                *params, use_qk_l2norm, cp_h0_ptr, cp_h0_bytes, &layout_storage,
                default_zero_scale, varlen_uniform_chunks)) {
            return FLASH_QLA_STATUS_INVALID_VALUE;
        }
        layout_ptr = &layout_storage;
    }
    const ApiFwdWorkspaceLayout& layout = *layout_ptr;
    if (layout.total_bytes > 0u &&
        (!params->workspace_ptr || params->workspace_bytes < layout.total_bytes ||
         (reinterpret_cast<std::uintptr_t>(params->workspace_ptr) & 255u) != 0u)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    ResolvedFwdPagedState paged_state{};
    if (!resolve_fwd_paged_state(*params, layout, paged_cfg, &paged_state)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (((reinterpret_cast<std::uintptr_t>(params->initial_state_ptr) |
          reinterpret_cast<std::uintptr_t>(params->ht_ptr)) & 3u) != 0u) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (params->initial_state_ptr != nullptr && params->ht_ptr != nullptr &&
        params->initial_state_ptr != params->ht_ptr &&
        ranges_overlap(params->initial_state_ptr, paged_state.init_bytes,
                       params->ht_ptr, paged_state.ht_bytes)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (layout_out && precomputed_layout == nullptr) *layout_out = layout;
    if (resolved_paged_out) *resolved_paged_out = paged_state;
    return FLASH_QLA_STATUS_SUCCESS;
}

int launch_fwd_common(
    const FlashQlaFwdParams* params,
    int use_qk_l2norm,
    float l2norm_eps,
    float* cp_h0_ptr,
    std::size_t cp_h0_bytes,
    hipStream_t stream,
    bool default_zero_scale = false,
    const FwdPagedStateConfig* paged_cfg = nullptr,
    const ApiFwdWorkspaceLayout* precomputed_layout = nullptr,
    int q_row_stride_elems = 0,
    int k_row_stride_elems = 0,
    int v_row_stride_elems = 0,
    const std::int64_t* precomputed_cp_meta_dev = nullptr,
    int cur_dev_hint = -1) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    ApiFwdWorkspaceLayout layout_storage{};
    ResolvedFwdPagedState paged_state{};
    const int v = validate_fwd_common(
        params, use_qk_l2norm, l2norm_eps, cp_h0_ptr, cp_h0_bytes,
        precomputed_layout ? nullptr : &layout_storage,
        default_zero_scale, paged_cfg, &paged_state, precomputed_layout);
    if (v != FLASH_QLA_STATUS_SUCCESS) return v;
    const ApiFwdWorkspaceLayout& layout = precomputed_layout ? *precomputed_layout : layout_storage;

    unsigned char* ws_cur = static_cast<unsigned char*>(params->workspace_ptr);
    auto take = [&ws_cur](std::size_t n) -> unsigned char* {
        if (n == 0u) return nullptr;
        unsigned char* ptr = ws_cur;
        ws_cur += align256(n);
        return ptr;
    };
    float* cp_seed_ws = reinterpret_cast<float*>(take(layout.cp_seed_bytes));
    std::int64_t* cp_meta_ws = reinterpret_cast<std::int64_t*>(take(layout.cp_meta_bytes));
    std::int64_t* varlen_co_ws = reinterpret_cast<std::int64_t*>(take(layout.varlen_co_bytes));
    std::int32_t* lpt_order_ws = reinterpret_cast<std::int32_t*>(take(layout.lpt_order_bytes));
    void* temp_a_ws = take(layout.temp_a_bytes);
    float* temp_g_ws = reinterpret_cast<float*>(take(layout.temp_g_bytes));
    void* q_norm_ws = take(layout.l2_q_norm_bytes);
    void* k_norm_ws = take(layout.l2_k_norm_bytes);
    void* prefill_extra_ws = take(layout.prefill_extra_bytes);

    FwdProblem p = to_fwd_problem(*params, use_qk_l2norm, l2norm_eps, default_zero_scale);
    p.num_xcds = resolve_device_num_xcds(p.num_xcds);

    const int min_qk_stride = p.num_query_heads * 128;
    const int min_v_stride = p.num_value_heads * 128;
    const int raw_q_stride = (q_row_stride_elems == 0 || q_row_stride_elems == min_qk_stride) ? 0 : q_row_stride_elems;
    const int raw_k_stride = (k_row_stride_elems == 0 || k_row_stride_elems == min_qk_stride) ? 0 : k_row_stride_elems;
    const int raw_v_stride = (v_row_stride_elems == 0 || v_row_stride_elems == min_v_stride) ? 0 : v_row_stride_elems;
    if ((raw_q_stride != 0 && (raw_q_stride < min_qk_stride || (raw_q_stride & 7) != 0 || !ptr_aligned16(params->q_ptr))) ||
        (raw_k_stride != 0 && (raw_k_stride < min_qk_stride || (raw_k_stride & 7) != 0 || !ptr_aligned16(params->k_ptr))) ||
        (raw_v_stride != 0 && (raw_v_stride < min_v_stride || (raw_v_stride & 7) != 0 || !ptr_aligned16(params->v_ptr)))) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    p.q_row_stride_elems = raw_q_stride;
    p.k_row_stride_elems = raw_k_stride;
    p.v_row_stride_elems = raw_v_stride;
    const bool fuse_qk_l2norm =
        (use_qk_l2norm != 0) &&
        prefill::supports_fused_qk_l2norm(p, params->q_ptr, params->k_ptr);
    if (use_qk_l2norm != 0 && !fuse_qk_l2norm) {
        p.q_row_stride_elems = 0;
        p.k_row_stride_elems = 0;
        p.use_qk_l2norm = 0;  // Standalone pass handles L2Norm; prevent double-norm in prefill.
    }

    // Derive varlen chunk_offsets on device if caller left chunk_offsets_ptr == nullptr.
    const std::int64_t* eff_chunk_offsets = params->chunk_offsets_ptr;
    if (params->is_varlen != 0 && eff_chunk_offsets == nullptr) {
        hipLaunchKernelGGL(
            build_varlen_chunk_offsets_kernel,
            dim3(1u), dim3(64u), 0, stream,
            params->cu_seqlens_ptr, params->num_sequences, params->total_chunks, varlen_co_ws);
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
        eff_chunk_offsets = varlen_co_ws;
    }

    // Build LPT (longest-document-first) schedule table on device for packed varlen N >= 2.
    if (lpt_order_ws != nullptr && params->is_varlen != 0 && params->num_sequences >= 2) {
        if (launch_build_varlen_lpt_order(
                params->cu_seqlens_ptr, params->num_sequences, lpt_order_ws, stream) != hipSuccess) {
            return FLASH_QLA_STATUS_HIP_ERROR;
        }
    }

    const bool varlen_uniform_chunks =
        (paged_cfg != nullptr) &&
        ((paged_cfg->paged_state_flags & FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS) != 0);
    if (params->is_varlen != 0 && !varlen_uniform_chunks) {
        hipLaunchKernelGGL(
            zero_varlen_padded_rows_kernel,
            dim3(4u), dim3(256u), 0, stream,
            params->cu_seqlens_ptr, params->num_sequences, params->num_tokens,
            params->num_value_heads,
            static_cast<std::uint16_t*>(params->o_ptr),
            static_cast<std::uint16_t*>(params->a_ptr),
            params->g_ptr);
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
    }

    // Apply standalone Q/K L2Norm into workspace scratch only when fused L2Norm is ineligible.
    if (use_qk_l2norm != 0 && !fuse_qk_l2norm) {
        const std::int64_t num_rows =
            static_cast<std::int64_t>(params->is_varlen ? 1 : params->batch_size) *
            static_cast<std::int64_t>(params->num_tokens);
        const int l2_st = decode::launch_qk_l2norm_fwd(
            params->q_ptr, params->k_ptr, q_norm_ws, k_norm_ws,
            nullptr, nullptr, num_rows, params->num_query_heads,
            static_cast<std::int64_t>(raw_q_stride),
            static_cast<std::int64_t>(raw_k_stride),
            l2norm_eps, stream);
        if (l2_st != FLASH_QLA_STATUS_SUCCESS) return l2_st;
    }

    // Bind Auto-CP metadata on device (zero H2D/SDMA barrier when cached; HIP-graph-safe fallback).
    FwdAutoCpDevice cp_dev{};
    if (layout.cp.enabled && !layout.cp.packed_words.empty()) {
        const auto& cp = layout.cp;
        const std::int64_t* meta_dev = precomputed_cp_meta_dev;
        if (meta_dev == nullptr) {
            meta_dev = acquire_cached_cp_meta(
                cur_dev_hint, cp.packed_words.data(), cp.packed_words.size(), stream);
        }
        if (meta_dev == nullptr) {
            if (cp_meta_ws == nullptr) return FLASH_QLA_STATUS_INVALID_VALUE;
            const int k_split = cp.num_segments / cp.raw_seqs;
            const int c_per_seq = cp.total_chunks / cp.raw_seqs;
            hipLaunchKernelGGL(
                build_fast_cp_meta_kernel,
                dim3(1u), dim3(64u), 0, stream,
                cp_meta_ws, cp.raw_seqs, c_per_seq, k_split,
                static_cast<int>(cp.off_seg_cu),
                static_cast<int>(cp.off_seg_co),
                static_cast<int>(cp.off_seg_to_raw),
                static_cast<int>(cp.off_raw_to_seg),
                static_cast<int>(cp.off_raw_cu),
                static_cast<int>(cp.off_raw_co));
            if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
            meta_dev = cp_meta_ws;
        }
        cp_dev.enabled = 1;
        cp_dev.num_segments = cp.num_segments;
        cp_dev.seg_cu_seqlens = meta_dev + cp.off_seg_cu;
        cp_dev.seg_chunk_offsets = meta_dev + cp.off_seg_co;
        cp_dev.seg_to_raw = meta_dev + cp.off_seg_to_raw;
        cp_dev.raw_to_seg = meta_dev + cp.off_raw_to_seg;
        cp_dev.raw_cu_seqlens = meta_dev + cp.off_raw_cu;
        cp_dev.raw_chunk_offsets = meta_dev + cp.off_raw_co;
        cp_dev.segment_h0 = layout.use_external_cp_h0 ? cp_h0_ptr : cp_seed_ws;
    }

    const FwdInputs in{
        (use_qk_l2norm != 0 && !fuse_qk_l2norm) ? q_norm_ws : params->q_ptr,
        (use_qk_l2norm != 0 && !fuse_qk_l2norm) ? k_norm_ws : params->k_ptr,
        params->v_ptr,
        params->raw_g_ptr,
        params->beta_ptr,
        params->initial_state_ptr,
        params->cu_seqlens_ptr,
        eff_chunk_offsets,
        lpt_order_ws,
    };
    const FwdOutputs out{
        (params->a_ptr != nullptr) ? params->a_ptr : temp_a_ws,
        (params->g_ptr != nullptr) ? params->g_ptr : temp_g_ws,
        params->o_ptr,
        params->h_ptr,
        params->ht_ptr,
        cp_h0_ptr,
        (params->a_ptr != nullptr && params->g_ptr != nullptr) ? 1 : 0,
    };
    const FwdPagedState paged{
        (paged_state.paged_init || paged_state.paged_ht) && paged_cfg ? paged_cfg->state_indices_ptr : nullptr,
        paged_state.eff_slot_stride,
        paged_state.slot_limit,
        paged_state.state_flags,
    };
    const FwdWorkspaceSlices ws{
        temp_a_ws,
        temp_g_ws,
        q_norm_ws,
        k_norm_ws,
        prefill_extra_ws,
        layout.prefill_extra_bytes,
        lpt_order_ws,
    };

    return prefill::launch_fwd_prefill(p, in, out, paged, ws, cp_dev, stream);
}

// ============================================================================
// Auto-workspace TLS cache for `flash_qla_fwd_paged_auto(_strided)`
// ============================================================================
struct FwdAutoWorkspaceEntry {
    void* ptr = nullptr;
    std::size_t cap = 0u;
};

std::mutex g_fwd_auto_ws_mu;
FwdAutoWorkspaceEntry g_fwd_auto_ws[64]{};
std::atomic<std::uint64_t> g_fwd_auto_ws_gen{1u};

int acquire_fwd_auto_workspace(std::size_t needed, hipStream_t stream, void** out_ptr, std::size_t* out_cap) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        return FLASH_QLA_STATUS_HIP_ERROR;
    }
    std::lock_guard<std::mutex> lk(g_fwd_auto_ws_mu);
    auto& e = g_fwd_auto_ws[dev];
    if (e.ptr != nullptr && e.cap >= needed) {
        *out_ptr = e.ptr;
        *out_cap = e.cap;
        return FLASH_QLA_STATUS_SUCCESS;
    }
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap_status) == hipSuccess &&
        cap_status != hipStreamCaptureStatusNone) {
        // Avoid illegal hipStreamSynchronize / hipFree / hipMalloc under HIP Graph
        // capture (ROCm 7 enforces strict capture rules); callers fall back cleanly.
        return FLASH_QLA_STATUS_UNSUPPORTED;
    }
    if (e.ptr != nullptr) {
        (void)hipStreamSynchronize(stream);
        (void)hipFree(e.ptr);
        e.ptr = nullptr;
        e.cap = 0u;
        g_fwd_auto_ws_gen.fetch_add(1u, std::memory_order_release);
    }
    const std::size_t alloc_bytes = align256(needed);
    void* p = nullptr;
    if (hipMalloc(&p, alloc_bytes) != hipSuccess || p == nullptr) {
        return FLASH_QLA_STATUS_HIP_ERROR;
    }
    e.ptr = p;
    e.cap = alloc_bytes;
    g_hip_cache_touched.store(true, std::memory_order_release);
    *out_ptr = p;
    *out_cap = alloc_bytes;
    return FLASH_QLA_STATUS_SUCCESS;
}

void release_fwd_auto_workspaces() {
    std::lock_guard<std::mutex> lk(g_fwd_auto_ws_mu);
    for (auto& e : g_fwd_auto_ws) {
        if (e.ptr != nullptr) {
            (void)hipFree(e.ptr);
            e.ptr = nullptr;
            e.cap = 0u;
        }
    }
    g_fwd_auto_ws_gen.fetch_add(1u, std::memory_order_release);
}

struct FwdAutoFastKey {
    int dev = -1;
    hipStream_t stream = nullptr;
    int batch_size = 0;
    int num_tokens = 0;
    int num_sequences = 0;
    int num_query_heads = 0;
    int num_value_heads = 0;
    int total_chunks = 0;
    int is_varlen = 0;
    int state_v_first = 0;
    int persistent_blocks = 0;
    int auto_cp = 0;
    int num_xcds = 0;
    int use_qk_l2norm = 0;
    int paged_state_flags = 0;
    int has_init = 0;
    int has_a = 0;
    int has_g = 0;
    int has_co = 0;
    int has_cp_h0 = 0;
    std::size_t cp_h0_bytes = 0;
    int q_stride = 0;
    int k_stride = 0;
    int v_stride = 0;

    bool operator==(const FwdAutoFastKey& o) const {
        return dev == o.dev && stream == o.stream &&
               batch_size == o.batch_size && num_tokens == o.num_tokens &&
               num_sequences == o.num_sequences && num_query_heads == o.num_query_heads &&
               num_value_heads == o.num_value_heads && total_chunks == o.total_chunks &&
               is_varlen == o.is_varlen && state_v_first == o.state_v_first &&
               persistent_blocks == o.persistent_blocks && auto_cp == o.auto_cp &&
               num_xcds == o.num_xcds && use_qk_l2norm == o.use_qk_l2norm &&
               paged_state_flags == o.paged_state_flags && has_init == o.has_init &&
               has_a == o.has_a && has_g == o.has_g && has_co == o.has_co &&
               has_cp_h0 == o.has_cp_h0 && cp_h0_bytes == o.cp_h0_bytes &&
               q_stride == o.q_stride && k_stride == o.k_stride && v_stride == o.v_stride;
    }
};

struct FwdAutoTlsCache {
    bool valid = false;
    std::uint64_t ws_gen = 0u;
    std::uint64_t cp_meta_gen = 0u;
    FwdAutoFastKey key{};
    void* ws_ptr = nullptr;
    std::size_t ws_cap = 0u;
    const std::int64_t* cp_meta_dev = nullptr;
    ApiFwdWorkspaceLayout layout{};
};

thread_local FwdAutoTlsCache g_fwd_auto_tls_cache{};

// ============================================================================
// Super Decode validation (exact match to flash_qla_c_api.h contract)
// ============================================================================
int validate_super_decode(const FlashQlaSuperDecodeParams* params) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    if (params->batch_size < 0 || params->num_query_heads <= 0 || params->num_value_heads <= 0 ||
        (params->num_value_heads % params->num_query_heads) != 0) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (!std::isfinite(params->scale) || !std::isfinite(params->l2norm_eps) || params->l2norm_eps < 0.0F ||
        !std::isfinite(params->rms_eps) || params->rms_eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (params->batch_size == 0) return FLASH_QLA_STATUS_SUCCESS;
    if (!params->q_ptr || !params->k_ptr || !params->v_ptr ||
        !params->a_ptr || !params->b_ptr || !params->a_log_ptr || !params->dt_bias_ptr ||
        !params->ssm_state_ptr || !params->out_ptr) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const bool skip_conv = (params->flags & FLASH_QLA_SUPER_DECODE_FLAG_SKIP_CONV) != 0 ||
                           (params->conv_state_ptr == nullptr);
    if (!skip_conv) {
        if (!params->conv_weight_ptr) return FLASH_QLA_STATUS_INVALID_VALUE;
        if (params->conv_width < 2 || params->conv_width > 4) {
            return FLASH_QLA_STATUS_UNSUPPORTED;
        }
        if (params->conv_state_slot_stride_elems <= 0 ||
            params->conv_state_dim_stride_elems <= 0 ||
            params->conv_state_tok_stride_elems <= 0 ||
            params->conv_w_dim_stride_elems <= 0 ||
            params->conv_w_tok_stride_elems <= 0) {
            return FLASH_QLA_STATUS_INVALID_VALUE;
        }
    }
    const std::int64_t min_ssm_slot = static_cast<std::int64_t>(params->num_value_heads) * 16384LL;
    if (params->ssm_slot_stride_elems > 0 && params->ssm_slot_stride_elems < min_ssm_slot) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if ((reinterpret_cast<std::uintptr_t>(params->ssm_state_ptr) & 15u) != 0u) {
        return FLASH_QLA_STATUS_UNSUPPORTED;
    }
    if (params->ssm_slot_stride_elems > 0 && ((params->ssm_slot_stride_elems & 7LL) != 0LL)) {
        return FLASH_QLA_STATUS_UNSUPPORTED;
    }
    return FLASH_QLA_STATUS_SUCCESS;
}

}  // namespace

// ============================================================================
// Shared host utilities declared in include/gfx938/arch_dispatch.h
// ============================================================================
int resolve_device_cu_count() {
    static std::atomic<int> cached_cus[64]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        return 70;
    }
    const int cached = cached_cus[dev].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
    int cus = 0;
    if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && cus > 0) {
        cached_cus[dev].store(cus, std::memory_order_relaxed);
        return cus;
    }
    return 70;
}

int resolve_device_num_xcds(int requested_num_xcds) {
    // gfx938 / gfx936 are single-XCD (64-80 CUs) architectures.
    const int hw_cus = resolve_device_cu_count();
    if (hw_cus <= 96) {
        return (requested_num_xcds > 0 && requested_num_xcds <= 2) ? requested_num_xcds : 1;
    }
    if (requested_num_xcds > 0) return requested_num_xcds;
    return 1;
}

int choose_fast_cp_split_gfx938(
    int raw_seqs,
    int chunks_per_seq,
    int num_value_heads,
    int persistent_blocks) {
    const std::int64_t cus = (persistent_blocks > 0)
        ? static_cast<std::int64_t>(persistent_blocks)
        : static_cast<std::int64_t>(resolve_device_cu_count());
    if (raw_seqs <= 0 || chunks_per_seq < 16 || num_value_heads <= 0 || cus <= 0) return 1;

    const std::int64_t o_raw =
        static_cast<std::int64_t>(raw_seqs) * static_cast<std::int64_t>(num_value_heads);

    // Small synthetic CU counts (unit tests & HIP graph capture tests, e.g. pblocks=8/12):
    if (cus < 24) {
        const std::int64_t w_raw = (o_raw + cus - 1LL) / cus;
        const double base_cost = static_cast<double>(w_raw) * static_cast<double>(chunks_per_seq);
        const std::int64_t seed_slots = 4LL * cus;
        const std::int64_t cap_k = std::min<std::int64_t>(
            16LL, std::max<std::int64_t>(2LL, (8LL * cus) / std::max<std::int64_t>(o_raw, 1LL)));
        const int max_k = std::min(chunks_per_seq / 8, static_cast<int>(cap_k));
        if (max_k < 2) return 1;
        int best_k = 1;
        double best_cost = base_cost * 0.97;
        for (int k = 2; k <= max_k; ++k) {
            const std::int64_t o_seg = o_raw * static_cast<std::int64_t>(k);
            const std::int64_t w_seg = (o_seg + cus - 1LL) / cus;
            const int c_seg_max = (chunks_per_seq + k - 1) / k;
            const int c_warm = std::min(chunks_per_seq - (chunks_per_seq / k), 16);
            const std::int64_t active_segs =
                static_cast<std::int64_t>(raw_seqs) * static_cast<std::int64_t>(k - 1);
            const std::int64_t seed_wgs = 4LL * active_segs * static_cast<std::int64_t>(num_value_heads);
            const std::int64_t w_seed = (seed_wgs + seed_slots - 1LL) / seed_slots;
            const double cost = 0.20 * static_cast<double>(w_seed) * static_cast<double>(c_warm) +
                                static_cast<double>(w_seg) * static_cast<double>(c_seg_max) +
                                6.2 + 0.85 * static_cast<double>(w_seg);
            if (cost < best_cost) {
                best_cost = cost;
                best_k = k;
            }
        }
        return best_k;
    }

    // Real gfx936 (80 CU) / gfx938 (64 CU) silicon model calibrated on Round 5
    // 3-CTA/CU (24w/CU) H^T/dH^T-resident Stage 2 & BWD (`s2_slots = 3 * cus`)
    // paired with 2-CTA/CU `fwd_cp_seed` (`seed_slots = 2 * cus`, `LDS = 26,992 B`).
    // `min_seg_chunks = 25` unlocks k=5 on 1x4096 (80 CU: -9.5% FWD / -8.7% BWD)
    // while staying strictly above the <24-chunk slow-decay serial chaining cliff.
    // Empirically verified on both gfx936 (80 CU) and gfx938 (64 CU) across K=1..8.
    if (chunks_per_seq < 64) return 1;
    const std::int64_t s2_slots = 3LL * cus;
    const std::int64_t seed_slots = 2LL * cus;
    if (o_raw >= s2_slots && (o_raw % s2_slots) == 0LL) return 1;

    auto s2_rounds = [cus, s2_slots](std::int64_t ctas) -> double {
        const std::int64_t full = ctas / s2_slots;
        const std::int64_t rem = ctas % s2_slots;
        if (rem == 0LL) return static_cast<double>(full);
        if (rem <= cus) return static_cast<double>(full) + 0.52;
        if (rem <= 2LL * cus) return static_cast<double>(full) + 0.78;
        return static_cast<double>(full) + 1.0;
    };
    auto seed_rounds = [cus, seed_slots](std::int64_t ctas) -> double {
        const std::int64_t full = ctas / seed_slots;
        const std::int64_t rem = ctas % seed_slots;
        if (rem == 0LL) return static_cast<double>(full);
        if (rem <= cus) return static_cast<double>(full) + 0.68;
        return static_cast<double>(full) + 0.68 +
               0.32 * static_cast<double>(rem - cus) / static_cast<double>(cus);
    };

    const double base_rounds = (o_raw < 64LL)
        ? (s2_rounds(2LL * o_raw) * 0.95)
        : s2_rounds(o_raw);
    const double base_cost = base_rounds * static_cast<double>(chunks_per_seq);

    const std::int64_t cap_k = std::min<std::int64_t>(
        16LL, std::max<std::int64_t>(2LL, (4LL * s2_slots) / std::max<std::int64_t>(o_raw, 1LL)));
    const int max_k = std::min(chunks_per_seq / 25, static_cast<int>(cap_k));
    if (max_k < 2) return 1;

    int best_k = 1;
    double best_cost = base_cost * 0.97;
    for (int k = 2; k <= max_k; ++k) {
        const std::int64_t o_seg = o_raw * static_cast<std::int64_t>(k);
        const double r_s2 = s2_rounds(o_seg);
        const int c_seg_max = (chunks_per_seq + k - 1) / k;
        const int c_warm = std::min(chunks_per_seq - (chunks_per_seq / k), 24);
        const std::int64_t seed_ctas =
            static_cast<std::int64_t>(raw_seqs) * static_cast<std::int64_t>(k - 1) *
            static_cast<std::int64_t>(num_value_heads);
        const double r_seed = seed_rounds(seed_ctas);
        const double cost = 0.90 * r_seed * static_cast<double>(c_warm) +
                            r_s2 * static_cast<double>(c_seg_max) +
                            10.0 + 0.8 * r_s2;
        if (cost < best_cost) {
            best_cost = cost;
            best_k = k;
        }
    }
    return best_k;
}

hipError_t launch_build_varlen_lpt_order(
    const std::int64_t* cu_seqlens_dev,
    int num_sequences,
    std::int32_t* doc_order_out_dev,
    hipStream_t stream) {
    if (!cu_seqlens_dev || !doc_order_out_dev || num_sequences <= 0 ||
        num_sequences > kMaxLptVarlenDocs) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(
        build_varlen_lpt_order_kernel,
        dim3(1u), dim3(256u), 0, stream,
        cu_seqlens_dev, num_sequences, doc_order_out_dev);
    return hipGetLastError();
}

void mark_hip_cache_touched() {
    g_hip_cache_touched.store(true, std::memory_order_release);
}

hipError_t upload_transient_h2d(
    void* dst_dev,
    const void* src_host,
    std::size_t bytes,
    hipStream_t stream) {
    if (bytes == 0u) return hipSuccess;
    if (bytes <= kUploadRingSlotBytes) {
        unsigned char* buf = ensure_upload_ring();
        if (buf != nullptr) {
            const std::size_t slot =
                g_upload_ring_cursor.fetch_add(1u, std::memory_order_relaxed) & (kUploadRingSlots - 1u);
            unsigned char* pinned_slot = buf + slot * kUploadRingSlotBytes;
            std::memcpy(pinned_slot, src_host, bytes);
            return hipMemcpyAsync(dst_dev, pinned_slot, bytes, hipMemcpyHostToDevice, stream);
        }
    }
    return hipMemcpyAsync(dst_dev, src_host, bytes, hipMemcpyHostToDevice, stream);
}

}  // namespace flashqla::gfx938

// ============================================================================
// Pure-C ABI Exports (flash_qla_c_api.h — 100% ABI compatible)
// ============================================================================
extern "C" {

int flash_qla_prepare_varlen_chunk_offsets(
    const int64_t* host_cu_seqlens,
    int num_sequences,
    int num_tokens,
    int64_t* host_chunk_offsets_out,
    int* total_chunks_out) {
    return flashqla::gfx938::compute_varlen_chunk_offsets_host(
        host_cu_seqlens, num_sequences, num_tokens, host_chunk_offsets_out, total_chunks_out);
}

// --- Forward ---
void flash_qla_fwd_params_init(FlashQlaFwdParams* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->scale = 1.0F;
}

size_t flash_qla_fwd_workspace_bytes(const FlashQlaFwdParams* params) {
    if (!params) return 0u;
    flashqla::gfx938::ApiFwdWorkspaceLayout layout{};
    if (!flashqla::gfx938::compute_api_fwd_layout(*params, 0, nullptr, 0u, &layout, false)) {
        return 0u;
    }
    return layout.total_bytes;
}

int flash_qla_fwd_bind_workspace(FlashQlaFwdParams* params, void* workspace, size_t workspace_bytes) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    flashqla::gfx938::ApiFwdWorkspaceLayout layout{};
    if (!flashqla::gfx938::compute_api_fwd_layout(*params, 0, nullptr, 0u, &layout, false)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const size_t needed = layout.total_bytes;
    if (needed == 0u) {
        params->workspace_ptr = workspace;
        params->workspace_bytes = workspace_bytes;
        return FLASH_QLA_STATUS_SUCCESS;
    }
    if (!workspace || workspace_bytes < needed ||
        (reinterpret_cast<std::uintptr_t>(workspace) & 255u) != 0u) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    params->workspace_ptr = workspace;
    params->workspace_bytes = workspace_bytes;
    return FLASH_QLA_STATUS_SUCCESS;
}

int flash_qla_fwd_validate(const FlashQlaFwdParams* params) {
    return flashqla::gfx938::validate_fwd_common(params, 0, 1.0e-6F, nullptr, 0u, nullptr, false);
}

int flash_qla_fwd(const FlashQlaFwdParams* params, hipStream_t stream) {
    return flashqla::gfx938::launch_fwd_common(params, 0, 1.0e-6F, nullptr, 0u, stream, false);
}

// --- Forward Ex ---
void flash_qla_fwd_ex_params_init(FlashQlaFwdExParams* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->base.scale = 0.0F;
    params->l2norm_eps = 1.0e-6F;
}

size_t flash_qla_fwd_ex_workspace_bytes(const FlashQlaFwdExParams* params) {
    if (!params || !std::isfinite(params->l2norm_eps) || params->l2norm_eps < 0.0F) return 0u;
    flashqla::gfx938::ApiFwdWorkspaceLayout layout{};
    if (!flashqla::gfx938::compute_api_fwd_layout(
            params->base, params->use_qk_l2norm, params->cp_h0_ptr, params->cp_h0_bytes, &layout, true)) {
        return 0u;
    }
    return layout.total_bytes;
}

int flash_qla_fwd_ex_bind_workspace(FlashQlaFwdExParams* params, void* workspace, size_t workspace_bytes) {
    if (!params || !std::isfinite(params->l2norm_eps) || params->l2norm_eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    flashqla::gfx938::ApiFwdWorkspaceLayout layout{};
    if (!flashqla::gfx938::compute_api_fwd_layout(
            params->base, params->use_qk_l2norm, params->cp_h0_ptr, params->cp_h0_bytes, &layout, true)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const size_t needed = layout.total_bytes;
    if (needed == 0u) {
        params->base.workspace_ptr = workspace;
        params->base.workspace_bytes = workspace_bytes;
        return FLASH_QLA_STATUS_SUCCESS;
    }
    if (!workspace || workspace_bytes < needed ||
        (reinterpret_cast<std::uintptr_t>(workspace) & 255u) != 0u) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    params->base.workspace_ptr = workspace;
    params->base.workspace_bytes = workspace_bytes;
    return FLASH_QLA_STATUS_SUCCESS;
}

int flash_qla_fwd_ex_validate(const FlashQlaFwdExParams* params) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    return flashqla::gfx938::validate_fwd_common(
        &params->base, params->use_qk_l2norm, params->l2norm_eps,
        params->cp_h0_ptr, params->cp_h0_bytes, nullptr, true);
}

int flash_qla_fwd_ex(const FlashQlaFwdExParams* params, hipStream_t stream) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    return flashqla::gfx938::launch_fwd_common(
        &params->base, params->use_qk_l2norm, params->l2norm_eps,
        params->cp_h0_ptr, params->cp_h0_bytes, stream, true);
}

// --- Forward Paged ---
void flash_qla_fwd_paged_params_init(FlashQlaFwdPagedParams* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->base.base.scale = 0.0F;
    params->base.l2norm_eps = 1.0e-6F;
}

size_t flash_qla_fwd_paged_workspace_bytes(const FlashQlaFwdPagedParams* params) {
    if (!params || !std::isfinite(params->base.l2norm_eps) || params->base.l2norm_eps < 0.0F) return 0u;
    const bool varlen_uniform =
        (params->paged_state_flags & FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS) != 0;
    flashqla::gfx938::ApiFwdWorkspaceLayout layout{};
    if (!flashqla::gfx938::compute_api_fwd_layout(
            params->base.base, params->base.use_qk_l2norm,
            params->base.cp_h0_ptr, params->base.cp_h0_bytes, &layout, true, varlen_uniform)) {
        return 0u;
    }
    return layout.total_bytes;
}

int flash_qla_fwd_paged_bind_workspace(FlashQlaFwdPagedParams* params, void* workspace, size_t workspace_bytes) {
    if (!params || !std::isfinite(params->base.l2norm_eps) || params->base.l2norm_eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const bool varlen_uniform =
        (params->paged_state_flags & FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS) != 0;
    flashqla::gfx938::ApiFwdWorkspaceLayout layout{};
    if (!flashqla::gfx938::compute_api_fwd_layout(
            params->base.base, params->base.use_qk_l2norm,
            params->base.cp_h0_ptr, params->base.cp_h0_bytes, &layout, true, varlen_uniform)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const size_t needed = layout.total_bytes;
    if (needed == 0u) {
        params->base.base.workspace_ptr = workspace;
        params->base.base.workspace_bytes = workspace_bytes;
        return FLASH_QLA_STATUS_SUCCESS;
    }
    if (!workspace || workspace_bytes < needed ||
        (reinterpret_cast<std::uintptr_t>(workspace) & 255u) != 0u) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    params->base.base.workspace_ptr = workspace;
    params->base.base.workspace_bytes = workspace_bytes;
    return FLASH_QLA_STATUS_SUCCESS;
}

int flash_qla_fwd_paged_validate(const FlashQlaFwdPagedParams* params) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    const flashqla::gfx938::FwdPagedStateConfig cfg{
        params->state_indices_ptr,
        params->state_indices_is_i32,
        params->paged_state_flags,
        params->state_slot_stride_elems,
        params->num_state_slots,
    };
    return flashqla::gfx938::validate_fwd_common(
        &params->base.base, params->base.use_qk_l2norm, params->base.l2norm_eps,
        params->base.cp_h0_ptr, params->base.cp_h0_bytes, nullptr, true, &cfg);
}

int flash_qla_fwd_paged(const FlashQlaFwdPagedParams* params, hipStream_t stream) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    const flashqla::gfx938::FwdPagedStateConfig cfg{
        params->state_indices_ptr,
        params->state_indices_is_i32,
        params->paged_state_flags,
        params->state_slot_stride_elems,
        params->num_state_slots,
    };
    return flashqla::gfx938::launch_fwd_common(
        &params->base.base, params->base.use_qk_l2norm, params->base.l2norm_eps,
        params->base.cp_h0_ptr, params->base.cp_h0_bytes, stream, true, &cfg);
}

int flash_qla_fwd_paged_strided(
    const FlashQlaFwdPagedParams* params,
    int64_t q_row_stride_elems,
    int64_t k_row_stride_elems,
    int64_t v_row_stride_elems,
    hipStream_t stream) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    if (q_row_stride_elems < 0 || k_row_stride_elems < 0 || v_row_stride_elems < 0 ||
        q_row_stride_elems > std::numeric_limits<int>::max() ||
        k_row_stride_elems > std::numeric_limits<int>::max() ||
        v_row_stride_elems > std::numeric_limits<int>::max()) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const int min_qk = (params->base.base.num_query_heads > 0)
        ? (params->base.base.num_query_heads * 128) : 0;
    const int min_v = (params->base.base.num_value_heads > 0)
        ? (params->base.base.num_value_heads * 128) : 0;
    const int qs = (q_row_stride_elems == 0 || q_row_stride_elems == min_qk)
        ? 0 : static_cast<int>(q_row_stride_elems);
    const int ks = (k_row_stride_elems == 0 || k_row_stride_elems == min_qk)
        ? 0 : static_cast<int>(k_row_stride_elems);
    const int vs = (v_row_stride_elems == 0 || v_row_stride_elems == min_v)
        ? 0 : static_cast<int>(v_row_stride_elems);
    const flashqla::gfx938::FwdPagedStateConfig cfg{
        params->state_indices_ptr,
        params->state_indices_is_i32,
        params->paged_state_flags,
        params->state_slot_stride_elems,
        params->num_state_slots,
    };
    return flashqla::gfx938::launch_fwd_common(
        &params->base.base, params->base.use_qk_l2norm, params->base.l2norm_eps,
        params->base.cp_h0_ptr, params->base.cp_h0_bytes, stream, true, &cfg,
        nullptr, qs, ks, vs);
}

int flash_qla_fwd_paged_auto_strided(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    const float* raw_g_ptr,
    const float* beta_ptr,
    const void* initial_state_ptr,
    const int64_t* cu_seqlens_ptr,
    const int64_t* chunk_offsets_ptr,
    void* a_ptr,
    float* g_ptr,
    void* o_ptr,
    void* h_ptr,
    void* ht_ptr,
    float* cp_h0_ptr,
    size_t cp_h0_bytes,
    const void* state_indices_ptr,
    int state_indices_is_i32,
    int paged_state_flags,
    int64_t state_slot_stride_elems,
    int64_t num_state_slots,
    int batch_size,
    int num_tokens,
    int num_sequences,
    int num_query_heads,
    int num_value_heads,
    int total_chunks,
    int is_varlen,
    int state_v_first,
    int persistent_blocks,
    float scale,
    int auto_cp,
    int num_xcds,
    int use_qk_l2norm,
    float l2norm_eps,
    int64_t q_row_stride_elems,
    int64_t k_row_stride_elems,
    int64_t v_row_stride_elems,
    hipStream_t stream) {
    using namespace flashqla::gfx938;
    if (q_row_stride_elems < 0 || k_row_stride_elems < 0 || v_row_stride_elems < 0 ||
        q_row_stride_elems > std::numeric_limits<int>::max() ||
        k_row_stride_elems > std::numeric_limits<int>::max() ||
        v_row_stride_elems > std::numeric_limits<int>::max()) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if ((use_qk_l2norm != 0 && use_qk_l2norm != 1) ||
        !std::isfinite(l2norm_eps) || l2norm_eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const int min_qk_stride = (num_query_heads > 0) ? (num_query_heads * 128) : 0;
    const int min_v_stride = (num_value_heads > 0) ? (num_value_heads * 128) : 0;
    const int qs = (q_row_stride_elems == 0 || q_row_stride_elems == min_qk_stride)
        ? 0 : static_cast<int>(q_row_stride_elems);
    const int ks = (k_row_stride_elems == 0 || k_row_stride_elems == min_qk_stride)
        ? 0 : static_cast<int>(k_row_stride_elems);
    const int vs = (v_row_stride_elems == 0 || v_row_stride_elems == min_v_stride)
        ? 0 : static_cast<int>(v_row_stride_elems);

    FlashQlaFwdParams base{};
    base.q_ptr = q_ptr;
    base.k_ptr = k_ptr;
    base.v_ptr = v_ptr;
    base.raw_g_ptr = raw_g_ptr;
    base.beta_ptr = beta_ptr;
    base.initial_state_ptr = static_cast<const float*>(initial_state_ptr);
    base.cu_seqlens_ptr = cu_seqlens_ptr;
    base.chunk_offsets_ptr = chunk_offsets_ptr;
    base.a_ptr = a_ptr;
    base.g_ptr = g_ptr;
    base.o_ptr = o_ptr;
    base.h_ptr = h_ptr;
    base.ht_ptr = static_cast<float*>(ht_ptr);
    base.batch_size = batch_size;
    base.num_tokens = num_tokens;
    base.num_sequences = num_sequences;
    base.num_query_heads = num_query_heads;
    base.num_value_heads = num_value_heads;
    base.total_chunks = total_chunks;
    base.is_varlen = is_varlen;
    base.state_v_first = state_v_first;
    base.persistent_blocks = persistent_blocks;
    base.scale = scale;
    base.auto_cp = auto_cp;
    base.num_xcds = num_xcds;

    const FwdPagedStateConfig cfg{
        state_indices_ptr, state_indices_is_i32, paged_state_flags,
        state_slot_stride_elems, num_state_slots,
    };
    const bool varlen_uniform =
        (paged_state_flags & FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS) != 0;

    int cur_dev = 0;
    if (hipGetDevice(&cur_dev) != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;

    const FwdAutoFastKey fkey{
        cur_dev, stream,
        batch_size, num_tokens, num_sequences, num_query_heads, num_value_heads,
        total_chunks, is_varlen, state_v_first, persistent_blocks, auto_cp, num_xcds,
        use_qk_l2norm, paged_state_flags,
        initial_state_ptr != nullptr ? 1 : 0,
        a_ptr != nullptr ? 1 : 0,
        g_ptr != nullptr ? 1 : 0,
        chunk_offsets_ptr != nullptr ? 1 : 0,
        cp_h0_ptr != nullptr ? 1 : 0,
        cp_h0_bytes,
        qs, ks, vs,
    };
    const std::uint64_t cur_gen = g_fwd_auto_ws_gen.load(std::memory_order_acquire);
    const std::uint64_t cur_cp_gen = g_cp_meta_gen.load(std::memory_order_acquire);
    auto& tls = g_fwd_auto_tls_cache;
    if (tls.valid && tls.key == fkey && tls.ws_gen == cur_gen &&
        (tls.layout.total_bytes == 0u || (tls.ws_ptr != nullptr && tls.ws_cap >= tls.layout.total_bytes))) {
        base.workspace_ptr = tls.ws_ptr;
        base.workspace_bytes = tls.ws_cap;
        const std::int64_t* cp_meta_dev = (tls.cp_meta_gen == cur_cp_gen) ? tls.cp_meta_dev : nullptr;
        if (tls.layout.cp.enabled && cp_meta_dev == nullptr && !tls.layout.cp.packed_words.empty()) {
            cp_meta_dev = acquire_cached_cp_meta(
                cur_dev, tls.layout.cp.packed_words.data(), tls.layout.cp.packed_words.size(), stream);
            if (cp_meta_dev != nullptr) {
                tls.cp_meta_dev = cp_meta_dev;
                tls.cp_meta_gen = g_cp_meta_gen.load(std::memory_order_acquire);
            }
        }
        return launch_fwd_common(
            &base, use_qk_l2norm, l2norm_eps, cp_h0_ptr, cp_h0_bytes, stream,
            true, &cfg, &tls.layout, qs, ks, vs, cp_meta_dev, cur_dev);
    }

    ApiFwdWorkspaceLayout layout{};
    if (!compute_api_fwd_layout(
            base, use_qk_l2norm, cp_h0_ptr, cp_h0_bytes, &layout, true, varlen_uniform)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    void* ws_ptr = nullptr;
    std::size_t ws_cap = 0u;
    if (layout.total_bytes > 0u) {
        const int ws_st = acquire_fwd_auto_workspace(layout.total_bytes, stream, &ws_ptr, &ws_cap);
        if (ws_st != FLASH_QLA_STATUS_SUCCESS) return ws_st;
        base.workspace_ptr = ws_ptr;
        base.workspace_bytes = ws_cap;
    }
    const std::int64_t* cp_meta_dev = nullptr;
    if (layout.cp.enabled && !layout.cp.packed_words.empty()) {
        cp_meta_dev = acquire_cached_cp_meta(
            cur_dev, layout.cp.packed_words.data(), layout.cp.packed_words.size(), stream);
    }
    tls.valid = true;
    tls.key = fkey;
    tls.ws_gen = g_fwd_auto_ws_gen.load(std::memory_order_acquire);
    tls.cp_meta_gen = g_cp_meta_gen.load(std::memory_order_acquire);
    tls.ws_ptr = ws_ptr;
    tls.ws_cap = ws_cap;
    tls.cp_meta_dev = cp_meta_dev;
    tls.layout = layout;
    return launch_fwd_common(
        &base, use_qk_l2norm, l2norm_eps, cp_h0_ptr, cp_h0_bytes, stream,
        true, &cfg, &tls.layout, qs, ks, vs, cp_meta_dev, cur_dev);
}

int flash_qla_fwd_paged_auto(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    const float* raw_g_ptr,
    const float* beta_ptr,
    const void* initial_state_ptr,
    const int64_t* cu_seqlens_ptr,
    const int64_t* chunk_offsets_ptr,
    void* a_ptr,
    float* g_ptr,
    void* o_ptr,
    void* h_ptr,
    void* ht_ptr,
    float* cp_h0_ptr,
    size_t cp_h0_bytes,
    const void* state_indices_ptr,
    int state_indices_is_i32,
    int paged_state_flags,
    int64_t state_slot_stride_elems,
    int64_t num_state_slots,
    int batch_size,
    int num_tokens,
    int num_sequences,
    int num_query_heads,
    int num_value_heads,
    int total_chunks,
    int is_varlen,
    int state_v_first,
    int persistent_blocks,
    float scale,
    int auto_cp,
    int num_xcds,
    int use_qk_l2norm,
    float l2norm_eps,
    hipStream_t stream) {
    return flash_qla_fwd_paged_auto_strided(
        q_ptr, k_ptr, v_ptr, raw_g_ptr, beta_ptr, initial_state_ptr,
        cu_seqlens_ptr, chunk_offsets_ptr, a_ptr, g_ptr, o_ptr, h_ptr, ht_ptr,
        cp_h0_ptr, cp_h0_bytes, state_indices_ptr, state_indices_is_i32,
        paged_state_flags, state_slot_stride_elems, num_state_slots,
        batch_size, num_tokens, num_sequences, num_query_heads, num_value_heads,
        total_chunks, is_varlen, state_v_first, persistent_blocks, scale,
        auto_cp, num_xcds, use_qk_l2norm, l2norm_eps, 0, 0, 0, stream);
}

size_t flash_qla_cp_cache_bytes(
    int batch_size,
    int num_tokens,
    int num_sequences,
    int total_chunks,
    int is_varlen,
    int num_query_heads,
    int num_value_heads,
    int state_v_first,
    int persistent_blocks,
    int auto_cp,
    int num_xcds) {
    using namespace flashqla::gfx938;
    if ((auto_cp != 1) || persistent_blocks <= 0 ||
        (is_varlen != 0 && is_varlen != 1) ||
        !can_share_cp_h0_cache(num_query_heads, num_value_heads, total_chunks) ||
        (state_v_first != 0 && state_v_first != 1) || num_xcds < 0) {
        return 0u;
    }
    const auto cp = build_fast_cp_topology(
        batch_size, num_tokens, num_sequences, total_chunks,
        is_varlen, num_value_heads, persistent_blocks, auto_cp, false);
    if (!cp.enabled) return 0u;
    std::size_t bytes = 0u, aligned = 0u;
    if (!checked_mul_bytes({static_cast<std::size_t>(cp.num_segments),
                            static_cast<std::size_t>(num_value_heads),
                            16384u},
                           sizeof(float), &bytes) ||
        !checked_align256(bytes, &aligned)) {
        return 0u;
    }
    return aligned;
}

// --- Backward (dispatches to bwd_gfx938.h) ---
void flash_qla_bwd_params_init(FlashQlaBwdParams* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->scale = 1.0F;
}

size_t flash_qla_bwd_workspace_bytes_with_ckpt(
    const FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt) {
    if (!params) return 0u;
    return flashqla::gfx938::bwd::query_bwd_workspace_bytes(*params, ckpt, 0, nullptr, 0u);
}

size_t flash_qla_bwd_workspace_bytes(const FlashQlaBwdParams* params) {
    return flash_qla_bwd_workspace_bytes_with_ckpt(params, nullptr);
}

int flash_qla_bwd_bind_workspace_with_ckpt(
    FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt, void* workspace, size_t workspace_bytes) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    const size_t needed = flashqla::gfx938::bwd::query_bwd_workspace_bytes(*params, ckpt, 0, nullptr, 0u);
    if (needed == 0u || !workspace || workspace_bytes < needed ||
        (reinterpret_cast<std::uintptr_t>(workspace) & 255u) != 0u) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    params->workspace_ptr = workspace;
    params->workspace_bytes = workspace_bytes;
    return FLASH_QLA_STATUS_SUCCESS;
}

int flash_qla_bwd_bind_workspace(FlashQlaBwdParams* params, void* workspace, size_t workspace_bytes) {
    return flash_qla_bwd_bind_workspace_with_ckpt(params, nullptr, workspace, workspace_bytes);
}

int flash_qla_bwd_validate_ckpt(const FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    return flashqla::gfx938::bwd::validate_bwd(*params, ckpt, 0, 1.0e-6F, nullptr, 0u);
}

int flash_qla_bwd_validate(const FlashQlaBwdParams* params) {
    return flash_qla_bwd_validate_ckpt(params, nullptr);
}

int flash_qla_bwd_with_ckpt(const FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt, hipStream_t stream) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    return flashqla::gfx938::bwd::launch_bwd(*params, ckpt, 0, 1.0e-6F, nullptr, 0u, false, stream);
}

int flash_qla_bwd(const FlashQlaBwdParams* params, hipStream_t stream) {
    return flash_qla_bwd_with_ckpt(params, nullptr, stream);
}

void flash_qla_bwd_ex_params_init(FlashQlaBwdExParams* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->base.scale = 0.0F;
    params->l2norm_eps = 1.0e-6F;
}

size_t flash_qla_bwd_ex_workspace_bytes(const FlashQlaBwdExParams* params) {
    if (!params || !std::isfinite(params->l2norm_eps) || params->l2norm_eps < 0.0F) return 0u;
    return flashqla::gfx938::bwd::query_bwd_workspace_bytes(
        params->base, &params->ckpt, params->use_qk_l2norm, params->cp_h0_ptr, params->cp_h0_bytes);
}

int flash_qla_bwd_ex_bind_workspace(FlashQlaBwdExParams* params, void* workspace, size_t workspace_bytes) {
    if (!params || !std::isfinite(params->l2norm_eps) || params->l2norm_eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const size_t needed = flashqla::gfx938::bwd::query_bwd_workspace_bytes(
        params->base, &params->ckpt, params->use_qk_l2norm, params->cp_h0_ptr, params->cp_h0_bytes);
    if (needed == 0u || !workspace || workspace_bytes < needed ||
        (reinterpret_cast<std::uintptr_t>(workspace) & 255u) != 0u) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    params->base.workspace_ptr = workspace;
    params->base.workspace_bytes = workspace_bytes;
    return FLASH_QLA_STATUS_SUCCESS;
}

int flash_qla_bwd_ex_validate(const FlashQlaBwdExParams* params) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    return flashqla::gfx938::bwd::validate_bwd(
        params->base, &params->ckpt, params->use_qk_l2norm, params->l2norm_eps,
        params->cp_h0_ptr, params->cp_h0_bytes);
}

int flash_qla_bwd_ex(const FlashQlaBwdExParams* params, hipStream_t stream) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    return flashqla::gfx938::bwd::launch_bwd(
        params->base, &params->ckpt, params->use_qk_l2norm, params->l2norm_eps,
        params->cp_h0_ptr, params->cp_h0_bytes, true, stream);
}

// --- Decode ---
void flash_qla_decode_params_init(FlashQlaDecodeParams* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->state_v_first = 1;
    params->scale = 1.0F;
}

int flash_qla_decode_validate(const FlashQlaDecodeParams* params) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    if (!params->q_ptr || !params->k_ptr || !params->v_ptr ||
        !params->raw_g_ptr || !params->beta_ptr || !params->state_ptr ||
        !params->o_ptr || !params->new_state_ptr) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (params->batch_size <= 0 || params->num_query_heads <= 0 || params->num_value_heads <= 0 ||
        (params->num_value_heads % params->num_query_heads) != 0) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if ((params->state_v_first != 0 && params->state_v_first != 1) ||
        params->num_xcds < 0 || !std::isfinite(params->scale)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::uintptr_t bf16_align =
        reinterpret_cast<std::uintptr_t>(params->q_ptr) |
        reinterpret_cast<std::uintptr_t>(params->k_ptr) |
        reinterpret_cast<std::uintptr_t>(params->v_ptr) |
        reinterpret_cast<std::uintptr_t>(params->o_ptr);
    const std::uintptr_t f32_align =
        reinterpret_cast<std::uintptr_t>(params->raw_g_ptr) |
        reinterpret_cast<std::uintptr_t>(params->beta_ptr);
    const std::uintptr_t st_align =
        reinterpret_cast<std::uintptr_t>(params->state_ptr) |
        reinterpret_cast<std::uintptr_t>(params->new_state_ptr);
    if ((bf16_align & 3u) != 0u || (f32_align & 3u) != 0u || (st_align & 7u) != 0u) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::int64_t total_heads =
        static_cast<std::int64_t>(params->batch_size) * static_cast<std::int64_t>(params->num_value_heads);
    if (total_heads <= 0 || total_heads > static_cast<std::int64_t>(std::numeric_limits<int>::max() / 16)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::uintptr_t s_beg = reinterpret_cast<std::uintptr_t>(params->state_ptr);
    const std::uintptr_t d_beg = reinterpret_cast<std::uintptr_t>(params->new_state_ptr);
    if (s_beg != d_beg) {
        const std::uint64_t state_bytes = static_cast<std::uint64_t>(total_heads) * 65536ull;
        const std::uint64_t diff = (s_beg > d_beg)
            ? static_cast<std::uint64_t>(s_beg - d_beg)
            : static_cast<std::uint64_t>(d_beg - s_beg);
        if (diff < state_bytes) return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    return FLASH_QLA_STATUS_SUCCESS;
}

int flash_qla_decode(const FlashQlaDecodeParams* params, hipStream_t stream) {
    const int v = flash_qla_decode_validate(params);
    if (v != FLASH_QLA_STATUS_SUCCESS) return v;
    return flashqla::gfx938::decode::launch_decode(*params, params->scale, false, 1.0e-6F, stream);
}

void flash_qla_decode_ex_params_init(FlashQlaDecodeExParams* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->base.state_v_first = 1;
    params->base.scale = 0.0F;
    params->use_qk_l2norm = 0;
    params->l2norm_eps = 1.0e-6F;
}

int flash_qla_decode_ex_validate(const FlashQlaDecodeExParams* params) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    if ((params->use_qk_l2norm != 0 && params->use_qk_l2norm != 1) ||
        !std::isfinite(params->l2norm_eps) || params->l2norm_eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    return flash_qla_decode_validate(&params->base);
}

int flash_qla_decode_ex(const FlashQlaDecodeExParams* params, hipStream_t stream) {
    const int v = flash_qla_decode_ex_validate(params);
    if (v != FLASH_QLA_STATUS_SUCCESS) return v;
    const float eff_scale = flashqla::gfx938::resolve_api_scale(params->base.scale, true);
    return flashqla::gfx938::decode::launch_decode(
        params->base, eff_scale, params->use_qk_l2norm != 0, params->l2norm_eps, stream);
}

void flash_qla_decode_paged_params_init(FlashQlaDecodePagedParams* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    flash_qla_decode_ex_params_init(&params->base);
    params->softplus_beta = 1.0F;
    params->softplus_threshold = 20.0F;
}

int flash_qla_decode_paged_validate(const FlashQlaDecodePagedParams* params) {
    if (!params) return FLASH_QLA_STATUS_INVALID_VALUE;
    const FlashQlaDecodeExParams& ex = params->base;
    const FlashQlaDecodeParams& dp = ex.base;
    if ((ex.use_qk_l2norm != 0 && ex.use_qk_l2norm != 1) ||
        !std::isfinite(ex.l2norm_eps) || ex.l2norm_eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (!dp.q_ptr || !dp.k_ptr || !dp.v_ptr || !dp.state_ptr || !dp.o_ptr || !dp.new_state_ptr) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (dp.batch_size <= 0 || dp.num_query_heads <= 0 || dp.num_value_heads <= 0 ||
        (dp.num_value_heads % dp.num_query_heads) != 0) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if ((dp.state_v_first != 0 && dp.state_v_first != 1) ||
        dp.num_xcds < 0 || !std::isfinite(dp.scale)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if ((params->state_indices_is_i32 != 0 && params->state_indices_is_i32 != 1) ||
        (params->state_is_bf16 != 0 && params->state_is_bf16 != 1) ||
        (params->fuse_gating != 0 && params->fuse_gating != 1) ||
        (params->gating_ab_is_fp32 != 0 && params->gating_ab_is_fp32 != 1) ||
        (params->dt_bias_is_bf16 != 0 && params->dt_bias_is_bf16 != 1)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (params->state_slot_stride_elems < 0 || params->num_state_slots < 0 ||
        params->q_row_stride_elems < 0 || params->k_row_stride_elems < 0 ||
        params->v_row_stride_elems < 0) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (!std::isfinite(params->softplus_beta) || !std::isfinite(params->softplus_threshold)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::uintptr_t bf16_align =
        reinterpret_cast<std::uintptr_t>(dp.q_ptr) |
        reinterpret_cast<std::uintptr_t>(dp.k_ptr) |
        reinterpret_cast<std::uintptr_t>(dp.v_ptr) |
        reinterpret_cast<std::uintptr_t>(dp.o_ptr);
    const std::uintptr_t st_align =
        reinterpret_cast<std::uintptr_t>(dp.state_ptr) |
        reinterpret_cast<std::uintptr_t>(dp.new_state_ptr);
    const std::uintptr_t st_align_mask = (params->state_is_bf16 != 0) ? 3u : 7u;
    if ((bf16_align & 3u) != 0u || (st_align & st_align_mask) != 0u) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (params->state_indices_ptr != nullptr) {
        const std::uintptr_t idx_mask = params->state_indices_is_i32 ? 3u : 7u;
        if ((reinterpret_cast<std::uintptr_t>(params->state_indices_ptr) & idx_mask) != 0u) {
            return FLASH_QLA_STATUS_INVALID_VALUE;
        }
    }
    if (params->fuse_gating == 0) {
        if (!dp.raw_g_ptr || !dp.beta_ptr) return FLASH_QLA_STATUS_INVALID_VALUE;
        const std::uintptr_t f32_align =
            reinterpret_cast<std::uintptr_t>(dp.raw_g_ptr) |
            reinterpret_cast<std::uintptr_t>(dp.beta_ptr);
        if ((f32_align & 3u) != 0u) return FLASH_QLA_STATUS_INVALID_VALUE;
    } else {
        if (params->softplus_beta <= 0.0F ||
            !params->a_ptr || !params->b_ptr || !params->a_log_ptr || !params->dt_bias_ptr) {
            return FLASH_QLA_STATUS_INVALID_VALUE;
        }
        const std::uintptr_t ab_mask = params->gating_ab_is_fp32 ? 3u : 1u;
        const std::uintptr_t bias_mask = params->dt_bias_is_bf16 ? 1u : 3u;
        if ((reinterpret_cast<std::uintptr_t>(params->a_ptr) & ab_mask) != 0u ||
            (reinterpret_cast<std::uintptr_t>(params->b_ptr) & ab_mask) != 0u ||
            (reinterpret_cast<std::uintptr_t>(params->a_log_ptr) & 3u) != 0u ||
            (reinterpret_cast<std::uintptr_t>(params->dt_bias_ptr) & bias_mask) != 0u) {
            return FLASH_QLA_STATUS_INVALID_VALUE;
        }
    }
    const std::int64_t min_qk_stride = static_cast<std::int64_t>(dp.num_query_heads) * 128LL;
    const std::int64_t min_v_stride = static_cast<std::int64_t>(dp.num_value_heads) * 128LL;
    const std::int64_t eff_q_stride = (params->q_row_stride_elems > 0) ? params->q_row_stride_elems : min_qk_stride;
    const std::int64_t eff_k_stride = (params->k_row_stride_elems > 0) ? params->k_row_stride_elems : min_qk_stride;
    const std::int64_t eff_v_stride = (params->v_row_stride_elems > 0) ? params->v_row_stride_elems : min_v_stride;
    if (eff_q_stride < min_qk_stride || (eff_q_stride & 1LL) != 0 ||
        eff_k_stride < min_qk_stride || (eff_k_stride & 1LL) != 0 ||
        eff_v_stride < min_v_stride || (eff_v_stride & 1LL) != 0) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::int64_t max_row_stride =
        std::numeric_limits<std::int64_t>::max() / static_cast<std::int64_t>(dp.batch_size);
    if (eff_q_stride > max_row_stride || eff_k_stride > max_row_stride || eff_v_stride > max_row_stride) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::int64_t min_slot_stride = static_cast<std::int64_t>(dp.num_value_heads) * 16384LL;
    const std::int64_t eff_slot_stride =
        (params->state_slot_stride_elems > 0) ? params->state_slot_stride_elems : min_slot_stride;
    if (eff_slot_stride < min_slot_stride || (eff_slot_stride & 1LL) != 0) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::int64_t total_heads =
        static_cast<std::int64_t>(dp.batch_size) * static_cast<std::int64_t>(dp.num_value_heads);
    if (total_heads <= 0 || total_heads > static_cast<std::int64_t>(std::numeric_limits<int>::max() / 16)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::uintptr_t s_beg = reinterpret_cast<std::uintptr_t>(dp.state_ptr);
    const std::uintptr_t d_beg = reinterpret_cast<std::uintptr_t>(dp.new_state_ptr);
    if (s_beg != d_beg) {
        const std::uint64_t st_elem_bytes = (params->state_is_bf16 != 0) ? 2ull : 4ull;
        const std::int64_t checked_slots = (params->num_state_slots > 0)
            ? params->num_state_slots
            : ((params->state_indices_ptr == nullptr) ? static_cast<std::int64_t>(dp.batch_size) : 1LL);
        if (eff_slot_stride > (std::numeric_limits<std::int64_t>::max() / checked_slots) ||
            static_cast<std::uint64_t>(eff_slot_stride * checked_slots) >
                (std::numeric_limits<std::uint64_t>::max() / st_elem_bytes)) {
            return FLASH_QLA_STATUS_INVALID_VALUE;
        }
        const std::uint64_t pool_bytes =
            static_cast<std::uint64_t>(eff_slot_stride * checked_slots) * st_elem_bytes;
        const std::uint64_t diff = (s_beg > d_beg)
            ? static_cast<std::uint64_t>(s_beg - d_beg)
            : static_cast<std::uint64_t>(d_beg - s_beg);
        if (diff < pool_bytes) return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    return FLASH_QLA_STATUS_SUCCESS;
}

int flash_qla_decode_paged(const FlashQlaDecodePagedParams* params, hipStream_t stream) {
    const int v = flash_qla_decode_paged_validate(params);
    if (v != FLASH_QLA_STATUS_SUCCESS) return v;
    const float eff_scale = flashqla::gfx938::resolve_api_scale(params->base.base.scale, true);
    return flashqla::gfx938::decode::launch_decode_paged(*params, eff_scale, stream);
}

// --- Standalone Q/K L2Norm ---
int flash_qla_qk_l2norm_fwd(
    const void* q_ptr,
    const void* k_ptr,
    void* q_norm_ptr,
    void* k_norm_ptr,
    float* q_rstd_ptr,
    float* k_rstd_ptr,
    int64_t num_rows,
    int num_query_heads,
    float eps,
    hipStream_t stream) {
    using flashqla::gfx938::ranges_overlap;
    if (!q_ptr || !k_ptr || !q_norm_ptr || !k_norm_ptr ||
        num_rows <= 0 || num_query_heads <= 0 ||
        !std::isfinite(eps) || eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::uintptr_t align4 =
        reinterpret_cast<std::uintptr_t>(q_ptr) |
        reinterpret_cast<std::uintptr_t>(k_ptr) |
        reinterpret_cast<std::uintptr_t>(q_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(k_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(q_rstd_ptr) |
        reinterpret_cast<std::uintptr_t>(k_rstd_ptr);
    if ((align4 & 3u) != 0u) return FLASH_QLA_STATUS_INVALID_VALUE;
    if (num_rows > (std::numeric_limits<std::int64_t>::max() / num_query_heads)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::int64_t total_vecs = num_rows * static_cast<std::int64_t>(num_query_heads);
    if (static_cast<std::uint64_t>(total_vecs) > (std::numeric_limits<std::size_t>::max() / 256u)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::size_t qk_bytes = static_cast<std::size_t>(total_vecs) * 256u;
    const std::size_t rstd_bytes = static_cast<std::size_t>(total_vecs) * sizeof(float);
    if ((q_norm_ptr != q_ptr && ranges_overlap(q_norm_ptr, qk_bytes, q_ptr, qk_bytes)) ||
        (k_norm_ptr != k_ptr && ranges_overlap(k_norm_ptr, qk_bytes, k_ptr, qk_bytes)) ||
        ranges_overlap(q_norm_ptr, qk_bytes, k_norm_ptr, qk_bytes) ||
        ranges_overlap(q_norm_ptr, qk_bytes, k_ptr, qk_bytes) ||
        ranges_overlap(k_norm_ptr, qk_bytes, q_ptr, qk_bytes) ||
        ranges_overlap(q_rstd_ptr, rstd_bytes, k_rstd_ptr, rstd_bytes) ||
        ranges_overlap(q_rstd_ptr, rstd_bytes, q_ptr, qk_bytes) ||
        ranges_overlap(q_rstd_ptr, rstd_bytes, k_ptr, qk_bytes) ||
        ranges_overlap(q_rstd_ptr, rstd_bytes, q_norm_ptr, qk_bytes) ||
        ranges_overlap(q_rstd_ptr, rstd_bytes, k_norm_ptr, qk_bytes) ||
        ranges_overlap(k_rstd_ptr, rstd_bytes, q_ptr, qk_bytes) ||
        ranges_overlap(k_rstd_ptr, rstd_bytes, k_ptr, qk_bytes) ||
        ranges_overlap(k_rstd_ptr, rstd_bytes, q_norm_ptr, qk_bytes) ||
        ranges_overlap(k_rstd_ptr, rstd_bytes, k_norm_ptr, qk_bytes)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    return flashqla::gfx938::decode::launch_qk_l2norm_fwd(
        q_ptr, k_ptr, q_norm_ptr, k_norm_ptr, q_rstd_ptr, k_rstd_ptr,
        num_rows, num_query_heads, 0, 0, eps, stream);
}

int flash_qla_qk_l2norm_bwd(
    const void* q_norm_ptr,
    const void* k_norm_ptr,
    const float* q_rstd_ptr,
    const float* k_rstd_ptr,
    const void* dq_norm_ptr,
    const void* dk_norm_ptr,
    void* dq_ptr,
    void* dk_ptr,
    int64_t num_rows,
    int num_query_heads,
    hipStream_t stream) {
    using flashqla::gfx938::ranges_overlap;
    if (!q_norm_ptr || !k_norm_ptr || !q_rstd_ptr || !k_rstd_ptr ||
        !dq_norm_ptr || !dk_norm_ptr || !dq_ptr || !dk_ptr ||
        num_rows <= 0 || num_query_heads <= 0) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::uintptr_t align4 =
        reinterpret_cast<std::uintptr_t>(q_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(k_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(q_rstd_ptr) |
        reinterpret_cast<std::uintptr_t>(k_rstd_ptr) |
        reinterpret_cast<std::uintptr_t>(dq_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(dk_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(dq_ptr) |
        reinterpret_cast<std::uintptr_t>(dk_ptr);
    if ((align4 & 3u) != 0u) return FLASH_QLA_STATUS_INVALID_VALUE;
    if (num_rows > (std::numeric_limits<std::int64_t>::max() / num_query_heads)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::int64_t total_vecs = num_rows * static_cast<std::int64_t>(num_query_heads);
    if (static_cast<std::uint64_t>(total_vecs) > (std::numeric_limits<std::size_t>::max() / 256u)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::size_t qk_bytes = static_cast<std::size_t>(total_vecs) * 256u;
    const std::size_t rstd_bytes = static_cast<std::size_t>(total_vecs) * sizeof(float);
    if ((dq_ptr != dq_norm_ptr && ranges_overlap(dq_ptr, qk_bytes, dq_norm_ptr, qk_bytes)) ||
        (dq_ptr != q_norm_ptr && ranges_overlap(dq_ptr, qk_bytes, q_norm_ptr, qk_bytes)) ||
        (dk_ptr != dk_norm_ptr && ranges_overlap(dk_ptr, qk_bytes, dk_norm_ptr, qk_bytes)) ||
        (dk_ptr != k_norm_ptr && ranges_overlap(dk_ptr, qk_bytes, k_norm_ptr, qk_bytes)) ||
        ranges_overlap(dq_ptr, qk_bytes, dk_ptr, qk_bytes) ||
        ranges_overlap(dq_ptr, qk_bytes, k_norm_ptr, qk_bytes) ||
        ranges_overlap(dq_ptr, qk_bytes, dk_norm_ptr, qk_bytes) ||
        ranges_overlap(dk_ptr, qk_bytes, q_norm_ptr, qk_bytes) ||
        ranges_overlap(dk_ptr, qk_bytes, dq_norm_ptr, qk_bytes) ||
        ranges_overlap(dq_ptr, qk_bytes, q_rstd_ptr, rstd_bytes) ||
        ranges_overlap(dq_ptr, qk_bytes, k_rstd_ptr, rstd_bytes) ||
        ranges_overlap(dk_ptr, qk_bytes, q_rstd_ptr, rstd_bytes) ||
        ranges_overlap(dk_ptr, qk_bytes, k_rstd_ptr, rstd_bytes)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    return flashqla::gfx938::decode::launch_qk_l2norm_bwd(
        q_norm_ptr, k_norm_ptr, q_rstd_ptr, k_rstd_ptr,
        dq_norm_ptr, dk_norm_ptr, dq_ptr, dk_ptr,
        num_rows, num_query_heads, stream);
}

// --- Super Decode ---
void flash_qla_super_decode_params_init(FlashQlaSuperDecodeParams* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->conv_width = 4;
    params->flags = FLASH_QLA_SUPER_DECODE_FLAG_CONV_SILU |
                    FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM |
                    FLASH_QLA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE |
                    FLASH_QLA_SUPER_DECODE_FLAG_SSM_IS_BF16 |
                    FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_SHARED |
                    FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32;
    params->scale = 0.0F;
    params->l2norm_eps = 1.0e-6F;
    params->rms_eps = 1.0e-6F;
}

int flash_qla_super_decode_validate(const FlashQlaSuperDecodeParams* params) {
    return flashqla::gfx938::validate_super_decode(params);
}

int flash_qla_super_decode(const FlashQlaSuperDecodeParams* params, hipStream_t stream) {
    const int st = flashqla::gfx938::validate_super_decode(params);
    if (st != FLASH_QLA_STATUS_SUCCESS) return st;
    if (params->batch_size == 0) return FLASH_QLA_STATUS_SUCCESS;

    FlashQlaSuperDecodeParams eff = *params;
    const std::int64_t def_qk = static_cast<std::int64_t>(eff.num_query_heads) * 128LL;
    const std::int64_t def_v = static_cast<std::int64_t>(eff.num_value_heads) * 128LL;
    const std::int64_t def_ab = static_cast<std::int64_t>(eff.num_value_heads);
    if (eff.q_row_stride_elems <= 0) eff.q_row_stride_elems = def_qk;
    if (eff.k_row_stride_elems <= 0) eff.k_row_stride_elems = def_qk;
    if (eff.v_row_stride_elems <= 0) eff.v_row_stride_elems = def_v;
    if (eff.z_row_stride_elems <= 0) eff.z_row_stride_elems = def_v;
    if (eff.a_row_stride_elems <= 0) eff.a_row_stride_elems = def_ab;
    if (eff.b_row_stride_elems <= 0) eff.b_row_stride_elems = def_ab;
    if (eff.out_row_stride_elems <= 0) eff.out_row_stride_elems = def_v;
    if (eff.ssm_slot_stride_elems <= 0) {
        eff.ssm_slot_stride_elems = static_cast<std::int64_t>(eff.num_value_heads) * 16384LL;
    }
    if (eff.scale == 0.0F) eff.scale = flashqla::gfx938::kInvSqrt128;
    eff.num_xcds = flashqla::gfx938::resolve_device_num_xcds(eff.num_xcds);
    return flashqla::gfx938::decode::launch_super_decode(eff, stream);
}

// --- RMSNormGated ---
int flash_qla_rmsnorm_gated_bf16(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* y_ptr,
    int64_t num_rows,
    int num_heads,
    int head_dim,
    int w_is_fp32,
    int w_per_head_shared,
    int norm_before_gate,
    float eps,
    int64_t x_row_stride_elems,
    int64_t z_row_stride_elems,
    int64_t y_row_stride_elems,
    hipStream_t stream) {
    using flashqla::gfx938::ptr_aligned16;
    if (num_rows < 0 || num_heads <= 0 || head_dim <= 0 || !std::isfinite(eps) || eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (head_dim != 128) return FLASH_QLA_STATUS_UNSUPPORTED;
    if (num_rows == 0) return FLASH_QLA_STATUS_SUCCESS;
    if (!x_ptr || !w_ptr || !y_ptr) return FLASH_QLA_STATUS_INVALID_VALUE;
    const std::int64_t min_stride = static_cast<std::int64_t>(num_heads) * 128LL;
    const std::int64_t xs = (x_row_stride_elems > 0) ? x_row_stride_elems : min_stride;
    const std::int64_t zs = (z_row_stride_elems > 0) ? z_row_stride_elems : min_stride;
    const std::int64_t ys = (y_row_stride_elems > 0) ? y_row_stride_elems : min_stride;
    if (xs < min_stride || ys < min_stride || (z_ptr != nullptr && zs < min_stride)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if ((xs & 7LL) != 0LL || (ys & 7LL) != 0LL || (z_ptr != nullptr && (zs & 7LL) != 0LL) ||
        !ptr_aligned16(x_ptr) || !ptr_aligned16(w_ptr) || !ptr_aligned16(y_ptr) ||
        (z_ptr != nullptr && !ptr_aligned16(z_ptr))) {
        return FLASH_QLA_STATUS_UNSUPPORTED;
    }
    return flashqla::gfx938::decode::launch_rmsnorm_gated_bf16(
        x_ptr, z_ptr, w_ptr, y_ptr, num_rows, num_heads, head_dim,
        w_is_fp32, w_per_head_shared, norm_before_gate, eps, xs, zs, ys, stream);
}

int flash_qla_rmsnorm_gated_quant_fp8(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* q_out_ptr,
    float* scale_out_ptr,
    int64_t num_rows,
    int num_heads,
    int head_dim,
    int w_is_fp32,
    int w_per_head_shared,
    int norm_before_gate,
    int fp8_is_fnuz,
    float eps,
    float fp8_max,
    float min_scale,
    int64_t x_row_stride_elems,
    int64_t z_row_stride_elems,
    int64_t q_row_stride_elems,
    hipStream_t stream) {
    using flashqla::gfx938::ptr_aligned16;
    if (num_rows < 0 || num_heads <= 0 || head_dim <= 0 || !std::isfinite(eps) || eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (head_dim != 128) return FLASH_QLA_STATUS_UNSUPPORTED;
    if (num_rows == 0) return FLASH_QLA_STATUS_SUCCESS;
    if (!x_ptr || !w_ptr || !q_out_ptr || !scale_out_ptr) return FLASH_QLA_STATUS_INVALID_VALUE;
    const std::int64_t min_stride = static_cast<std::int64_t>(num_heads) * 128LL;
    const std::int64_t xs = (x_row_stride_elems > 0) ? x_row_stride_elems : min_stride;
    const std::int64_t zs = (z_row_stride_elems > 0) ? z_row_stride_elems : min_stride;
    const std::int64_t qs = (q_row_stride_elems > 0) ? q_row_stride_elems : min_stride;
    if (xs < min_stride || qs < min_stride || (z_ptr != nullptr && zs < min_stride)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if ((xs & 7LL) != 0LL || (qs & 15LL) != 0LL || (z_ptr != nullptr && (zs & 7LL) != 0LL) ||
        !ptr_aligned16(x_ptr) || !ptr_aligned16(w_ptr) || !ptr_aligned16(q_out_ptr) ||
        (z_ptr != nullptr && !ptr_aligned16(z_ptr))) {
        return FLASH_QLA_STATUS_UNSUPPORTED;
    }
    const bool is_fnuz = (fp8_is_fnuz != 0);
    const float fmax_cap = is_fnuz ? 240.0F : 448.0F;
    const float eff_fp8_max = (fp8_max > 0.0F && std::isfinite(fp8_max))
        ? std::fmin(fp8_max, fmax_cap) : fmax_cap;
    const float eff_min_scale = (min_scale > 0.0F && std::isfinite(min_scale)) ? min_scale : 1.0e-12F;
    return flashqla::gfx938::decode::launch_rmsnorm_gated_quant_fp8(
        x_ptr, z_ptr, w_ptr, q_out_ptr, scale_out_ptr, num_rows, num_heads, head_dim,
        w_is_fp32, w_per_head_shared, norm_before_gate, fp8_is_fnuz, eps,
        eff_fp8_max, eff_min_scale, xs, zs, qs, stream);
}

// --- Lifecycle & Status ---
void flash_qla_release_caches(void) {
    // Guard against ROCm 7 / DTK shutdown teardown races (calling hipDeviceSynchronize
    // or hipFree when no HIP device context is active or HSA is already torn down).
    int cur_dev = -1;
    if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev < 0) {
        return;
    }
    if (flashqla::gfx938::g_hip_cache_touched.exchange(false, std::memory_order_acq_rel)) {
        (void)hipDeviceSynchronize();
        flashqla::gfx938::release_fwd_auto_workspaces();
        flashqla::gfx938::release_cached_cp_meta();
        flashqla::gfx938::release_upload_ring();
    }
    flashqla::gfx938::decode::release_super_decode_caches();
}

const char* flash_qla_status_string(int status) {
    switch (status) {
        case FLASH_QLA_STATUS_SUCCESS: return "FLASH_QLA_STATUS_SUCCESS";
        case FLASH_QLA_STATUS_INVALID_VALUE: return "FLASH_QLA_STATUS_INVALID_VALUE";
        case FLASH_QLA_STATUS_UNSUPPORTED: return "FLASH_QLA_STATUS_UNSUPPORTED";
        case FLASH_QLA_STATUS_HIP_ERROR: return "FLASH_QLA_STATUS_HIP_ERROR";
        default: return "FLASH_QLA_STATUS_UNKNOWN";
    }
}

}  // extern "C"
