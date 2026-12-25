// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 architecture dispatch & shared host/device contracts.
// Decouples pure-C ABI validation/workspace/Auto-CP planning
// (src/gfx938/flash_gfx938_api.cpp) from the 3 kernel modules:
//   - include/gfx938/decode_gfx938.h   (Decode, Super Decode, RMSNormGated, QK L2Norm)
//   - include/gfx938/prefill_gfx938.h  (Chunk-32 AG + Fused H/O + Auto-CP Prefill)
//   - include/gfx938/bwd_gfx938.h      (Backward module)

#pragma once

#include "ops/gdn/gfx936-gfx938/gdn_internal_api.h"

#include <cstddef>
#include <cstdint>

namespace flashqla::gfx938 {

// Canonical GDN head geometry for FlashQLA C32.
inline constexpr int kChunkTokens = 32;
inline constexpr int kKeyDim = 128;
inline constexpr int kValDim = 128;
inline constexpr int kStateElems = kKeyDim * kValDim;  // 16384
inline constexpr float kInvSqrt128 = 0.08838834764831844F;  // 1 / sqrt(128)

// Internal bitmask flags for FwdPagedState::state_flags.
inline constexpr int kFwdStateFlagIdxI32 = 1 << 0;
inline constexpr int kFwdStateFlagPagedInit = 1 << 1;
inline constexpr int kFwdStateFlagPagedHt = 1 << 2;
inline constexpr int kFwdStateFlagInitBf16 = 1 << 3;
inline constexpr int kFwdStateFlagHtBf16 = 1 << 4;
inline constexpr int kFwdStateFlagVarlenUniformChunks = 1 << 5;

// Resolved forward problem descriptor (validated by flash_gfx938_api.cpp).
struct FwdProblem {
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
    int num_xcds = 1;
    int use_qk_l2norm = 0;
    float scale = 1.0F;
    float l2norm_eps = 1.0e-6F;
    // Strides in BF16 elements between consecutive token rows.
    // 0 means contiguous (num_query_heads * 128 for Q/K, num_value_heads * 128 for V).
    int q_row_stride_elems = 0;
    int k_row_stride_elems = 0;
    int v_row_stride_elems = 0;
};

struct FwdInputs {
    const void* q_ptr = nullptr;            // BF16 [B, T, Hq, 128] (strided if q_row_stride_elems > 0)
    const void* k_ptr = nullptr;            // BF16 [B, T, Hq, 128] (strided if k_row_stride_elems > 0)
    const void* v_ptr = nullptr;            // BF16 [B, T, Hv, 128] (strided if v_row_stride_elems > 0)
    const float* raw_g_ptr = nullptr;       // FP32 [B, T, Hv]
    const float* beta_ptr = nullptr;        // FP32 [B, T, Hv]
    const void* initial_state_ptr = nullptr;// FP32 or BF16 [S or slots, Hv, 128, 128]
    const std::int64_t* cu_seqlens_ptr = nullptr;
    const std::int64_t* chunk_offsets_ptr = nullptr;  // Always non-null when is_varlen != 0
    const std::int32_t* doc_order_ptr = nullptr;      // Optional [num_sequences] LPT (longest-doc-first) map for varlen N >= 2
};

struct FwdOutputs {
    void* a_ptr = nullptr;      // BF16 [B, T, Hv, 32] (caller a_ptr or workspace temp_a)
    float* g_ptr = nullptr;     // FP32 [B, T, Hv] (caller g_ptr or workspace temp_g)
    void* o_ptr = nullptr;      // BF16 [B, T, Hv, 128]
    void* h_ptr = nullptr;      // Optional BF16 [total_chunks, Hv, 128, 128]
    void* ht_ptr = nullptr;     // Optional FP32 or BF16 [S or slots, Hv, 128, 128]
    float* cp_h0_ptr = nullptr; // Optional caller Auto-CP segment initial state cache
    int caller_owns_ag = 0;     // 1 if caller supplied a_ptr & g_ptr (must preserve [B,T,Hv,*] layout)
};

struct FwdPagedState {
    const void* state_indices_ptr = nullptr;
    std::int64_t state_slot_stride_elems = 0;
    std::int64_t slot_limit = 0;
    int state_flags = 0;
};

struct FwdAutoCpDevice {
    int enabled = 0;
    int num_segments = 0;
    const std::int64_t* seg_cu_seqlens = nullptr;     // [num_segments + 1]
    const std::int64_t* seg_chunk_offsets = nullptr;  // [num_segments + 1]
    const std::int64_t* seg_to_raw = nullptr;         // [num_segments]
    const std::int64_t* raw_to_seg = nullptr;         // [raw_seqs + 1]
    const std::int64_t* raw_cu_seqlens = nullptr;     // [raw_seqs + 1]
    const std::int64_t* raw_chunk_offsets = nullptr;  // [raw_seqs + 1]
    float* segment_h0 = nullptr;                      // [num_segments, Hv, 128, 128] FP32
};

struct FwdWorkspaceSlices {
    void* temp_a_bf16 = nullptr;
    float* temp_g_fp32 = nullptr;
    void* q_norm_bf16 = nullptr;      // Contiguous [B, T, Hq, 128] when use_qk_l2norm != 0
    void* k_norm_bf16 = nullptr;      // Contiguous [B, T, Hq, 128] when use_qk_l2norm != 0
    void* prefill_extra_ptr = nullptr;// Owned by prefill module (sized via query_prefill_extra_workspace_bytes)
    std::size_t prefill_extra_bytes = 0;
    const std::int32_t* lpt_doc_order = nullptr;  // Optional [num_sequences] LPT (longest-doc-first) permutation for varlen N >= 2
};

// Maximum number of packed varlen documents supported by single-CTA device LPT sort.
inline constexpr int kMaxLptVarlenDocs = 1024;

// Launches a 1-wave device-side LPT (longest-document-first) sort of `cu_seqlens[0..num_sequences]`
// into `doc_order_out[0..num_sequences-1]` (stable tie-break by doc id, zero host sync, HIP-Graph safe).
// Shared by Prefill (`launch_fwd_common`) and Backward (`flash_bwd_gfx938.cpp`).
hipError_t launch_build_varlen_lpt_order(
    const std::int64_t* cu_seqlens_dev,
    int num_sequences,
    std::int32_t* doc_order_out_dev,
    hipStream_t stream);

// Cached device CU count query (safe fallback if HIP device query fails).
int resolve_device_cu_count();

// Clamp / auto-detect num_xcds for current gfx938/gfx936 device.
int resolve_device_num_xcds(int requested_num_xcds);

// Single source of truth for gfx936/gfx938 Auto-CP segment split factor `k >= 1`
// (shared by FWD, flash_qla_cp_cache_bytes, and BWD cp_h0 cache reuse).
int choose_fast_cp_split_gfx938(
    int raw_seqs,
    int chunks_per_seq,
    int num_value_heads,
    int persistent_blocks);

// Record that a persistent HIP cache buffer (workspace, cp_meta, sdec scratch) was
// allocated so flash_qla_release_caches() synchronizes cleanly before teardown.
void mark_hip_cache_touched();

// Transient host-to-device upload helper safe under HIP Graph Capture.
hipError_t upload_transient_h2d(
    void* dst_dev,
    const void* src_host,
    std::size_t bytes,
    hipStream_t stream);

}  // namespace flashqla::gfx938
