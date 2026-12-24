// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hcu_la::common {

inline constexpr int kNativeC32TokenRows = 32;
inline constexpr int kCpCorrectStatePanel = 64;
inline constexpr int kCpCorrectStateRowTiles = kCpCorrectStatePanel / 32;
static_assert(kNativeC32TokenRows == 32 && kCpCorrectStateRowTiles == 2);

struct AutoCpConfig {
    int chunk_size = 32;
    int num_value_heads = 1;
    int compute_units = 48;
    int min_local_chunks = 4;
    float locality_scale = 3.0F;
    float short_owner_threshold = 40.0F;
    float long_owner_threshold = 56.0F;
    int long_sequence_chunks = 128;
    bool force_enable = false;
    bool force_disable = false;
};

struct AutoCpPlan {
    int chunk_size = 32;
    bool use_auto_cp = false;
    int raw_num_sequences = 0;
    int num_segments = 0;
    int total_chunks = 0;
    int max_raw_chunks = 0;
    int max_local_chunks = 0;
    float effective_owner_count = 0.0F;

    std::vector<std::int64_t> raw_cu_seqlens;
    std::vector<std::int64_t> segment_cu_seqlens;
    std::vector<std::int64_t> segment_chunk_offsets;
    std::vector<std::int32_t> seq_map_c2r;
    std::vector<std::int32_t> seq_map_r2c;
    std::vector<std::uint8_t> skip_forward_transfer;
    std::vector<std::uint8_t> skip_backward_transfer;
};

bool build_auto_cp_plan(
    const std::int64_t* cu_seqlens_host,
    int raw_num_sequences,
    const AutoCpConfig& config,
    AutoCpPlan* plan,
    std::string* error_message = nullptr);

inline bool c32_auto_cp_chunk_grid_valid(
    int raw_num_sequences,
    int num_segments,
    int total_chunks,
    const std::int64_t* raw_cu_seqlens,
    std::size_t raw_cu_count,
    const std::int64_t* segment_cu_seqlens,
    std::size_t segment_cu_count,
    const std::int64_t* segment_chunk_offsets,
    std::size_t segment_chunk_count,
    const std::int32_t* seq_map_c2r,
    std::size_t seq_map_c2r_count,
    const std::int32_t* seq_map_r2c,
    std::size_t seq_map_r2c_count) {
    if (raw_num_sequences <= 0 || num_segments <= raw_num_sequences ||
        total_chunks <= 0 || raw_cu_seqlens == nullptr ||
        segment_cu_seqlens == nullptr || segment_chunk_offsets == nullptr ||
        seq_map_c2r == nullptr || seq_map_r2c == nullptr ||
        raw_cu_count != static_cast<std::size_t>(raw_num_sequences) + 1 ||
        segment_cu_count != static_cast<std::size_t>(num_segments) + 1 ||
        segment_chunk_count != static_cast<std::size_t>(num_segments) + 1 ||
        seq_map_c2r_count != static_cast<std::size_t>(num_segments) ||
        seq_map_r2c_count != static_cast<std::size_t>(raw_num_sequences) + 1 ||
        raw_cu_seqlens[0] != 0 || segment_cu_seqlens[0] != 0 ||
        segment_chunk_offsets[0] != 0 ||
        segment_chunk_offsets[num_segments] != total_chunks ||
        seq_map_r2c[0] != 0 || seq_map_r2c[raw_num_sequences] != num_segments ||
        raw_cu_seqlens[raw_num_sequences] != segment_cu_seqlens[num_segments]) {
        return false;
    }
    std::int64_t expected_chunk = 0;
    for (int raw = 0; raw < raw_num_sequences; ++raw) {
        const std::int64_t raw_start = raw_cu_seqlens[raw];
        const std::int64_t raw_end = raw_cu_seqlens[raw + 1];
        const int first_seg = seq_map_r2c[raw];
        const int end_seg = seq_map_r2c[raw + 1];
        if (raw_end <= raw_start || first_seg < 0 || end_seg <= first_seg ||
            end_seg > num_segments || segment_cu_seqlens[first_seg] != raw_start ||
            segment_cu_seqlens[end_seg] != raw_end) {
            return false;
        }
        for (int seg = first_seg; seg < end_seg; ++seg) {
            const std::int64_t seg_start = segment_cu_seqlens[seg];
            const std::int64_t seg_end = segment_cu_seqlens[seg + 1];
            const std::int64_t seg_len = seg_end - seg_start;
            const std::int64_t seg_chunks = (seg_len + 31) / 32;
            if (seq_map_c2r[seg] != raw || seg_len <= 0 ||
                ((seg_start - raw_start) % 32) != 0 ||
                (seg + 1 < end_seg && (seg_len % 32) != 0) ||
                segment_chunk_offsets[seg] != expected_chunk ||
                segment_chunk_offsets[seg + 1] != expected_chunk + seg_chunks) {
                return false;
            }
            expected_chunk += seg_chunks;
        }
    }
    return expected_chunk == total_chunks;
}

}  // namespace hcu_la::common
