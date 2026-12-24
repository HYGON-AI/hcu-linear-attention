// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "common/autocp_plan.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace hcu_la::common {
namespace {

bool reject(AutoCpPlan* plan,
            std::string* error_message,
            const char* message) {
    if (plan != nullptr) {
        *plan = {};
    }
    if (error_message != nullptr) {
        *error_message = message;
    }
    return false;
}

int ceil_div_positive(std::int64_t value, int divisor) {
    return static_cast<int>((value + divisor - 1) / divisor);
}

int nearest_power_of_two(float value) {
    if (!(value > 1.0F) || !std::isfinite(value)) {
        return 1;
    }
    const float rounded_exponent = std::round(std::log2(value));
    const int exponent = static_cast<int>(rounded_exponent);
    if (exponent >= 30) {
        return 1 << 30;
    }
    return 1 << std::max(exponent, 0);
}

}  // namespace

bool build_auto_cp_plan(
    const std::int64_t* cu_seqlens_host,
    int raw_num_sequences,
    const AutoCpConfig& config,
    AutoCpPlan* plan,
    std::string* error_message) {
    if (plan == nullptr) {
        return reject(plan, error_message, "plan must be non-null");
    }
    *plan = {};
    if (cu_seqlens_host == nullptr) {
        return reject(plan, error_message,
                      "host cu_seqlens must be non-null");
    }
    // C32 topology feeds the C32 semantic bridge, which expands each logical
    // chunk into one padded C64 execution record. Keep every other size closed
    // until a matching source route exists.
    if (raw_num_sequences <= 0 ||
        (config.chunk_size != 32 && config.chunk_size != 64) ||
        config.num_value_heads <= 0 || config.compute_units <= 0 ||
        config.min_local_chunks <= 0 ||
        !(config.locality_scale > 0.0F) ||
        !std::isfinite(config.locality_scale) ||
        (config.force_enable && config.force_disable)) {
        return reject(plan, error_message,
                      "invalid Auto-CP configuration (chunk_size must be 32 or 64)");
    }
    if (cu_seqlens_host[0] != 0) {
        return reject(plan, error_message,
                      "packed cu_seqlens must start at zero");
    }

    std::vector<int> raw_chunks(static_cast<std::size_t>(raw_num_sequences));
    std::int64_t total_chunks64 = 0;
    int max_raw_chunks = 0;
    for (int sequence = 0; sequence < raw_num_sequences; ++sequence) {
        const std::int64_t start = cu_seqlens_host[sequence];
        const std::int64_t end = cu_seqlens_host[sequence + 1];
        if (start < 0 || end <= start) {
            return reject(plan, error_message,
                          "cu_seqlens must be strictly increasing");
        }
        const std::int64_t length = end - start;
        if (length >
            static_cast<std::int64_t>(std::numeric_limits<int>::max()) *
                config.chunk_size) {
            return reject(plan, error_message,
                          "sequence has too many chunks for int32 metadata");
        }
        const int chunks = ceil_div_positive(length, config.chunk_size);
        raw_chunks[static_cast<std::size_t>(sequence)] = chunks;
        total_chunks64 += chunks;
        max_raw_chunks = std::max(max_raw_chunks, chunks);
    }
    if (total_chunks64 <= 0 ||
        total_chunks64 > std::numeric_limits<int>::max()) {
        return reject(plan, error_message,
                      "total chunk count does not fit int32 metadata");
    }

    const int total_chunks = static_cast<int>(total_chunks64);
    const float ideal_local_chunks =
        config.locality_scale *
        std::sqrt(static_cast<float>(config.num_value_heads) *
                  static_cast<float>(total_chunks) /
                  static_cast<float>(config.compute_units));
    const int max_local_chunks = std::max(
        config.min_local_chunks, nearest_power_of_two(ideal_local_chunks));
    const float effective_owner_count =
        static_cast<float>(total_chunks) /
        static_cast<float>(max_raw_chunks) *
        static_cast<float>(config.num_value_heads);

    AutoCpPlan candidate;
    candidate.chunk_size = config.chunk_size;
    candidate.raw_num_sequences = raw_num_sequences;
    candidate.raw_cu_seqlens.assign(
        cu_seqlens_host, cu_seqlens_host + raw_num_sequences + 1);
    candidate.total_chunks = total_chunks;
    candidate.max_raw_chunks = max_raw_chunks;
    candidate.max_local_chunks = max_local_chunks;
    candidate.effective_owner_count = effective_owner_count;
    candidate.seq_map_r2c.reserve(
        static_cast<std::size_t>(raw_num_sequences + 1));
    candidate.seq_map_r2c.push_back(0);
    candidate.segment_chunk_offsets.push_back(0);

    const std::int64_t max_local_tokens =
        static_cast<std::int64_t>(max_local_chunks) * config.chunk_size;
    for (int raw_sequence = 0;
         raw_sequence < raw_num_sequences;
         ++raw_sequence) {
        std::int64_t segment_start = cu_seqlens_host[raw_sequence];
        const std::int64_t raw_end = cu_seqlens_host[raw_sequence + 1];
        const bool split =
            raw_chunks[static_cast<std::size_t>(raw_sequence)] >
            max_local_chunks;
        bool first_segment = true;
        do {
            const std::int64_t segment_end =
                split ? std::min(segment_start + max_local_tokens, raw_end)
                      : raw_end;
            candidate.segment_cu_seqlens.push_back(segment_start);
            candidate.seq_map_c2r.push_back(raw_sequence);
            candidate.skip_forward_transfer.push_back(
                segment_end == raw_end ? std::uint8_t{1}
                                       : std::uint8_t{0});
            candidate.skip_backward_transfer.push_back(
                first_segment ? std::uint8_t{1} : std::uint8_t{0});
            const int segment_chunks = ceil_div_positive(
                segment_end - segment_start, config.chunk_size);
            candidate.segment_chunk_offsets.push_back(
                candidate.segment_chunk_offsets.back() + segment_chunks);
            segment_start = segment_end;
            first_segment = false;
        } while (segment_start < raw_end);
        candidate.seq_map_r2c.push_back(
            static_cast<std::int32_t>(candidate.seq_map_c2r.size()));
    }
    candidate.segment_cu_seqlens.push_back(
        cu_seqlens_host[raw_num_sequences]);
    candidate.num_segments =
        static_cast<int>(candidate.seq_map_c2r.size());

    const bool topology_splits =
        candidate.num_segments > candidate.raw_num_sequences;
    const bool heuristic_enables =
        effective_owner_count <= config.short_owner_threshold ||
        (effective_owner_count <= config.long_owner_threshold &&
         max_raw_chunks >= config.long_sequence_chunks);
    candidate.use_auto_cp =
        !config.force_disable && topology_splits &&
        (config.force_enable || heuristic_enables);

    // A disabled plan is deliberately canonicalized to raw sequence topology.
    // This makes the fallback metadata usable without a second special-case
    // builder and guarantees exact non-CP segment ownership.
    if (!candidate.use_auto_cp) {
        candidate.segment_cu_seqlens.assign(
            cu_seqlens_host,
            cu_seqlens_host + raw_num_sequences + 1);
        candidate.segment_chunk_offsets.assign(1, 0);
        candidate.seq_map_c2r.clear();
        candidate.seq_map_r2c.clear();
        candidate.seq_map_r2c.push_back(0);
        candidate.skip_forward_transfer.assign(
            static_cast<std::size_t>(raw_num_sequences), 1);
        candidate.skip_backward_transfer.assign(
            static_cast<std::size_t>(raw_num_sequences), 1);
        for (int sequence = 0;
             sequence < raw_num_sequences;
             ++sequence) {
            candidate.seq_map_c2r.push_back(sequence);
            candidate.segment_chunk_offsets.push_back(
                candidate.segment_chunk_offsets.back() +
                raw_chunks[static_cast<std::size_t>(sequence)]);
            candidate.seq_map_r2c.push_back(sequence + 1);
        }
        candidate.num_segments = raw_num_sequences;
    }

    if (candidate.segment_chunk_offsets.back() != total_chunks) {
        return reject(plan, error_message,
                      "internal Auto-CP chunk topology mismatch");
    }
    *plan = std::move(candidate);
    if (error_message != nullptr) {
        error_message->clear();
    }
    return true;
}

}  // namespace hcu_la::common
