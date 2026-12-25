// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace flashqla_test {

inline std::uint32_t sha256_rotate_right(std::uint32_t value,
                                         unsigned int count) {
    return (value >> count) | (value << (32U - count));
}

inline void sha256_transform(std::uint32_t state[8],
                             const unsigned char block[64]) {
    static constexpr std::uint32_t kRoundConstants[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
        0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
        0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
        0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
        0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
    };
    std::uint32_t words[64]{};
    for (unsigned int index = 0; index < 16; ++index) {
        const unsigned int offset = index * 4;
        words[index] = (static_cast<std::uint32_t>(block[offset]) << 24) |
                       (static_cast<std::uint32_t>(block[offset + 1]) << 16) |
                       (static_cast<std::uint32_t>(block[offset + 2]) << 8) |
                       static_cast<std::uint32_t>(block[offset + 3]);
    }
    for (unsigned int index = 16; index < 64; ++index) {
        const std::uint32_t s0 =
            sha256_rotate_right(words[index - 15], 7) ^
            sha256_rotate_right(words[index - 15], 18) ^
            (words[index - 15] >> 3);
        const std::uint32_t s1 =
            sha256_rotate_right(words[index - 2], 17) ^
            sha256_rotate_right(words[index - 2], 19) ^
            (words[index - 2] >> 10);
        words[index] = words[index - 16] + s0 + words[index - 7] + s1;
    }

    std::uint32_t a = state[0];
    std::uint32_t b = state[1];
    std::uint32_t c = state[2];
    std::uint32_t d = state[3];
    std::uint32_t e = state[4];
    std::uint32_t f = state[5];
    std::uint32_t g = state[6];
    std::uint32_t h = state[7];
    for (unsigned int index = 0; index < 64; ++index) {
        const std::uint32_t sum1 =
            sha256_rotate_right(e, 6) ^ sha256_rotate_right(e, 11) ^
            sha256_rotate_right(e, 25);
        const std::uint32_t choose = (e & f) ^ (~e & g);
        const std::uint32_t temp1 =
            h + sum1 + choose + kRoundConstants[index] + words[index];
        const std::uint32_t sum0 =
            sha256_rotate_right(a, 2) ^ sha256_rotate_right(a, 13) ^
            sha256_rotate_right(a, 22);
        const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t temp2 = sum0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

inline std::string sha256_hex(const void* input, std::size_t size) {
    std::uint32_t state[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    const auto* bytes = static_cast<const unsigned char*>(input);
    const std::size_t full_blocks = size / 64;
    for (std::size_t index = 0; index < full_blocks; ++index) {
        sha256_transform(state, bytes + index * 64);
    }

    unsigned char tail[128]{};
    const std::size_t remainder = size % 64;
    if (remainder != 0) {
        std::memcpy(tail, bytes + full_blocks * 64, remainder);
    }
    tail[remainder] = 0x80U;
    const std::size_t tail_size = remainder < 56 ? 64 : 128;
    const std::uint64_t bit_length = static_cast<std::uint64_t>(size) * 8U;
    for (unsigned int byte = 0; byte < 8; ++byte) {
        tail[tail_size - 1 - byte] =
            static_cast<unsigned char>(bit_length >> (byte * 8));
    }
    sha256_transform(state, tail);
    if (tail_size == 128) {
        sha256_transform(state, tail + 64);
    }

    static constexpr char kHex[] = "0123456789abcdef";
    char output[64];
    for (unsigned int word = 0; word < 8; ++word) {
        for (unsigned int nibble = 0; nibble < 8; ++nibble) {
            const unsigned int shift = 28 - nibble * 4;
            output[word * 8 + nibble] =
                kHex[(state[word] >> shift) & 0x0fU];
        }
    }
    return std::string(output, sizeof(output));
}

struct JsonSpan {
    std::size_t begin;
    std::size_t end;
};

inline void json_skip_space(const std::string& text, std::size_t* position) {
    while (*position < text.size() &&
           (text[*position] == ' ' || text[*position] == '\t' ||
            text[*position] == '\r' || text[*position] == '\n')) {
        ++*position;
    }
}

inline bool json_root_object_span(const std::string& text, JsonSpan* root) {
    std::size_t begin = 0;
    json_skip_space(text, &begin);
    std::size_t end = text.size();
    while (end > begin &&
           (text[end - 1] == ' ' || text[end - 1] == '\t' ||
            text[end - 1] == '\r' || text[end - 1] == '\n')) {
        --end;
    }
    if (begin >= end || text[begin] != '{' || text[end - 1] != '}') {
        return false;
    }
    root->begin = begin;
    root->end = end;
    return true;
}

inline bool json_string_span(const std::string& text, std::size_t begin,
                             std::size_t* end) {
    if (begin >= text.size() || text[begin] != '"') return false;
    bool escaped = false;
    for (std::size_t position = begin + 1; position < text.size(); ++position) {
        const char value = text[position];
        if (escaped) {
            escaped = false;
        } else if (value == '\\') {
            escaped = true;
        } else if (value == '"') {
            *end = position + 1;
            return true;
        }
    }
    return false;
}

inline bool json_value_span(const std::string& text, std::size_t begin,
                            std::size_t* end) {
    if (begin >= text.size()) return false;
    if (text[begin] == '"') return json_string_span(text, begin, end);
    if (text[begin] == '{' || text[begin] == '[') {
        char closers[128]{};
        std::size_t depth = 0;
        bool in_string = false;
        bool escaped = false;
        for (std::size_t position = begin; position < text.size(); ++position) {
            const char value = text[position];
            if (in_string) {
                if (escaped) {
                    escaped = false;
                } else if (value == '\\') {
                    escaped = true;
                } else if (value == '"') {
                    in_string = false;
                }
                continue;
            }
            if (value == '"') {
                in_string = true;
            } else if (value == '{' || value == '[') {
                if (depth == sizeof(closers)) return false;
                closers[depth++] = value == '{' ? '}' : ']';
            } else if (value == '}' || value == ']') {
                if (depth == 0 || closers[depth - 1] != value) return false;
                --depth;
                if (depth == 0) {
                    *end = position + 1;
                    return true;
                }
            }
        }
        return false;
    }
    std::size_t position = begin;
    while (position < text.size() && text[position] != ',' &&
           text[position] != '}' && text[position] != ']') {
        ++position;
    }
    while (position > begin &&
           (text[position - 1] == ' ' || text[position - 1] == '\t' ||
            text[position - 1] == '\r' || text[position - 1] == '\n')) {
        --position;
    }
    if (position == begin) return false;
    *end = position;
    return true;
}

inline bool json_object_member_span(const std::string& text, JsonSpan object,
                                    const char* key, JsonSpan* member) {
    if (object.begin >= object.end || object.end > text.size() ||
        text[object.begin] != '{' || text[object.end - 1] != '}') {
        return false;
    }
    std::size_t position = object.begin + 1;
    bool found = false;
    while (position < object.end - 1) {
        json_skip_space(text, &position);
        if (position >= object.end - 1 || text[position] == '}') return found;
        const std::size_t key_begin = position;
        std::size_t key_end = 0;
        if (!json_string_span(text, key_begin, &key_end)) return false;
        const bool match =
            key_end - key_begin == std::strlen(key) + 2 &&
            text.compare(key_begin + 1, std::strlen(key), key) == 0;
        position = key_end;
        json_skip_space(text, &position);
        if (position >= object.end - 1 || text[position] != ':') return false;
        ++position;
        json_skip_space(text, &position);
        const std::size_t value_begin = position;
        std::size_t value_end = 0;
        if (!json_value_span(text, value_begin, &value_end) ||
            value_end > object.end - 1) {
            return false;
        }
        if (match) {
            if (found) return false;
            member->begin = value_begin;
            member->end = value_end;
            found = true;
        }
        position = value_end;
        json_skip_space(text, &position);
        if (position < object.end - 1 && text[position] == ',') {
            ++position;
        } else if (position < object.end - 1 && text[position] != '}') {
            return false;
        }
    }
    return found;
}

inline bool json_string_equals(const std::string& text, JsonSpan value,
                               const std::string& expected) {
    return value.begin < value.end && value.end <= text.size() &&
           text[value.begin] == '"' && text[value.end - 1] == '"' &&
           value.end - value.begin == expected.size() + 2 &&
           text.compare(value.begin + 1, expected.size(), expected) == 0;
}

inline bool sha256_pin_matches(const std::string& actual,
                               const char* expected) {
    return expected != nullptr && std::strlen(expected) == 64 &&
           actual == expected;
}

inline bool manifest_has_sha256(const std::string& manifest,
                                const char* file_name,
                                const std::string& actual_hash) {
    JsonSpan root{};
    JsonSpan outputs{};
    JsonSpan file_record{};
    JsonSpan digest{};
    return json_root_object_span(manifest, &root) &&
           json_object_member_span(manifest, root, "outputs", &outputs) &&
           json_object_member_span(manifest, outputs, file_name, &file_record) &&
           json_object_member_span(manifest, file_record, "sha256", &digest) &&
           json_string_equals(manifest, digest, actual_hash);
}

inline bool manifest_has_reference_source_sha256(
    const std::string& manifest, const char* field, const char* expected_hash) {
    JsonSpan root{};
    JsonSpan sources{};
    JsonSpan digest{};
    return json_root_object_span(manifest, &root) &&
           json_object_member_span(manifest, root, "reference_sources", &sources) &&
           json_object_member_span(manifest, sources, field, &digest) &&
           json_string_equals(manifest, digest, expected_hash);
}

inline bool manifest_shape_bool_equals(
    const std::string& manifest, const char* field, bool expected) {
    JsonSpan root{}, shape{}, value{};
    return json_root_object_span(manifest, &root) &&
           json_object_member_span(manifest, root, "shape", &shape) &&
           json_object_member_span(manifest, shape, field, &value) &&
           manifest.substr(value.begin, value.end-value.begin) ==
               (expected ? "true" : "false");
}

inline bool manifest_has_frozen_reference_sources(
    const std::string& manifest) {
    const bool historical =
        (manifest_has_reference_source_sha256(manifest, "generator_sha256",
            "c4540ce1e810c2d943a50f523b917abcb08a874c6fa38defdce5aa0898e41caf") ||
         manifest_has_reference_source_sha256(manifest, "generator_sha256",
            "d66524fde798de3e70b82563aa39be4495de806c0edec85b3d8c37ec0c9fb68b")) &&
        manifest_has_reference_source_sha256(manifest, "official_h_model_source_sha256",
            "778ec6b3cf3dde3a2b28c1f658a024c64042fb5ec1f884bc834e870d2938074d");
    const bool current =
        manifest_has_reference_source_sha256(manifest, "generator_sha256",
            "45f34c4f49184fcc3429ff512208b09a59b79f038910716207d200676a7c5f42") &&
        manifest_has_reference_source_sha256(manifest, "full_output_policy_sha256",
            "938e3d3f5e3159538690b9baf4978965cdc2dc977024b3811a3b305c7d6ca2d1") &&
        manifest_has_reference_source_sha256(manifest, "official_h_model_source_sha256",
            "1e6172d16ab5ec1139cd4086daad68667f7a88167af18d0fe23279831e134859");
    return (historical || current) &&
        manifest_has_reference_source_sha256(manifest, "fp64_oracle_sha256",
            "5bc480e430b32d5333ec943ce43b825ebdcbe4545e845fabbfff1dedf0b8c86f") &&
        manifest_has_reference_source_sha256(manifest, "mixed_b32_oracle_sha256",
            "5bc480e430b32d5333ec943ce43b825ebdcbe4545e845fabbfff1dedf0b8c86f");
}

}  // namespace flashqla_test
