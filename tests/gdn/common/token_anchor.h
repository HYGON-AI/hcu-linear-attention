// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Pure host FP64 token-recurrence reference oracle for FWD full-5 and BWD full-9.

#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace gdn_token {

using I = std::int64_t;

struct Shape {
    int hq;
    int hv;
    int seq;
    int vk;
    I tokens;
    I chunks;
    double scale;
};

inline double bf16_bits_to_f64(std::uint16_t u) {
    std::uint32_t w = static_cast<std::uint32_t>(u) << 16;
    float x = 0.0F;
    __builtin_memcpy(&x, &w, 4);
    return static_cast<double>(x);
}

inline void cpu_ag_seq_head(
    const Shape& z,
    const std::uint16_t* k,
    const float* beta,
    const float* raw_g,
    const I* cu,
    int seq,
    int head,
    double* a_out,
    double* g_out) {
    const I left = cu[seq], right = cu[seq + 1];
    const int qh = head / (z.hv / z.hq);
    double gram[1024]{};
    for (I t0 = left; t0 < right; t0 += 32) {
        const int n = static_cast<int>(right - t0 > 32 ? 32 : right - t0);
        for (int i = 0; i < n * 32; ++i) {
            const int r = i / 32, c = i % 32;
            double sum = 0.0;
            if (c < r) {
                const auto* kr = k + ((t0 + r) * z.hq + qh) * 128;
                const auto* kc = k + ((t0 + c) * z.hq + qh) * 128;
                for (int d = 0; d < 128; ++d) {
                    sum += bf16_bits_to_f64(kr[d]) * bf16_bits_to_f64(kc[d]);
                }
            }
            gram[i] = static_cast<double>(beta[(t0 + r) * z.hv + head]) * sum;
        }
        for (int c = 0; c < 32; ++c) {
            for (int r = 0; r < n; ++r) {
                double val = 0.0;
                if (r == c) {
                    val = 1.0;
                } else if (r > c) {
                    for (int j = c; j < r; ++j) {
                        val -= gram[r * 32 + j] * a_out[((t0 + j) * z.hv + head) * 32 + c];
                    }
                }
                a_out[((t0 + r) * z.hv + head) * 32 + c] = val;
            }
        }
        double gsum = 0.0;
        for (int r = 0; r < n; ++r) {
            gsum += static_cast<double>(raw_g[(t0 + r) * z.hv + head]);
            g_out[(t0 + r) * z.hv + head] = gsum;
        }
    }
}

inline void cpu_forward_all(
    const Shape& z,
    const std::uint16_t* q,
    const std::uint16_t* k,
    const std::uint16_t* v,
    const float* beta,
    const float* raw_g,
    const float* h0,
    const I* cu,
    const I* co,
    std::vector<double>& a_out,
    std::vector<double>& g_out,
    std::vector<double>& o_out,
    std::vector<double>& h_chk_out,
    std::vector<double>& ht_out) {
    a_out.assign(static_cast<std::size_t>(z.tokens) * z.hv * 32, 0.0);
    g_out.assign(static_cast<std::size_t>(z.tokens) * z.hv, 0.0);
    o_out.assign(static_cast<std::size_t>(z.tokens) * z.hv * 128, 0.0);
    h_chk_out.assign(static_cast<std::size_t>(z.chunks) * z.hv * 16384, 0.0);
    ht_out.assign(static_cast<std::size_t>(z.seq) * z.hv * 16384, 0.0);

    std::vector<double> H(16384, 0.0);
    std::vector<double> res(128, 0.0);
    for (int s = 0; s < z.seq; ++s) {
        const I l = cu[s], r = cu[s + 1], c0 = co[s];
        for (int head = 0; head < z.hv; ++head) {
            cpu_ag_seq_head(z, k, beta, raw_g, cu, s, head, a_out.data(), g_out.data());
            const I w = static_cast<I>(s) * z.hv + head;
            const int qh = head / (z.hv / z.hq);
            for (int i = 0; i < 16384; ++i) {
                const int j = z.vk ? (i % 128) * 128 + (i / 128) : i;
                H[i] = h0 ? static_cast<double>(h0[w * 16384 + j]) : 0.0;
            }
            for (I t = l; t < r; ++t) {
                const I slot = t * z.hv + head;
                const I qs = (t * z.hq + qh) * 128;
                const I ck = ((c0 + (t - l) / 32) * z.hv + head) * 16384;
                const double alpha = std::exp(static_cast<double>(raw_g[slot]));
                const double bval = static_cast<double>(beta[slot]);
                if ((t - l) % 32 == 0) {
                    for (int i = 0; i < 16384; ++i) {
                        const int j = z.vk ? (i % 128) * 128 + (i / 128) : i;
                        h_chk_out[ck + j] = H[i];
                    }
                }
                for (int dv = 0; dv < 128; ++dv) {
                    double dot = 0.0;
                    for (int dk = 0; dk < 128; ++dk) {
                        dot += bf16_bits_to_f64(k[qs + dk]) * (alpha * H[dk * 128 + dv]);
                    }
                    res[dv] = bf16_bits_to_f64(v[slot * 128 + dv]) - dot;
                }
                for (int dk = 0; dk < 128; ++dk) {
                    const double kv = bf16_bits_to_f64(k[qs + dk]);
                    for (int dv = 0; dv < 128; ++dv) {
                        H[dk * 128 + dv] = alpha * H[dk * 128 + dv] + kv * (bval * res[dv]);
                    }
                }
                for (int dv = 0; dv < 128; ++dv) {
                    double od = 0.0;
                    for (int dk = 0; dk < 128; ++dk) {
                        od += bf16_bits_to_f64(q[qs + dk]) * H[dk * 128 + dv];
                    }
                    o_out[slot * 128 + dv] = z.scale * od;
                }
            }
            for (int i = 0; i < 16384; ++i) {
                const int j = z.vk ? (i % 128) * 128 + (i / 128) : i;
                ht_out[w * 16384 + j] = H[i];
            }
        }
    }
}

inline void cpu_backward_all(
    const Shape& z,
    const std::uint16_t* q,
    const std::uint16_t* k,
    const std::uint16_t* v,
    const std::uint16_t* dout,
    const float* beta,
    const float* raw_g,
    const float* h0,
    const float* dht,
    const I* cu,
    const I* co,
    std::vector<double>& dq_out,
    std::vector<double>& dk_out,
    std::vector<double>& dv_out,
    std::vector<double>& dbeta_out,
    std::vector<double>& dg_out,
    std::vector<double>& dh0_out,
    std::vector<double>& a_out,
    std::vector<double>& g_out,
    std::vector<double>& h_chk_out) {
    dq_out.assign(static_cast<std::size_t>(z.tokens) * z.hq * 128, 0.0);
    dk_out.assign(static_cast<std::size_t>(z.tokens) * z.hq * 128, 0.0);
    dv_out.assign(static_cast<std::size_t>(z.tokens) * z.hv * 128, 0.0);
    dbeta_out.assign(static_cast<std::size_t>(z.tokens) * z.hv, 0.0);
    dg_out.assign(static_cast<std::size_t>(z.tokens) * z.hv, 0.0);
    dh0_out.assign(static_cast<std::size_t>(z.seq) * z.hv * 16384, 0.0);
    a_out.assign(static_cast<std::size_t>(z.tokens) * z.hv * 32, 0.0);
    g_out.assign(static_cast<std::size_t>(z.tokens) * z.hv, 0.0);
    h_chk_out.assign(static_cast<std::size_t>(z.chunks) * z.hv * 16384, 0.0);

    std::vector<double> dq_head(static_cast<std::size_t>(z.tokens) * z.hv * 128, 0.0);
    std::vector<double> dk_head(static_cast<std::size_t>(z.tokens) * z.hv * 128, 0.0);
    std::vector<double> residual(static_cast<std::size_t>(z.tokens) * z.hv * 128, 0.0);
    std::vector<double> h_kv(static_cast<std::size_t>(z.chunks) * z.hv * 16384, 0.0);
    std::vector<double> H(16384, 0.0), D(16384, 0.0), tmp(256, 0.0);

    for (int s = 0; s < z.seq; ++s) {
        const I l = cu[s], r = cu[s + 1], c0 = co[s];
        for (int head = 0; head < z.hv; ++head) {
            cpu_ag_seq_head(z, k, beta, raw_g, cu, s, head, a_out.data(), g_out.data());
            const I w = static_cast<I>(s) * z.hv + head;
            const int qh = head / (z.hv / z.hq);
            for (int i = 0; i < 16384; ++i) {
                const int j = z.vk ? (i % 128) * 128 + (i / 128) : i;
                H[i] = h0 ? static_cast<double>(h0[w * 16384 + j]) : 0.0;
                D[i] = dht ? static_cast<double>(dht[w * 16384 + j]) : 0.0;
            }
            for (I t = l; t < r; ++t) {
                const I slot = t * z.hv + head;
                const I qs = (t * z.hq + qh) * 128;
                const I ck = ((c0 + (t - l) / 32) * z.hv + head) * 16384;
                const double alpha = std::exp(static_cast<double>(raw_g[slot]));
                const double bval = static_cast<double>(beta[slot]);
                if ((t - l) % 32 == 0) {
                    for (int i = 0; i < 16384; ++i) {
                        h_kv[ck + i] = H[i];
                        const int j = z.vk ? (i % 128) * 128 + (i / 128) : i;
                        h_chk_out[ck + j] = H[i];
                    }
                }
                for (int dv = 0; dv < 128; ++dv) {
                    double dot = 0.0;
                    for (int dk = 0; dk < 128; ++dk) {
                        dot += bf16_bits_to_f64(k[qs + dk]) * (alpha * H[dk * 128 + dv]);
                    }
                    residual[slot * 128 + dv] = bf16_bits_to_f64(v[slot * 128 + dv]) - dot;
                }
                for (int dk = 0; dk < 128; ++dk) {
                    const double kv = bf16_bits_to_f64(k[qs + dk]);
                    for (int dv = 0; dv < 128; ++dv) {
                        H[dk * 128 + dv] = alpha * H[dk * 128 + dv] + kv * (bval * residual[slot * 128 + dv]);
                    }
                }
            }
            for (I t = r; t-- > l;) {
                const I slot = t * z.hv + head;
                const I qs = (t * z.hq + qh) * 128;
                const double alpha = std::exp(static_cast<double>(raw_g[slot]));
                const double bval = static_cast<double>(beta[slot]);
                if (t + 1 < r && (t + 1 - l) % 32 == 0) {
                    const I next = ((c0 + (t + 1 - l) / 32) * z.hv + head) * 16384;
                    for (int i = 0; i < 16384; ++i) H[i] = h_kv[next + i];
                }
                for (int dk = 0; dk < 128; ++dk) {
                    const double qv = bf16_bits_to_f64(q[qs + dk]);
                    for (int dv = 0; dv < 128; ++dv) {
                        D[dk * 128 + dv] += z.scale * qv * bf16_bits_to_f64(dout[slot * 128 + dv]);
                    }
                }
                for (int dv = 0; dv < 128; ++dv) {
                    double dy = 0.0;
                    for (int dk = 0; dk < 128; ++dk) {
                        dy += bf16_bits_to_f64(k[qs + dk]) * D[dk * 128 + dv];
                    }
                    dv_out[slot * 128 + dv] = bval * dy;
                    tmp[dv] = dy * residual[slot * 128 + dv];
                }
                for (int dk = 0; dk < 128; ++dk) {
                    double dq = 0.0, dk1 = 0.0, dk2 = 0.0, dg = 0.0;
                    const double key = bf16_bits_to_f64(k[qs + dk]);
                    for (int dv = 0; dv < 128; ++dv) {
                        const int idx = dk * 128 + dv;
                        const double yv = bval * residual[slot * 128 + dv];
                        const double dvv = dv_out[slot * 128 + dv];
                        const double old = H[idx], p = old - key * yv;
                        const double dh = D[idx], dp = dh - key * dvv;
                        dq += bf16_bits_to_f64(dout[slot * 128 + dv]) * old;
                        dk1 += dh * yv;
                        dk2 += p * dvv;
                        dg += dp * p;
                        H[idx] = p / alpha;
                        D[idx] = alpha * dp;
                    }
                    dq_head[slot * 128 + dk] = z.scale * dq;
                    dk_head[slot * 128 + dk] = dk1 - dk2;
                    tmp[128 + dk] = dg;
                }
                double db_sum = 0.0, dg_sum = 0.0;
                for (int j = 0; j < 128; ++j) {
                    db_sum += tmp[j];
                    dg_sum += tmp[128 + j];
                }
                dbeta_out[slot] = db_sum;
                dg_out[slot] = dg_sum;
            }
            for (int i = 0; i < 16384; ++i) {
                const int j = z.vk ? (i % 128) * 128 + (i / 128) : i;
                dh0_out[w * 16384 + j] = D[i];
            }
        }
    }
    const int group = z.hv / z.hq;
    for (I i = 0; i < z.tokens * z.hq * 128; ++i) {
        const I dk = i % 128;
        const I head = (i / 128) % z.hq;
        const I t = i / (128 * z.hq);
        double sq = 0.0, sk = 0.0;
        for (int h = 0; h < group; ++h) {
            const I at = ((t * z.hv + head * group + h) * 128 + dk);
            sq += dq_head[at];
            sk += dk_head[at];
        }
        dq_out[i] = sq;
        dk_out[i] = sk;
    }
}

}  // namespace gdn_token
