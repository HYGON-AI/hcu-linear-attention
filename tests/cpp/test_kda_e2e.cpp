// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Exact CPU FP64 Token-Recurrence Oracle + Cold/L2-Flushed E2E Benchmark Harness
// for KDA (Kimi Delta Attention, C=32, K=128, V=128) on gfx936 / gfx938.
//
// CLI:
//   test_kda_e2e [--mode=fwd|bwd|decode|verify|extend|all] [--bench=0|1]
//                [--smoke=0|1] [--filter=<substr>] [--iters=N] [--warmup=N]
//                [--cold=0|1] [--peak-tflops=F] [--peak-bw-gbs=F]
//                [--oracle-self-test=0|1] [--skip-oracle=0|1]

#include "hcu_la_c_api.h"

#if !defined(HCU_LA_HOST_STUB)
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kK = 128;
constexpr int kV = 128;
[[maybe_unused]] constexpr std::size_t kHeadElems = static_cast<std::size_t>(kK) * static_cast<std::size_t>(kV);
[[maybe_unused]] constexpr double kLog2E = 1.44269504088896340736;
constexpr double kInvSqrt128 = 0.08838834764831844299;

// ============================================================================
// Portable BF16-RNE, RNG & Error Metrics
// ============================================================================
std::uint16_t f32_to_bf16_rne(float x) {
    std::uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_f32(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    std::uint64_t next_u64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }
    double uniform_f64(double lo, double hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + u * (hi - lo);
    }
    float uniform(float lo, float hi) {
        return static_cast<float>(uniform_f64(static_cast<double>(lo), static_cast<double>(hi)));
    }
};

struct ErrorStats {
    double norm_rms = 0.0;
    double max_abs = 0.0;
    int non_finite = 0;
};

double fp64_softplus(double x, double beta, double thresh) {
    const double bx = beta * x;
    if (bx > thresh) return x;
    return std::log1p(std::exp(bx)) / beta;
}

double fp64_sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// ============================================================================
// Exact CPU FP64 Token-by-Token KDA Oracle (FWD + BWD + L2Norm VJP)
// ============================================================================
struct KdaOracleSeqInput {
    int tokens = 0;
    int hq = 0;
    int hv = 0;
    int kd = kK;
    int vd = kV;
    bool state_v_first = false;
    bool use_qk_l2norm = false;
    double scale = kInvSqrt128;
    double l2norm_eps = 1e-6;
    std::vector<std::int64_t> cu_seqlens;  // size S + 1

    std::vector<double> q;       // [T, Hq, K]
    std::vector<double> k;       // [T, Hq, K]
    std::vector<double> v;       // [T, Hv, V]
    std::vector<double> g_nat;   // [T, Hv, K] natural-log per-token decay
    std::vector<double> beta;    // [T, Hv] effective beta (after optional sigmoid & *2)
    std::vector<double> h0;      // empty or [S, Hv, K*V] (in state_v_first layout)
    std::vector<double> dout;    // empty (FWD-only) or [T, Hv, V]
    std::vector<double> dht;     // empty or [S, Hv, K*V]
};

struct KdaOracleOutput {
    std::vector<double> o;       // [T, Hv, V]
    std::vector<double> ht;      // [S, Hv, K*V]
    std::vector<double> dq;      // [T, Hq, K]
    std::vector<double> dk;      // [T, Hq, K]
    std::vector<double> dv;      // [T, Hv, V]
    std::vector<double> dg;      // [T, Hv, K] (dL / d g_nat)
    std::vector<double> dbeta;   // [T, Hv] (dL / d eff_beta)
    std::vector<double> dh0;     // [S, Hv, K*V]
};

void fp64_kda_step_dim(
    int kd,
    int vd,
    bool state_v_first,
    const double* q,
    const double* k,
    const double* v,
    const double* g_nat,
    double beta,
    double scale,
    std::vector<double>& H,
    double* o_out,
    std::vector<double>* decayed_out = nullptr,
    std::vector<double>* residual_out = nullptr,
    std::vector<double>* update_out = nullptr) {
    std::vector<double> decay(static_cast<std::size_t>(kd));
    for (int d = 0; d < kd; ++d) {
        decay[static_cast<std::size_t>(d)] = std::exp(g_nat[d]);
    }
    auto idx = [state_v_first, kd, vd](int kk, int vv) -> std::size_t {
        return state_v_first ? (static_cast<std::size_t>(vv) * static_cast<std::size_t>(kd) + static_cast<std::size_t>(kk))
                             : (static_cast<std::size_t>(kk) * static_cast<std::size_t>(vd) + static_cast<std::size_t>(vv));
    };
    if (decayed_out) decayed_out->resize(static_cast<std::size_t>(kd) * static_cast<std::size_t>(vd));
    if (residual_out) residual_out->resize(static_cast<std::size_t>(vd));
    if (update_out) update_out->resize(static_cast<std::size_t>(vd));

    for (int vv = 0; vv < vd; ++vv) {
        double pred = 0.0;
        for (int kk = 0; kk < kd; ++kk) {
            const std::size_t id = idx(kk, vv);
            const double hs = H[id] * decay[static_cast<std::size_t>(kk)];
            H[id] = hs;
            if (decayed_out) (*decayed_out)[id] = hs;
            pred += hs * k[kk];
        }
        const double res = v[vv] - pred;
        const double upd = beta * res;
        if (residual_out) (*residual_out)[static_cast<std::size_t>(vv)] = res;
        if (update_out) (*update_out)[static_cast<std::size_t>(vv)] = upd;
        double out = 0.0;
        for (int kk = 0; kk < kd; ++kk) {
            const std::size_t id = idx(kk, vv);
            const double hn = H[id] + k[kk] * upd;
            H[id] = hn;
            out += hn * q[kk];
        }
        o_out[vv] = out * scale;
    }
}

KdaOracleOutput run_fp64_kda_oracle(const KdaOracleSeqInput& in, bool want_bwd) {
    const int S = static_cast<int>(in.cu_seqlens.size()) - 1;
    const int T = in.tokens;
    const int Hq = in.hq;
    const int Hv = in.hv;
    const int kd = in.kd;
    const int vd = in.vd;
    const int gva = Hv / Hq;
    const std::size_t st_sz = static_cast<std::size_t>(kd) * static_cast<std::size_t>(vd);

    // Optional Q/K FP64 L2-normalization (saving x_hat and rstd for exact VJP)
    std::vector<double> q_eff = in.q;
    std::vector<double> k_eff = in.k;
    std::vector<double> q_rstd(static_cast<std::size_t>(T) * static_cast<std::size_t>(Hq), 1.0);
    std::vector<double> k_rstd(static_cast<std::size_t>(T) * static_cast<std::size_t>(Hq), 1.0);
    if (in.use_qk_l2norm) {
        for (int row = 0; row < T * Hq; ++row) {
            double sq = 0.0, sk = 0.0;
            const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(kd);
            for (int d = 0; d < kd; ++d) {
                sq += q_eff[base + static_cast<std::size_t>(d)] * q_eff[base + static_cast<std::size_t>(d)];
                sk += k_eff[base + static_cast<std::size_t>(d)] * k_eff[base + static_cast<std::size_t>(d)];
            }
            const double rq = 1.0 / std::sqrt(sq + in.l2norm_eps);
            const double rk = 1.0 / std::sqrt(sk + in.l2norm_eps);
            q_rstd[static_cast<std::size_t>(row)] = rq;
            k_rstd[static_cast<std::size_t>(row)] = rk;
            for (int d = 0; d < kd; ++d) {
                q_eff[base + static_cast<std::size_t>(d)] *= rq;
                k_eff[base + static_cast<std::size_t>(d)] *= rk;
            }
        }
    }

    KdaOracleOutput out{};
    out.o.assign(static_cast<std::size_t>(T) * static_cast<std::size_t>(Hv) * static_cast<std::size_t>(vd), 0.0);
    out.ht.assign(static_cast<std::size_t>(S) * static_cast<std::size_t>(Hv) * st_sz, 0.0);
    if (want_bwd) {
        out.dq.assign(in.q.size(), 0.0);
        out.dk.assign(in.k.size(), 0.0);
        out.dv.assign(in.v.size(), 0.0);
        out.dg.assign(in.g_nat.size(), 0.0);
        out.dbeta.assign(in.beta.size(), 0.0);
        out.dh0.assign(static_cast<std::size_t>(S) * static_cast<std::size_t>(Hv) * st_sz, 0.0);
    }

    auto st_idx = [vf = in.state_v_first, kd, vd](int kk, int vv) -> std::size_t {
        return vf ? (static_cast<std::size_t>(vv) * static_cast<std::size_t>(kd) + static_cast<std::size_t>(kk))
                  : (static_cast<std::size_t>(kk) * static_cast<std::size_t>(vd) + static_cast<std::size_t>(vv));
    };

    struct StepTape {
        std::vector<double> decayed;
        std::vector<double> residual;
        std::vector<double> update;
        std::vector<double> state;
    };

    for (int s = 0; s < S; ++s) {
        const int t0 = static_cast<int>(in.cu_seqlens[static_cast<std::size_t>(s)]);
        const int t1 = static_cast<int>(in.cu_seqlens[static_cast<std::size_t>(s + 1)]);
        const int len = t1 - t0;
        for (int hv = 0; hv < Hv; ++hv) {
            const int hq = hv / gva;
            const std::size_t h_off = (static_cast<std::size_t>(s) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * st_sz;
            std::vector<double> H(st_sz, 0.0);
            if (!in.h0.empty()) {
                std::copy_n(in.h0.begin() + static_cast<std::ptrdiff_t>(h_off), st_sz, H.begin());
            }
            std::vector<StepTape> tape;
            if (want_bwd) tape.resize(static_cast<std::size_t>(len));

            for (int r = 0; r < len; ++r) {
                const int t = t0 + r;
                const std::size_t qk_off = (static_cast<std::size_t>(t) * static_cast<std::size_t>(Hq) + static_cast<std::size_t>(hq)) * static_cast<std::size_t>(kd);
                const std::size_t v_off = (static_cast<std::size_t>(t) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * static_cast<std::size_t>(vd);
                const std::size_t g_off = (static_cast<std::size_t>(t) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * static_cast<std::size_t>(kd);
                const std::size_t b_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv);
                if (want_bwd) {
                    StepTape& tp = tape[static_cast<std::size_t>(r)];
                    fp64_kda_step_dim(
                        kd, vd, in.state_v_first,
                        &q_eff[qk_off], &k_eff[qk_off], &in.v[v_off], &in.g_nat[g_off],
                        in.beta[b_off], in.scale, H, &out.o[v_off],
                        &tp.decayed, &tp.residual, &tp.update);
                    tp.state = H;
                } else {
                    fp64_kda_step_dim(
                        kd, vd, in.state_v_first,
                        &q_eff[qk_off], &k_eff[qk_off], &in.v[v_off], &in.g_nat[g_off],
                        in.beta[b_off], in.scale, H, &out.o[v_off]);
                }
            }
            std::copy(H.begin(), H.end(), out.ht.begin() + static_cast<std::ptrdiff_t>(h_off));

            if (!want_bwd) continue;

            std::vector<double> dh(st_sz, 0.0);
            if (!in.dht.empty()) {
                std::copy_n(in.dht.begin() + static_cast<std::ptrdiff_t>(h_off), st_sz, dh.begin());
            }
            std::vector<double> total(st_sz), dupdate(static_cast<std::size_t>(vd)), dres(static_cast<std::size_t>(vd));
            for (int r = len - 1; r >= 0; --r) {
                const int t = t0 + r;
                const StepTape& tp = tape[static_cast<std::size_t>(r)];
                const std::size_t qk_off = (static_cast<std::size_t>(t) * static_cast<std::size_t>(Hq) + static_cast<std::size_t>(hq)) * static_cast<std::size_t>(kd);
                const std::size_t v_off = (static_cast<std::size_t>(t) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * static_cast<std::size_t>(vd);
                const std::size_t g_off = (static_cast<std::size_t>(t) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * static_cast<std::size_t>(kd);
                const std::size_t b_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv);
                const double beta_t = in.beta[b_off];

                total = dh;
                for (int kk = 0; kk < kd; ++kk) {
                    const double qk = q_eff[qk_off + static_cast<std::size_t>(kk)];
                    double dq_acc = 0.0;
                    for (int vv = 0; vv < vd; ++vv) {
                        const std::size_t id = st_idx(kk, vv);
                        const double go = in.dout[v_off + static_cast<std::size_t>(vv)];
                        total[id] += in.scale * qk * go;
                        dq_acc += in.scale * tp.state[id] * go;
                    }
                    out.dq[qk_off + static_cast<std::size_t>(kk)] += dq_acc;
                }
                double db_acc = 0.0;
                for (int vv = 0; vv < vd; ++vv) {
                    double du = 0.0;
                    for (int kk = 0; kk < kd; ++kk) {
                        du += k_eff[qk_off + static_cast<std::size_t>(kk)] * total[st_idx(kk, vv)];
                    }
                    dupdate[static_cast<std::size_t>(vv)] = du;
                    const double dr = beta_t * du;
                    dres[static_cast<std::size_t>(vv)] = dr;
                    out.dv[v_off + static_cast<std::size_t>(vv)] = dr;
                    db_acc += du * tp.residual[static_cast<std::size_t>(vv)];
                }
                out.dbeta[b_off] += db_acc;

                for (int kk = 0; kk < kd; ++kk) {
                    const double k_val = k_eff[qk_off + static_cast<std::size_t>(kk)];
                    const double exp_g = std::exp(in.g_nat[g_off + static_cast<std::size_t>(kk)]);
                    double dk_acc = 0.0;
                    double dg_acc = 0.0;
                    for (int vv = 0; vv < vd; ++vv) {
                        const std::size_t id = st_idx(kk, vv);
                        const double dr = dres[static_cast<std::size_t>(vv)];
                        dk_acc += total[id] * tp.update[static_cast<std::size_t>(vv)] - tp.decayed[id] * dr;
                        const double db = total[id] - k_val * dr;
                        dg_acc += db * tp.decayed[id];
                        dh[id] = exp_g * db;
                    }
                    out.dk[qk_off + static_cast<std::size_t>(kk)] += dk_acc;
                    out.dg[g_off + static_cast<std::size_t>(kk)] += dg_acc;
                }
            }
            std::copy(dh.begin(), dh.end(), out.dh0.begin() + static_cast<std::ptrdiff_t>(h_off));
        }
    }

    // Exact FP64 L2-normalization VJP: dx_raw = rstd * (dx_hat - x_hat * dot(x_hat, dx_hat))
    if (want_bwd && in.use_qk_l2norm) {
        for (int row = 0; row < T * Hq; ++row) {
            const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(kd);
            const double rq = q_rstd[static_cast<std::size_t>(row)];
            const double rk = k_rstd[static_cast<std::size_t>(row)];
            double dot_q = 0.0, dot_k = 0.0;
            for (int d = 0; d < kd; ++d) {
                dot_q += q_eff[base + static_cast<std::size_t>(d)] * out.dq[base + static_cast<std::size_t>(d)];
                dot_k += k_eff[base + static_cast<std::size_t>(d)] * out.dk[base + static_cast<std::size_t>(d)];
            }
            for (int d = 0; d < kd; ++d) {
                out.dq[base + static_cast<std::size_t>(d)] =
                    rq * (out.dq[base + static_cast<std::size_t>(d)] - q_eff[base + static_cast<std::size_t>(d)] * dot_q);
                out.dk[base + static_cast<std::size_t>(d)] =
                    rk * (out.dk[base + static_cast<std::size_t>(d)] - k_eff[base + static_cast<std::size_t>(d)] * dot_k);
            }
        }
    }
    return out;
}

// Pure-CPU finite-difference verification of the FP64 KDA oracle itself (runs even on Day-0 stubs).
void run_oracle_self_test() {
    // Sanity-check BF16 RNE, softplus, and sigmoid helpers
    if (bf16_to_f32(f32_to_bf16_rne(1.5f)) != 1.5f ||
        std::fabs(fp64_sigmoid(0.0) - 0.5) > 1e-12 ||
        std::fabs(fp64_softplus(0.0, 1.0, 20.0) - std::log(2.0)) > 1e-12 ||
        std::fabs(fp64_softplus(25.0, 1.0, 20.0) - 25.0) > 1e-12) {
        std::fprintf(stderr, "[FAIL] oracle_self_test scalar helper check\n");
        std::exit(10);
    }
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) -> double {
        double s = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
        return s;
    };
    int fd_checks = 0;
    for (int vk = 0; vk <= 1; ++vk) {
        for (int l2 = 0; l2 <= 1; ++l2) {
            Rng rng(0x12345678ULL + static_cast<std::uint64_t>(vk * 17 + l2 * 31));
            KdaOracleSeqInput in{};
            in.cu_seqlens = {0, 2, 5};
            in.tokens = 5;
            in.hq = 1;
            in.hv = 2;
            in.kd = 4;
            in.vd = 5;
            in.state_v_first = (vk != 0);
            in.use_qk_l2norm = (l2 != 0);
            in.scale = 0.37;
            in.l2norm_eps = 1e-6;
            const std::size_t st_sz = static_cast<std::size_t>(in.kd) * static_cast<std::size_t>(in.vd);
            in.q.resize(static_cast<std::size_t>(in.tokens * in.hq * in.kd));
            in.k.resize(in.q.size());
            in.v.resize(static_cast<std::size_t>(in.tokens * in.hv * in.vd));
            in.g_nat.resize(static_cast<std::size_t>(in.tokens * in.hv * in.kd));
            in.beta.resize(static_cast<std::size_t>(in.tokens * in.hv));
            in.h0.resize(2u * static_cast<std::size_t>(in.hv) * st_sz);
            in.dout.resize(in.v.size());
            in.dht.resize(in.h0.size());
            for (double& x : in.q) x = rng.uniform_f64(-0.5, 0.5);
            for (double& x : in.k) x = rng.uniform_f64(-0.4, 0.4);
            for (double& x : in.v) x = rng.uniform_f64(-0.5, 0.5);
            for (double& x : in.g_nat) x = rng.uniform_f64(-0.4, -0.02);
            for (double& x : in.beta) x = rng.uniform_f64(0.1, 0.85);
            for (double& x : in.h0) x = rng.uniform_f64(-0.3, 0.3);
            for (double& x : in.dout) x = rng.uniform_f64(-0.6, 0.6);
            for (double& x : in.dht) x = rng.uniform_f64(-0.5, 0.5);

            const KdaOracleOutput ref = run_fp64_kda_oracle(in, true);
            std::vector<double>* inputs[6] = {&in.q, &in.k, &in.v, &in.g_nat, &in.beta, &in.h0};
            const std::vector<double>* grads[6] = {&ref.dq, &ref.dk, &ref.dv, &ref.dg, &ref.dbeta, &ref.dh0};
            const char* names[6] = {"q", "k", "v", "g", "beta", "h0"};
            constexpr double eps = 1e-6;
            for (int f = 0; f < 6; ++f) {
                for (std::size_t i = 0; i < inputs[f]->size(); ++i) {
                    const double orig = (*inputs[f])[i];
                    (*inputs[f])[i] = orig + eps;
                    const KdaOracleOutput fp = run_fp64_kda_oracle(in, false);
                    const double lp = dot(fp.o, in.dout) + dot(fp.ht, in.dht);
                    (*inputs[f])[i] = orig - eps;
                    const KdaOracleOutput fm = run_fp64_kda_oracle(in, false);
                    const double lm = dot(fm.o, in.dout) + dot(fm.ht, in.dht);
                    (*inputs[f])[i] = orig;
                    const double num = (lp - lm) / (2.0 * eps);
                    const double ana = (*grads[f])[i];
                    if (!std::isfinite(num) || !std::isfinite(ana) ||
                        std::fabs(num - ana) > 2e-7 + 2e-6 * std::fabs(num)) {
                        std::fprintf(stderr,
                                     "[FAIL] oracle_self_test vk=%d l2=%d field=%s idx=%zu num=%.12e ana=%.12e\n",
                                     vk, l2, names[f], i, num, ana);
                        std::exit(10);
                    }
                    ++fd_checks;
                }
            }
        }
    }
    std::printf("[PASS] KDA FP64 token-recurrence oracle self-test (vk in {0,1}, l2norm in {0,1}, fd_checks=%d)\n",
                fd_checks);
}

#if !defined(HCU_LA_HOST_STUB)

#define HIP_CHECK(expr)                                                                     \
    do {                                                                                    \
        const hipError_t _e = (expr);                                                       \
        if (_e != hipSuccess) {                                                             \
            std::fprintf(stderr, "[HIP ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__,        \
                         hipGetErrorString(_e), static_cast<int>(_e));                      \
            std::exit(2);                                                                   \
        }                                                                                   \
    } while (0)

#define LA_CHECK(expr)                                                                      \
    do {                                                                                    \
        const HcuLaStatus _s = (expr);                                                      \
        if (_s != HCU_LA_STATUS_SUCCESS) {                                                  \
            std::fprintf(stderr, "[HCU_LA ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__,     \
                         hcu_la_status_string(_s), static_cast<int>(_s));                   \
            std::exit(3);                                                                   \
        }                                                                                   \
    } while (0)

// ============================================================================
// 4096 B Guard-Banded Device Buffer
// ============================================================================
struct GuardedDevBuf {
    unsigned char* raw = nullptr;
    std::size_t payload_bytes = 0u;
    static constexpr std::size_t kGuard = 4096u;

    GuardedDevBuf() = default;
    GuardedDevBuf(const GuardedDevBuf&) = delete;
    GuardedDevBuf& operator=(const GuardedDevBuf&) = delete;

    void allocate(std::size_t n, const void* init_host = nullptr) {
        release();
        payload_bytes = n;
        const std::size_t total = n + 2u * kGuard;
        std::vector<unsigned char> host(total, 0x5Au);
        if (init_host != nullptr && n > 0u) {
            std::memcpy(host.data() + kGuard, init_host, n);
        } else if (n > 0u) {
            std::memset(host.data() + kGuard, 0x3Fu, n);
        }
        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&raw), total));
        HIP_CHECK(hipMemcpy(raw, host.data(), total, hipMemcpyHostToDevice));
    }

    void upload(const void* src_host) {
        if (payload_bytes > 0u && src_host != nullptr) {
            HIP_CHECK(hipMemcpy(raw + kGuard, src_host, payload_bytes, hipMemcpyHostToDevice));
        }
    }

    void poison(unsigned char byte = 0x3Fu) {
        if (payload_bytes > 0u) {
            HIP_CHECK(hipMemset(raw + kGuard, byte, payload_bytes));
        }
    }

    void* ptr() const { return raw ? static_cast<void*>(raw + kGuard) : nullptr; }

    std::vector<unsigned char> readback_and_verify_guards(const char* tag, const char* field) const {
        if (raw == nullptr) return {};
        const std::size_t total = payload_bytes + 2u * kGuard;
        std::vector<unsigned char> host(total);
        HIP_CHECK(hipMemcpy(host.data(), raw, total, hipMemcpyDeviceToHost));
        for (std::size_t i = 0u; i < kGuard; ++i) {
            if (host[i] != 0x5Au || host[kGuard + payload_bytes + i] != 0x5Au) {
                std::fprintf(stderr, "[FAIL] %s %s: 4096 B GUARD BAND CORRUPTION at offset %zu\n", tag, field, i);
                std::exit(6);
            }
        }
        return std::vector<unsigned char>(host.begin() + static_cast<std::ptrdiff_t>(kGuard),
                                          host.begin() + static_cast<std::ptrdiff_t>(kGuard + payload_bytes));
    }

    void release() {
        if (raw != nullptr) {
            (void)hipFree(raw);
            raw = nullptr;
            payload_bytes = 0u;
        }
    }

    ~GuardedDevBuf() { release(); }
};

ErrorStats compare_f32_bytes(const std::vector<unsigned char>& got_bytes, const std::vector<double>& ref) {
    ErrorStats st{};
    const auto* got = reinterpret_cast<const float*>(got_bytes.data());
    const std::size_t n = ref.size();
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            ++st.non_finite;
            continue;
        }
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        const double d = g - r;
        diff_sq += d * d;
        ref_sq += r * r;
        const double ad = std::fabs(d);
        if (ad > st.max_abs) st.max_abs = ad;
    }
    const double denom = std::sqrt(ref_sq);
    st.norm_rms = (denom > 1e-12) ? (std::sqrt(diff_sq) / denom) : std::sqrt(diff_sq);
    return st;
}

ErrorStats compare_bf16_bytes(const std::vector<unsigned char>& got_bytes, const std::vector<double>& ref) {
    ErrorStats st{};
    const auto* got = reinterpret_cast<const std::uint16_t*>(got_bytes.data());
    const std::size_t n = ref.size();
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        const float fv = bf16_to_f32(got[i]);
        if (!std::isfinite(fv)) {
            ++st.non_finite;
            continue;
        }
        const double g = static_cast<double>(fv);
        const double r = ref[i];
        const double d = g - r;
        diff_sq += d * d;
        ref_sq += r * r;
        const double ad = std::fabs(d);
        if (ad > st.max_abs) st.max_abs = ad;
    }
    const double denom = std::sqrt(ref_sq);
    st.norm_rms = (denom > 1e-12) ? (std::sqrt(diff_sq) / denom) : std::sqrt(diff_sq);
    return st;
}

void check_stats(const char* tag, const char* field, const ErrorStats& st, double tol) {
    if (st.non_finite != 0 || st.norm_rms > tol) {
        std::fprintf(stderr,
                     "[FAIL] %s %s: norm_rms=%.6e (tol=%.3e) max_abs=%.6e non_finite=%d\n",
                     tag, field, st.norm_rms, tol, st.max_abs, st.non_finite);
        std::exit(4);
    }
}

void check_exact_bytes(const char* tag, const char* field,
                       const std::vector<unsigned char>& a,
                       const std::vector<unsigned char>& b) {
    if (a.size() != b.size() || (!a.empty() && std::memcmp(a.data(), b.data(), a.size()) != 0)) {
        std::fprintf(stderr, "[FAIL] %s %s: 2-pass bit-exact mismatch (%zu vs %zu bytes)\n",
                     tag, field, a.size(), b.size());
        std::exit(5);
    }
}

void check_exact_raw(const char* tag, const char* field, const void* a, const void* b, std::size_t n) {
    if (n > 0u && std::memcmp(a, b, n) != 0) {
        std::fprintf(stderr, "[FAIL] %s %s: exact byte mismatch (%zu bytes)\n", tag, field, n);
        std::exit(5);
    }
}

bool match_filter(const char* name, const std::string& filter) {
    return filter.empty() || std::string(name).find(filter) != std::string::npos;
}

std::vector<float> build_g_cum_log2(
    const std::vector<double>& g_nat,
    const std::vector<std::int64_t>& cu_seqlens,
    int Hv) {
    const int S = static_cast<int>(cu_seqlens.size()) - 1;
    std::vector<float> out(g_nat.size(), 0.0f);
    for (int s = 0; s < S; ++s) {
        const int t0 = static_cast<int>(cu_seqlens[static_cast<std::size_t>(s)]);
        const int len = static_cast<int>(cu_seqlens[static_cast<std::size_t>(s + 1)]) - t0;
        for (int hv = 0; hv < Hv; ++hv) {
            for (int c0 = 0; c0 < len; c0 += HCU_LA_CHUNK_SIZE) {
                const int rows = std::min(HCU_LA_CHUNK_SIZE, len - c0);
                for (int d = 0; d < kK; ++d) {
                    double acc = 0.0;
                    for (int r = 0; r < rows; ++r) {
                        const std::size_t idx =
                            (static_cast<std::size_t>(t0 + c0 + r) * static_cast<std::size_t>(Hv) +
                             static_cast<std::size_t>(hv)) * static_cast<std::size_t>(kK) +
                            static_cast<std::size_t>(d);
                        acc += g_nat[idx] * kLog2E;
                        out[idx] = static_cast<float>(acc);
                    }
                }
            }
        }
    }
    return out;
}

// ============================================================================
// 1. FWD & BWD (Training) Correctness Suite
// ============================================================================
struct TrainCase {
    const char* name;
    bool is_varlen;
    std::vector<int> seq_lens;
    int Hq;
    int Hv;
    bool state_v_first;
    HcuLaCkptMode ckpt_mode;
    bool use_l2norm;
    bool fuse_raw_gate;
    bool fuse_proj_alog;
    bool safe_gate;
    float lower_bound;
    bool fuse_beta_sigmoid;
    bool allow_neg_eigval;
    bool gating_fp32;
    bool with_h0;
    bool with_dht;
    bool corr_k_stress;
    bool expect_zero_fwd_ws;
    bool expect_exact_bwd_tape_ws;
    bool auto_cp;
    std::uint64_t seed;
};

void run_train_case(const TrainCase& cfg, bool run_bwd) {
    Rng rng(cfg.seed);
    const int S = static_cast<int>(cfg.seq_lens.size());
    const int Hq = cfg.Hq;
    const int Hv = cfg.Hv;
    const float scale = static_cast<float>(kInvSqrt128);
    const float eps = 1e-6f;
    const float sp_beta = 1.0f;
    const float sp_thresh = 20.0f;

    std::vector<std::int64_t> cu_seqlens(static_cast<std::size_t>(S + 1), 0);
    for (int s = 0; s < S; ++s) {
        cu_seqlens[static_cast<std::size_t>(s + 1)] =
            cu_seqlens[static_cast<std::size_t>(s)] + cfg.seq_lens[static_cast<std::size_t>(s)];
    }
    const int T = static_cast<int>(cu_seqlens[static_cast<std::size_t>(S)]);
    std::vector<std::int64_t> chunk_offsets(static_cast<std::size_t>(S + 1), 0);
    int total_chunks = 0;
    if (hcu_la_prepare_varlen_chunk_offsets(cu_seqlens.data(), S, T, HCU_LA_CHUNK_SIZE,
                                            chunk_offsets.data(), &total_chunks) != HCU_LA_STATUS_SUCCESS) {
        std::fprintf(stderr, "[FAIL] %s prepare_varlen_chunk_offsets failed\n", cfg.name);
        std::exit(11);
    }

    const std::size_t qk_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(Hq) * kK;
    const std::size_t v_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(Hv) * kV;
    const std::size_t g_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(Hv) * kK;
    const std::size_t b_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(Hv);
    const std::size_t h_elems = static_cast<std::size_t>(S) * static_cast<std::size_t>(Hv) * kHeadElems;

    std::vector<std::uint16_t> h_q(qk_elems), h_k(qk_elems), h_v(v_elems), h_do(v_elems);
    const float qk_bound = cfg.use_l2norm ? 0.6f : 0.14f;
    if (cfg.corr_k_stress) {
        // High-correlation K stress: shared dominant direction + small perturbation
        std::vector<float> base_dir(static_cast<std::size_t>(Hq) * kK);
        for (float& x : base_dir) x = rng.uniform(-0.12f, 0.12f);
        for (int t = 0; t < T; ++t) {
            for (int hq = 0; hq < Hq; ++hq) {
                for (int d = 0; d < kK; ++d) {
                    const std::size_t idx = (static_cast<std::size_t>(t) * static_cast<std::size_t>(Hq) + static_cast<std::size_t>(hq)) * kK + static_cast<std::size_t>(d);
                    h_q[idx] = f32_to_bf16_rne(rng.uniform(-qk_bound, qk_bound));
                    const float kv = base_dir[static_cast<std::size_t>(hq) * kK + static_cast<std::size_t>(d)] + rng.uniform(-0.025f, 0.025f);
                    h_k[idx] = f32_to_bf16_rne(kv);
                }
            }
        }
    } else {
        for (std::size_t i = 0u; i < qk_elems; ++i) {
            h_q[i] = f32_to_bf16_rne(rng.uniform(-qk_bound, qk_bound));
            h_k[i] = f32_to_bf16_rne(rng.uniform(-qk_bound, qk_bound));
        }
    }
    for (std::size_t i = 0u; i < v_elems; ++i) {
        h_v[i] = f32_to_bf16_rne(rng.uniform(-0.55f, 0.55f));
        h_do[i] = f32_to_bf16_rne(rng.uniform(-0.55f, 0.55f));
    }

    std::vector<float> h_a_log(static_cast<std::size_t>(Hv));
    std::vector<float> h_dt_bias(static_cast<std::size_t>(Hv) * kK);
    for (int hv = 0; hv < Hv; ++hv) {
        h_a_log[static_cast<std::size_t>(hv)] = rng.uniform(-1.3f, 0.1f);
        for (int d = 0; d < kK; ++d) {
            h_dt_bias[static_cast<std::size_t>(hv) * kK + static_cast<std::size_t>(d)] = rng.uniform(-0.3f, 0.3f);
        }
    }

    std::vector<float> h_g_raw(g_elems);
    std::vector<std::uint16_t> h_g_raw_bf16(g_elems);
    std::vector<double> oracle_g_nat(g_elems);
    for (int t = 0; t < T; ++t) {
        for (int hv = 0; hv < Hv; ++hv) {
            const double neg_exp_a = -std::exp(static_cast<double>(h_a_log[static_cast<std::size_t>(hv)]));
            for (int d = 0; d < kK; ++d) {
                const std::size_t idx = (static_cast<std::size_t>(t) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * kK + static_cast<std::size_t>(d);
                if (cfg.fuse_raw_gate && cfg.fuse_proj_alog) {
                    const float x = rng.uniform(-1.0f, 1.0f);
                    h_g_raw[idx] = x;
                    h_g_raw_bf16[idx] = f32_to_bf16_rne(x);
                    const double raw_v = cfg.gating_fp32 ? static_cast<double>(x) : static_cast<double>(bf16_to_f32(h_g_raw_bf16[idx]));
                    double gv = neg_exp_a * fp64_softplus(raw_v + static_cast<double>(h_dt_bias[static_cast<std::size_t>(hv) * kK + static_cast<std::size_t>(d)]),
                                                          static_cast<double>(sp_beta), static_cast<double>(sp_thresh));
                    if (cfg.safe_gate && cfg.lower_bound < 0.0f) {
                        gv = std::max(gv, static_cast<double>(cfg.lower_bound));
                    }
                    oracle_g_nat[idx] = gv;
                } else {
                    const float x = cfg.corr_k_stress ? rng.uniform(-0.8f, -0.02f) : rng.uniform(-0.22f, -0.01f);
                    h_g_raw[idx] = x;
                    h_g_raw_bf16[idx] = f32_to_bf16_rne(x);
                    double gv = static_cast<double>(x);
                    if (cfg.safe_gate && cfg.lower_bound < 0.0f) {
                        gv = std::max(gv, static_cast<double>(cfg.lower_bound));
                    }
                    oracle_g_nat[idx] = gv;
                }
            }
        }
    }
    const std::vector<float> h_g_cum = build_g_cum_log2(oracle_g_nat, cu_seqlens, Hv);

    std::vector<float> h_beta_f32(b_elems);
    std::vector<std::uint16_t> h_beta_bf16(b_elems);
    std::vector<double> oracle_beta(b_elems);
    for (std::size_t i = 0u; i < b_elems; ++i) {
        const float bx = cfg.fuse_beta_sigmoid ? rng.uniform(-1.5f, 1.5f)
                                               : (cfg.corr_k_stress ? rng.uniform(0.25f, 0.85f) : rng.uniform(0.05f, 0.55f));
        h_beta_f32[i] = bx;
        h_beta_bf16[i] = f32_to_bf16_rne(bx);
        double bv = cfg.gating_fp32 ? static_cast<double>(bx) : static_cast<double>(bf16_to_f32(h_beta_bf16[i]));
        if (cfg.fuse_beta_sigmoid) bv = fp64_sigmoid(bv);
        if (cfg.allow_neg_eigval) bv *= 2.0;
        oracle_beta[i] = bv;
    }

    std::vector<float> h_h0(cfg.with_h0 ? h_elems : 0u);
    std::vector<float> h_dht(cfg.with_dht ? h_elems : 0u);
    for (float& x : h_h0) x = rng.uniform(-0.25f, 0.25f);
    for (float& x : h_dht) x = rng.uniform(-0.25f, 0.25f);

    // Run CPU FP64 Token Oracle
    KdaOracleSeqInput oin{};
    oin.tokens = T;
    oin.hq = Hq;
    oin.hv = Hv;
    oin.kd = kK;
    oin.vd = kV;
    oin.state_v_first = cfg.state_v_first;
    oin.use_qk_l2norm = cfg.use_l2norm;
    oin.scale = static_cast<double>(scale);
    oin.l2norm_eps = static_cast<double>(eps);
    oin.cu_seqlens = cu_seqlens;
    oin.q.resize(qk_elems);
    oin.k.resize(qk_elems);
    oin.v.resize(v_elems);
    for (std::size_t i = 0u; i < qk_elems; ++i) {
        oin.q[i] = static_cast<double>(bf16_to_f32(h_q[i]));
        oin.k[i] = static_cast<double>(bf16_to_f32(h_k[i]));
    }
    for (std::size_t i = 0u; i < v_elems; ++i) oin.v[i] = static_cast<double>(bf16_to_f32(h_v[i]));
    oin.g_nat = oracle_g_nat;
    oin.beta = oracle_beta;
    if (cfg.with_h0) {
        oin.h0.resize(h_elems);
        for (std::size_t i = 0u; i < h_elems; ++i) oin.h0[i] = static_cast<double>(h_h0[i]);
    }
    if (run_bwd) {
        oin.dout.resize(v_elems);
        for (std::size_t i = 0u; i < v_elems; ++i) oin.dout[i] = static_cast<double>(bf16_to_f32(h_do[i]));
        if (cfg.with_dht) {
            oin.dht.resize(h_elems);
            for (std::size_t i = 0u; i < h_elems; ++i) oin.dht[i] = static_cast<double>(h_dht[i]);
        }
    }
    const KdaOracleOutput ref = run_fp64_kda_oracle(oin, run_bwd);

    // Guard-banded Device Allocations
    GuardedDevBuf d_q, d_k, d_v, d_g, d_gcum, d_b, d_h0, d_o, d_ht, d_f0, d_f1, d_sh, d_cp, d_fws;
    GuardedDevBuf d_cu, d_co, d_alog, d_dt;
    d_q.allocate(qk_elems * 2u, h_q.data());
    d_k.allocate(qk_elems * 2u, h_k.data());
    d_v.allocate(v_elems * 2u, h_v.data());
    const bool raw_bf16 = cfg.fuse_raw_gate && cfg.fuse_proj_alog && !cfg.gating_fp32;
    if (raw_bf16) {
        d_g.allocate(g_elems * 2u, h_g_raw_bf16.data());
    } else if (cfg.fuse_raw_gate) {
        d_g.allocate(g_elems * 4u, h_g_raw.data());
    } else {
        d_g.allocate(g_elems * 4u, h_g_cum.data());
    }
    d_gcum.allocate(g_elems * 4u, h_g_cum.data());
    if (cfg.gating_fp32) {
        d_b.allocate(b_elems * 4u, h_beta_f32.data());
    } else {
        d_b.allocate(b_elems * 2u, h_beta_bf16.data());
    }
    if (cfg.with_h0) d_h0.allocate(h_elems * 4u, h_h0.data());
    d_o.allocate(v_elems * 2u);
    d_ht.allocate(h_elems * 4u);
    if (cfg.is_varlen) {
        d_cu.allocate(cu_seqlens.size() * sizeof(std::int64_t), cu_seqlens.data());
        d_co.allocate(chunk_offsets.size() * sizeof(std::int64_t), chunk_offsets.data());
    }
    if (cfg.fuse_raw_gate && cfg.fuse_proj_alog) {
        d_alog.allocate(h_a_log.size() * sizeof(float), h_a_log.data());
        d_dt.allocate(h_dt_bias.size() * sizeof(float), h_dt_bias.data());
    }
    if (cfg.ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE) {
        d_f0.allocate(static_cast<std::size_t>(T) * static_cast<std::size_t>(Hv) * HCU_LA_CHUNK_SIZE * 2u);
        d_f1.allocate(static_cast<std::size_t>(T) * static_cast<std::size_t>(Hv) * HCU_LA_CHUNK_SIZE * 2u);
    }
    if (cfg.ckpt_mode == HCU_LA_CKPT_FULL_WITH_H) {
        d_sh.allocate(static_cast<std::size_t>(total_chunks) * static_cast<std::size_t>(Hv) * kHeadElems * 2u);
    }

    // Build FWD params
    HcuLaFwdParams fp;
    hcu_la_fwd_params_init(&fp);
    fp.variant = HCU_LA_VARIANT_KDA;
    fp.ckpt_mode = cfg.ckpt_mode;
    fp.flags = 0u;
    if (cfg.state_v_first) fp.flags |= HCU_LA_FLAG_STATE_V_FIRST;
    if (cfg.use_l2norm) fp.flags |= HCU_LA_FLAG_USE_QK_L2NORM;
    if (cfg.fuse_raw_gate) fp.flags |= HCU_LA_FLAG_FUSE_RAW_GATE;
    if (cfg.safe_gate) fp.flags |= HCU_LA_FLAG_SAFE_GATE;
    if (cfg.fuse_beta_sigmoid) fp.flags |= HCU_LA_FLAG_FUSE_BETA_SIGMOID;
    if (cfg.allow_neg_eigval) fp.flags |= HCU_LA_FLAG_ALLOW_NEG_EIGVAL;
    if (cfg.auto_cp) fp.flags |= HCU_LA_FLAG_AUTO_CP;

    fp.topo.batch_size = cfg.is_varlen ? 1 : S;
    fp.topo.num_sequences = S;
    fp.topo.num_tokens = T;
    fp.topo.total_chunks = total_chunks;
    fp.topo.num_query_heads = Hq;
    fp.topo.num_value_heads = Hv;
    fp.topo.is_varlen = cfg.is_varlen ? 1 : 0;
    if (cfg.is_varlen) {
        fp.topo.host_cu_seqlens = cu_seqlens.data();
        fp.topo.d_cu_seqlens = static_cast<const std::int64_t*>(d_cu.ptr());
        fp.topo.d_chunk_offsets = static_cast<const std::int64_t*>(d_co.ptr());
    }
    fp.fusion.scale = scale;
    fp.fusion.l2norm_eps = eps;
    fp.fusion.softplus_beta = sp_beta;
    fp.fusion.softplus_threshold = sp_thresh;
    fp.fusion.lower_bound = cfg.lower_bound;
    fp.fusion.gating_input_is_fp32 = cfg.gating_fp32 ? 1 : 0;
    if (cfg.fuse_raw_gate && cfg.fuse_proj_alog) {
        fp.fusion.a_log_ptr = static_cast<const float*>(d_alog.ptr());
        fp.fusion.dt_bias_ptr = d_dt.ptr();
        if (raw_bf16) {
            fp.fusion.raw_a_ptr = d_g.ptr();
            fp.decay_g_ptr = nullptr;
        } else {
            fp.decay_g_ptr = d_g.ptr();
        }
    } else {
        fp.decay_g_ptr = d_g.ptr();
    }
    fp.q_ptr = d_q.ptr();
    fp.k_ptr = d_k.ptr();
    fp.v_ptr = d_v.ptr();
    fp.beta_ptr = d_b.ptr();
    fp.initial_state_ptr = cfg.with_h0 ? d_h0.ptr() : nullptr;
    fp.o_ptr = d_o.ptr();
    fp.final_state_ptr = d_ht.ptr();
    fp.saved_factor0_ptr = d_f0.ptr();
    fp.saved_factor1_ptr = d_f1.ptr();
    fp.saved_h_ptr = d_sh.ptr();

    const std::size_t cp_bytes = cfg.auto_cp ? hcu_la_fwd_cp_cache_bytes(&fp) : 0u;
    if (cp_bytes > 0u) {
        d_cp.allocate(cp_bytes);
        fp.cp_h0_ptr = static_cast<float*>(d_cp.ptr());
        fp.cp_h0_bytes = cp_bytes;
    }

    const std::size_t fws = hcu_la_fwd_workspace_bytes(&fp);
    if (cfg.expect_zero_fwd_ws && fws != 0u) {
        std::fprintf(stderr, "[FAIL] %s expected 0 B FWD workspace, got %zu B\n", cfg.name, fws);
        std::exit(7);
    }
    if (fws > 0u) d_fws.allocate(fws);
    LA_CHECK(hcu_la_fwd_bind_workspace(&fp, d_fws.ptr(), fws));

    // If testing FWD directly OR populating checkpoints/Auto-CP cache for BWD:
    if (!run_bwd || cfg.ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE || (cfg.auto_cp && cp_bytes > 0u)) {
        d_o.poison();
        d_ht.poison();
        if (cfg.ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE) {
            d_f0.poison();
            d_f1.poison();
        }
        if (cfg.ckpt_mode == HCU_LA_CKPT_FULL_WITH_H) {
            d_sh.poison();
        }
        if (cp_bytes > 0u) {
            d_cp.poison();
        }
        LA_CHECK(hcu_la_fwd_run(&fp, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        const auto o1 = d_o.readback_and_verify_guards(cfg.name, "O");
        const auto ht1 = d_ht.readback_and_verify_guards(cfg.name, "ht");
        if (fws > 0u) (void)d_fws.readback_and_verify_guards(cfg.name, "fwd_ws");
        if (cfg.ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE) {
            (void)d_f0.readback_and_verify_guards(cfg.name, "saved_f0");
            (void)d_f1.readback_and_verify_guards(cfg.name, "saved_f1");
        }
        if (cfg.ckpt_mode == HCU_LA_CKPT_FULL_WITH_H) {
            (void)d_sh.readback_and_verify_guards(cfg.name, "saved_h");
        }
        if (cp_bytes > 0u) {
            (void)d_cp.readback_and_verify_guards(cfg.name, "cp_h0");
        }

        if (!run_bwd) {
            // Pass 2: bit-exact determinism
            d_o.poison(0x7Eu);
            d_ht.poison(0x7Eu);
            if (cfg.ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE) {
                d_f0.poison(0x7Eu);
                d_f1.poison(0x7Eu);
            }
            if (cfg.ckpt_mode == HCU_LA_CKPT_FULL_WITH_H) {
                d_sh.poison(0x7Eu);
            }
            if (cp_bytes > 0u) {
                d_cp.poison(0x7Eu);
            }
            LA_CHECK(hcu_la_fwd_run(&fp, nullptr));
            HIP_CHECK(hipDeviceSynchronize());
            const auto o2 = d_o.readback_and_verify_guards(cfg.name, "O_p2");
            const auto ht2 = d_ht.readback_and_verify_guards(cfg.name, "ht_p2");
            if (fws > 0u) (void)d_fws.readback_and_verify_guards(cfg.name, "fwd_ws_p2");
            if (cfg.ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE) {
                (void)d_f0.readback_and_verify_guards(cfg.name, "saved_f0_p2");
                (void)d_f1.readback_and_verify_guards(cfg.name, "saved_f1_p2");
            }
            if (cfg.ckpt_mode == HCU_LA_CKPT_FULL_WITH_H) {
                (void)d_sh.readback_and_verify_guards(cfg.name, "saved_h_p2");
            }
            if (cp_bytes > 0u) {
                (void)d_cp.readback_and_verify_guards(cfg.name, "cp_h0_p2");
            }
            check_exact_bytes(cfg.name, "O_2pass", o1, o2);
            check_exact_bytes(cfg.name, "ht_2pass", ht1, ht2);

            const ErrorStats st_o = compare_bf16_bytes(o1, ref.o);
            const ErrorStats st_ht = compare_f32_bytes(ht1, ref.ht);
            check_stats(cfg.name, "O", st_o, 0.008);
            check_stats(cfg.name, "ht", st_ht, 0.008);
            std::printf("[PASS] %-44s O_rms=%.3e ht_rms=%.3e ws=%zu B cp=%zu B\n",
                        cfg.name, st_o.norm_rms, st_ht.norm_rms, fws, cp_bytes);
            return;
        }
    }

    // BWD Execution & Oracle Verification
    GuardedDevBuf d_do, d_dht, d_dq, d_dk, d_dv, d_dg, d_db, d_dh0, d_bws;
    d_do.allocate(v_elems * 2u, h_do.data());
    if (cfg.with_dht) d_dht.allocate(h_elems * 4u, h_dht.data());
    d_dq.allocate(qk_elems * 4u);
    d_dk.allocate(qk_elems * 4u);
    d_dv.allocate(v_elems * 2u);
    d_dg.allocate(g_elems * 4u);
    d_db.allocate(b_elems * 4u);
    if (cfg.with_h0) d_dh0.allocate(h_elems * 4u);

    HcuLaBwdParams bp;
    hcu_la_bwd_params_init(&bp);
    bp.variant = HCU_LA_VARIANT_KDA;
    bp.ckpt_mode = cfg.ckpt_mode;
    bp.flags = 0u;
    if (cfg.state_v_first) bp.flags |= HCU_LA_FLAG_STATE_V_FIRST;
    if (cfg.use_l2norm) bp.flags |= HCU_LA_FLAG_USE_QK_L2NORM;
    if (cfg.fuse_raw_gate && !cfg.fuse_proj_alog) bp.flags |= HCU_LA_FLAG_FUSE_RAW_GATE;
    if (cfg.safe_gate) bp.flags |= HCU_LA_FLAG_SAFE_GATE;
    if (cfg.auto_cp) bp.flags |= HCU_LA_FLAG_AUTO_CP;
    bp.topo = fp.topo;
    bp.fusion.scale = scale;
    bp.fusion.l2norm_eps = eps;
    bp.fusion.lower_bound = cfg.lower_bound;
    bp.fusion.gating_input_is_fp32 = cfg.gating_fp32 ? 1 : 0;

    bp.q_ptr = d_q.ptr();
    bp.k_ptr = d_k.ptr();
    bp.v_ptr = d_v.ptr();
    bp.decay_g_ptr = (cfg.fuse_raw_gate && !cfg.fuse_proj_alog) ? d_g.ptr() : d_gcum.ptr();
    bp.beta_ptr = d_b.ptr();
    bp.dout_ptr = d_do.ptr();
    bp.initial_state_ptr = cfg.with_h0 ? d_h0.ptr() : nullptr;
    bp.dht_ptr = cfg.with_dht ? static_cast<const float*>(d_dht.ptr()) : nullptr;
    bp.saved_factor0_ptr = d_f0.ptr();
    bp.saved_factor1_ptr = d_f1.ptr();
    bp.saved_h_ptr = d_sh.ptr();
    if (cp_bytes > 0u) {
        bp.cp_h0_ptr = static_cast<const float*>(d_cp.ptr());
        bp.cp_h0_bytes = cp_bytes;
    }
    bp.dq_ptr = d_dq.ptr();
    bp.dk_ptr = d_dk.ptr();
    bp.dv_ptr = d_dv.ptr();
    bp.dg_ptr = static_cast<float*>(d_dg.ptr());
    bp.dbeta_ptr = static_cast<float*>(d_db.ptr());
    bp.dh0_ptr = cfg.with_h0 ? static_cast<float*>(d_dh0.ptr()) : nullptr;
    bp.dqkv_is_fp32 = 1;

    const std::size_t bws = hcu_la_bwd_workspace_bytes(&bp);
    if (cfg.expect_exact_bwd_tape_ws) {
        const std::size_t expected = static_cast<std::size_t>(total_chunks) * static_cast<std::size_t>(Hv) * 57344u;
        if (bws != expected) {
            std::fprintf(stderr, "[FAIL] %s expected exact BWD tape ws=%zu B, got %zu B\n", cfg.name, expected, bws);
            std::exit(7);
        }
    }
    if (bws > 0u) d_bws.allocate(bws);
    LA_CHECK(hcu_la_bwd_bind_workspace(&bp, d_bws.ptr(), bws));

    auto run_bwd_pass = [&](unsigned char poison_byte,
                            std::vector<unsigned char>& out_dq,
                            std::vector<unsigned char>& out_dk,
                            std::vector<unsigned char>& out_dv,
                            std::vector<unsigned char>& out_dg,
                            std::vector<unsigned char>& out_db,
                            std::vector<unsigned char>& out_dh0) {
        d_dq.poison(poison_byte);
        d_dk.poison(poison_byte);
        d_dv.poison(poison_byte);
        d_dg.poison(poison_byte);
        d_db.poison(poison_byte);
        if (cfg.with_h0) d_dh0.poison(poison_byte);
        LA_CHECK(hcu_la_bwd_run(&bp, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        out_dq = d_dq.readback_and_verify_guards(cfg.name, "dQ");
        out_dk = d_dk.readback_and_verify_guards(cfg.name, "dK");
        out_dv = d_dv.readback_and_verify_guards(cfg.name, "dV");
        out_dg = d_dg.readback_and_verify_guards(cfg.name, "dG");
        out_db = d_db.readback_and_verify_guards(cfg.name, "dBeta");
        if (cfg.with_h0) out_dh0 = d_dh0.readback_and_verify_guards(cfg.name, "dH0");
        if (bws > 0u) (void)d_bws.readback_and_verify_guards(cfg.name, "bwd_ws");
    };

    std::vector<unsigned char> dq1, dk1, dv1, dg1, db1, dh01;
    std::vector<unsigned char> dq2, dk2, dv2, dg2, db2, dh02;
    run_bwd_pass(0x3Fu, dq1, dk1, dv1, dg1, db1, dh01);
    run_bwd_pass(0x7Eu, dq2, dk2, dv2, dg2, db2, dh02);

    check_exact_bytes(cfg.name, "dQ_2pass", dq1, dq2);
    check_exact_bytes(cfg.name, "dK_2pass", dk1, dk2);
    check_exact_bytes(cfg.name, "dV_2pass", dv1, dv2);
    check_exact_bytes(cfg.name, "dG_2pass", dg1, dg2);
    check_exact_bytes(cfg.name, "dBeta_2pass", db1, db2);
    if (cfg.with_h0) check_exact_bytes(cfg.name, "dH0_2pass", dh01, dh02);

    const ErrorStats st_dq = compare_f32_bytes(dq1, ref.dq);
    const ErrorStats st_dk = compare_f32_bytes(dk1, ref.dk);
    const ErrorStats st_dv = compare_bf16_bytes(dv1, ref.dv);
    const ErrorStats st_dg = compare_f32_bytes(dg1, ref.dg);
    const ErrorStats st_db = compare_f32_bytes(db1, ref.dbeta);
    check_stats(cfg.name, "dQ", st_dq, 0.008);
    check_stats(cfg.name, "dK", st_dk, 0.008);
    check_stats(cfg.name, "dV", st_dv, 0.008);
    check_stats(cfg.name, "dG", st_dg, 0.02);
    check_stats(cfg.name, "dBeta", st_db, 0.02);
    double dh0_rms = 0.0;
    if (cfg.with_h0) {
        const ErrorStats st_dh0 = compare_f32_bytes(dh01, ref.dh0);
        check_stats(cfg.name, "dH0", st_dh0, 0.008);
        dh0_rms = st_dh0.norm_rms;
    }
    std::printf("[PASS] %-44s dQ=%.2e dK=%.2e dV=%.2e dG=%.2e dB=%.2e dH0=%.2e ws=%zu B\n",
                cfg.name, st_dq.norm_rms, st_dk.norm_rms, st_dv.norm_rms,
                st_dg.norm_rms, st_db.norm_rms, dh0_rms, bws);
}

// ============================================================================
// 2. Recurrent (DECODE & TARGET_VERIFY) Correctness Suite (0 B WS)
// ============================================================================
struct RecurrentCase {
    const char* name;
    int B;
    int Tq;
    int Hq;
    int Hv;
    int num_slots;
    int extra_slot_pad;
    int qkv_extra_stride;
    bool state_v_first;
    bool init_bf16;
    bool final_bf16;
    bool inter_bf16;
    bool in_place;
    bool use_l2norm;
    bool fuse_raw_gate;
    bool raw_gate_use_raw_a;
    bool gating_fp32;
    bool dt_bias_bf16;
    bool safe_gate;
    float lower_bound;
    bool fuse_beta_sigmoid;
    bool allow_neg_eigval;
    bool cache_indices_i64;
    bool use_write_indices;
    bool use_has_init;
    bool eagle_tree;
    bool want_inter;
    int commit_final_to_pool;
    std::vector<int> read_slots;
    std::vector<int> write_slots;
    std::vector<std::uint8_t> has_init;
    std::vector<int> parents;
    std::uint64_t seed;
};

void run_recurrent_case(const RecurrentCase& cfg) {
    Rng rng(cfg.seed);
    const int B = cfg.B;
    const int Tq = cfg.Tq;
    const int Hq = cfg.Hq;
    const int Hv = cfg.Hv;
    const int gva = Hv / Hq;
    const int rows = B * Tq;
    const float scale = static_cast<float>(kInvSqrt128);
    const float eps = 1e-6f;
    const float sp_beta = 1.0f;
    const float sp_thresh = 20.0f;

    const int q_stride = Hq * kK + cfg.qkv_extra_stride;
    const int k_stride = Hq * kK + cfg.qkv_extra_stride;
    const int v_stride = Hv * kV + cfg.qkv_extra_stride;
    const std::size_t slot_stride = static_cast<std::size_t>(Hv) * kHeadElems + static_cast<std::size_t>(cfg.extra_slot_pad);
    const std::size_t pool_elems = static_cast<std::size_t>(cfg.num_slots) * slot_stride;

    std::vector<std::uint16_t> h_q(static_cast<std::size_t>(rows) * static_cast<std::size_t>(q_stride), f32_to_bf16_rne(0.0f));
    std::vector<std::uint16_t> h_k(static_cast<std::size_t>(rows) * static_cast<std::size_t>(k_stride), f32_to_bf16_rne(0.0f));
    std::vector<std::uint16_t> h_v(static_cast<std::size_t>(rows) * static_cast<std::size_t>(v_stride), f32_to_bf16_rne(0.0f));
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < Hq * kK; ++i) {
            h_q[static_cast<std::size_t>(r) * static_cast<std::size_t>(q_stride) + static_cast<std::size_t>(i)] = f32_to_bf16_rne(rng.uniform(-0.7f, 0.7f));
            h_k[static_cast<std::size_t>(r) * static_cast<std::size_t>(k_stride) + static_cast<std::size_t>(i)] = f32_to_bf16_rne(rng.uniform(-0.7f, 0.7f));
        }
        for (int i = 0; i < Hv * kV; ++i) {
            h_v[static_cast<std::size_t>(r) * static_cast<std::size_t>(v_stride) + static_cast<std::size_t>(i)] = f32_to_bf16_rne(rng.uniform(-0.7f, 0.7f));
        }
    }

    const std::size_t g_elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(Hv) * kK;
    const std::size_t b_elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(Hv);
    std::vector<float> h_g_f32(g_elems);
    std::vector<std::uint16_t> h_g_bf16(g_elems);
    std::vector<float> h_beta_f32(b_elems);
    std::vector<std::uint16_t> h_beta_bf16(b_elems);
    std::vector<float> h_a_log(static_cast<std::size_t>(Hv));
    std::vector<float> h_dt_bias_f32(static_cast<std::size_t>(Hv) * kK);
    std::vector<std::uint16_t> h_dt_bias_bf16(static_cast<std::size_t>(Hv) * kK);

    for (int hv = 0; hv < Hv; ++hv) {
        h_a_log[static_cast<std::size_t>(hv)] = rng.uniform(-1.2f, 0.3f);
        for (int d = 0; d < kK; ++d) {
            const float db = rng.uniform(-0.4f, 0.4f);
            h_dt_bias_f32[static_cast<std::size_t>(hv) * kK + static_cast<std::size_t>(d)] = db;
            h_dt_bias_bf16[static_cast<std::size_t>(hv) * kK + static_cast<std::size_t>(d)] = f32_to_bf16_rne(db);
        }
    }
    for (std::size_t i = 0u; i < g_elems; ++i) {
        const float x = cfg.fuse_raw_gate ? rng.uniform(-1.5f, 1.8f) : rng.uniform(-0.9f, -0.02f);
        h_g_f32[i] = x;
        h_g_bf16[i] = f32_to_bf16_rne(x);
    }
    for (std::size_t i = 0u; i < b_elems; ++i) {
        const float bx = cfg.fuse_beta_sigmoid ? rng.uniform(-2.0f, 2.0f) : rng.uniform(0.05f, 0.85f);
        h_beta_f32[i] = bx;
        h_beta_bf16[i] = f32_to_bf16_rne(bx);
    }

    std::vector<float> h_pool_in_f32(pool_elems), h_pool_out_init_f32(pool_elems);
    std::vector<std::uint16_t> h_pool_in_bf16(pool_elems), h_pool_out_init_bf16(pool_elems);
    for (std::size_t i = 0u; i < pool_elems; ++i) {
        const float v = rng.uniform(-0.4f, 0.4f);
        h_pool_in_f32[i] = v;
        h_pool_in_bf16[i] = f32_to_bf16_rne(v);
        const float c = cfg.in_place ? v : rng.uniform(-0.35f, 0.35f);
        h_pool_out_init_f32[i] = c;
        h_pool_out_init_bf16[i] = f32_to_bf16_rne(c);
    }

    // Build FP64 oracle references
    std::vector<double> ref_o(static_cast<std::size_t>(rows) * static_cast<std::size_t>(Hv) * kV, 0.0);
    std::vector<double> ref_pool_out(pool_elems, 0.0);
    for (std::size_t i = 0u; i < pool_elems; ++i) {
        ref_pool_out[i] = cfg.final_bf16 ? static_cast<double>(bf16_to_f32(h_pool_out_init_bf16[i]))
                                         : static_cast<double>(h_pool_out_init_f32[i]);
    }
    std::vector<double> ref_inter;
    if (cfg.want_inter) {
        ref_inter.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(Hv) * kHeadElems, 0.0);
    }
    std::vector<bool> slot_written(static_cast<std::size_t>(cfg.num_slots), false);

    auto l2norm_vec = [](double* x, double e) {
        double sq = 0.0;
        for (int d = 0; d < kK; ++d) sq += x[d] * x[d];
        const double inv = 1.0 / std::sqrt(sq + e);
        for (int d = 0; d < kK; ++d) x[d] *= inv;
    };

    for (int b = 0; b < B; ++b) {
        const int rslot = cfg.read_slots[static_cast<std::size_t>(b)];
        const bool rvalid = (rslot >= 0 && rslot < cfg.num_slots);
        if (!rvalid) continue;
        const bool has_init = !cfg.use_has_init || (cfg.has_init[static_cast<std::size_t>(b)] != 0u);
        const int wslot = cfg.use_write_indices ? cfg.write_slots[static_cast<std::size_t>(b)] : rslot;
        const bool wvalid = (cfg.commit_final_to_pool != 0) && (wslot >= 0 && wslot < cfg.num_slots);
        if (wvalid) slot_written[static_cast<std::size_t>(wslot)] = true;

        for (int hv = 0; hv < Hv; ++hv) {
            const int hq = hv / gva;
            std::vector<double> H_init(kHeadElems, 0.0);
            if (has_init) {
                const std::size_t base = static_cast<std::size_t>(rslot) * slot_stride + static_cast<std::size_t>(hv) * kHeadElems;
                for (std::size_t i = 0u; i < kHeadElems; ++i) {
                    H_init[i] = cfg.init_bf16 ? static_cast<double>(bf16_to_f32(h_pool_in_bf16[base + i]))
                                              : static_cast<double>(h_pool_in_f32[base + i]);
                }
            }
            std::vector<std::vector<double>> step_states(static_cast<std::size_t>(Tq));
            std::vector<double> H = H_init;

            for (int step = 0; step < Tq; ++step) {
                const int row = b * Tq + step;
                if (cfg.eagle_tree) {
                    const int p = cfg.parents[static_cast<std::size_t>(row)];
                    H = (step == 0 || p < 0) ? H_init : step_states[static_cast<std::size_t>(p)];
                }
                double qd[kK], kd[kK], vd[kV], gd[kK];
                const std::size_t qbase = static_cast<std::size_t>(row) * static_cast<std::size_t>(q_stride) + static_cast<std::size_t>(hq) * kK;
                const std::size_t kbase = static_cast<std::size_t>(row) * static_cast<std::size_t>(k_stride) + static_cast<std::size_t>(hq) * kK;
                const std::size_t vbase = static_cast<std::size_t>(row) * static_cast<std::size_t>(v_stride) + static_cast<std::size_t>(hv) * kV;
                for (int d = 0; d < kK; ++d) {
                    qd[d] = static_cast<double>(bf16_to_f32(h_q[qbase + static_cast<std::size_t>(d)]));
                    kd[d] = static_cast<double>(bf16_to_f32(h_k[kbase + static_cast<std::size_t>(d)]));
                }
                if (cfg.use_l2norm) {
                    l2norm_vec(qd, static_cast<double>(eps));
                    l2norm_vec(kd, static_cast<double>(eps));
                }
                for (int d = 0; d < kV; ++d) vd[d] = static_cast<double>(bf16_to_f32(h_v[vbase + static_cast<std::size_t>(d)]));
                const std::size_t gbase = (static_cast<std::size_t>(row) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * kK;
                const double neg_exp_a = cfg.fuse_raw_gate ? -std::exp(static_cast<double>(h_a_log[static_cast<std::size_t>(hv)])) : 0.0;
                const bool raw_is_bf16 = cfg.fuse_raw_gate && cfg.raw_gate_use_raw_a && !cfg.gating_fp32;
                for (int d = 0; d < kK; ++d) {
                    double gv = raw_is_bf16 ? static_cast<double>(bf16_to_f32(h_g_bf16[gbase + static_cast<std::size_t>(d)]))
                                            : static_cast<double>(h_g_f32[gbase + static_cast<std::size_t>(d)]);
                    if (cfg.fuse_raw_gate) {
                        const double dt = cfg.dt_bias_bf16
                            ? static_cast<double>(bf16_to_f32(h_dt_bias_bf16[static_cast<std::size_t>(hv) * kK + static_cast<std::size_t>(d)]))
                            : static_cast<double>(h_dt_bias_f32[static_cast<std::size_t>(hv) * kK + static_cast<std::size_t>(d)]);
                        gv = neg_exp_a * fp64_softplus(gv + dt, static_cast<double>(sp_beta), static_cast<double>(sp_thresh));
                    }
                    if (cfg.safe_gate && cfg.lower_bound < 0.0f) {
                        gv = std::max(gv, static_cast<double>(cfg.lower_bound));
                    }
                    gd[d] = gv;
                }
                const std::size_t boff = static_cast<std::size_t>(row) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv);
                double bv = cfg.gating_fp32 ? static_cast<double>(h_beta_f32[boff])
                                            : static_cast<double>(bf16_to_f32(h_beta_bf16[boff]));
                if (cfg.fuse_beta_sigmoid) bv = fp64_sigmoid(bv);
                if (cfg.allow_neg_eigval) bv *= 2.0;

                const std::size_t obase = (static_cast<std::size_t>(row) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * kV;
                fp64_kda_step_dim(kK, kV, cfg.state_v_first, qd, kd, vd, gd, bv, static_cast<double>(scale), H, &ref_o[obase]);
                step_states[static_cast<std::size_t>(step)] = H;
                if (cfg.want_inter) {
                    const std::size_t ioff = (static_cast<std::size_t>(row) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * kHeadElems;
                    std::copy(H.begin(), H.end(), ref_inter.begin() + static_cast<std::ptrdiff_t>(ioff));
                }
                if (step == Tq - 1 && wvalid) {
                    const std::size_t foff = static_cast<std::size_t>(wslot) * slot_stride + static_cast<std::size_t>(hv) * kHeadElems;
                    std::copy(H.begin(), H.end(), ref_pool_out.begin() + static_cast<std::ptrdiff_t>(foff));
                }
            }
        }
    }

    // Guard-banded Device Allocations (strictly 0 B workspace!)
    const std::size_t in_elem_sz = cfg.init_bf16 ? 2u : 4u;
    const std::size_t out_elem_sz = cfg.final_bf16 ? 2u : 4u;
    const std::size_t inter_elem_sz = cfg.inter_bf16 ? 2u : 4u;
    const std::size_t pool_in_bytes = pool_elems * in_elem_sz;
    const std::size_t pool_out_bytes = pool_elems * out_elem_sz;
    const std::size_t o_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(Hv) * kV * 2u;
    const std::size_t inter_bytes = cfg.want_inter
        ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(Hv) * kHeadElems * inter_elem_sz : 0u;
    const bool raw_is_bf16 = cfg.fuse_raw_gate && cfg.raw_gate_use_raw_a && !cfg.gating_fp32;

    GuardedDevBuf d_q, d_k, d_v, d_g, d_b, d_alog, d_dt, d_pin, d_pout, d_o, d_inter, d_slots, d_wslots, d_hinit, d_par;
    d_q.allocate(h_q.size() * 2u, h_q.data());
    d_k.allocate(h_k.size() * 2u, h_k.data());
    d_v.allocate(h_v.size() * 2u, h_v.data());
    d_g.allocate(g_elems * (raw_is_bf16 ? 2u : 4u),
                 raw_is_bf16 ? static_cast<const void*>(h_g_bf16.data()) : static_cast<const void*>(h_g_f32.data()));
    d_b.allocate(b_elems * (cfg.gating_fp32 ? 4u : 2u),
                 cfg.gating_fp32 ? static_cast<const void*>(h_beta_f32.data()) : static_cast<const void*>(h_beta_bf16.data()));
    d_pin.allocate(pool_in_bytes);
    if (!cfg.in_place) d_pout.allocate(pool_out_bytes);
    d_o.allocate(o_bytes);
    if (cfg.want_inter) d_inter.allocate(inter_bytes);
    if (cfg.fuse_raw_gate) {
        d_alog.allocate(h_a_log.size() * 4u, h_a_log.data());
        d_dt.allocate(h_dt_bias_f32.size() * (cfg.dt_bias_bf16 ? 2u : 4u),
                      cfg.dt_bias_bf16 ? static_cast<const void*>(h_dt_bias_bf16.data()) : static_cast<const void*>(h_dt_bias_f32.data()));
    }
    if (cfg.cache_indices_i64) {
        std::vector<std::int64_t> s64(cfg.read_slots.begin(), cfg.read_slots.end());
        d_slots.allocate(s64.size() * 8u, s64.data());
        if (cfg.use_write_indices) {
            std::vector<std::int64_t> w64(cfg.write_slots.begin(), cfg.write_slots.end());
            d_wslots.allocate(w64.size() * 8u, w64.data());
        }
    } else {
        std::vector<std::int32_t> s32(cfg.read_slots.begin(), cfg.read_slots.end());
        d_slots.allocate(s32.size() * 4u, s32.data());
        if (cfg.use_write_indices) {
            std::vector<std::int32_t> w32(cfg.write_slots.begin(), cfg.write_slots.end());
            d_wslots.allocate(w32.size() * 4u, w32.data());
        }
    }
    if (cfg.use_has_init) d_hinit.allocate(cfg.has_init.size(), cfg.has_init.data());
    if (cfg.eagle_tree) {
        std::vector<std::int32_t> p32(cfg.parents.begin(), cfg.parents.end());
        d_par.allocate(p32.size() * 4u, p32.data());
    }

    HcuLaRecurrentParams p;
    hcu_la_recurrent_params_init(&p);
    p.variant = HCU_LA_VARIANT_KDA;
    p.flags = HCU_LA_FLAG_PAGED_INIT_STATE | HCU_LA_FLAG_PAGED_FINAL_STATE;
    if (cfg.state_v_first) p.flags |= HCU_LA_FLAG_STATE_V_FIRST;
    if (cfg.init_bf16) p.flags |= HCU_LA_FLAG_INIT_STATE_BF16;
    if (cfg.final_bf16) p.flags |= HCU_LA_FLAG_FINAL_STATE_BF16;
    if (cfg.inter_bf16) p.flags |= HCU_LA_FLAG_INTERMEDIATE_STATE_BF16;
    if (cfg.use_l2norm) p.flags |= HCU_LA_FLAG_USE_QK_L2NORM;
    if (cfg.fuse_raw_gate) p.flags |= HCU_LA_FLAG_FUSE_RAW_GATE;
    if (cfg.fuse_beta_sigmoid) p.flags |= HCU_LA_FLAG_FUSE_BETA_SIGMOID;
    if (cfg.allow_neg_eigval) p.flags |= HCU_LA_FLAG_ALLOW_NEG_EIGVAL;
    if (cfg.safe_gate) p.flags |= HCU_LA_FLAG_SAFE_GATE;

    p.batch_size = B;
    p.query_tokens_per_seq = Tq;
    p.num_query_heads = Hq;
    p.num_value_heads = Hv;
    p.cache_indices_is_i64 = cfg.cache_indices_i64 ? 1 : 0;
    p.commit_final_to_pool = cfg.commit_final_to_pool;
    p.state_slot_stride_elems = static_cast<std::int64_t>(slot_stride);
    p.num_state_slots = cfg.num_slots;
    p.q_row_stride_elems = (cfg.qkv_extra_stride > 0) ? q_stride : 0;
    p.k_row_stride_elems = (cfg.qkv_extra_stride > 0) ? k_stride : 0;
    p.v_row_stride_elems = (cfg.qkv_extra_stride > 0) ? v_stride : 0;

    p.fusion.scale = scale;
    p.fusion.l2norm_eps = eps;
    p.fusion.softplus_beta = sp_beta;
    p.fusion.softplus_threshold = sp_thresh;
    p.fusion.lower_bound = cfg.lower_bound;
    p.fusion.dt_bias_is_bf16 = cfg.dt_bias_bf16 ? 1 : 0;
    p.fusion.gating_input_is_fp32 = cfg.gating_fp32 ? 1 : 0;
    p.fusion.a_log_ptr = cfg.fuse_raw_gate ? static_cast<const float*>(d_alog.ptr()) : nullptr;
    p.fusion.dt_bias_ptr = cfg.fuse_raw_gate ? d_dt.ptr() : nullptr;
    if (cfg.fuse_raw_gate && cfg.raw_gate_use_raw_a) {
        p.fusion.raw_a_ptr = d_g.ptr();
        p.decay_g_ptr = nullptr;
    } else {
        p.decay_g_ptr = d_g.ptr();
    }
    p.beta_ptr = d_b.ptr();
    p.q_ptr = d_q.ptr();
    p.k_ptr = d_k.ptr();
    p.v_ptr = d_v.ptr();
    p.d_cache_indices = d_slots.ptr();
    p.d_write_cache_indices = cfg.use_write_indices ? d_wslots.ptr() : nullptr;
    p.d_has_initial_state = cfg.use_has_init ? static_cast<const std::uint8_t*>(d_hinit.ptr()) : nullptr;
    p.d_parent_token_idx = cfg.eagle_tree ? static_cast<const std::int32_t*>(d_par.ptr()) : nullptr;
    p.state_in_ptr = d_pin.ptr();
    p.state_out_ptr = (cfg.commit_final_to_pool != 0) ? (cfg.in_place ? d_pin.ptr() : d_pout.ptr()) : nullptr;
    p.o_ptr = d_o.ptr();
    p.intermediate_states_out_ptr = cfg.want_inter ? d_inter.ptr() : nullptr;

    auto reset_outputs = [&](unsigned char poison_b) {
        d_pin.upload(cfg.init_bf16 ? static_cast<const void*>(h_pool_in_bf16.data())
                                   : static_cast<const void*>(h_pool_in_f32.data()));
        if (!cfg.in_place) {
            d_pout.upload(cfg.final_bf16 ? static_cast<const void*>(h_pool_out_init_bf16.data())
                                         : static_cast<const void*>(h_pool_out_init_f32.data()));
        }
        d_o.poison(poison_b);
        if (cfg.want_inter) d_inter.poison(poison_b);
    };

    reset_outputs(0x3Fu);
    LA_CHECK(hcu_la_recurrent_run(&p, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    const auto o1 = d_o.readback_and_verify_guards(cfg.name, "O");
    const auto pin1 = d_pin.readback_and_verify_guards(cfg.name, "pool_in");
    const auto pout1 = cfg.in_place ? pin1 : d_pout.readback_and_verify_guards(cfg.name, "pool_out");
    const auto inter1 = cfg.want_inter ? d_inter.readback_and_verify_guards(cfg.name, "inter") : std::vector<unsigned char>{};

    reset_outputs(0x7Eu);
    LA_CHECK(hcu_la_recurrent_run(&p, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    const auto o2 = d_o.readback_and_verify_guards(cfg.name, "O_p2");
    const auto pout2 = cfg.in_place ? d_pin.readback_and_verify_guards(cfg.name, "pool_in_p2")
                                    : d_pout.readback_and_verify_guards(cfg.name, "pool_out_p2");
    const auto inter2 = cfg.want_inter ? d_inter.readback_and_verify_guards(cfg.name, "inter_p2") : std::vector<unsigned char>{};

    check_exact_bytes(cfg.name, "O_2pass", o1, o2);
    check_exact_bytes(cfg.name, "pool_2pass", pout1, pout2);
    if (cfg.want_inter) check_exact_bytes(cfg.name, "inter_2pass", inter1, inter2);

    const ErrorStats st_o = compare_bf16_bytes(o1, ref_o);
    check_stats(cfg.name, "O", st_o, 0.008);
    // Exact zero check on -1 sentinel slots
    const auto* o1_u16 = reinterpret_cast<const std::uint16_t*>(o1.data());
    for (int b = 0; b < B; ++b) {
        const int rslot = cfg.read_slots[static_cast<std::size_t>(b)];
        if (rslot < 0 || rslot >= cfg.num_slots) {
            for (int step = 0; step < Tq; ++step) {
                const std::size_t base = static_cast<std::size_t>(b * Tq + step) * static_cast<std::size_t>(Hv) * kV;
                for (std::size_t i = 0u; i < static_cast<std::size_t>(Hv) * kV; ++i) {
                    if (o1_u16[base + i] != 0u) {
                        std::fprintf(stderr, "[FAIL] %s -1 sentinel b=%d step=%d O[%zu]=0x%04x != 0\n",
                                     cfg.name, b, step, i, unsigned(o1_u16[base + i]));
                        std::exit(6);
                    }
                }
            }
        }
    }

    if (cfg.commit_final_to_pool == 0) {
        const void* orig_in = cfg.init_bf16 ? static_cast<const void*>(h_pool_in_bf16.data())
                                            : static_cast<const void*>(h_pool_in_f32.data());
        check_exact_raw(cfg.name, "commit0_pool_unmutated", pin1.data(), orig_in, pool_in_bytes);
    } else {
        const auto* orig_out = cfg.final_bf16
            ? reinterpret_cast<const unsigned char*>(h_pool_out_init_bf16.data())
            : reinterpret_cast<const unsigned char*>(h_pool_out_init_f32.data());
        for (int s = 0; s < cfg.num_slots; ++s) {
            const std::size_t sb = static_cast<std::size_t>(s) * slot_stride * out_elem_sz;
            if (!slot_written[static_cast<std::size_t>(s)]) {
                check_exact_raw(cfg.name, "untouched_slot", pout1.data() + sb, orig_out + sb, slot_stride * out_elem_sz);
            } else if (cfg.extra_slot_pad > 0) {
                const std::size_t pb = sb + static_cast<std::size_t>(Hv) * kHeadElems * out_elem_sz;
                check_exact_raw(cfg.name, "slot_padding", pout1.data() + pb, orig_out + pb,
                                static_cast<std::size_t>(cfg.extra_slot_pad) * out_elem_sz);
            }
        }
        const double ht_tol = (cfg.final_bf16 || (cfg.eagle_tree && cfg.inter_bf16)) ? 0.008 : 1e-4;
        const ErrorStats st_ht = cfg.final_bf16 ? compare_bf16_bytes(pout1, ref_pool_out)
                                                : compare_f32_bytes(pout1, ref_pool_out);
        check_stats(cfg.name, "ht", st_ht, ht_tol);
    }

    if (cfg.want_inter) {
        const double itol = cfg.inter_bf16 ? 0.008 : 1e-4;
        const ErrorStats st_i = cfg.inter_bf16 ? compare_bf16_bytes(inter1, ref_inter)
                                               : compare_f32_bytes(inter1, ref_inter);
        check_stats(cfg.name, "inter", st_i, itol);
        std::printf("[PASS] %-44s O_rms=%.3e inter_rms=%.3e ws=0 B\n", cfg.name, st_o.norm_rms, st_i.norm_rms);
    } else {
        std::printf("[PASS] %-44s O_rms=%.3e ws=0 B\n", cfg.name, st_o.norm_rms);
    }
}

// ============================================================================
// 3. SGLang EXTEND (Varlen + Paged + d_has_initial_state) Correctness Suite
// ============================================================================
struct ExtendCase {
    const char* name;
    std::vector<int> seq_lens;
    int Hq;
    int Hv;
    int num_slots;
    int extra_slot_pad;
    bool state_v_first;
    bool init_bf16;
    bool final_bf16;
    bool in_place;
    bool use_l2norm;
    bool fuse_raw_gate;
    bool fuse_proj_alog;
    bool raw_a_bf16;
    bool dt_bias_bf16;
    bool safe_gate;
    float lower_bound;
    bool fuse_beta_sigmoid;
    bool allow_neg_eigval;
    bool beta_fp32;
    bool cache_indices_i64;
    std::vector<int> slots;
    std::vector<std::uint8_t> has_init;
    std::uint64_t seed;
};

void run_extend_case(const ExtendCase& cfg) {
    Rng rng(cfg.seed);
    const int S = static_cast<int>(cfg.seq_lens.size());
    const int Hq = cfg.Hq;
    const int Hv = cfg.Hv;
    const int gva = Hv / Hq;
    const float scale = static_cast<float>(kInvSqrt128);
    const float eps = 1e-6f;
    const float sp_beta = 1.0f;
    const float sp_thresh = 20.0f;

    std::vector<std::int64_t> cu_seqlens(static_cast<std::size_t>(S + 1), 0);
    for (int s = 0; s < S; ++s) {
        cu_seqlens[static_cast<std::size_t>(s + 1)] =
            cu_seqlens[static_cast<std::size_t>(s)] + cfg.seq_lens[static_cast<std::size_t>(s)];
    }
    const int T = static_cast<int>(cu_seqlens[static_cast<std::size_t>(S)]);
    const std::size_t slot_stride = static_cast<std::size_t>(Hv) * kHeadElems + static_cast<std::size_t>(cfg.extra_slot_pad);
    const std::size_t pool_elems = static_cast<std::size_t>(cfg.num_slots) * slot_stride;

    std::vector<std::uint16_t> h_q(static_cast<std::size_t>(T) * static_cast<std::size_t>(Hq) * kK);
    std::vector<std::uint16_t> h_k(static_cast<std::size_t>(T) * static_cast<std::size_t>(Hq) * kK);
    std::vector<std::uint16_t> h_v(static_cast<std::size_t>(T) * static_cast<std::size_t>(Hv) * kV);
    const float qk_bound = cfg.use_l2norm ? 0.6f : 0.14f;
    for (std::size_t i = 0u; i < h_q.size(); ++i) {
        h_q[i] = f32_to_bf16_rne(rng.uniform(-qk_bound, qk_bound));
        h_k[i] = f32_to_bf16_rne(rng.uniform(-qk_bound, qk_bound));
    }
    for (std::size_t i = 0u; i < h_v.size(); ++i) h_v[i] = f32_to_bf16_rne(rng.uniform(-0.6f, 0.6f));

    const std::size_t g_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(Hv) * kK;
    const std::size_t b_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(Hv);
    std::vector<float> h_g_f32(g_elems), h_beta_f32(b_elems), h_a_log(static_cast<std::size_t>(Hv)), h_dt_f32(static_cast<std::size_t>(Hv) * kK);
    std::vector<std::uint16_t> h_g_bf16(g_elems), h_beta_bf16(b_elems), h_dt_bf16(static_cast<std::size_t>(Hv) * kK);

    for (int hv = 0; hv < Hv; ++hv) {
        h_a_log[static_cast<std::size_t>(hv)] = rng.uniform(-1.3f, 0.1f);
        for (int d = 0; d < kK; ++d) {
            const float db = rng.uniform(-0.3f, 0.3f);
            h_dt_f32[static_cast<std::size_t>(hv) * kK + static_cast<std::size_t>(d)] = db;
            h_dt_bf16[static_cast<std::size_t>(hv) * kK + static_cast<std::size_t>(d)] = f32_to_bf16_rne(db);
        }
    }
    for (std::size_t i = 0u; i < g_elems; ++i) {
        const float x = (cfg.fuse_raw_gate && cfg.fuse_proj_alog) ? rng.uniform(-1.2f, 1.0f) : rng.uniform(-0.18f, -0.01f);
        h_g_f32[i] = x;
        h_g_bf16[i] = f32_to_bf16_rne(x);
    }
    for (std::size_t i = 0u; i < b_elems; ++i) {
        const float bx = cfg.fuse_beta_sigmoid ? rng.uniform(-1.5f, 1.5f) : rng.uniform(0.05f, 0.55f);
        h_beta_f32[i] = bx;
        h_beta_bf16[i] = f32_to_bf16_rne(bx);
    }

    std::vector<double> oracle_g_nat(g_elems);
    const bool raw_bf16 = cfg.fuse_raw_gate && cfg.fuse_proj_alog && cfg.raw_a_bf16 && !cfg.beta_fp32;
    for (int t = 0; t < T; ++t) {
        for (int hv = 0; hv < Hv; ++hv) {
            const double neg_exp_a = (cfg.fuse_raw_gate && cfg.fuse_proj_alog)
                ? -std::exp(static_cast<double>(h_a_log[static_cast<std::size_t>(hv)])) : 0.0;
            for (int d = 0; d < kK; ++d) {
                const std::size_t idx = (static_cast<std::size_t>(t) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * kK + static_cast<std::size_t>(d);
                double gv = raw_bf16 ? static_cast<double>(bf16_to_f32(h_g_bf16[idx])) : static_cast<double>(h_g_f32[idx]);
                if (cfg.fuse_raw_gate && cfg.fuse_proj_alog) {
                    const double dt = cfg.dt_bias_bf16
                        ? static_cast<double>(bf16_to_f32(h_dt_bf16[static_cast<std::size_t>(hv) * kK + static_cast<std::size_t>(d)]))
                        : static_cast<double>(h_dt_f32[static_cast<std::size_t>(hv) * kK + static_cast<std::size_t>(d)]);
                    gv = neg_exp_a * fp64_softplus(gv + dt, static_cast<double>(sp_beta), static_cast<double>(sp_thresh));
                }
                if (cfg.safe_gate && cfg.lower_bound < 0.0f) gv = std::max(gv, static_cast<double>(cfg.lower_bound));
                oracle_g_nat[idx] = gv;
            }
        }
    }
    const std::vector<float> h_g_cum = build_g_cum_log2(oracle_g_nat, cu_seqlens, Hv);

    std::vector<float> h_pin_f32(pool_elems), h_pout_init_f32(pool_elems);
    std::vector<std::uint16_t> h_pin_bf16(pool_elems), h_pout_init_bf16(pool_elems);
    for (std::size_t i = 0u; i < pool_elems; ++i) {
        const float v = rng.uniform(-0.35f, 0.35f);
        h_pin_f32[i] = v;
        h_pin_bf16[i] = f32_to_bf16_rne(v);
        const float c = cfg.in_place ? v : rng.uniform(-0.35f, 0.35f);
        h_pout_init_f32[i] = c;
        h_pout_init_bf16[i] = f32_to_bf16_rne(c);
    }

    // FP64 Oracle
    std::vector<double> ref_o(static_cast<std::size_t>(T) * static_cast<std::size_t>(Hv) * kV, 0.0);
    std::vector<double> ref_pool_out(pool_elems, 0.0);
    for (std::size_t i = 0u; i < pool_elems; ++i) {
        ref_pool_out[i] = cfg.final_bf16 ? static_cast<double>(bf16_to_f32(h_pout_init_bf16[i]))
                                         : static_cast<double>(h_pout_init_f32[i]);
    }
    std::vector<bool> slot_written(static_cast<std::size_t>(cfg.num_slots), false);
    auto l2norm_vec = [](double* x, double e) {
        double sq = 0.0;
        for (int d = 0; d < kK; ++d) sq += x[d] * x[d];
        const double inv = 1.0 / std::sqrt(sq + e);
        for (int d = 0; d < kK; ++d) x[d] *= inv;
    };

    for (int s = 0; s < S; ++s) {
        const int t0 = static_cast<int>(cu_seqlens[static_cast<std::size_t>(s)]);
        const int len = cfg.seq_lens[static_cast<std::size_t>(s)];
        if (len <= 0) continue;
        const int slot = cfg.slots[static_cast<std::size_t>(s)];
        const bool slot_valid = (slot >= 0 && slot < cfg.num_slots);
        const bool has_init = slot_valid && (cfg.has_init.empty() || cfg.has_init[static_cast<std::size_t>(s)] != 0u);
        if (slot_valid) slot_written[static_cast<std::size_t>(slot)] = true;

        for (int hv = 0; hv < Hv; ++hv) {
            const int hq = hv / gva;
            std::vector<double> H(kHeadElems, 0.0);
            if (has_init) {
                const std::size_t base = static_cast<std::size_t>(slot) * slot_stride + static_cast<std::size_t>(hv) * kHeadElems;
                for (std::size_t i = 0u; i < kHeadElems; ++i) {
                    H[i] = cfg.init_bf16 ? static_cast<double>(bf16_to_f32(h_pin_bf16[base + i]))
                                         : static_cast<double>(h_pin_f32[base + i]);
                }
            }
            for (int r = 0; r < len; ++r) {
                const int tok = t0 + r;
                double qd[kK], kd[kK], vd[kV], gd[kK];
                const std::size_t qk_base = (static_cast<std::size_t>(tok) * static_cast<std::size_t>(Hq) + static_cast<std::size_t>(hq)) * kK;
                const std::size_t v_base = (static_cast<std::size_t>(tok) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * kV;
                const std::size_t g_base = (static_cast<std::size_t>(tok) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * kK;
                for (int d = 0; d < kK; ++d) {
                    qd[d] = static_cast<double>(bf16_to_f32(h_q[qk_base + static_cast<std::size_t>(d)]));
                    kd[d] = static_cast<double>(bf16_to_f32(h_k[qk_base + static_cast<std::size_t>(d)]));
                    gd[d] = oracle_g_nat[g_base + static_cast<std::size_t>(d)];
                }
                if (cfg.use_l2norm) {
                    l2norm_vec(qd, static_cast<double>(eps));
                    l2norm_vec(kd, static_cast<double>(eps));
                }
                for (int d = 0; d < kV; ++d) vd[d] = static_cast<double>(bf16_to_f32(h_v[v_base + static_cast<std::size_t>(d)]));
                const std::size_t boff = static_cast<std::size_t>(tok) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv);
                double bv = cfg.beta_fp32 ? static_cast<double>(h_beta_f32[boff]) : static_cast<double>(bf16_to_f32(h_beta_bf16[boff]));
                if (cfg.fuse_beta_sigmoid) bv = fp64_sigmoid(bv);
                if (cfg.allow_neg_eigval) bv *= 2.0;
                fp64_kda_step_dim(kK, kV, cfg.state_v_first, qd, kd, vd, gd, bv, static_cast<double>(scale), H, &ref_o[v_base]);
            }
            if (slot_valid) {
                const std::size_t foff = static_cast<std::size_t>(slot) * slot_stride + static_cast<std::size_t>(hv) * kHeadElems;
                std::copy(H.begin(), H.end(), ref_pool_out.begin() + static_cast<std::ptrdiff_t>(foff));
            }
        }
    }

    const std::size_t in_elem_sz = cfg.init_bf16 ? 2u : 4u;
    const std::size_t out_elem_sz = cfg.final_bf16 ? 2u : 4u;
    const std::size_t pool_in_bytes = pool_elems * in_elem_sz;
    const std::size_t pool_out_bytes = pool_elems * out_elem_sz;
    const std::size_t o_bytes = static_cast<std::size_t>(T) * static_cast<std::size_t>(Hv) * kV * 2u;

    GuardedDevBuf d_q, d_k, d_v, d_g, d_b, d_pin, d_pout, d_o, d_ws, d_cu, d_slots, d_hinit, d_alog, d_dt;
    d_q.allocate(h_q.size() * 2u, h_q.data());
    d_k.allocate(h_k.size() * 2u, h_k.data());
    d_v.allocate(h_v.size() * 2u, h_v.data());
    if (raw_bf16) d_g.allocate(g_elems * 2u, h_g_bf16.data());
    else if (cfg.fuse_raw_gate) d_g.allocate(g_elems * 4u, h_g_f32.data());
    else d_g.allocate(g_elems * 4u, h_g_cum.data());
    d_b.allocate(b_elems * (cfg.beta_fp32 ? 4u : 2u),
                 cfg.beta_fp32 ? static_cast<const void*>(h_beta_f32.data()) : static_cast<const void*>(h_beta_bf16.data()));
    d_pin.allocate(pool_in_bytes);
    if (!cfg.in_place) d_pout.allocate(pool_out_bytes);
    d_o.allocate(o_bytes);
    d_cu.allocate(cu_seqlens.size() * sizeof(std::int64_t), cu_seqlens.data());
    if (cfg.cache_indices_i64) {
        std::vector<std::int64_t> s64(cfg.slots.begin(), cfg.slots.end());
        d_slots.allocate(s64.size() * 8u, s64.data());
    } else {
        std::vector<std::int32_t> s32(cfg.slots.begin(), cfg.slots.end());
        d_slots.allocate(s32.size() * 4u, s32.data());
    }
    if (!cfg.has_init.empty()) d_hinit.allocate(cfg.has_init.size(), cfg.has_init.data());
    if (cfg.fuse_raw_gate && cfg.fuse_proj_alog) {
        d_alog.allocate(h_a_log.size() * 4u, h_a_log.data());
        d_dt.allocate(h_dt_f32.size() * (cfg.dt_bias_bf16 ? 2u : 4u),
                      cfg.dt_bias_bf16 ? static_cast<const void*>(h_dt_bf16.data()) : static_cast<const void*>(h_dt_f32.data()));
    }

    HcuLaFwdParams p;
    hcu_la_fwd_params_init(&p);
    p.variant = HCU_LA_VARIANT_KDA;
    p.ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;
    p.flags = HCU_LA_FLAG_PAGED_INIT_STATE | HCU_LA_FLAG_PAGED_FINAL_STATE;
    if (cfg.state_v_first) p.flags |= HCU_LA_FLAG_STATE_V_FIRST;
    if (cfg.init_bf16) p.flags |= HCU_LA_FLAG_INIT_STATE_BF16;
    if (cfg.final_bf16) p.flags |= HCU_LA_FLAG_FINAL_STATE_BF16;
    if (cfg.use_l2norm) p.flags |= HCU_LA_FLAG_USE_QK_L2NORM;
    if (cfg.fuse_raw_gate) p.flags |= HCU_LA_FLAG_FUSE_RAW_GATE;
    if (cfg.fuse_beta_sigmoid) p.flags |= HCU_LA_FLAG_FUSE_BETA_SIGMOID;
    if (cfg.allow_neg_eigval) p.flags |= HCU_LA_FLAG_ALLOW_NEG_EIGVAL;
    if (cfg.safe_gate) p.flags |= HCU_LA_FLAG_SAFE_GATE;

    p.topo.batch_size = 1;
    p.topo.is_varlen = 1;
    p.topo.num_sequences = S;
    p.topo.num_tokens = T;
    p.topo.num_query_heads = Hq;
    p.topo.num_value_heads = Hv;
    p.topo.cache_indices_is_i64 = cfg.cache_indices_i64 ? 1 : 0;
    p.topo.host_cu_seqlens = nullptr;  // Device-only varlen (HIP-Graph / SGLang parity)
    p.topo.d_cu_seqlens = static_cast<const std::int64_t*>(d_cu.ptr());
    p.topo.d_cache_indices = d_slots.ptr();
    p.topo.d_has_initial_state = cfg.has_init.empty() ? nullptr : static_cast<const std::uint8_t*>(d_hinit.ptr());
    p.topo.state_slot_stride_elems = static_cast<std::int64_t>(slot_stride);
    p.topo.num_state_slots = cfg.num_slots;

    p.fusion.scale = scale;
    p.fusion.l2norm_eps = eps;
    p.fusion.softplus_beta = sp_beta;
    p.fusion.softplus_threshold = sp_thresh;
    p.fusion.lower_bound = cfg.lower_bound;
    p.fusion.dt_bias_is_bf16 = cfg.dt_bias_bf16 ? 1 : 0;
    p.fusion.gating_input_is_fp32 = cfg.beta_fp32 ? 1 : 0;
    p.fusion.a_log_ptr = (cfg.fuse_raw_gate && cfg.fuse_proj_alog) ? static_cast<const float*>(d_alog.ptr()) : nullptr;
    p.fusion.dt_bias_ptr = (cfg.fuse_raw_gate && cfg.fuse_proj_alog) ? d_dt.ptr() : nullptr;
    if (cfg.fuse_raw_gate && cfg.fuse_proj_alog && cfg.raw_a_bf16) {
        p.fusion.raw_a_ptr = d_g.ptr();
        p.decay_g_ptr = nullptr;
    } else {
        p.decay_g_ptr = d_g.ptr();
    }
    p.beta_ptr = d_b.ptr();
    p.q_ptr = d_q.ptr();
    p.k_ptr = d_k.ptr();
    p.v_ptr = d_v.ptr();
    p.o_ptr = d_o.ptr();
    p.initial_state_ptr = d_pin.ptr();
    p.final_state_ptr = cfg.in_place ? d_pin.ptr() : d_pout.ptr();

    const std::size_t ws_bytes = hcu_la_fwd_workspace_bytes(&p);
    if (ws_bytes > 0u) d_ws.allocate(ws_bytes);
    LA_CHECK(hcu_la_fwd_bind_workspace(&p, d_ws.ptr(), ws_bytes));

    auto reset_outputs = [&](unsigned char poison_b) {
        d_pin.upload(cfg.init_bf16 ? static_cast<const void*>(h_pin_bf16.data()) : static_cast<const void*>(h_pin_f32.data()));
        if (!cfg.in_place) {
            d_pout.upload(cfg.final_bf16 ? static_cast<const void*>(h_pout_init_bf16.data()) : static_cast<const void*>(h_pout_init_f32.data()));
        }
        d_o.poison(poison_b);
    };

    reset_outputs(0x3Fu);
    LA_CHECK(hcu_la_fwd_run(&p, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    const auto o1 = d_o.readback_and_verify_guards(cfg.name, "O");
    const auto pout1 = cfg.in_place ? d_pin.readback_and_verify_guards(cfg.name, "pool_in")
                                    : d_pout.readback_and_verify_guards(cfg.name, "pool_out");

    reset_outputs(0x7Eu);
    LA_CHECK(hcu_la_fwd_run(&p, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    const auto o2 = d_o.readback_and_verify_guards(cfg.name, "O_p2");
    const auto pout2 = cfg.in_place ? d_pin.readback_and_verify_guards(cfg.name, "pool_in_p2")
                                    : d_pout.readback_and_verify_guards(cfg.name, "pool_out_p2");
    check_exact_bytes(cfg.name, "O_2pass", o1, o2);
    check_exact_bytes(cfg.name, "pool_2pass", pout1, pout2);

    const auto* orig_out = cfg.final_bf16
        ? reinterpret_cast<const unsigned char*>(h_pout_init_bf16.data())
        : reinterpret_cast<const unsigned char*>(h_pout_init_f32.data());
    for (int s = 0; s < cfg.num_slots; ++s) {
        const std::size_t sb = static_cast<std::size_t>(s) * slot_stride * out_elem_sz;
        if (!slot_written[static_cast<std::size_t>(s)]) {
            check_exact_raw(cfg.name, "untouched_slot", pout1.data() + sb, orig_out + sb, slot_stride * out_elem_sz);
        } else if (cfg.extra_slot_pad > 0) {
            const std::size_t pb = sb + static_cast<std::size_t>(Hv) * kHeadElems * out_elem_sz;
            check_exact_raw(cfg.name, "slot_padding", pout1.data() + pb, orig_out + pb,
                            static_cast<std::size_t>(cfg.extra_slot_pad) * out_elem_sz);
        }
    }

    const ErrorStats st_o = compare_bf16_bytes(o1, ref_o);
    const ErrorStats st_ht = cfg.final_bf16 ? compare_bf16_bytes(pout1, ref_pool_out)
                                            : compare_f32_bytes(pout1, ref_pool_out);
    check_stats(cfg.name, "O", st_o, 0.008);
    check_stats(cfg.name, "ht", st_ht, 0.008);
    std::printf("[PASS] %-44s O_rms=%.3e ht_rms=%.3e ws=%zu B\n", cfg.name, st_o.norm_rms, st_ht.norm_rms, ws_bytes);
}

// ============================================================================
// 4. Cold / L2-Flushed E2E Benchmark Harness (64 MiB L2 Flush + HIP Events)
// ============================================================================
__global__ __launch_bounds__(256)
void kda_l2_flush_kernel(std::uint64_t* dst, std::size_t n_u64, std::uint64_t seed) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < n_u64; i += stride) {
        dst[i] = seed ^ i;
    }
}

__device__ __forceinline__ std::uint16_t kda_bench_f32_to_bf16(float x) {
    unsigned int u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<std::uint16_t>(u >> 16u);
}

__device__ __forceinline__ float kda_bench_hash_u01(std::uint64_t idx, std::uint64_t seed) {
    std::uint64_t z = (idx + 1ULL) * 0x9E3779B97F4A7C15ULL ^ seed;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31u);
    return static_cast<float>((z >> 40u) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

__global__ __launch_bounds__(256)
void kda_bench_fill_bf16_kernel(std::uint16_t* dst, std::size_t n, float lo, float hi, std::uint64_t seed) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const float span = hi - lo;
    for (std::size_t i = tid; i < n; i += stride) {
        const float v = lo + span * kda_bench_hash_u01(static_cast<std::uint64_t>(i), seed);
        dst[i] = kda_bench_f32_to_bf16(v);
    }
}

__global__ __launch_bounds__(256)
void kda_bench_fill_f32_kernel(float* dst, std::size_t n, float lo, float hi, std::uint64_t seed) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const float span = hi - lo;
    for (std::size_t i = tid; i < n; i += stride) {
        dst[i] = lo + span * kda_bench_hash_u01(static_cast<std::uint64_t>(i), seed);
    }
}

__global__ __launch_bounds__(256)
void kda_bench_fill_gcum_kernel(float* dst, int B, int T_seq, int Hv, std::uint64_t seed) {
    const int nchunks = (T_seq + HCU_LA_CHUNK_SIZE - 1) / HCU_LA_CHUNK_SIZE;
    const std::size_t total_lanes =
        static_cast<std::size_t>(B) * static_cast<std::size_t>(nchunks) * static_cast<std::size_t>(Hv) * kK;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t lane = tid; lane < total_lanes; lane += stride) {
        const int d = static_cast<int>(lane % kK);
        std::size_t tmp = lane / kK;
        const int hv = static_cast<int>(tmp % static_cast<std::size_t>(Hv));
        tmp /= static_cast<std::size_t>(Hv);
        const int ci = static_cast<int>(tmp % static_cast<std::size_t>(nchunks));
        const int b = static_cast<int>(tmp / static_cast<std::size_t>(nchunks));
        const int r_base = ci * HCU_LA_CHUNK_SIZE;
        const int len = (T_seq - r_base < HCU_LA_CHUNK_SIZE) ? (T_seq - r_base) : HCU_LA_CHUNK_SIZE;
        float acc = 0.0f;
        for (int r = 0; r < len; ++r) {
            const int tok = b * T_seq + r_base + r;
            const std::size_t off =
                (static_cast<std::size_t>(tok) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * kK +
                static_cast<std::size_t>(d);
            // Chunk-local log2 decay step in [-0.09f, -0.015f] -> cumulative in [-2.88f, -0.015f]
            const float step = -0.09f + 0.075f * kda_bench_hash_u01(static_cast<std::uint64_t>(off), seed);
            acc += step;
            dst[off] = acc;
        }
    }
}

void bench_fill_bf16(void* dst, std::size_t n, float lo, float hi, std::uint64_t seed) {
    if (n == 0u) return;
    const unsigned int grid = static_cast<unsigned int>(std::min<std::size_t>(4096u, (n + 255u) / 256u));
    hipLaunchKernelGGL(kda_bench_fill_bf16_kernel, dim3(grid), dim3(256), 0, nullptr,
                       static_cast<std::uint16_t*>(dst), n, lo, hi, seed);
    HIP_CHECK(hipGetLastError());
}

void bench_fill_f32(void* dst, std::size_t n, float lo, float hi, std::uint64_t seed) {
    if (n == 0u) return;
    const unsigned int grid = static_cast<unsigned int>(std::min<std::size_t>(4096u, (n + 255u) / 256u));
    hipLaunchKernelGGL(kda_bench_fill_f32_kernel, dim3(grid), dim3(256), 0, nullptr,
                       static_cast<float*>(dst), n, lo, hi, seed);
    HIP_CHECK(hipGetLastError());
}

void bench_fill_gcum(void* dst, int B, int T_seq, int Hv, std::uint64_t seed) {
    const int nchunks = (T_seq + HCU_LA_CHUNK_SIZE - 1) / HCU_LA_CHUNK_SIZE;
    const std::size_t lanes =
        static_cast<std::size_t>(B) * static_cast<std::size_t>(nchunks) * static_cast<std::size_t>(Hv) * kK;
    if (lanes == 0u) return;
    const unsigned int grid = static_cast<unsigned int>(std::min<std::size_t>(4096u, (lanes + 255u) / 256u));
    hipLaunchKernelGGL(kda_bench_fill_gcum_kernel, dim3(grid), dim3(256), 0, nullptr,
                       static_cast<float*>(dst), B, T_seq, Hv, seed);
    HIP_CHECK(hipGetLastError());
}

struct HwRoofline {
    std::string device_name;
    std::string gcn_arch;
    int cus = 0;
    double clock_ghz = 0.0;
    double peak_tflops = 0.0;
    double peak_bw_gbs = 0.0;
};

HwRoofline calibrate_hardware(double override_tflops, double override_bw) {
    HwRoofline hw{};
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    hw.device_name = prop.name;
    hw.gcn_arch = prop.gcnArchName;
    hw.cus = prop.multiProcessorCount;
    hw.clock_ghz = static_cast<double>(prop.clockRate) * 1.0e-6;  // kHz -> GHz
    // gfx936 / gfx938 BF16 MMAC peak: 4096 FLOP / CU / cycle (4 SIMDs * 1024 BF16 FMA/cyc)
    const double theo_tflops = static_cast<double>(hw.cus) * 4096.0 * hw.clock_ghz * 1.0e-3;
    hw.peak_tflops = (override_tflops > 0.0) ? override_tflops : theo_tflops;

    if (override_bw > 0.0) {
        hw.peak_bw_gbs = override_bw;
    } else {
        // Empirical 64 MiB D2D copy bandwidth calibration
        constexpr std::size_t kCopyBytes = 64u * 1024u * 1024u;
        void *a = nullptr, *b = nullptr;
        HIP_CHECK(hipMalloc(&a, kCopyBytes));
        HIP_CHECK(hipMalloc(&b, kCopyBytes));
        HIP_CHECK(hipMemset(a, 0x11, kCopyBytes));
        HIP_CHECK(hipMemset(b, 0x22, kCopyBytes));
        HIP_CHECK(hipDeviceSynchronize());
        hipEvent_t ev0, ev1;
        HIP_CHECK(hipEventCreate(&ev0));
        HIP_CHECK(hipEventCreate(&ev1));
        for (int w = 0; w < 3; ++w) HIP_CHECK(hipMemcpyAsync(b, a, kCopyBytes, hipMemcpyDeviceToDevice, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        double best_ms = 1e9;
        for (int it = 0; it < 10; ++it) {
            HIP_CHECK(hipEventRecord(ev0, nullptr));
            HIP_CHECK(hipMemcpyAsync(b, a, kCopyBytes, hipMemcpyDeviceToDevice, nullptr));
            HIP_CHECK(hipEventRecord(ev1, nullptr));
            HIP_CHECK(hipEventSynchronize(ev1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
            best_ms = std::min(best_ms, static_cast<double>(ms));
        }
        hw.peak_bw_gbs = (2.0 * static_cast<double>(kCopyBytes)) / (best_ms * 1.0e6);
        HIP_CHECK(hipEventDestroy(ev0));
        HIP_CHECK(hipEventDestroy(ev1));
        HIP_CHECK(hipFree(a));
        HIP_CHECK(hipFree(b));
    }
    return hw;
}

double kda_fwd_useful_flops(const std::vector<int>& seq_lens, int Hv) {
    double flops = 0.0;
    for (int len : seq_lens) {
        for (int c0 = 0; c0 < len; c0 += HCU_LA_CHUNK_SIZE) {
            const double L = static_cast<double>(std::min(HCU_LA_CHUNK_SIZE, len - c0));
            const double p = L * (L - 1.0) * 0.5;
            const double t = L * (L + 1.0) * 0.5;
            const double tri_inv = (L >= 3.0) ? (L * (L - 1.0) * (L - 2.0) / 3.0) : 0.0;
            const double K = static_cast<double>(kK);
            const double V = static_cast<double>(kV);
            // Per-vhead KDA C=32 contractions: Akk + Aqk + inv + W/U + U_new + O + H_next
            const double per_hv =
                2.0 * K * p + 2.0 * K * t + tri_inv +
                2.0 * t * (K + V) +
                3.0 * (2.0 * L * K * V) +
                2.0 * t * V + K * V;
            flops += static_cast<double>(Hv) * per_hv;
        }
    }
    return flops;
}

double kda_bwd_useful_flops(const std::vector<int>& seq_lens, int Hv) {
    double flops = 0.0;
    for (int len : seq_lens) {
        const int nchunks = (len + HCU_LA_CHUNK_SIZE - 1) / HCU_LA_CHUNK_SIZE;
        for (int ci = 0; ci < nchunks; ++ci) {
            const double L = static_cast<double>(std::min(HCU_LA_CHUNK_SIZE, len - ci * HCU_LA_CHUNK_SIZE));
            const double p = L * (L - 1.0) * 0.5;
            const double t = L * (L + 1.0) * 0.5;
            const double tri_inv = (L >= 3.0) ? (L * (L - 1.0) * (L - 2.0) / 3.0) : 0.0;
            const double K = static_cast<double>(kK);
            const double V = static_cast<double>(kV);
            const double nonfinal = (ci + 1 < nchunks) ? 1.0 : 0.0;
            // Primal recompute (Akk/Aqk/inv/W/U/KH + nonfinal H_next) + VJP contractions
            const double per_hv =
                (7.0 + nonfinal) * (2.0 * L * K * V) +
                (1.0 + nonfinal) * K * V +
                6.0 * K * p + 6.0 * K * t +
                6.0 * t * (K + V) + 3.0 * tri_inv;
            flops += static_cast<double>(Hv) * per_hv;
        }
    }
    return flops;
}

struct BenchStats {
    double med_us = 0.0;
    double min_us = 0.0;
    double p90_us = 0.0;
};

template <typename Fn>
BenchStats measure_l2_flushed(Fn&& fn, std::uint64_t* l2_buf, std::size_t l2_u64, int warmup, int iters) {
    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    for (int w = 0; w < warmup; ++w) {
        hipLaunchKernelGGL(kda_l2_flush_kernel, dim3(512), dim3(256), 0, nullptr, l2_buf, l2_u64, static_cast<std::uint64_t>(w + 1));
        LA_CHECK(fn());
    }
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        hipLaunchKernelGGL(kda_l2_flush_kernel, dim3(512), dim3(256), 0, nullptr, l2_buf, l2_u64, static_cast<std::uint64_t>(it + 100));
        HIP_CHECK(hipEventRecord(ev0, nullptr));
        LA_CHECK(fn());
        HIP_CHECK(hipEventRecord(ev1, nullptr));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }
    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    std::sort(samples.begin(), samples.end());
    BenchStats st{};
    st.min_us = samples.front();
    st.med_us = samples[samples.size() / 2u];
    st.p90_us = samples[(samples.size() * 9u) / 10u];
    return st;
}

void run_benchmarks(const std::string& mode, const std::string& filter,
                    const HwRoofline& hw, int warmup, int iters) {
    constexpr std::size_t kL2FlushBytes = 64u * 1024u * 1024u;
    constexpr std::size_t kL2FlushU64 = kL2FlushBytes / sizeof(std::uint64_t);
    std::uint64_t* d_l2 = nullptr;
    HIP_CHECK(hipMalloc(&d_l2, kL2FlushBytes));

    std::printf("\n=== KDA Cold/L2-Flushed Roofline Benchmark (64 MiB L2 Flush, warmup=%d, iters=%d) ===\n",
                warmup, iters);
    std::printf("Device: %s (%s) | CUs=%d | Clock=%.3f GHz | Peak BF16=%.2f TFLOP/s | Calib HBM=%.1f GB/s\n",
                hw.device_name.c_str(), hw.gcn_arch.c_str(), hw.cus, hw.clock_ghz, hw.peak_tflops, hw.peak_bw_gbs);

    if (mode == "all" || mode == "fwd") {
        struct FwdBench { const char* name; int B; int T_seq; int Hq; int Hv; bool fuse_raw; };
        const FwdBench shapes[] = {
            {"BENCH_FWD_1x512_h16_32_gcum",   1,  512, 16, 32, false},
            {"BENCH_FWD_1x4096_h16_32_gcum",  1, 4096, 16, 32, false},
            {"BENCH_FWD_4x4096_h16_32_gcum",  4, 4096, 16, 32, false},
            {"BENCH_FWD_1x4096_h32_32_gqa1",  1, 4096, 32, 32, false},
            {"BENCH_FWD_1x2048_h4_16_gqa4",   1, 2048,  4, 16, true},
        };
        for (const auto& s : shapes) {
            if (!match_filter(s.name, filter)) continue;
            const int T = s.B * s.T_seq;
            const std::size_t qk_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hq) * kK;
            const std::size_t v_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hv) * kV;
            const std::size_t g_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hv) * kK;
            const std::size_t b_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hv);
            const std::size_t h_elems = static_cast<std::size_t>(s.B) * static_cast<std::size_t>(s.Hv) * kHeadElems;
            void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr, *db = nullptr;
            void *dh0 = nullptr, *do_ = nullptr, *dht = nullptr, *dws = nullptr;
            HIP_CHECK(hipMalloc(&dq, qk_elems * 2u));
            HIP_CHECK(hipMalloc(&dk, qk_elems * 2u));
            HIP_CHECK(hipMalloc(&dv, v_elems * 2u));
            HIP_CHECK(hipMalloc(&dg, g_elems * 4u));
            HIP_CHECK(hipMalloc(&db, b_elems * 2u));
            HIP_CHECK(hipMalloc(&dh0, h_elems * 4u));
            HIP_CHECK(hipMalloc(&do_, v_elems * 2u));
            HIP_CHECK(hipMalloc(&dht, h_elems * 4u));
            // Deterministic well-conditioned finite inputs (no stale VRAM NaNs / degenerate zero gates)
            bench_fill_bf16(dq, qk_elems, -0.10f, 0.10f, 101ULL);
            bench_fill_bf16(dk, qk_elems, -0.10f, 0.10f, 102ULL);
            bench_fill_bf16(dv, v_elems, -0.25f, 0.25f, 103ULL);
            if (s.fuse_raw) {
                bench_fill_f32(dg, g_elems, -0.08f, -0.015f, 104ULL);
            } else {
                bench_fill_gcum(dg, s.B, s.T_seq, s.Hv, 104ULL);
            }
            bench_fill_bf16(db, b_elems, 0.20f, 0.35f, 105ULL);
            bench_fill_f32(dh0, h_elems, -0.10f, 0.10f, 106ULL);
            HIP_CHECK(hipDeviceSynchronize());

            HcuLaFwdParams p;
            hcu_la_fwd_params_init(&p);
            p.variant = HCU_LA_VARIANT_KDA;
            p.flags = s.fuse_raw ? HCU_LA_FLAG_FUSE_RAW_GATE : 0u;
            p.topo.batch_size = s.B;
            p.topo.num_sequences = s.B;
            p.topo.num_tokens = T;
            p.topo.num_query_heads = s.Hq;
            p.topo.num_value_heads = s.Hv;
            p.q_ptr = dq; p.k_ptr = dk; p.v_ptr = dv; p.decay_g_ptr = dg; p.beta_ptr = db;
            p.initial_state_ptr = dh0; p.o_ptr = do_; p.final_state_ptr = dht;
            const std::size_t ws = hcu_la_fwd_workspace_bytes(&p);
            if (ws > 0u) HIP_CHECK(hipMalloc(&dws, ws));
            LA_CHECK(hcu_la_fwd_bind_workspace(&p, dws, ws));

            const BenchStats st = measure_l2_flushed([&]() { return hcu_la_fwd_run(&p, nullptr); }, d_l2, kL2FlushU64, warmup, iters);
            const std::vector<int> lens(static_cast<std::size_t>(s.B), s.T_seq);
            const double flops = kda_fwd_useful_flops(lens, s.Hv);
            const double tflops = flops / (st.med_us * 1.0e6);
            const double pct = (hw.peak_tflops > 0.0) ? (100.0 * tflops / hw.peak_tflops) : 0.0;
            std::printf("[BENCH] %-34s med=%8.1f us  min=%8.1f us  eff=%7.2f TFLOP/s  peak=%5.2f%%  ws=%zu B\n",
                        s.name, st.med_us, st.min_us, tflops, pct, ws);

            HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dk)); HIP_CHECK(hipFree(dv));
            HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(db)); HIP_CHECK(hipFree(dh0));
            HIP_CHECK(hipFree(do_)); HIP_CHECK(hipFree(dht));
            if (dws) HIP_CHECK(hipFree(dws));
        }
    }

    if (mode == "all" || mode == "bwd") {
        struct BwdBench { const char* name; int B; int T_seq; int Hq; int Hv; };
        const BwdBench shapes[] = {
            {"BENCH_BWD_1x512_h16_32_I3",  1,  512, 16, 32},
            {"BENCH_BWD_1x4096_h16_32_I3", 1, 4096, 16, 32},
            {"BENCH_BWD_4x4096_h16_32_I3", 4, 4096, 16, 32},
            {"BENCH_BWD_1x4096_h32_32_I3", 1, 4096, 32, 32},
        };
        for (const auto& s : shapes) {
            if (!match_filter(s.name, filter)) continue;
            const int T = s.B * s.T_seq;
            const std::size_t qk_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hq) * kK;
            const std::size_t v_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hv) * kV;
            const std::size_t g_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hv) * kK;
            const std::size_t b_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hv);
            const std::size_t h_elems = static_cast<std::size_t>(s.B) * static_cast<std::size_t>(s.Hv) * kHeadElems;
            void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr, *db = nullptr;
            void *ddo = nullptr, *dh0 = nullptr, *ddht = nullptr;
            void *odq = nullptr, *odk = nullptr, *odv = nullptr, *odg = nullptr, *odb = nullptr, *odh0 = nullptr, *dws = nullptr;
            HIP_CHECK(hipMalloc(&dq, qk_elems * 2u));
            HIP_CHECK(hipMalloc(&dk, qk_elems * 2u));
            HIP_CHECK(hipMalloc(&dv, v_elems * 2u));
            HIP_CHECK(hipMalloc(&dg, g_elems * 4u));
            HIP_CHECK(hipMalloc(&db, b_elems * 2u));
            HIP_CHECK(hipMalloc(&ddo, v_elems * 2u));
            HIP_CHECK(hipMalloc(&dh0, h_elems * 4u));
            HIP_CHECK(hipMalloc(&ddht, h_elems * 4u));
            HIP_CHECK(hipMalloc(&odq, qk_elems * 4u));
            HIP_CHECK(hipMalloc(&odk, qk_elems * 4u));
            HIP_CHECK(hipMalloc(&odv, v_elems * 2u));
            HIP_CHECK(hipMalloc(&odg, g_elems * 4u));
            HIP_CHECK(hipMalloc(&odb, b_elems * 4u));
            HIP_CHECK(hipMalloc(&odh0, h_elems * 4u));
            // Deterministic well-conditioned finite inputs (prevents NaN / cold-rescue distortion)
            bench_fill_bf16(dq, qk_elems, -0.10f, 0.10f, 201ULL);
            bench_fill_bf16(dk, qk_elems, -0.10f, 0.10f, 202ULL);
            bench_fill_bf16(dv, v_elems, -0.25f, 0.25f, 203ULL);
            bench_fill_gcum(dg, s.B, s.T_seq, s.Hv, 204ULL);
            bench_fill_bf16(db, b_elems, 0.20f, 0.35f, 205ULL);
            bench_fill_bf16(ddo, v_elems, -0.25f, 0.25f, 206ULL);
            bench_fill_f32(dh0, h_elems, -0.10f, 0.10f, 207ULL);
            bench_fill_f32(ddht, h_elems, -0.10f, 0.10f, 208ULL);
            HIP_CHECK(hipDeviceSynchronize());

            HcuLaBwdParams p;
            hcu_la_bwd_params_init(&p);
            p.variant = HCU_LA_VARIANT_KDA;
            p.topo.batch_size = s.B;
            p.topo.num_sequences = s.B;
            p.topo.num_tokens = T;
            p.topo.num_query_heads = s.Hq;
            p.topo.num_value_heads = s.Hv;
            p.q_ptr = dq; p.k_ptr = dk; p.v_ptr = dv; p.decay_g_ptr = dg; p.beta_ptr = db;
            p.dout_ptr = ddo; p.initial_state_ptr = dh0; p.dht_ptr = static_cast<const float*>(ddht);
            p.dq_ptr = odq; p.dk_ptr = odk; p.dv_ptr = odv;
            p.dg_ptr = static_cast<float*>(odg); p.dbeta_ptr = static_cast<float*>(odb);
            p.dh0_ptr = static_cast<float*>(odh0);
            p.dqkv_is_fp32 = 1;
            const std::size_t ws = hcu_la_bwd_workspace_bytes(&p);
            if (ws > 0u) HIP_CHECK(hipMalloc(&dws, ws));
            LA_CHECK(hcu_la_bwd_bind_workspace(&p, dws, ws));

            const BenchStats st = measure_l2_flushed([&]() { return hcu_la_bwd_run(&p, nullptr); }, d_l2, kL2FlushU64, warmup, iters);
            const std::vector<int> lens(static_cast<std::size_t>(s.B), s.T_seq);
            const double flops = kda_bwd_useful_flops(lens, s.Hv);
            const double tflops = flops / (st.med_us * 1.0e6);
            const double pct = (hw.peak_tflops > 0.0) ? (100.0 * tflops / hw.peak_tflops) : 0.0;
            std::printf("[BENCH] %-34s med=%8.1f us  min=%8.1f us  eff=%7.2f TFLOP/s  peak=%5.2f%%  ws=%zu B\n",
                        s.name, st.med_us, st.min_us, tflops, pct, ws);

            HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dk)); HIP_CHECK(hipFree(dv));
            HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(db)); HIP_CHECK(hipFree(ddo));
            HIP_CHECK(hipFree(dh0)); HIP_CHECK(hipFree(ddht)); HIP_CHECK(hipFree(odq));
            HIP_CHECK(hipFree(odk)); HIP_CHECK(hipFree(odv)); HIP_CHECK(hipFree(odg));
            HIP_CHECK(hipFree(odb)); HIP_CHECK(hipFree(odh0));
            if (dws) HIP_CHECK(hipFree(dws));
        }
    }

    if (mode == "all" || mode == "decode" || mode == "verify") {
        struct RecBench { const char* name; int B; int Tq; int Hq; int Hv; bool bf16; bool v_first; bool want_inter; int commit; };
        const RecBench shapes[] = {
            {"BENCH_DECODE_B1_h16_32_f32_kf",    1, 1, 16, 32, false, false, false, 1},
            {"BENCH_DECODE_B8_h16_32_f32_kf",    8, 1, 16, 32, false, false, false, 1},
            {"BENCH_DECODE_B32_h16_32_f32_kf",  32, 1, 16, 32, false, false, false, 1},
            {"BENCH_DECODE_B32_h16_32_bf16_kf", 32, 1, 16, 32, true,  false, false, 1},
            {"BENCH_DECODE_B64_h16_32_bf16_vf", 64, 1, 16, 32, true,  true,  false, 1},
            {"BENCH_VERIFY_B8_Tq4_h16_32_f32",   8, 4, 16, 32, false, false, true,  0},
            {"BENCH_VERIFY_B8_Tq4_h16_32_bf16",  8, 4, 16, 32, true,  false, true,  1},
        };
        for (const auto& s : shapes) {
            if (mode == "decode" && s.Tq != 1) continue;
            if (mode == "verify" && s.Tq <= 1) continue;
            if (!match_filter(s.name, filter)) continue;
            const int rows = s.B * s.Tq;
            const std::size_t qk_elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(s.Hq) * kK;
            const std::size_t v_elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(s.Hv) * kV;
            const std::size_t g_elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(s.Hv) * kK;
            const std::size_t b_elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(s.Hv);
            const std::size_t pool_elems = static_cast<std::size_t>(s.B) * static_cast<std::size_t>(s.Hv) * kHeadElems;
            const std::size_t st_elem_sz = s.bf16 ? 2u : 4u;
            const std::size_t pool_bytes = pool_elems * st_elem_sz;
            const std::size_t inter_bytes = s.want_inter ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(s.Hv) * kHeadElems * st_elem_sz : 0u;
            void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr, *db = nullptr;
            void *do_ = nullptr, *dpool = nullptr, *dinter = nullptr, *dslots = nullptr;
            HIP_CHECK(hipMalloc(&dq, qk_elems * 2u));
            HIP_CHECK(hipMalloc(&dk, qk_elems * 2u));
            HIP_CHECK(hipMalloc(&dv, v_elems * 2u));
            HIP_CHECK(hipMalloc(&dg, g_elems * 4u));
            HIP_CHECK(hipMalloc(&db, b_elems * 2u));
            HIP_CHECK(hipMalloc(&do_, v_elems * 2u));
            HIP_CHECK(hipMalloc(&dpool, pool_bytes));
            if (s.want_inter) HIP_CHECK(hipMalloc(&dinter, inter_bytes));
            std::vector<std::int32_t> h_slots(static_cast<std::size_t>(s.B));
            for (int i = 0; i < s.B; ++i) h_slots[static_cast<std::size_t>(i)] = i;
            HIP_CHECK(hipMalloc(&dslots, static_cast<std::size_t>(s.B) * sizeof(std::int32_t)));
            HIP_CHECK(hipMemcpy(dslots, h_slots.data(), static_cast<std::size_t>(s.B) * sizeof(std::int32_t), hipMemcpyHostToDevice));
            // Deterministic well-conditioned finite inputs (normal BF16, negative natural-log g, beta ~0.25)
            bench_fill_bf16(dq, qk_elems, -0.20f, 0.20f, 301ULL);
            bench_fill_bf16(dk, qk_elems, -0.20f, 0.20f, 302ULL);
            bench_fill_bf16(dv, v_elems, -0.25f, 0.25f, 303ULL);
            bench_fill_f32(dg, g_elems, -0.15f, -0.02f, 304ULL);
            bench_fill_bf16(db, b_elems, 0.20f, 0.35f, 305ULL);
            if (s.bf16) {
                bench_fill_bf16(dpool, pool_elems, -0.10f, 0.10f, 306ULL);
            } else {
                bench_fill_f32(dpool, pool_elems, -0.10f, 0.10f, 306ULL);
            }
            HIP_CHECK(hipDeviceSynchronize());

            HcuLaRecurrentParams p;
            hcu_la_recurrent_params_init(&p);
            p.variant = HCU_LA_VARIANT_KDA;
            p.flags = HCU_LA_FLAG_PAGED_INIT_STATE | HCU_LA_FLAG_PAGED_FINAL_STATE | HCU_LA_FLAG_USE_QK_L2NORM;
            if (s.v_first) p.flags |= HCU_LA_FLAG_STATE_V_FIRST;
            if (s.bf16) p.flags |= HCU_LA_FLAG_INIT_STATE_BF16 | HCU_LA_FLAG_FINAL_STATE_BF16 | HCU_LA_FLAG_INTERMEDIATE_STATE_BF16;
            p.batch_size = s.B;
            p.query_tokens_per_seq = s.Tq;
            p.num_query_heads = s.Hq;
            p.num_value_heads = s.Hv;
            p.num_state_slots = s.B;
            p.commit_final_to_pool = s.commit;
            p.d_cache_indices = dslots;
            p.q_ptr = dq; p.k_ptr = dk; p.v_ptr = dv; p.decay_g_ptr = dg; p.beta_ptr = db;
            p.state_in_ptr = dpool;
            p.state_out_ptr = (s.commit != 0) ? dpool : nullptr;
            p.o_ptr = do_;
            p.intermediate_states_out_ptr = dinter;

            HIP_CHECK(hipMemset(do_, 0, v_elems * 2u));
            const BenchStats st = measure_l2_flushed([&]() { return hcu_la_recurrent_run(&p, nullptr); }, d_l2, kL2FlushU64, warmup, iters);
            std::vector<std::uint16_t> output(v_elems);
            HIP_CHECK(hipMemcpy(output.data(), do_, v_elems * 2u, hipMemcpyDeviceToHost));
            if (!std::all_of(output.begin(), output.end(), [](std::uint16_t x) { return std::isfinite(bf16_to_f32(x)); }) ||
                std::none_of(output.begin(), output.end(), [](std::uint16_t x) { return bf16_to_f32(x) != 0.0f; })) {
                std::fprintf(stderr, "[FAIL] %s non-finite or all-zero output\n", s.name);
                std::exit(4);
            }
            const double useful_bytes =
                static_cast<double>(pool_bytes) * static_cast<double>(1 + (s.commit != 0 ? 1 : 0)) +
                static_cast<double>(inter_bytes) +
                static_cast<double>(rows) * (
                    static_cast<double>(s.Hq) * kK * 4.0 +
                    static_cast<double>(s.Hv) * kV * 4.0 +
                    static_cast<double>(s.Hv) * kK * 4.0 +
                    static_cast<double>(s.Hv) * 2.0);
            const double gbs = useful_bytes / (st.med_us * 1.0e3);
            const double pct = (hw.peak_bw_gbs > 0.0) ? (100.0 * gbs / hw.peak_bw_gbs) : 0.0;
            std::printf("[BENCH] %-34s med=%8.1f us  min=%8.1f us  eff=%7.1f GB/s     peak=%5.2f%%  ws=0 B\n",
                        s.name, st.med_us, st.min_us, gbs, pct);

            HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dk)); HIP_CHECK(hipFree(dv));
            HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(db)); HIP_CHECK(hipFree(do_));
            HIP_CHECK(hipFree(dpool)); HIP_CHECK(hipFree(dslots));
            if (dinter) HIP_CHECK(hipFree(dinter));
        }
    }

    if (mode == "all" || mode == "extend") {
        struct ExtBench { const char* name; int S; int T_seq; int Hq; int Hv; bool bf16; };
        const ExtBench shapes[] = {
            {"BENCH_EXTEND_1x512_h16_32_bf16",  1, 512, 16, 32, true},
            {"BENCH_EXTEND_4x512_h16_32_f32",   4, 512, 16, 32, false},
        };
        for (const auto& s : shapes) {
            if (!match_filter(s.name, filter)) continue;
            const int T = s.S * s.T_seq;
            const std::size_t qk_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hq) * kK;
            const std::size_t v_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hv) * kV;
            const std::size_t g_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hv) * kK;
            const std::size_t b_elems = static_cast<std::size_t>(T) * static_cast<std::size_t>(s.Hv);
            const std::size_t pool_elems = static_cast<std::size_t>(s.S) * static_cast<std::size_t>(s.Hv) * kHeadElems;
            std::vector<std::int64_t> cu(static_cast<std::size_t>(s.S + 1), 0);
            std::vector<std::int32_t> slots(static_cast<std::size_t>(s.S));
            for (int i = 0; i < s.S; ++i) {
                cu[static_cast<std::size_t>(i + 1)] = cu[static_cast<std::size_t>(i)] + s.T_seq;
                slots[static_cast<std::size_t>(i)] = i;
            }
            const std::size_t st_sz = s.bf16 ? 2u : 4u;
            const std::size_t pool_bytes = pool_elems * st_sz;
            void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr, *db = nullptr;
            void *do_ = nullptr, *dpool = nullptr, *d_cu = nullptr, *dslots = nullptr, *dws = nullptr;
            HIP_CHECK(hipMalloc(&dq, qk_elems * 2u));
            HIP_CHECK(hipMalloc(&dk, qk_elems * 2u));
            HIP_CHECK(hipMalloc(&dv, v_elems * 2u));
            HIP_CHECK(hipMalloc(&dg, g_elems * 4u));
            HIP_CHECK(hipMalloc(&db, b_elems * 2u));
            HIP_CHECK(hipMalloc(&do_, v_elems * 2u));
            HIP_CHECK(hipMalloc(&dpool, pool_bytes));
            HIP_CHECK(hipMalloc(&d_cu, cu.size() * sizeof(std::int64_t)));
            HIP_CHECK(hipMalloc(&dslots, slots.size() * sizeof(std::int32_t)));
            HIP_CHECK(hipMemcpy(d_cu, cu.data(), cu.size() * sizeof(std::int64_t), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dslots, slots.data(), slots.size() * sizeof(std::int32_t), hipMemcpyHostToDevice));
            // Deterministic well-conditioned finite inputs (chunk-local log2 g_cum, beta ~0.25)
            bench_fill_bf16(dq, qk_elems, -0.10f, 0.10f, 401ULL);
            bench_fill_bf16(dk, qk_elems, -0.10f, 0.10f, 402ULL);
            bench_fill_bf16(dv, v_elems, -0.25f, 0.25f, 403ULL);
            bench_fill_gcum(dg, s.S, s.T_seq, s.Hv, 404ULL);
            bench_fill_bf16(db, b_elems, 0.20f, 0.35f, 405ULL);
            if (s.bf16) {
                bench_fill_bf16(dpool, pool_elems, -0.10f, 0.10f, 406ULL);
            } else {
                bench_fill_f32(dpool, pool_elems, -0.10f, 0.10f, 406ULL);
            }
            HIP_CHECK(hipDeviceSynchronize());

            HcuLaFwdParams p;
            hcu_la_fwd_params_init(&p);
            p.variant = HCU_LA_VARIANT_KDA;
            p.flags = HCU_LA_FLAG_PAGED_INIT_STATE | HCU_LA_FLAG_PAGED_FINAL_STATE;
            if (s.bf16) p.flags |= HCU_LA_FLAG_INIT_STATE_BF16 | HCU_LA_FLAG_FINAL_STATE_BF16;
            p.topo.batch_size = 1;
            p.topo.is_varlen = 1;
            p.topo.num_sequences = s.S;
            p.topo.num_tokens = T;
            p.topo.num_query_heads = s.Hq;
            p.topo.num_value_heads = s.Hv;
            p.topo.d_cu_seqlens = static_cast<const std::int64_t*>(d_cu);
            p.topo.d_cache_indices = dslots;
            p.topo.num_state_slots = s.S;
            p.q_ptr = dq; p.k_ptr = dk; p.v_ptr = dv; p.decay_g_ptr = dg; p.beta_ptr = db;
            p.initial_state_ptr = dpool; p.final_state_ptr = dpool; p.o_ptr = do_;
            const std::size_t ws = hcu_la_fwd_workspace_bytes(&p);
            if (ws > 0u) HIP_CHECK(hipMalloc(&dws, ws));
            LA_CHECK(hcu_la_fwd_bind_workspace(&p, dws, ws));

            const BenchStats st = measure_l2_flushed([&]() { return hcu_la_fwd_run(&p, nullptr); }, d_l2, kL2FlushU64, warmup, iters);
            const std::vector<int> lens(static_cast<std::size_t>(s.S), s.T_seq);
            const double flops = kda_fwd_useful_flops(lens, s.Hv);
            const double tflops = flops / (st.med_us * 1.0e6);
            const double pct = (hw.peak_tflops > 0.0) ? (100.0 * tflops / hw.peak_tflops) : 0.0;
            std::printf("[BENCH] %-34s med=%8.1f us  min=%8.1f us  eff=%7.2f TFLOP/s  peak=%5.2f%%  ws=%zu B\n",
                        s.name, st.med_us, st.min_us, tflops, pct, ws);

            HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dk)); HIP_CHECK(hipFree(dv));
            HIP_CHECK(hipFree(dg)); HIP_CHECK(hipFree(db)); HIP_CHECK(hipFree(do_));
            HIP_CHECK(hipFree(dpool)); HIP_CHECK(hipFree(d_cu)); HIP_CHECK(hipFree(dslots));
            if (dws) HIP_CHECK(hipFree(dws));
        }
    }

    HIP_CHECK(hipFree(d_l2));
}

void run_fwd_suite(bool smoke, const std::string& filter) {
    const std::vector<TrainCase> cases = {
        {"FWD_dense_gcum_kfirst_gqa1_I3", false, {64, 64}, 4, 4, false, HCU_LA_CKPT_NONE_RECOMPUTE,
         false, false, false, false, 0.0f, false, false, false, true, false, false, true, false, false, 1001ULL},
        {"FWD_dense_rawg_vfirst_gqa2_T65_I3", false, {65, 65}, 2, 4, true, HCU_LA_CKPT_NONE_RECOMPUTE,
         true, true, false, false, 0.0f, false, false, false, true, false, false, false, false, false, 1002ULL},
        {"FWD_dense_gqa3_T33_factors", false, {33}, 2, 6, false, HCU_LA_CKPT_FACTORS_ONLY,
         false, false, false, false, 0.0f, false, false, false, true, false, false, false, false, false, 1003ULL},
        {"FWD_dense_gqa4_T64_fullH_fuse_alog_beta", false, {64, 64}, 1, 4, true, HCU_LA_CKPT_FULL_WITH_H,
         true, true, true, true, -1.5f, true, true, false, true, false, false, false, false, false, 1004ULL},
        {"FWD_varlen_odd_T359_gqa2_I3", true, {33, 65, 97, 164}, 2, 4, false, HCU_LA_CKPT_NONE_RECOMPUTE,
         true, true, false, false, 0.0f, false, false, false, true, false, false, false, false, false, 1005ULL},
        {"FWD_corrK_stress_gqa2_I3", false, {65}, 2, 4, false, HCU_LA_CKPT_NONE_RECOMPUTE,
         false, true, false, true, -1.5f, false, false, false, true, false, true, false, false, false, 1006ULL},
        {"FWD_dense_autocp_T1024_gqa2_I3", false, {1024}, 2, 4, false, HCU_LA_CKPT_NONE_RECOMPUTE,
         false, false, false, false, 0.0f, false, false, false, true, false, false, false, false, true, 1007ULL},
    };
    std::size_t count = smoke ? std::min<std::size_t>(2u, cases.size()) : cases.size();
    for (std::size_t i = 0u; i < count; ++i) {
        if (match_filter(cases[i].name, filter)) run_train_case(cases[i], false);
    }
}

void run_bwd_suite(bool smoke, const std::string& filter) {
    const std::vector<TrainCase> cases = {
        {"BWD_dense_gcum_kfirst_gqa1_I3", false, {64, 64}, 2, 2, false, HCU_LA_CKPT_NONE_RECOMPUTE,
         false, false, false, false, 0.0f, false, false, false, true, true, false, true, true, false, 2001ULL},
        {"BWD_dense_rawg_vfirst_gqa2_T65_I3_l2", false, {65, 65}, 2, 4, true, HCU_LA_CKPT_NONE_RECOMPUTE,
         true, true, false, false, 0.0f, false, false, false, true, true, false, false, false, false, 2002ULL},
        {"BWD_dense_gqa3_T33_factors", false, {33}, 2, 6, false, HCU_LA_CKPT_FACTORS_ONLY,
         false, false, false, false, 0.0f, false, false, false, true, true, false, false, true, false, 2003ULL},
        {"BWD_dense_gqa4_T64_fullH", false, {64, 64}, 1, 4, true, HCU_LA_CKPT_FULL_WITH_H,
         false, false, false, false, 0.0f, false, false, false, true, true, false, false, true, false, 2004ULL},
        {"BWD_varlen_odd_T359_gqa2_I3", true, {33, 65, 97, 164}, 2, 4, false, HCU_LA_CKPT_NONE_RECOMPUTE,
         true, false, false, false, 0.0f, false, false, false, true, true, false, false, false, false, 2005ULL},
        {"BWD_corrK_stress_gqa2_I3", false, {65}, 2, 4, false, HCU_LA_CKPT_NONE_RECOMPUTE,
         false, false, false, true, -1.5f, false, false, false, true, true, true, false, true, false, 2006ULL},
    };
    std::size_t count = smoke ? std::min<std::size_t>(2u, cases.size()) : cases.size();
    for (std::size_t i = 0u; i < count; ++i) {
        if (match_filter(cases[i].name, filter)) run_train_case(cases[i], true);
    }
}

void run_decode_suite(bool smoke, const std::string& filter) {
    const std::vector<RecurrentCase> cases = {
        {"DECODE_kfirst_f32_gqa2_sentinel_strided", 4, 1, 2, 4, 6, 128, 64,
         false, false, false, false, true, true, false, false, false, false, false, 0.0f,
         false, false, false, false, true, false, false, 1,
         {4, -1, 1, 5}, {}, {1, 1, 0, 1}, {}, 3001ULL},
        {"DECODE_kfirst_bf16_gqa3_fuse_alog_negeig", 3, 1, 2, 6, 5, 0, 0,
         false, true, true, false, true, true, true, true, false, true, true, -1.5f,
         true, true, false, false, true, false, false, 1,
         {3, -1, 0}, {}, {1, 0, 0}, {}, 3002ULL},
        {"DECODE_vfirst_f32_gqa4_widx_i64_fuse", 4, 1, 1, 4, 7, 64, 32,
         true, false, false, false, false, true, true, false, true, false, false, 0.0f,
         true, false, true, true, true, false, false, 1,
         {0, 2, -1, 5}, {6, 3, 1, -1}, {1, 0, 1, 1}, {}, 3003ULL},
        {"DECODE_vfirst_bf16_gqa1_sentinel", 3, 1, 4, 4, 5, 0, 0,
         true, true, true, false, true, false, false, false, false, false, false, 0.0f,
         false, false, false, false, false, false, false, 1,
         {2, -1, 4}, {}, {}, {}, 3004ULL},
        {"DECODE_kfirst_mixed_f32_to_bf16_gqa2", 2, 1, 2, 4, 4, 0, 0,
         false, false, true, false, false, true, false, false, false, false, false, 0.0f,
         false, false, false, false, false, false, false, 1,
         {1, 3}, {}, {}, {}, 3005ULL},
    };
    std::size_t count = smoke ? std::min<std::size_t>(2u, cases.size()) : cases.size();
    for (std::size_t i = 0u; i < count; ++i) {
        if (match_filter(cases[i].name, filter)) run_recurrent_case(cases[i]);
    }
}

void run_verify_suite(bool smoke, const std::string& filter) {
    const std::vector<RecurrentCase> cases = {
        {"VERIFY_kfirst_chain_f32_commit1", 3, 4, 2, 4, 5, 64, 0,
         false, false, false, false, true, true, false, false, false, false, false, 0.0f,
         false, false, false, false, true, false, true, 1,
         {4, -1, 1}, {}, {1, 1, 0}, {}, 4001ULL},
        {"VERIFY_kfirst_eagle_f32_commit0_fuse", 2, 5, 2, 4, 4, 0, 0,
         false, false, false, false, false, true, true, true, false, true, true, -1.8f,
         true, true, false, false, true, true, true, 0,
         {2, 0}, {}, {1, 0}, {-1, 0, 0, 1, -1, -1, 0, 1, 0, 2}, 4002ULL},
        {"VERIFY_vfirst_eagle_bf16_commit1", 3, 5, 1, 4, 5, 0, 32,
         true, true, true, false, true, true, false, false, false, false, false, 0.0f,
         false, false, false, false, true, true, true, 1,
         {3, -1, 0}, {}, {1, 1, 0}, {-1, 0, 0, 2, 1, -1, 0, 1, 2, 3, -1, 0, 1, 0, -1}, 4003ULL},
        {"VERIFY_vfirst_chain_bf16_inter_commit0", 2, 4, 2, 2, 3, 0, 0,
         true, true, true, true, false, true, true, false, true, false, false, 0.0f,
         true, false, false, false, false, false, true, 0,
         {1, 2}, {}, {}, {}, 4004ULL},
    };
    std::size_t count = smoke ? std::min<std::size_t>(2u, cases.size()) : cases.size();
    for (std::size_t i = 0u; i < count; ++i) {
        if (match_filter(cases[i].name, filter)) run_recurrent_case(cases[i]);
    }
}

void run_extend_suite(bool smoke, const std::string& filter) {
    const std::vector<ExtendCase> cases = {
        {"EXTEND_varlen_f32_kfirst_hasinit_sentinel_l2", {17, 35, 65}, 2, 4, 5, 128,
         false, false, false, true, true, true, false, false, false, false, 0.0f,
         false, false, false, false, {3, 1, -1}, {0, 1, 0}, 5001ULL},
        {"EXTEND_varlen_bf16_kfirst_0len_fuse_alog_l2", {19, 0, 41}, 2, 4, 5, 0,
         false, true, true, true, true, true, true, true, true, true, -1.2f,
         true, true, false, false, {4, 2, 0}, {0, 1, 1}, 5002ULL},
        {"EXTEND_varlen_bf16_vfirst_gcum_gqa3_i64", {32, 48}, 2, 6, 4, 64,
         true, true, true, false, false, false, false, false, false, false, 0.0f,
         false, false, false, true, {2, 0}, {1, 0}, 5003ULL},
        {"EXTEND_varlen_vfirst_mixed_f32_bf16_fuse", {25, 33, 15}, 1, 4, 5, 0,
         true, false, true, false, true, true, true, false, false, false, 0.0f,
         true, false, true, false, {4, -1, 1}, {1, 1, 0}, 5004ULL},
    };
    std::size_t count = smoke ? std::min<std::size_t>(2u, cases.size()) : cases.size();
    for (std::size_t i = 0u; i < count; ++i) {
        if (match_filter(cases[i].name, filter)) run_extend_case(cases[i]);
    }
}

void run_hardening_suite(const std::string& filter) {
    // 1. High-coupling Split-BF16 Schur stress (is_cold == 0), mirroring GDN's two-tier contract:
    //    - Tier 1 (rank1_akk_only == true, c = 127/64 = 1.984375): pure rank-1 K=(1,1,0,...,0)
    //      verifying saved_factor1 (Akk) bit-exact unit lower-triangular structure and tight
    //      Akk rel_l2 <= akk_tol (0.005 at g=0 matching FP64-to-BF16 floor ~0.00134 vs 0.0229 pre-fix;
    //      0.02 at g=-0.02 with L2Norm + BF16 midpoint-quantized L ~0.0151 vs 0.1714 pre-fix).
    //    - Tier 2 (rank1_akk_only == false, c ~ 1.8125): strongly correlated K (0.80*shared + 0.20*rand,
    //      ||k||^2 = 2.0 or L2Norm|ALLOW_NEG_EIGVAL) verifying full end-to-end FWD+BWD O/ht/dQ/dK/dV/dH0 <= 0.02
    //      across T=64 (FACTORS_ONLY) and T=256 (2-stage AUTO_CP).
    struct SchurStressSubcase {
        const char* name;
        int T;
        bool rank1_akk_only;
        bool use_l2norm;
        bool allow_neg_eigval;
        bool auto_cp;
        HcuLaCkptMode ckpt_mode;
        float beta_in;
        float g_nat_val;
        double akk_tol;
    };
    const SchurStressSubcase schur_cases[] = {
        {"FWD_schur_rank1_c198_g0_T32_akk", 32, true, false, false, false, HCU_LA_CKPT_FACTORS_ONLY, 0.9921875f, 0.0f, 0.005},
        {"FWD_schur_rank1_c198_l2_negeig_T32_akk", 32, true, true, true, false, HCU_LA_CKPT_FACTORS_ONLY, 0.9921875f, -0.02f, 0.02},
        {"FWD_BWD_corrK_c181_flags0_T64_factors", 64, false, false, false, false, HCU_LA_CKPT_FACTORS_ONLY, 0.90625f, -0.03f, 0.005},
        {"FWD_corrK_c181_flags0_T256_autocp", 256, false, false, false, true, HCU_LA_CKPT_NONE_RECOMPUTE, 0.90625f, -0.03f, 0.005},
        {"FWD_BWD_corrK_c181_l2_negeig_T64_factors", 64, false, true, true, false, HCU_LA_CKPT_FACTORS_ONLY, 0.90625f, -0.03f, 0.005},
    };
    for (const auto& sc : schur_cases) {
        if (!match_filter(sc.name, filter)) continue;
        Rng rng(7101ULL);
        const int S = 1, T = sc.T, Hq = 2, Hv = 4;
        const int total_chunks = T / HCU_LA_CHUNK_SIZE;
        const std::vector<std::int64_t> cu_seqlens = {0, T};
        const std::size_t qk_elems = static_cast<std::size_t>(T) * Hq * kK;
        const std::size_t v_elems = static_cast<std::size_t>(T) * Hv * kV;
        const std::size_t g_elems = static_cast<std::size_t>(T) * Hv * kK;
        const std::size_t b_elems = static_cast<std::size_t>(T) * Hv;
        const std::size_t h_elems = static_cast<std::size_t>(S) * Hv * kHeadElems;

        std::vector<std::uint16_t> h_q(qk_elems), h_k(qk_elems, f32_to_bf16_rne(0.0f));
        std::vector<std::uint16_t> h_v(v_elems), h_do(v_elems);
        for (std::size_t i = 0u; i < qk_elems; ++i) h_q[i] = f32_to_bf16_rne(rng.uniform(-0.35f, 0.35f));
        if (sc.rank1_akk_only) {
            for (int t = 0; t < T; ++t) {
                for (int hq = 0; hq < Hq; ++hq) {
                    const std::size_t base = (static_cast<std::size_t>(t) * Hq + static_cast<std::size_t>(hq)) * kK;
                    h_k[base + 0u] = f32_to_bf16_rne(1.0f);
                    if (!sc.use_l2norm) h_k[base + 1u] = f32_to_bf16_rne(1.0f);  // ||k||^2 = 2.0 exact BF16
                }
            }
        } else {
            std::vector<float> shared_k(static_cast<std::size_t>(Hq) * kK);
            for (float& x : shared_k) x = rng.uniform(-1.0f, 1.0f);
            const double target_norm = sc.use_l2norm ? 1.0 : std::sqrt(2.0);
            for (int t = 0; t < T; ++t) {
                for (int hq = 0; hq < Hq; ++hq) {
                    const std::size_t base = (static_cast<std::size_t>(t) * Hq + static_cast<std::size_t>(hq)) * kK;
                    float tmp[kK];
                    double sq = 0.0;
                    for (int d = 0; d < kK; ++d) {
                        tmp[d] = 0.80f * shared_k[static_cast<std::size_t>(hq) * kK + static_cast<std::size_t>(d)] +
                                 0.20f * rng.uniform(-1.0f, 1.0f);
                        sq += static_cast<double>(tmp[d]) * static_cast<double>(tmp[d]);
                    }
                    const float inv = (sq > 1e-12) ? static_cast<float>(target_norm / std::sqrt(sq)) : 0.0f;
                    for (int d = 0; d < kK; ++d) {
                        h_k[base + static_cast<std::size_t>(d)] = f32_to_bf16_rne(tmp[d] * inv);
                    }
                }
            }
        }
        for (std::size_t i = 0u; i < v_elems; ++i) {
            h_v[i] = f32_to_bf16_rne(rng.uniform(-0.35f, 0.35f));
            h_do[i] = f32_to_bf16_rne(rng.uniform(-0.35f, 0.35f));
        }
        const std::vector<double> oracle_g_nat(g_elems, static_cast<double>(sc.g_nat_val));
        const std::vector<float> h_g_cum = build_g_cum_log2(oracle_g_nat, cu_seqlens, Hv);
        const std::uint16_t beta_bf16 = f32_to_bf16_rne(sc.beta_in);
        const std::vector<std::uint16_t> h_beta_bf16(b_elems, beta_bf16);
        const double eff_beta = static_cast<double>(bf16_to_f32(beta_bf16)) * (sc.allow_neg_eigval ? 2.0 : 1.0);
        const std::vector<double> oracle_beta(b_elems, eff_beta);
        std::vector<float> h_h0(h_elems), h_dht(h_elems);
        for (float& x : h_h0) x = rng.uniform(-0.15f, 0.15f);
        for (float& x : h_dht) x = rng.uniform(-0.15f, 0.15f);

        KdaOracleSeqInput oin{};
        oin.tokens = T; oin.hq = Hq; oin.hv = Hv; oin.kd = kK; oin.vd = kV;
        oin.use_qk_l2norm = sc.use_l2norm;
        oin.scale = static_cast<double>(static_cast<float>(kInvSqrt128));
        oin.l2norm_eps = 1e-6;
        oin.cu_seqlens = cu_seqlens;
        oin.q.resize(qk_elems); oin.k.resize(qk_elems); oin.v.resize(v_elems);
        oin.dout.resize(v_elems); oin.h0.resize(h_elems); oin.dht.resize(h_elems);
        for (std::size_t i = 0u; i < qk_elems; ++i) {
            oin.q[i] = static_cast<double>(bf16_to_f32(h_q[i]));
            oin.k[i] = static_cast<double>(bf16_to_f32(h_k[i]));
        }
        for (std::size_t i = 0u; i < v_elems; ++i) {
            oin.v[i] = static_cast<double>(bf16_to_f32(h_v[i]));
            oin.dout[i] = static_cast<double>(bf16_to_f32(h_do[i]));
        }
        for (std::size_t i = 0u; i < h_elems; ++i) {
            oin.h0[i] = static_cast<double>(h_h0[i]);
            oin.dht[i] = static_cast<double>(h_dht[i]);
        }
        oin.g_nat = oracle_g_nat;
        oin.beta = oracle_beta;
        const bool want_bwd = (!sc.rank1_akk_only && sc.ckpt_mode == HCU_LA_CKPT_FACTORS_ONLY);
        const KdaOracleOutput ref = run_fp64_kda_oracle(oin, want_bwd);

        GuardedDevBuf d_q, d_k, d_v, d_gcum, d_b, d_h0, d_o, d_ht, d_f0, d_f1, d_fws;
        d_q.allocate(qk_elems * 2u, h_q.data());
        d_k.allocate(qk_elems * 2u, h_k.data());
        d_v.allocate(v_elems * 2u, h_v.data());
        d_gcum.allocate(g_elems * 4u, h_g_cum.data());
        d_b.allocate(b_elems * 2u, h_beta_bf16.data());
        d_h0.allocate(h_elems * 4u, h_h0.data());
        d_o.allocate(v_elems * 2u);
        d_ht.allocate(h_elems * 4u);
        if (sc.ckpt_mode == HCU_LA_CKPT_FACTORS_ONLY) {
            d_f0.allocate(static_cast<std::size_t>(T) * Hv * HCU_LA_CHUNK_SIZE * 2u);
            d_f1.allocate(static_cast<std::size_t>(T) * Hv * HCU_LA_CHUNK_SIZE * 2u);
        }

        HcuLaFwdParams fp;
        hcu_la_fwd_params_init(&fp);
        fp.variant = HCU_LA_VARIANT_KDA;
        fp.ckpt_mode = sc.ckpt_mode;
        if (sc.use_l2norm) fp.flags |= HCU_LA_FLAG_USE_QK_L2NORM;
        if (sc.allow_neg_eigval) fp.flags |= HCU_LA_FLAG_ALLOW_NEG_EIGVAL;
        if (sc.auto_cp) fp.flags |= HCU_LA_FLAG_AUTO_CP;
        fp.topo.batch_size = 1; fp.topo.num_sequences = 1;
        fp.topo.num_tokens = T; fp.topo.total_chunks = total_chunks;
        fp.topo.num_query_heads = Hq; fp.topo.num_value_heads = Hv;
        fp.q_ptr = d_q.ptr(); fp.k_ptr = d_k.ptr(); fp.v_ptr = d_v.ptr();
        fp.decay_g_ptr = d_gcum.ptr(); fp.beta_ptr = d_b.ptr();
        fp.initial_state_ptr = d_h0.ptr();
        fp.o_ptr = d_o.ptr(); fp.final_state_ptr = d_ht.ptr();
        fp.saved_factor0_ptr = d_f0.ptr(); fp.saved_factor1_ptr = d_f1.ptr();
        const std::size_t fws = hcu_la_fwd_workspace_bytes(&fp);
        if (sc.auto_cp && fws == 0u) {
            std::fprintf(stderr, "[FAIL] %s expected 2-stage AUTO_CP workspace > 0\n", sc.name);
            std::exit(7);
        }
        if (fws > 0u) d_fws.allocate(fws);
        LA_CHECK(hcu_la_fwd_bind_workspace(&fp, d_fws.ptr(), fws));

        d_o.poison(); d_ht.poison();
        if (sc.ckpt_mode == HCU_LA_CKPT_FACTORS_ONLY) { d_f0.poison(); d_f1.poison(); }
        LA_CHECK(hcu_la_fwd_run(&fp, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        const auto o1 = d_o.readback_and_verify_guards(sc.name, "O");
        const auto ht1 = d_ht.readback_and_verify_guards(sc.name, "ht");

        double akk_rl2 = 0.0;
        if (sc.ckpt_mode == HCU_LA_CKPT_FACTORS_ONLY) {
            const auto f1_bytes = d_f1.readback_and_verify_guards(sc.name, "Akk");
            const auto* akk_u16 = reinterpret_cast<const std::uint16_t*>(f1_bytes.data());
            const std::uint16_t bf1 = f32_to_bf16_rne(1.0f);
            // Compute exact FP64 (I + L)^{-1} on chunk 0, head 0 (hq = 0)
            double k_eff0[32][kK];
            for (int i = 0; i < 32; ++i) {
                double sq = 0.0;
                for (int d = 0; d < kK; ++d) {
                    k_eff0[i][d] = oin.k[static_cast<std::size_t>(i) * Hq * kK + static_cast<std::size_t>(d)];
                    sq += k_eff0[i][d] * k_eff0[i][d];
                }
                if (sc.use_l2norm) {
                    const double inv = 1.0 / std::sqrt(sq + 1e-6);
                    for (int d = 0; d < kK; ++d) k_eff0[i][d] *= inv;
                }
            }
            std::vector<double> a_ref(32u * 32u, 0.0);
            for (int i = 0; i < 32; ++i) {
                a_ref[static_cast<std::size_t>(i) * 32u + static_cast<std::size_t>(i)] = 1.0;
                for (int j = 0; j < i; ++j) {
                    double sum = 0.0;
                    for (int m = j; m < i; ++m) {
                        double dot = 0.0;
                        for (int d = 0; d < kK; ++d) dot += k_eff0[i][d] * k_eff0[m][d];
                        const double l_im = eff_beta * dot * std::exp(static_cast<double>(i - m) * sc.g_nat_val);
                        sum += l_im * a_ref[static_cast<std::size_t>(m) * 32u + static_cast<std::size_t>(j)];
                    }
                    a_ref[static_cast<std::size_t>(i) * 32u + static_cast<std::size_t>(j)] = -sum;
                }
            }
            double diff2 = 0.0, ref2 = 0.0;
            for (int r = 0; r < 32; ++r) {
                for (int c = 0; c < 32; ++c) {
                    const std::uint16_t raw = akk_u16[(static_cast<std::size_t>(r) * Hv + 0u) * 32u + static_cast<std::size_t>(c)];
                    if (r == c && raw != bf1) {
                        std::fprintf(stderr, "[FAIL] %s Akk diag[%d]=0x%04x != 1.0\n", sc.name, r, unsigned(raw));
                        std::exit(8);
                    }
                    if (c > r && raw != 0u) {
                        std::fprintf(stderr, "[FAIL] %s Akk upper[%d,%d]=0x%04x != 0.0\n", sc.name, r, c, unsigned(raw));
                        std::exit(8);
                    }
                    const double got = static_cast<double>(bf16_to_f32(raw));
                    const double rv = a_ref[static_cast<std::size_t>(r) * 32u + static_cast<std::size_t>(c)];
                    diff2 += (got - rv) * (got - rv);
                    ref2 += rv * rv;
                }
            }
            akk_rl2 = std::sqrt(diff2 / ref2);
            if (!(akk_rl2 <= sc.akk_tol)) {
                std::fprintf(stderr, "[FAIL] %s Akk rel_l2=%.6f > %.4f\n", sc.name, akk_rl2, sc.akk_tol);
                std::exit(8);
            }
        }

        if (sc.rank1_akk_only) {
            std::printf("[PASS] %-44s Akk_rl2=%.3e (diag=1, upper=0 bit-exact) ws=%zu B\n",
                        sc.name, akk_rl2, fws);
            continue;
        }

        const ErrorStats st_o = compare_bf16_bytes(o1, ref.o);
        const ErrorStats st_ht = compare_f32_bytes(ht1, ref.ht);
        check_stats(sc.name, "O", st_o, 0.02);
        check_stats(sc.name, "ht", st_ht, 0.02);

        if (sc.ckpt_mode == HCU_LA_CKPT_FACTORS_ONLY) {
            // Verify BWD consuming saved_factor1 (FACTORS_ONLY) passes end-to-end correlated stress gate
            GuardedDevBuf d_do, d_dht, d_dq, d_dk, d_dv, d_dg, d_db, d_dh0, d_bws;
            d_do.allocate(v_elems * 2u, h_do.data());
            d_dht.allocate(h_elems * 4u, h_dht.data());
            d_dq.allocate(qk_elems * 4u); d_dk.allocate(qk_elems * 4u);
            d_dv.allocate(v_elems * 2u); d_dg.allocate(g_elems * 4u);
            d_db.allocate(b_elems * 4u); d_dh0.allocate(h_elems * 4u);
            HcuLaBwdParams bp;
            hcu_la_bwd_params_init(&bp);
            bp.variant = HCU_LA_VARIANT_KDA;
            bp.ckpt_mode = HCU_LA_CKPT_FACTORS_ONLY;
            bp.flags = fp.flags & ~static_cast<std::uint32_t>(HCU_LA_FLAG_ALLOW_NEG_EIGVAL);
            bp.topo = fp.topo;
            bp.q_ptr = d_q.ptr(); bp.k_ptr = d_k.ptr(); bp.v_ptr = d_v.ptr();
            bp.decay_g_ptr = d_gcum.ptr();
            std::vector<std::uint16_t> h_beta_eff(b_elems, f32_to_bf16_rne(static_cast<float>(eff_beta)));
            GuardedDevBuf d_beff;
            d_beff.allocate(b_elems * 2u, h_beta_eff.data());
            bp.beta_ptr = sc.allow_neg_eigval ? d_beff.ptr() : d_b.ptr();
            bp.dout_ptr = d_do.ptr(); bp.initial_state_ptr = d_h0.ptr();
            bp.dht_ptr = static_cast<const float*>(d_dht.ptr());
            bp.saved_factor0_ptr = d_f0.ptr(); bp.saved_factor1_ptr = d_f1.ptr();
            bp.dq_ptr = d_dq.ptr(); bp.dk_ptr = d_dk.ptr(); bp.dv_ptr = d_dv.ptr();
            bp.dg_ptr = static_cast<float*>(d_dg.ptr()); bp.dbeta_ptr = static_cast<float*>(d_db.ptr());
            bp.dh0_ptr = static_cast<float*>(d_dh0.ptr());
            bp.dqkv_is_fp32 = 1;
            const std::size_t bws = hcu_la_bwd_workspace_bytes(&bp);
            if (bws > 0u) d_bws.allocate(bws);
            LA_CHECK(hcu_la_bwd_bind_workspace(&bp, d_bws.ptr(), bws));
            LA_CHECK(hcu_la_bwd_run(&bp, nullptr));
            HIP_CHECK(hipDeviceSynchronize());
            check_stats(sc.name, "dQ", compare_f32_bytes(d_dq.readback_and_verify_guards(sc.name, "dQ"), ref.dq), 0.02);
            check_stats(sc.name, "dK", compare_f32_bytes(d_dk.readback_and_verify_guards(sc.name, "dK"), ref.dk), 0.02);
            check_stats(sc.name, "dV", compare_bf16_bytes(d_dv.readback_and_verify_guards(sc.name, "dV"), ref.dv), 0.02);
            check_stats(sc.name, "dH0", compare_f32_bytes(d_dh0.readback_and_verify_guards(sc.name, "dH0"), ref.dh0), 0.02);
            std::printf("[PASS] %-44s Akk_rl2=%.3e O_rms=%.3e ht_rms=%.3e ws=%zu B\n",
                        sc.name, akk_rl2, st_o.norm_rms, st_ht.norm_rms, fws);
        } else {
            std::printf("[PASS] %-44s O_rms=%.3e ht_rms=%.3e ws=%zu B\n",
                        sc.name, st_o.norm_rms, st_ht.norm_rms, fws);
        }
    }

    // 2. Extreme unclamped FUSE_RAW_GATE (without SAFE_GATE): g_nat = -1e37f and a_log = +100.0f
    const char* ext_name = "FWD_BWD_REC_extreme_raw_gate_unclamped_nan_free";
    if (match_filter(ext_name, filter)) {
        Rng rng(7202ULL);
        const int S = 1, T = 32, Hq = 2, Hv = 2;
        const std::vector<std::int64_t> cu_seqlens = {0, T};
        const std::size_t qk_elems = static_cast<std::size_t>(T) * Hq * kK;
        const std::size_t v_elems = static_cast<std::size_t>(T) * Hv * kV;
        const std::size_t g_elems = static_cast<std::size_t>(T) * Hv * kK;
        const std::size_t b_elems = static_cast<std::size_t>(T) * Hv;
        const std::size_t h_elems = static_cast<std::size_t>(S) * Hv * kHeadElems;

        std::vector<std::uint16_t> h_q(qk_elems), h_k(qk_elems), h_v(v_elems), h_do(v_elems), h_b(b_elems);
        for (std::size_t i = 0u; i < qk_elems; ++i) {
            h_q[i] = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
            h_k[i] = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
        }
        for (std::size_t i = 0u; i < v_elems; ++i) {
            h_v[i] = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
            h_do[i] = f32_to_bf16_rne(rng.uniform(-0.4f, 0.4f));
        }
        for (std::size_t i = 0u; i < b_elems; ++i) h_b[i] = f32_to_bf16_rne(0.35f);

        std::vector<float> h_g_raw(g_elems);
        std::vector<double> oracle_g(g_elems);
        for (int t = 0; t < T; ++t) {
            const float gv = (t < 16) ? -1.0e37f : -0.05f;
            for (std::size_t d = 0u; d < static_cast<std::size_t>(Hv) * kK; ++d) {
                h_g_raw[static_cast<std::size_t>(t) * Hv * kK + d] = gv;
                oracle_g[static_cast<std::size_t>(t) * Hv * kK + d] = static_cast<double>(gv);
            }
        }
        std::vector<float> h_h0(h_elems, 0.1f), h_dht(h_elems, 0.05f);

        KdaOracleSeqInput oin{};
        oin.tokens = T; oin.hq = Hq; oin.hv = Hv; oin.kd = kK; oin.vd = kV;
        oin.use_qk_l2norm = true;
        oin.scale = static_cast<double>(static_cast<float>(kInvSqrt128));
        oin.l2norm_eps = 1e-6;
        oin.cu_seqlens = cu_seqlens;
        oin.q.resize(qk_elems); oin.k.resize(qk_elems); oin.v.resize(v_elems); oin.dout.resize(v_elems);
        for (std::size_t i = 0u; i < qk_elems; ++i) {
            oin.q[i] = static_cast<double>(bf16_to_f32(h_q[i]));
            oin.k[i] = static_cast<double>(bf16_to_f32(h_k[i]));
        }
        for (std::size_t i = 0u; i < v_elems; ++i) {
            oin.v[i] = static_cast<double>(bf16_to_f32(h_v[i]));
            oin.dout[i] = static_cast<double>(bf16_to_f32(h_do[i]));
        }
        oin.g_nat = oracle_g;
        oin.beta.assign(b_elems, static_cast<double>(bf16_to_f32(h_b[0])));
        oin.h0.assign(h_elems, 0.1);
        oin.dht.assign(h_elems, 0.05);
        const KdaOracleOutput ref = run_fp64_kda_oracle(oin, true);

        GuardedDevBuf d_q, d_k, d_v, d_g, d_b, d_h0, d_o, d_ht;
        d_q.allocate(qk_elems * 2u, h_q.data());
        d_k.allocate(qk_elems * 2u, h_k.data());
        d_v.allocate(v_elems * 2u, h_v.data());
        d_g.allocate(g_elems * 4u, h_g_raw.data());
        d_b.allocate(b_elems * 2u, h_b.data());
        d_h0.allocate(h_elems * 4u, h_h0.data());
        d_o.allocate(v_elems * 2u);
        d_ht.allocate(h_elems * 4u);

        HcuLaFwdParams fp;
        hcu_la_fwd_params_init(&fp);
        fp.variant = HCU_LA_VARIANT_KDA;
        fp.ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;
        fp.flags = HCU_LA_FLAG_USE_QK_L2NORM | HCU_LA_FLAG_FUSE_RAW_GATE;  // SAFE_GATE intentionally OFF!
        fp.topo.batch_size = 1; fp.topo.num_sequences = 1;
        fp.topo.num_tokens = T; fp.topo.total_chunks = 1;
        fp.topo.num_query_heads = Hq; fp.topo.num_value_heads = Hv;
        fp.q_ptr = d_q.ptr(); fp.k_ptr = d_k.ptr(); fp.v_ptr = d_v.ptr();
        fp.decay_g_ptr = d_g.ptr(); fp.beta_ptr = d_b.ptr();
        fp.initial_state_ptr = d_h0.ptr();
        fp.o_ptr = d_o.ptr(); fp.final_state_ptr = d_ht.ptr();
        LA_CHECK(hcu_la_fwd_run(&fp, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        const ErrorStats st_o = compare_bf16_bytes(d_o.readback_and_verify_guards(ext_name, "O"), ref.o);
        const ErrorStats st_ht = compare_f32_bytes(d_ht.readback_and_verify_guards(ext_name, "ht"), ref.ht);
        check_stats(ext_name, "O", st_o, 0.008);
        check_stats(ext_name, "ht", st_ht, 0.008);

        GuardedDevBuf d_do, d_dht, d_dq, d_dk, d_dv, d_dg, d_db, d_dh0, d_bws;
        d_do.allocate(v_elems * 2u, h_do.data());
        d_dht.allocate(h_elems * 4u, h_dht.data());
        d_dq.allocate(qk_elems * 4u); d_dk.allocate(qk_elems * 4u);
        d_dv.allocate(v_elems * 2u); d_dg.allocate(g_elems * 4u);
        d_db.allocate(b_elems * 4u); d_dh0.allocate(h_elems * 4u);
        HcuLaBwdParams bp;
        hcu_la_bwd_params_init(&bp);
        bp.variant = HCU_LA_VARIANT_KDA;
        bp.ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;
        bp.flags = HCU_LA_FLAG_USE_QK_L2NORM | HCU_LA_FLAG_FUSE_RAW_GATE;
        bp.topo = fp.topo;
        bp.q_ptr = d_q.ptr(); bp.k_ptr = d_k.ptr(); bp.v_ptr = d_v.ptr();
        bp.decay_g_ptr = d_g.ptr(); bp.beta_ptr = d_b.ptr();
        bp.dout_ptr = d_do.ptr(); bp.initial_state_ptr = d_h0.ptr();
        bp.dht_ptr = static_cast<const float*>(d_dht.ptr());
        bp.dq_ptr = d_dq.ptr(); bp.dk_ptr = d_dk.ptr(); bp.dv_ptr = d_dv.ptr();
        bp.dg_ptr = static_cast<float*>(d_dg.ptr()); bp.dbeta_ptr = static_cast<float*>(d_db.ptr());
        bp.dh0_ptr = static_cast<float*>(d_dh0.ptr());
        bp.dqkv_is_fp32 = 1;
        const std::size_t bws = hcu_la_bwd_workspace_bytes(&bp);
        d_bws.allocate(bws);
        LA_CHECK(hcu_la_bwd_bind_workspace(&bp, d_bws.ptr(), bws));
        LA_CHECK(hcu_la_bwd_run(&bp, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        check_stats(ext_name, "dQ", compare_f32_bytes(d_dq.readback_and_verify_guards(ext_name, "dQ"), ref.dq), 0.008);
        check_stats(ext_name, "dK", compare_f32_bytes(d_dk.readback_and_verify_guards(ext_name, "dK"), ref.dk), 0.008);
        check_stats(ext_name, "dV", compare_bf16_bytes(d_dv.readback_and_verify_guards(ext_name, "dV"), ref.dv), 0.008);
        check_stats(ext_name, "dG", compare_f32_bytes(d_dg.readback_and_verify_guards(ext_name, "dG"), ref.dg), 0.02);
        check_stats(ext_name, "dBeta", compare_f32_bytes(d_db.readback_and_verify_guards(ext_name, "dBeta"), ref.dbeta), 0.02);
        check_stats(ext_name, "dH0", compare_f32_bytes(d_dh0.readback_and_verify_guards(ext_name, "dH0"), ref.dh0), 0.008);

        // Subcase B: Fused projection with a_log = +100.0f and mixed raw_a = {-100.0f, +1.0f} across FWD & DECODE
        const std::vector<float> h_alog(Hv, 100.0f), h_dt(static_cast<std::size_t>(Hv) * kK, 0.0f);
        for (int t = 0; t < T; ++t) {
            const float rv = ((t & 1) == 0) ? -100.0f : 1.0f;
            for (std::size_t d = 0u; d < static_cast<std::size_t>(Hv) * kK; ++d) {
                h_g_raw[static_cast<std::size_t>(t) * Hv * kK + d] = rv;
            }
        }
        GuardedDevBuf d_alog, d_dt;
        d_alog.allocate(h_alog.size() * sizeof(float), h_alog.data());
        d_dt.allocate(h_dt.size() * sizeof(float), h_dt.data());
        d_g.upload(h_g_raw.data());
        fp.fusion.a_log_ptr = static_cast<const float*>(d_alog.ptr());
        fp.fusion.dt_bias_ptr = d_dt.ptr();
        d_o.poison(); d_ht.poison();
        LA_CHECK(hcu_la_fwd_run(&fp, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        const auto o_proj = d_o.readback_and_verify_guards(ext_name, "O_proj");
        const auto ht_proj = d_ht.readback_and_verify_guards(ext_name, "ht_proj");
        const auto* op_u16 = reinterpret_cast<const std::uint16_t*>(o_proj.data());
        const auto* htp_f32 = reinterpret_cast<const float*>(ht_proj.data());
        for (std::size_t i = 0u; i < v_elems; ++i) {
            if (!std::isfinite(bf16_to_f32(op_u16[i]))) {
                std::fprintf(stderr, "[FAIL] %s O_proj[%zu] non-finite\n", ext_name, i);
                std::exit(9);
            }
        }
        for (std::size_t i = 0u; i < h_elems; ++i) {
            if (!std::isfinite(htp_f32[i])) {
                std::fprintf(stderr, "[FAIL] %s ht_proj[%zu] non-finite\n", ext_name, i);
                std::exit(9);
            }
        }

        // Recurrent DECODE with a_log = +100.0f & raw_a = -100.0f (0 * (-Inf) guard)
        const std::int32_t slot0 = 0;
        GuardedDevBuf d_slot;
        d_slot.allocate(sizeof(std::int32_t), &slot0);
        HcuLaRecurrentParams rp;
        hcu_la_recurrent_params_init(&rp);
        rp.variant = HCU_LA_VARIANT_KDA;
        rp.flags = HCU_LA_FLAG_PAGED_INIT_STATE | HCU_LA_FLAG_PAGED_FINAL_STATE |
                   HCU_LA_FLAG_USE_QK_L2NORM | HCU_LA_FLAG_FUSE_RAW_GATE;
        rp.batch_size = 1; rp.query_tokens_per_seq = 1;
        rp.num_query_heads = Hq; rp.num_value_heads = Hv;
        rp.num_state_slots = 1;
        rp.d_cache_indices = d_slot.ptr();
        rp.fusion.a_log_ptr = static_cast<const float*>(d_alog.ptr());
        rp.fusion.dt_bias_ptr = d_dt.ptr();
        rp.fusion.gating_input_is_fp32 = 1;
        const std::vector<float> h_b_f32(Hv, 0.35f);
        GuardedDevBuf d_bf32;
        d_bf32.allocate(Hv * sizeof(float), h_b_f32.data());
        rp.q_ptr = d_q.ptr(); rp.k_ptr = d_k.ptr(); rp.v_ptr = d_v.ptr();
        rp.decay_g_ptr = d_g.ptr(); rp.beta_ptr = d_bf32.ptr();
        rp.state_in_ptr = d_h0.ptr(); rp.state_out_ptr = d_ht.ptr();
        rp.o_ptr = d_o.ptr();
        d_o.poison(); d_ht.poison();
        LA_CHECK(hcu_la_recurrent_run(&rp, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        const auto o_dec = d_o.readback_and_verify_guards(ext_name, "O_dec");
        const auto* od_u16 = reinterpret_cast<const std::uint16_t*>(o_dec.data());
        for (int i = 0; i < Hv * kV; ++i) {
            if (!std::isfinite(bf16_to_f32(od_u16[i]))) {
                std::fprintf(stderr, "[FAIL] %s O_dec[%d] non-finite\n", ext_name, i);
                std::exit(9);
            }
        }

        // Subcase C: Partial tail chunk (T = 17, rows = 17 < 32) with document-boundary g_nat[0] = -1e37f
        // and g_nat[1..16] = -0.05f (mid ~ -320.58f, |gv - mid| <= 0.58f <= 7.0f -> is_cold == 0 fast path!)
        {
            const int T_part = 17;
            const std::size_t qk_p = static_cast<std::size_t>(T_part) * Hq * kK;
            const std::size_t v_p = static_cast<std::size_t>(T_part) * Hv * kV;
            const std::size_t g_p = static_cast<std::size_t>(T_part) * Hv * kK;
            const std::size_t b_p = static_cast<std::size_t>(T_part) * Hv;
            std::vector<float> h_gp(g_p);
            std::vector<double> ora_gp(g_p);
            for (int t = 0; t < T_part; ++t) {
                const float gv = (t == 0) ? -1.0e37f : -0.05f;
                for (std::size_t d = 0u; d < static_cast<std::size_t>(Hv) * kK; ++d) {
                    h_gp[static_cast<std::size_t>(t) * Hv * kK + d] = gv;
                    ora_gp[static_cast<std::size_t>(t) * Hv * kK + d] = static_cast<double>(gv);
                }
            }
            KdaOracleSeqInput oin_p = oin;
            oin_p.tokens = T_part;
            oin_p.cu_seqlens = {0, T_part};
            oin_p.q.resize(qk_p); oin_p.k.resize(qk_p);
            oin_p.v.resize(v_p); oin_p.dout.resize(v_p);
            oin_p.g_nat = ora_gp;
            oin_p.beta.resize(b_p);
            const KdaOracleOutput ref_p = run_fp64_kda_oracle(oin_p, true);

            GuardedDevBuf d_gp, d_op, d_htp, d_dqp, d_dkp, d_dvp, d_dgp, d_dbp, d_dh0p, d_bwsp;
            d_gp.allocate(g_p * 4u, h_gp.data());
            d_op.allocate(v_p * 2u);
            d_htp.allocate(h_elems * 4u);
            d_dqp.allocate(qk_p * 4u); d_dkp.allocate(qk_p * 4u);
            d_dvp.allocate(v_p * 2u); d_dgp.allocate(g_p * 4u);
            d_dbp.allocate(b_p * 4u); d_dh0p.allocate(h_elems * 4u);

            HcuLaFwdParams fp_p = fp;
            fp_p.fusion.a_log_ptr = nullptr;
            fp_p.fusion.dt_bias_ptr = nullptr;
            fp_p.topo.num_tokens = T_part;
            fp_p.topo.total_chunks = 1;
            fp_p.decay_g_ptr = d_gp.ptr();
            fp_p.o_ptr = d_op.ptr();
            fp_p.final_state_ptr = d_htp.ptr();
            d_op.poison(); d_htp.poison();
            LA_CHECK(hcu_la_fwd_run(&fp_p, nullptr));
            HIP_CHECK(hipDeviceSynchronize());
            check_stats(ext_name, "O_T17", compare_bf16_bytes(d_op.readback_and_verify_guards(ext_name, "O_T17"), ref_p.o), 0.008);
            check_stats(ext_name, "ht_T17", compare_f32_bytes(d_htp.readback_and_verify_guards(ext_name, "ht_T17"), ref_p.ht), 0.008);

            HcuLaBwdParams bp_p = bp;
            bp_p.topo = fp_p.topo;
            bp_p.decay_g_ptr = d_gp.ptr();
            bp_p.dq_ptr = d_dqp.ptr(); bp_p.dk_ptr = d_dkp.ptr(); bp_p.dv_ptr = d_dvp.ptr();
            bp_p.dg_ptr = static_cast<float*>(d_dgp.ptr());
            bp_p.dbeta_ptr = static_cast<float*>(d_dbp.ptr());
            bp_p.dh0_ptr = static_cast<float*>(d_dh0p.ptr());
            const std::size_t bws_p = hcu_la_bwd_workspace_bytes(&bp_p);
            d_bwsp.allocate(bws_p);
            LA_CHECK(hcu_la_bwd_bind_workspace(&bp_p, d_bwsp.ptr(), bws_p));
            d_dqp.poison(); d_dkp.poison(); d_dvp.poison(); d_dgp.poison(); d_dbp.poison(); d_dh0p.poison();
            LA_CHECK(hcu_la_bwd_run(&bp_p, nullptr));
            HIP_CHECK(hipDeviceSynchronize());
            check_stats(ext_name, "dQ_T17", compare_f32_bytes(d_dqp.readback_and_verify_guards(ext_name, "dQ_T17"), ref_p.dq), 0.008);
            check_stats(ext_name, "dK_T17", compare_f32_bytes(d_dkp.readback_and_verify_guards(ext_name, "dK_T17"), ref_p.dk), 0.008);
            check_stats(ext_name, "dV_T17", compare_bf16_bytes(d_dvp.readback_and_verify_guards(ext_name, "dV_T17"), ref_p.dv), 0.008);
            check_stats(ext_name, "dG_T17", compare_f32_bytes(d_dgp.readback_and_verify_guards(ext_name, "dG_T17"), ref_p.dg), 0.02);
            check_stats(ext_name, "dBeta_T17", compare_f32_bytes(d_dbp.readback_and_verify_guards(ext_name, "dBeta_T17"), ref_p.dbeta), 0.02);
            check_stats(ext_name, "dH0_T17", compare_f32_bytes(d_dh0p.readback_and_verify_guards(ext_name, "dH0_T17"), ref_p.dh0), 0.008);
        }
        std::printf("[PASS] %-44s O_rms=%.3e ht_rms=%.3e NaN=0 (T=32 & T=17)\n",
                    ext_name, st_o.norm_rms, st_ht.norm_rms);
    }
}

#endif  // !defined(HCU_LA_HOST_STUB)

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string filter;
    bool bench = false;
    bool smoke = false;
    bool oracle_self_test = false;
    bool skip_oracle = false;
    int iters = 15;
    int warmup = 3;
    double peak_tflops = 0.0;
    double peak_bw_gbs = 0.0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--mode=", 0) == 0) {
            mode = arg.substr(7);
        } else if (arg == "--bench" || arg == "--bench=1") {
            bench = true;
        } else if (arg == "--bench=0") {
            bench = false;
        } else if (arg == "--smoke" || arg == "--smoke=1") {
            smoke = true;
        } else if (arg == "--smoke=0") {
            smoke = false;
        } else if (arg == "--cold" || arg == "--cold=1") {
            warmup = 0;
            iters = 1;
        } else if (arg == "--oracle-self-test" || arg == "--oracle-self-test=1") {
            oracle_self_test = true;
        } else if (arg == "--skip-oracle" || arg == "--skip-oracle=1") {
            skip_oracle = true;
        } else if (arg.rfind("--filter=", 0) == 0) {
            filter = arg.substr(9);
        } else if (arg.rfind("--iters=", 0) == 0) {
            iters = std::max(1, std::atoi(arg.substr(8).c_str()));
        } else if (arg.rfind("--warmup=", 0) == 0) {
            warmup = std::max(0, std::atoi(arg.substr(9).c_str()));
        } else if (arg.rfind("--peak-tflops=", 0) == 0) {
            peak_tflops = std::atof(arg.substr(14).c_str());
        } else if (arg.rfind("--peak-bw-gbs=", 0) == 0) {
            peak_bw_gbs = std::atof(arg.substr(14).c_str());
        } else {
            std::fprintf(stderr,
                         "Usage: %s [--mode=fwd|bwd|decode|verify|extend|all] [--bench=0|1] "
                         "[--smoke=0|1] [--cold=0|1] [--filter=<substr>] [--iters=N] [--warmup=N] "
                         "[--peak-tflops=F] [--peak-bw-gbs=F] [--oracle-self-test=1] [--skip-oracle=1]\n",
                         argv[0]);
            return 1;
        }
    }

    if (mode != "all" && mode != "fwd" && mode != "bwd" &&
        mode != "decode" && mode != "verify" && mode != "extend") {
        std::fprintf(stderr, "Invalid --mode=%s (expected fwd|bwd|decode|verify|extend|all)\n", mode.c_str());
        return 1;
    }

    if (oracle_self_test) {
        run_oracle_self_test();
#if defined(HCU_LA_HOST_STUB)
        return 0;
#endif
    }

#if defined(HCU_LA_HOST_STUB)
    (void)bench; (void)smoke; (void)skip_oracle; (void)iters; (void)warmup;
    (void)peak_tflops; (void)peak_bw_gbs; (void)filter;
    run_oracle_self_test();
    return 0;
#else
    if (!skip_oracle && !oracle_self_test) {
        if (mode == "all" || mode == "fwd") run_fwd_suite(smoke, filter);
        if (mode == "all" || mode == "bwd") run_bwd_suite(smoke, filter);
        if (mode == "all" || mode == "decode") run_decode_suite(smoke, filter);
        if (mode == "all" || mode == "verify") run_verify_suite(smoke, filter);
        if (mode == "all" || mode == "extend") run_extend_suite(smoke, filter);
        if (!smoke && (mode == "all" || mode == "fwd")) run_hardening_suite(filter);
    }
    if (bench) {
        const HwRoofline hw = calibrate_hardware(peak_tflops, peak_bw_gbs);
        run_benchmarks(mode, filter, hw, warmup, iters);
    }
    std::printf("[ALL PASS] test_kda_e2e (mode=%s, bench=%d, smoke=%d)\n",
                mode.c_str(), bench ? 1 : 0, smoke ? 1 : 0);
    return 0;
#endif
}
