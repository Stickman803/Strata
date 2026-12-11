// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_mmvq.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 multi-column decode GEMV & T=8..16 WMMA verify:
//   - rdna_q6k_kernel<NC>: Q6_K x q8_1 decode GEMV (one Wave32 per row, DPP reduction, NC=1..8, sliced for 9..16)
//   - rdna_kq_kernel<FMT, NC>: Q4_K (12), Q5_K (13), IQ4_XS (23), IQ3_S (21) using strata-quant-common.h iq3s_grid
//   - rdna_q80_wmma_t8_kernel: T=8..16 Q8_0 x q8_1 direct Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
// Enabled via STRATA_RDNA_Q6K=1 or STRATA_HIP_FAST_DEC=1 on gfx1100..gfx1151 (zero rocWMMA dependency).
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/kernels/rdna_prog.hpp"
#include "strata/kernels/dflash2.hpp"   // Df2Prog (STRATA_SIDE & 64)
#include <cstddef>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "rdna_side.cuh"
#include "rdna_side_exp.cuh"
#include "rdna_prog.cuh"
// the dense matrices' formats in the decode program (see rdna_prog2.cuh); anything but the first line needs STRATA_KD=<folder>
#ifndef LP_KD
#define LP_KD 5
#endif
#ifndef LP_FH
#define LP_FH 13   // (Q4_K, half of it rounded plainly, drifts 45% further from the original)
#endif
#if LP_KD == 5
#define LP_FQ 13
#define LP_FO 13
#define LP_FP 13
#define LP_FD 13
#elif LP_KD == 4
#define LP_FQ 12
#define LP_FO 12
#define LP_FP 12
#define LP_FD 12
#endif
//#define LP_PROF   // a profiling build: STRATA_P2_PROF=1 then prints where each phase of a window goes
#include "rdna_prog2.cuh"
//#define PP_DBG
#include "rdna_peer_prog.cuh"
#include "rdna_side_dfprog.cuh"   // STRATA_SIDE & 64: the drafter's round as one resident program (rdna_side_dfprog.cuh)
#include "rdna_side_dq.cuh"       // STRATA_DQ=1: its second program, half the time
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/hip_unsloth_dp4a.hpp"
#endif

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2, float* y2, int n_out2);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
struct Q80 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36 && sizeof(Q80) == 34);

constexpr int QK = 256;
constexpr int BB_Q6K = 210;

__device__ __forceinline__ float wsum32(float v) {
#define STRATA_DPP6(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_DPP6(v, 0x161);
    v += STRATA_DPP6(v, 0x162);
    v += STRATA_DPP6(v, 0x164);
    v += STRATA_DPP6(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_DPP6
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = dot4_s8(w0, q[0], acc);
    return dot4_s8(w1, q[1], acc);
}

template <int NC, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)>
__global__ void __launch_bounds__(256) rdna_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out,
                                                       const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = dot4_s8(w0, q[0], 0);
            s = dot4_s8(w1, q[1], s);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

__device__ __forceinline__ int neg_by_signbits4(uint32_t g, uint32_t mask4) {
    // mask4 bits 0..3 negate bytes 0..3 of g (each byte in g is small positive magnitude 1..15)
    const uint32_t m0 = (mask4 & 1u) ? 0x000000FFu : 0u;
    const uint32_t m1 = (mask4 & 2u) ? 0x0000FF00u : 0u;
    const uint32_t m2 = (mask4 & 4u) ? 0x00FF0000u : 0u;
    const uint32_t m3 = (mask4 & 8u) ? 0xFF000000u : 0u;
    const uint32_t sg = m0 | m1 | m2 | m3;
    // two's complement per byte without cross-byte borrow (no byte is 0x80)
    const uint32_t a = g ^ sg;
    const uint32_t b = (sg & 0x01010101u);
    return (int) (a + b);
}

template <int FMT> struct KFmt;
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };

template <int FMT, int NC, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2))>
__global__ void __launch_bounds__(256) rdna_kq_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                      float* __restrict__ y, int n_in, int n_out,
                                                      const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const int l = lane & 3;
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const int qh = b[66 + j];
            const uint32_t sg = b[74 + 4 * j + l];
            const uint32_t g1 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g2 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            w0 = neg_by_signbits4(g1, sg & 0x0Fu);
            w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
            const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
            w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
            const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21) {
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else {
                const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

template <int FMT>
void kq_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                     const uint8_t* w2, float* y2, int n_out2) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    switch (ncols) {
        case 1: rdna_kq_kernel<FMT, 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_kq_kernel<FMT, 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_kq_kernel<FMT, 3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_kq_kernel<FMT, 4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_kq_kernel<FMT, 5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_kq_kernel<FMT, 6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_kq_kernel<FMT, 7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, 8><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

// ---- T=8..16 Wave32 INT8 WMMA target-verify GEMM for Q8_0 x Q8_1 (direct __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) ----
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_RDNA_WMMA_I8 1
#else
#define STRATA_RDNA_WMMA_I8 0
#endif

using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

// 1 block = 4 waves (128 threads), 64 output rows (16 per wave) x up to 16 token columns.
// Each K step processes one 32-element Q8_0/Q8_1 block via two 16x16x16 INT8 WMMA ops, scaling per-block in FP32.
__global__ void __launch_bounds__(128) rdna_q80_wmma_t8_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                               float* __restrict__ y, int n_in, int n_out, int ncols) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int nb = n_in / 32;

    __shared__ int s_x[16][8];      // [col 0..15][8 int32 = 32 int8]
    __shared__ float s_xd[16];      // [col 0..15] q8_1 scale

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = 0; blk < nb; ++blk) {
        // Cooperatively stage ncols x 32 int8 activations + scales into LDS (128 threads = 16 cols x 8 int32)
        const int sc = tid >> 3;
        const int si = tid & 7;
        if (sc < ncols) {
            const Q81* xb = x + (size_t) sc * nb + blk;
            s_x[sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[sc] = __low2float(xb->ds);
        } else {
            s_x[sc][si] = 0;
            if (si == 0) s_xd[sc] = 0.0f;
        }
        __syncthreads();

        // Load 16 rows x 32 int8 weights for this wave: lane (half, r16) loads row (row0 + r16)
        const int row = row0 + r16;
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const Q80* wb = w + (size_t) row * nb + blk;
            wd = __half2float(wb->d);
            const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
            auto ld32 = [&](int idx) -> int {
                return (int) q16[2 * idx] | ((int) q16[2 * idx + 1] << 16);
            };
            a0[0] = ld32(0); a0[1] = ld32(1); a0[2] = ld32(2); a0[3] = ld32(3);
            a1[0] = ld32(4); a1[1] = ld32(5); a1[2] = ld32(6); a1[3] = ld32(7);
        }
        v4i b0 = {s_x[r16][0], s_x[r16][1], s_x[r16][2], s_x[r16][3]};
        v4i b1 = {s_x[r16][4], s_x[r16][5], s_x[r16][6], s_x[r16][7]};
        v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);
        // Output layout on Wave32 WMMA: lane (half, col=r16) holds rows (2*k + half) for k=0..7 at column r16!
        // Fetch wd for row (row0 + 2*k + half) via lane shuffle from lane (2*k + half)
        const float xd = s_xd[r16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wdk = __shfl_sync(0xffffffffu, wd, 2 * k + half);
            acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
        }
        __syncthreads();
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[(size_t) r16 * n_out + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

typedef uint32_t u32_a2_t __attribute__((aligned(2), may_alias));

__device__ __forceinline__ uint32_t ld32_a2(const void* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

// Strix Halo (gfx1151, STRATA_HALO_Q4=1 fast mode): Wave32 DPP Q8_0 x Q8_1 decode GEMV (8 rows/CTA, 0 LDS, 0 extra VRAM).
// Replaces 248,320 separate 4-warp LDS CTAs on UD-Q8_K_XL lm_head with 31,040 single-wave-per-row CTAs.
template <int NC>
__global__ void __launch_bounds__(256) rdna_q80_dpp_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                           float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nb = n_in / 32;
    const int b_lane = lane >> 2;      // 0..7 blocks processed in parallel per wave step
    const int q_off = (lane & 3) * 8;  // 8 int8s (2 int32 words) per lane within a 32-element block
    const Q80* wr = w + (size_t) row * nb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int blk = b0 + b_lane;
        if (blk < nb) {
            const Q80* wb = wr + blk;
            const float wd = __half2float(wb->d);
            const int w0 = (int) ld32_a2(wb->qs + q_off);
            const int w1 = (int) ld32_a2(wb->qs + q_off + 4);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) c * nb + blk;
                const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
                int s = dot4_s8(w0, qp[0], 0);
                s = dot4_s8(w1, qp[1], s);
                acc[c] = fmaf(wd * __low2float(xb->ds), (float) s, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

bool arch_is_rdna3_or_4() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                   (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool arch_is_gfx11_wmma() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(p.gcnArchName)) ? 2 : 1;
    }
    return ok[dev] == 2;
}

}  // namespace

bool rdna_q6k_enabled() {
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_RDNA_Q6K"); v != nullptr && v[0] != '\0') return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC"); f != nullptr && f[0] != '\0') return f[0] == '1' ? 2 : 0;
        return -1;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    if (env == 2) return arch_is_rdna3_or_4();
    return strata::core::rdna23_active() && !strata::core::rdna23_exact();
}

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_kq_mmvq2(type, w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2v, float* y2, int n_out2) {
    if (w2v == nullptr && side::mmvq(type, w, xq, y, n_in, n_out, ncols, stream)) return true;   // STRATA_SIDE=1
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (type) {
            case 12:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;   // RDNA23 (not exact) or the Strix Halo fast form
                kq_launch_slice<12>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 13:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;
                kq_launch_slice<13>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 23:
                kq_launch_slice<23>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 21:
                kq_launch_slice<21>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 8:
            case 18:
                if (w2 != nullptr) return false;
                if (!strata::kernels::hip_unsloth::hip_unsloth_dp4a_mmvq(type, wb, xc, yc, n_in, n_out, nc, 1.0f, s)) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2v, float* y2, int n_out2) {
    if (w2v == nullptr && side::mmvq(14, w, xq, y, n_in, n_out, ncols, stream)) return true;   // STRATA_SIDE=1
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (nc) {
            case 1: rdna_q6k_kernel<1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 2: rdna_q6k_kernel<2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 3: rdna_q6k_kernel<3><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 4: rdna_q6k_kernel<4><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 5: rdna_q6k_kernel<5><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 6: rdna_q6k_kernel<6><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 7: rdna_q6k_kernel<7><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            default: rdna_q6k_kernel<8><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
        }
    }
    return true;
}

bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled()) return false;
    static const bool wmma_dec_off = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA");
        return v != nullptr && v[0] == '0';
    }();
    if (wmma_dec_off) return false;
    if (ncols < 8 || ncols > 16 || (n_in % 32) != 0 || n_out < 64) return false;
    if (!arch_is_gfx11_wmma()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_q80_mmvq(w, xq, y, n_in, n_out, ncols, stream);
    }
    const unsigned blocks = (unsigned) ((n_out + 63) / 64);
    rdna_q80_wmma_t8_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
    return true;
}

bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled() || ncols < 1 || ncols > 7 || (n_in % 32) != 0 || n_out <= 0) return false;
    const auto* wb = static_cast<const Q80*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    switch (ncols) {
        case 1: rdna_q80_dpp_kernel<1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 2: rdna_q80_dpp_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 3: rdna_q80_dpp_kernel<3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 4: rdna_q80_dpp_kernel<4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 5: rdna_q80_dpp_kernel<5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 6: rdna_q80_dpp_kernel<6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        default: rdna_q80_dpp_kernel<7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
    }
    return true;
}

bool rdna_side_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) { return side::mmvq(type, w, xq, y, n_in, n_out, ncols, stream); }
bool rdna_side_on() { return side::on(); }
bool rdna_side_on_bit(int bit) { return side::on(bit); }
// STRATA_SIDE & 32: the resident layer program
namespace { struct ProgWs { side::lp::Ctl* ctl = nullptr; uint32_t* err = nullptr; float *xn = nullptr, *xnd = nullptr, *lo = nullptr; int8_t* xnq = nullptr; side::Q81* yq = nullptr; } g_prog[64]; }
bool rdna_prog_ready() { int d = 0; return side::on(32) && cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < 64 && g_prog[d].ctl != nullptr; }
static void prog2_init(int d);
static void gstamp_init(int d);
static void p2prof_report();
void rdna_prog_init() {
    int d = 0; if (!side::on(32) || cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64 || g_prog[d].ctl != nullptr) return;
    const size_t nctl = sizeof(side::lp::Ctl) * side::lp::P_COUNT * 64, sz[7] = {nctl, 64, 8 * 8192 * 4, 8 * 512 * 4, 8 * 256 * 4, 8 * 8192, 8 * 128 * 36}; size_t tot = 0; for (size_t s : sz) tot += (s + 255) & ~(size_t) 255;
    char* p = nullptr; if (cudaMalloc((void**) &p, tot) != cudaSuccess || cudaMemset(p, 0, tot) != cudaSuccess) return;
    char* q[7]; for (int i = 0; i < 7; ++i) { q[i] = p; p += (sz[i] + 255) & ~(size_t) 255; }
    ProgWs& w = g_prog[d]; w.err = (uint32_t*) q[1]; w.xn = (float*) q[2]; w.xnd = (float*) q[3]; w.lo = (float*) q[4]; w.xnq = (int8_t*) q[5]; w.yq = (side::Q81*) q[6]; w.ctl = (side::lp::Ctl*) q[0];
    std::fprintf(stderr, "strata side: GPU %d: GDN layers run as one resident program (STRATA_SIDE & 32)\n", d);
    prog2_init(d); gstamp_init(d);
}
void rdna_prog_reset(void* stream) { int d = 0; cudaGetDevice(&d); cudaMemsetAsync(g_prog[d].ctl, 0, sizeof(side::lp::Ctl) * side::lp::P_COUNT * 64, (cudaStream_t) stream); }
unsigned rdna_prog_error() { int d = 0; unsigned e = 0; if (rdna_prog_ready() && cudaGetDevice(&d) == cudaSuccess) cudaMemcpy(&e, g_prog[d].err, 4, cudaMemcpyDeviceToHost); return e; }
void rdna_prog_launch(const LayerProg& p, int T, void* stream) {
    int d = 0; cudaGetDevice(&d); const ProgWs& w = g_prog[d]; side::lp::Args a{};
    for (int h = 0; h < 2; ++h) { a.hc[h].norm = p.hc[h].norm; a.hc[h].down = p.hc[h].down; a.hc[h].sd = p.hc[h].sd; a.hc[h].up = p.hc[h].up; a.hc[h].su = p.hc[h].su; a.hc[h].inj = p.hc[h].inj; }
    a.R = p.R; a.bo_prev = a.bo = p.bo; a.inj_prev = p.inj1; a.inj[0] = p.inj0; a.inj[1] = p.inj1; a.mixed = p.mixed; a.tap = p.tap; a.tap_stride = p.tap_stride; a.xq[0] = (side::Q81*) p.xq_mixer; a.xq[1] = (side::Q81*) p.xq_ffn;
    a.wqkv = (const uint8_t*) p.wqkv; a.wz = (const uint8_t*) p.wz; a.wout = (const uint8_t*) p.wout; a.qkv = p.qkv; a.z = p.z; a.hist = p.hist; a.wconv = p.wconv; a.h = p.h; a.wa = p.wa; a.wb = p.wb; a.dt = p.dt; a.ssa = p.ssa; a.gate = p.gate; a.beta = p.beta; a.state = p.state; a.gamma = p.gamma;
    a.yq = w.yq; a.xn = w.xn; a.xnq = w.xnq; a.xnd = w.xnd; a.lo = w.lo; a.ctl = w.ctl + (size_t) p.layer * side::lp::P_COUNT; a.err = w.err; a.eps = p.eps; a.apply0 = p.apply0; a.commit = p.commit;
    a.first = p.part == 2 ? side::lp::P_N1 : side::lp::P_N0; a.last = p.part == 1 ? side::lp::P_U0 : side::lp::P_U1;
    side::lp::launch(a, T, (cudaStream_t) stream);
}
// STRATA_SIDE & 128: whole layers as resident programs
// STRATA_PEER_GATE=1 (with STRATA_PEER_PROG): the mixers' gate rows (GDN z, QSA gate: 4096 a token and layer) are the helper card's work.  A mailbox in host memory: doorbell, flag, the read as q8_1, the rows as halfs; the weights are copied to the helper
namespace { struct GateBox { char* h = nullptr; char* dev[64] = {}; char* wz = nullptr; unsigned long long at[64] = {}; }; GateBox g_gate; constexpr size_t kGateX = 128, kGateY = kGateX + 8 * 64 * 36, kGateN = kGateY + 8 * 4096 * 2; }
static char* gate_box(int d) {
    static const bool on = [] { const char *e = std::getenv("STRATA_PEER_GATE"), *p = std::getenv("STRATA_PEER_PROG"); return e && e[0] == '1' && p && (std::atoi(p) & 1); }(); if (!on || d < 0 || d >= 64) return nullptr;
    if (!g_gate.h) { if (cudaHostAlloc((void**) &g_gate.h, kGateN, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) { g_gate.h = nullptr; return nullptr; } std::memset(g_gate.h, 0, kGateN); }
    if (!g_gate.dev[d] && cudaHostGetDevicePointer((void**) &g_gate.dev[d], g_gate.h, 0) != cudaSuccess) g_gate.dev[d] = nullptr;
    return g_gate.dev[d];
}
void rdna_gate_words(uint32_t v) { if (g_gate.h) { *(volatile uint32_t*) g_gate.h = v; *(volatile uint32_t*) (g_gate.h + 64) = v; } }
namespace { constexpr int kTabs = 40, kTabL = 64; struct Prog2Ws { uint8_t *fdown = nullptr, *fup = nullptr; side::lp2::Seg* seg = nullptr; bool segs = false; side::lp2::Args* tab = nullptr; side::lp2::Ctl* ctl = nullptr; uint32_t* err = nullptr; float *logits, *sg, *w, *acc, *hs; uint4* rec; side::Q81 *hq, *hqs; uint2* hl; float *scores, *part, *pm, *pl; uint32_t *sel, *inv; int* lgp; float *lg, *lgc; int8_t* w8 = nullptr; float* s8 = nullptr; _Float16* sh = nullptr; unsigned long long i8 = 0; uint8_t *pk = nullptr, *pv = nullptr; float *pkey = nullptr, *pring = nullptr; side::Q81* px = nullptr; unsigned long long* prof = nullptr; int used = 0; std::vector<side::lp2::Args> host[kTabs]; bool dirty[kTabs] = {}; } g_prog2[64]; }
bool rdna_prog2_on() { return side::on(128) && rdna_prog_ready(); }
// STRATA_PF=<MB>: how far ahead the waiting waves read the window's fixed weights into the Infinity Cache (lp2::Seg)
namespace { struct P2Tail { const void* p = nullptr; size_t n = 0; } g_p2tail; }
void rdna_prog2_tail(const void* p, size_t n) { g_p2tail.p = p; g_p2tail.n = n; }
static uint32_t prog2_pfw() { static const uint32_t w = [] { const char* e = std::getenv("STRATA_PF_WAVES"); const int v = e ? std::atoi(e) : 1; return (uint32_t) (v < 1 ? 1 : v > side::lp2::PFW ? side::lp2::PFW : v); }(); return w; }
static int prog2_look() { static const int mb = [] { const char* e = std::getenv("STRATA_PF"); return e ? std::atoi(e) : 0; }(); return mb; }
static size_t prog2_rows8(int l) { return (size_t) l * 257 + (size_t) (l / 4) * 640; }   // Args::w8: the rows before layer l's
static void prog2_init(int d) {
    using namespace side::lp2; Prog2Ws& w = g_prog2[d]; if (!side::on(128) || w.tab != nullptr) return;
    const size_t sz[18] = {sizeof(Args) * kTabs * kTabL, sizeof(Ctl) * NP * kTabL, 64, 8 * 256 * 4, 64, 256, 8 * 2048 * 4, 8 * 2048 * 4, 129 * 16, 64 * 16 * 36, 8 * 16 * 36, 65 * 8,
                           ((size_t) 8 * kProg2MaxBlocks + 512) * 4, (size_t) 128 * 8 * PST * 32 * 4, 128 * PST * 4, 128 * PST * 4, 8 * SELS * 4, 128}; size_t tot = 0; for (size_t s : sz) tot += (s + 255) & ~(size_t) 255;
    char* p = nullptr; if (cudaMalloc((void**) &p, tot) != cudaSuccess || cudaMemset(p, 0, tot) != cudaSuccess) return;
    char* q[18]; for (int i = 0; i < 18; ++i) { q[i] = p; p += (sz[i] + 255) & ~(size_t) 255; }
    uint32_t inv[32]; for (int i = 0; i < 32; ++i) inv[i] = (uint32_t) std::llround(4294967296.0 * std::pow(1e7, -i / 32.0) / 6.283185307179586);   // each rotary pair's turns a position, 0.32
    if (cudaMemcpy(q[17], inv, 128, cudaMemcpyHostToDevice) != cudaSuccess) return;
    constexpr size_t GL = 48, LGB = GL * 32 * LC * 256 * 4; char* lb = nullptr; if (cudaMalloc((void**) &lb, 30 * (LGB / GL) + GL * 32 * LC * 4 + 256) != cudaSuccess || cudaMemset(lb, 0, 30 * (LGB / GL) + GL * 32 * LC * 4 + 256) != cudaSuccess) return;   // the GDN layers' logs (30 of them)
    w.lgp = (int*) lb; w.lgc = (float*) (lb + 256); w.lg = (float*) (lb + 256 + GL * 32 * LC * 4); { const int stale = STALE; if (cudaMemcpy(w.lgp, &stale, 4, cudaMemcpyHostToDevice) != cudaSuccess) return; }
    { const size_t R = prog2_rows8(40); char* g = nullptr; if (cudaMalloc((void**) &g, ((size_t) 30 << 20) + R * 2052) != cudaSuccess) return; w.sh = (_Float16*) g; w.w8 = (int8_t*) (g + ((size_t) 30 << 20)); w.s8 = (float*) (w.w8 + R * 2048); }   // the GDN states as halfs; the router's and the indexer's rows as int8
    w.scores = (float*) q[12]; w.part = (float*) q[13]; w.pm = (float*) q[14]; w.pl = (float*) q[15]; w.sel = (uint32_t*) q[16]; w.inv = (uint32_t*) q[17];
    w.ctl = (Ctl*) q[1]; w.err = (uint32_t*) q[2]; w.logits = (float*) q[3]; w.sg = (float*) q[4]; w.w = (float*) q[5]; w.acc = (float*) q[6]; w.hs = (float*) q[7]; w.rec = (uint4*) q[8]; w.hq = (side::Q81*) q[9]; w.hqs = (side::Q81*) q[10]; w.hl = (uint2*) q[11]; w.tab = (Args*) q[0];
#ifdef LP_PROF
    { const char* e = std::getenv("STRATA_P2_PROF"); if (e && e[0] == '1') { const size_t n = (size_t) 41 * NP * PRJ * 16; if (cudaMalloc((void**) &w.prof, n) != cudaSuccess || cudaMemset(w.prof, 0, n) != cudaSuccess) w.prof = nullptr; } }
#endif
    (void) gate_box(d);
    if (const char* e = std::getenv("STRATA_KD"); KF(LP_FH) && e && *e) {   // the final mixer's blocks: read by the program alone
        constexpr size_t n = (size_t) 8192 * BB(LP_FH); std::vector<char> b(2 * n); bool ok = true; int k = 0;
        for (const char* m : {"down", "up"}) { FILE* f = std::fopen((std::string(e) + "/output_hc_" + m + ".weight.k" + (LP_FH == 13 ? "5" : "4")).c_str(), "rb"); ok = ok && f && std::fread(b.data() + n * k++, 1, n, f) == n; if (f) std::fclose(f); }
        uint8_t* g = nullptr; if (ok && cudaMalloc((void**) &g, 2 * n) == cudaSuccess && cudaMemcpy(g, b.data(), 2 * n, cudaMemcpyHostToDevice) == cudaSuccess) { w.fdown = g; w.fup = g + n; } }
    if (const char* e = std::getenv("STRATA_KD"), *x = std::getenv("STRATA_PLE_PROG"); KF(LP_FH) && e && *e && !(x && x[0] == '0')) {   // the n-gram block's key and value for the program
        constexpr size_t nk = (size_t) 8192 * 8 * BB(LP_FK), nv = (size_t) 2048 * 8 * BB(LP_FV), ring = (size_t) (32 * 2048 + 8 * 8192 + 128) * 4, q8 = 8 * 64 * 36; std::vector<char> b(nk + nv); bool ok = true;
        auto rd = [&](const char* m, int f, char* to, size_t n) { FILE* h = std::fopen((std::string(e) + "/blk.1.ple_" + m + ".weight.k" + (f == 13 ? "5" : f == 12 ? "4" : "8")).c_str(), "rb"); ok = ok && h && std::fread(to, 1, n, h) == n; if (h) std::fclose(h); }; rd("key", LP_FK, b.data(), nk); rd("value", LP_FV, b.data() + nk, nv);
        uint8_t* g = nullptr; if (ok && cudaMalloc((void**) &g, nk + nv + ring + q8) == cudaSuccess && cudaMemcpy(g, b.data(), nk + nv, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemset(g + nk + nv, 0, ring + q8) == cudaSuccess) { w.pk = g; w.pv = g + nk; w.pring = (float*) (g + nk + nv); w.pkey = w.pring + 32 * 2048; w.px = (side::Q81*) (g + nk + nv + ring); std::fprintf(stderr, "strata side: the n-gram block runs inside the layer program\n"); } }
    if (prog2_look() > 0 && (cudaMalloc((void**) &w.seg, 1024 * sizeof(Seg)) != cudaSuccess || cudaMemset(w.seg, 0, 1024 * sizeof(Seg)) != cudaSuccess)) w.seg = nullptr;
    std::fprintf(stderr, "strata side: GPU %d: whole layers run as resident programs (STRATA_SIDE & 128)\n", d);
}
// STRATA_GSTAMP=1: the card's own 100 MHz clock at named points of a window, a commit and a draft; a table a request
namespace { struct Gst { uint32_t* ctr = nullptr; unsigned long long* ring = nullptr; uint32_t seen = 0; } g_gst[64]; constexpr uint32_t kGst = 1u << 16; }
__global__ void gstamp_kernel(uint32_t* ctr, unsigned long long* ring, uint32_t id) { const uint32_t i = atomicAdd(ctr, 1u) & (kGst - 1); ring[i] = ((unsigned long long) id << 56) | (wall_clock64() & 0xffffffffffffffull); }
bool gstamp_on() { static const bool on = [] { const char* e = std::getenv("STRATA_GSTAMP"); return e && e[0] == '1'; }(); return on; }
static void gstamp_init(int d) { if (!gstamp_on() || g_gst[d].ring) return; char* p = nullptr; if (cudaMalloc((void**) &p, 256 + (size_t) kGst * 8) != cudaSuccess || cudaMemset(p, 0, 256 + (size_t) kGst * 8) != cudaSuccess) return; g_gst[d].ctr = (uint32_t*) p; g_gst[d].ring = (unsigned long long*) (p + 256); }
void gstamp(int id, void* stream) { int d = 0; if (!gstamp_on()) return; cudaGetDevice(&d); if (g_gst[d].ring) gstamp_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(g_gst[d].ctr, g_gst[d].ring, (uint32_t) id); }
namespace { struct Hst { std::vector<std::pair<int, double>> v; } g_hst; }
void hstamp(int id) { if (!gstamp_on()) return; g_hst.v.emplace_back(id, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count()); }
static void hstamp_report() {
    std::vector<double> at[64], period; double t0 = 0; bool have[64] = {}; auto med = [](std::vector<double>& x) { if (x.empty()) return 0.0; std::sort(x.begin(), x.end()); return x[x.size() / 2]; };
    for (const auto& [id, t] : g_hst.v) { if (id == 1) { if (t0 > 0) period.push_back(t - t0); t0 = t; for (bool& h : have) h = false; continue; } if (t0 > 0 && !have[id & 63]) { have[id & 63] = true; at[id & 63].push_back(t - t0); } }
    std::fprintf(stderr, "strata hstamp: period %.0f us; us after the window's host start:", med(period)); for (int k = 2; k < 64; ++k) if (!at[k].empty()) std::fprintf(stderr, " %d:%.0f", k, med(at[k])); std::fprintf(stderr, "\n"); g_hst.v.clear();
}
void gstamp_report() {
    p2prof_report();
    if (gstamp_on()) hstamp_report();
    int d = 0; if (!gstamp_on() || cudaGetDevice(&d) != cudaSuccess || !g_gst[d].ring) return; Gst& g = g_gst[d]; uint32_t c = 0; cudaDeviceSynchronize(); cudaMemcpy(&c, g.ctr, 4, cudaMemcpyDeviceToHost);
    std::vector<unsigned long long> r(kGst); cudaMemcpy(r.data(), g.ring, (size_t) kGst * 8, cudaMemcpyDeviceToHost); uint32_t i0 = c - g.seen > kGst ? c - kGst : g.seen; g.seen = c;
    std::vector<double> at[64]; std::vector<double> period; unsigned long long t0 = 0; bool have[64] = {}; int nw = 0;
    for (uint32_t i = i0; i != c; ++i) { const unsigned long long v = r[i & (kGst - 1)]; const int id = (int) (v >> 56) & 63; const unsigned long long t = v & 0xffffffffffffffull;
        if (id == 1) { if (t0) period.push_back((double) (t - t0) * 0.01); t0 = t; for (bool& h : have) h = false; ++nw; continue; }
        if (t0 && !have[id]) { have[id] = true; at[id].push_back((double) (long long) (t - t0) * 0.01); } }
    auto med = [](std::vector<double>& x) { if (x.empty()) return 0.0; std::sort(x.begin(), x.end()); return x[x.size() / 2]; };
    std::fprintf(stderr, "strata gstamp: %d windows, period %.0f us; us after the window's first kernel:", nw, med(period));
    for (int k = 2; k < 64; ++k) if (!at[k].empty()) std::fprintf(stderr, " %d:%.0f", k, med(at[k]));
    std::fprintf(stderr, "\n");
}
void rdna_prog2_formats(int* f) { f[0] = LP_FQ; f[1] = LP_FO; f[2] = LP_FP; f[3] = LP_FD; f[4] = LP_FH; }   // qkv + z, outputs + shared gate and up, QSA's q k v, the shared down, the hyper-connections (0: int8 rows)
int rdna_prog2_begin(void* stream) {   // (no stream: the counters were zeroed in front of the waiting kernel, any_wait)
    int d = 0; cudaGetDevice(&d); Prog2Ws& w = g_prog2[d]; if (w.tab == nullptr || w.used >= kTabs) { std::fprintf(stderr, "strata side: no layer table left for a whole-layer program (%d used)\n", w.used); return -1; }
    const int t = w.used++; w.host[t].assign(kTabL, side::lp2::Args{}); w.dirty[t] = true; if (stream) side::lp2::reset(w.ctl, kTabL, (cudaStream_t) stream); return t;
}
void rdna_prog2_layer(int tab, const LayerProg& p, const LayerFfn& f, const LayerQsa* q) {
    int d = 0; cudaGetDevice(&d); const ProgWs& v = g_prog[d]; Prog2Ws& w = g_prog2[d]; side::lp2::Args& a = w.host[tab][(size_t) p.layer];
    for (int h = 0; h < 2; ++h) { a.hc[h].norm = p.hc[h].norm; a.hc[h].down = p.hc[h].down; a.hc[h].sd = p.hc[h].sd; a.hc[h].up = p.hc[h].up; a.hc[h].su = p.hc[h].su; a.hc[h].inj = p.hc[h].inj; }
    a.R = p.R; a.bo = p.bo; a.inj[0] = p.inj0; a.inj[1] = p.inj1; a.mixed = p.mixed; a.tap = p.tap; a.tap_stride = p.tap_stride; a.xq[0] = (side::Q81*) p.xq_mixer; a.xq[1] = (side::Q81*) p.xq_ffn;
    a.wqkv = (const uint8_t*) p.wqkv; a.wz = (const uint8_t*) p.wz; a.wout = (const uint8_t*) p.wout; a.qkv = p.qkv; a.z = p.z; a.hist = p.hist; a.wconv = p.wconv; a.h = p.h; a.wa = p.wa; a.wb = p.wb; a.dt = p.dt; a.ssa = p.ssa; a.gate = p.gate; a.beta = p.beta; a.state = p.state; a.gamma = p.gamma;
    a.yq = v.yq; a.xn = v.xn; a.xnq = v.xnq; a.xnd = v.xnd; a.lo = v.lo; a.eps = p.eps; a.apply0 = f.apply0; a.ring = f.ring;
    a.wrt = f.router; a.wsg = f.sh_gate; a.w8 = w.w8 + prog2_rows8(p.layer) * 2048; a.s8 = w.s8 + prog2_rows8(p.layer); a.shg = (const uint8_t*) f.shg; a.shu = (const uint8_t*) f.shu; a.shd = (const uint8_t*) f.shd; a.logits = w.logits; a.sg = w.sg; a.w = w.w; a.rec = w.rec; a.hq = w.hq; a.hqs = w.hqs; a.acc = w.acc; a.hs = w.hs; a.hl = w.hl;
    a.res = f.res; a.base = (const uint8_t*) f.base; a.slot_off = f.slot_off; a.blob = f.blob; a.up_off = f.up_off; a.down_off = f.down_off; a.hx = f.hx; a.hxq = (side::Q81*) f.hxq; a.hids = f.hids; a.hw = f.hw; a.seq = f.seq; a.fpeer = f.fpeer; a.fcpu = f.fcpu; a.herr = f.herr; a.ymiss = f.ymiss; a.ram = f.ram; a.rstride = f.ram_stride; a.loc = f.loc; a.hlog = f.hlog; a.fsl = f.fsl; a.rtl = f.rtl;
    if (char* m = f.fpeer != nullptr && LP_FQ == 13 && (LP_FP == 8 || LP_FP == 13) ? g_gate.dev[d] : nullptr) { a.zseq = (uint32_t*) m; a.zflag = (const uint32_t*) (m + 64); a.zx = (side::Q81*) (m + kGateX); a.zh = (const _Float16*) (m + kGateY); }
    a.qsa = q != nullptr; if (q == nullptr) { const size_t g = (size_t) (p.layer - (p.layer + 1) / 4); a.lgp = w.lgp; a.sh = w.sh + (g << 19); a.lg = w.lg + g * 32 * side::lp2::LC * 256; a.lgc = w.lgc + g * 32 * side::lp2::LC; return; }
    side::lp2::Qsa& o = a.q; o.wq = (const uint8_t*) q->wq; o.wk = (const uint8_t*) q->wk; o.wv = (const uint8_t*) q->wv; o.scores = w.scores; o.sel = w.sel; o.part = w.part; o.pm = w.pm; o.pl = w.pl; o.inv = w.inv;
#define LQ(x) o.x = q->x;
    LQ(wik) LQ(wiq) LQ(gq) LQ(gk) LQ(giq) LQ(gik) LQ(qfull) LQ(kcur) LQ(vcur) LQ(iraw) LQ(qidx) LQ(qcur) LQ(tail) LQ(dead) LQ(pooled) LQ(snap) LQ(bpos) LQ(kq) LQ(vq) LQ(ks) LQ(vs) LQ(table) LQ(hkq) LQ(hvq) LQ(hks) LQ(hvs)
    LQ(sblock) LQ(sstamp) LQ(sref) LQ(mctl) LQ(mblock) LQ(mslot) LQ(mtab) LQ(n_slots) LQ(max_blocks) LQ(max_cells)
#undef LQ
}
bool rdna_prog2_ple_on() { int d = 0; return side::on(128) && cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < 64 && g_prog2[d].pk != nullptr; }
void* rdna_prog2_ple(int tab, float* hist, const float* gk, const float* gq, const float* gc, const uint16_t* cw) {
    int d = 0; cudaGetDevice(&d); Prog2Ws& w = g_prog2[d]; if (tab < 0 || w.pk == nullptr) return nullptr;
    for (int l = 0; l < 2; ++l) { side::lp2::Args& a = w.host[tab][(size_t) l]; a.pk = w.pk; a.pv = w.pv; a.px = w.px; a.pkey = w.pkey; a.pring = w.pring; a.pcg = w.pring + 32 * 2048 + 8 * 8192; a.phist = hist; a.pgk = gk; a.pgq = gq; a.pgc = gc; a.pcw = l ? cw : nullptr; }
    return w.px;
}
bool rdna_prog2_final(int tab, int last, const float* norm, float* mixed, void* xq) {
    int d = 0; cudaGetDevice(&d); Prog2Ws& w = g_prog2[d]; if (w.fdown == nullptr || last + 1 >= kTabL) return false; side::lp2::Args a = w.host[tab][(size_t) last]; side::lp2::HcW& h = a.hc[0];
    h.norm = norm; h.down = (const int8_t*) w.fdown; h.up = (const int8_t*) w.fup; h.sd = h.su = nullptr; a.apply0 = 2; a.mixed = mixed; a.xq[0] = (side::Q81*) xq; a.tap = nullptr; w.host[tab][(size_t) last + 1] = a; return true;   // (its inject rows are the last layer's again: nobody reads them)
}
// STRATA_ANY=1: the next window sits on the card before its tokens are known.  any_wait, the graph's first kernel, streams that window's first weights as soon as the commit before it has run, until the host gives the width (any_go);
// every kernel behind it reads the width from any_width().  A mapped box host -> card and back, and three words on the card: the width, the commits that ran (any_done, a commit graph's last kernel), the last wait that ended
struct AnyBox { uint32_t want, need, pad0[14], go, pad1[15], ack, pad2[15], peer, pad3[15]; };
namespace { struct AnySt { volatile AnyBox* h = nullptr; AnyBox* m = nullptr; uint32_t* d = nullptr; uint32_t at = 0; } g_any; }
bool any_init() {
    if (g_any.d) return true; AnyBox* h = nullptr; uint32_t* d = nullptr;
    if (cudaHostAlloc((void**) &h, sizeof(AnyBox), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**) &g_any.m, h, 0) != cudaSuccess || cudaMalloc((void**) &d, 256) != cudaSuccess || cudaMemset(d, 0, 256) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaDeviceSynchronize(); std::memset(h, 0, sizeof *h); g_any.h = h; g_any.d = d; return true;
}
const int32_t* any_width() { return (const int32_t*) g_any.d; }
__global__ void __launch_bounds__(64) any_wait_kernel(const side::lp2::Seg* g, uint32_t n, volatile AnyBox* b, volatile uint32_t* d) {
    constexpr unsigned long long LIM = 6000000ull;   // 60 ms
    const uint32_t W = gridDim.x * 2, w = blockIdx.x * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31; const unsigned long long t0 = wall_clock64(); const uint32_t want = b->want, need = b->need;
#pragma nounroll
    while ((int32_t) (d[1] - need) < 0 && d[2] != want && wall_clock64() - t0 < LIM) __builtin_amdgcn_s_sleep(2);
    if (w == 0) {
        if (lane == 0) { bool ok = (int32_t) (d[1] - need) >= 0; uint32_t v = 0;
#pragma nounroll
            while (ok) { v = b->go; if ((v >> 4) == (want & 0x0fffffffu)) break; ok = wall_clock64() - t0 < LIM; }
            d[0] = ok ? v & 15u : 0u; __threadfence(); d[2] = want; b->ack = ok ? want : ~want; __threadfence_system(); }
        return; }
#pragma nounroll
    for (uint32_t c = w; c < n && d[2] != want; c += W) {
#pragma nounroll
        while (c >= g[1].at) ++g;
        const uint32_t m = g->bytes - 4, o = (c - g->at) * 4096 + lane * 128, v = *reinterpret_cast<const volatile uint32_t*>(g->base + (o < m ? o : m)); asm volatile("" :: "v"(v)); }
}
__global__ void any_done_kernel(volatile uint32_t* d) { d[1] = d[1] + 1; }
void any_wait(void* stream) {
    static const int mb = [] { const char* e = std::getenv("STRATA_PF0"); return e ? std::atoi(e) : 40; }(); int d = 0; cudaGetDevice(&d); Prog2Ws& w = g_prog2[d];
    side::lp2::reset(w.ctl, kTabL, (cudaStream_t) stream); any_wait_kernel<<<40, 64, 0, (cudaStream_t) stream>>>(w.seg, w.segs ? (uint32_t) mb * 256 : 0u, g_any.m, g_any.d); }
void any_done(void* stream) { if (g_any.d) any_done_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(g_any.d); }
void any_arm(uint32_t commits) { volatile AnyBox* h = g_any.h; h->peer = 0; h->ack = 0; h->need = commits; h->want = ++g_any.at; std::atomic_thread_fence(std::memory_order_seq_cst); }
bool any_go(int T, bool wait) {
    volatile AnyBox* h = g_any.h; const uint32_t at = g_any.at; if (wait && h->ack == ~at) return false;   /* it gave up: the helper card's program must not start either */ h->peer = T > 0 ? (uint32_t) T : 255u; std::atomic_thread_fence(std::memory_order_seq_cst); h->go = at << 4 | (uint32_t) T; std::atomic_thread_fence(std::memory_order_seq_cst); if (!wait) return true;
    const auto t0 = std::chrono::steady_clock::now(); uint32_t a = 0; for (unsigned i = 0; (a = h->ack) != at && a != ~at; ++i) if ((i & 4095u) == 4095u && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(200)) break; return a == at;
}
static const uint32_t* any_peer() { void* p = nullptr; return g_any.h && cudaHostGetDevicePointer(&p, (void*) &g_any.h->peer, 0) == cudaSuccess ? (const uint32_t*) p : nullptr; }   // the width for the helper card's program, on the current device
unsigned rdna_prog2_error() {   // (and once in a while how often not every group was on the card at once)
    int d = 0; unsigned e[6] = {}; static unsigned said = 0; if (!side::on(128) || cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64 || !g_prog2[d].err) return 0; cudaMemcpy(e, g_prog2[d].err, sizeof e, cudaMemcpyDeviceToHost);
    if (e[5] > said * 2 + 100) { said = e[5]; std::fprintf(stderr, "strata side: %u of %u windows ran without fixed crews (not every group was on the card at once)\n", e[5], e[4] + e[5]); }
    if (e[0]) cudaMemset(g_prog2[d].err, 0, 4); return e[0]; }
void rdna_prog2_test() { int d = 0; const unsigned one = 1; if (side::on(128) && cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < 64 && g_prog2[d].err) cudaMemcpy(g_prog2[d].err + 6, &one, 4, cudaMemcpyHostToDevice); }   // the next window loses a group (profile builds)
void rdna_prog2_run(int tab, int T, int s0, int s1, bool commit, const int32_t* step, void* stream) {
    int d = 0; cudaGetDevice(&d); const Prog2Ws& w = g_prog2[d]; side::lp2::Run r{}; r.tab = w.tab + (size_t) tab * kTabL; r.ctl = w.ctl; r.err = w.err; r.step = step; r.s0 = s0; r.s1 = s1; r.commit = commit; r.prof = w.prof; r.seg = w.seg; r.pfw = prog2_pfw(); r.look = (uint32_t) ((size_t) prog2_look() * 256 / (side::lp2::NG * r.pfw));
    static const uint32_t near_ = [] { const char* e = std::getenv("STRATA_PF_NEAR"); return e ? (uint32_t) std::atoi(e) : 0u; }(), mask = [] { const char* e = std::getenv("STRATA_PF_MASK"); return e ? (uint32_t) std::strtoul(e, nullptr, 0) : ~0u; }(); r.near = near_; r.pfm = mask; static const uint32_t crew_ = [] { const char* e = std::getenv("STRATA_CREW"); return e ? (uint32_t) std::atoi(e) : 1u; }(); r.crew = crew_; static const uint32_t deep_ = [] { const char* e = std::getenv("STRATA_PF_DEEP"); return e ? (uint32_t) std::atoi(e) : 0u; }(); r.deep = deep_;   // loads a streaming wave keeps in flight: 1, 2 or 4 (0, 1, 2)
    r.T = T; r.any = any_width(); side::lp2::launch(r, (cudaStream_t) stream);
}
#ifdef LP_PROF
namespace { struct P2Acc { double inc = 0, lag = 0, busy = 0, span = 0; long long n = 0, jobs = 0; }; struct P2Prof { P2Acc a[9][2][32]; double wall[9] = {}, gu[9] = {}, px[9] = {}, py[9] = {}, over[9] = {}; long long win[9] = {}, lay[9] = {}, late_p[9] = {}, late_c[9] = {}; unsigned long long* h = nullptr; unsigned long long last = 0; int skip = 0; } g_p2p; }
void rdna_prog2_prof(int T) {   // after a window: its jobs' times, by phase
    using namespace side::lp2; int d = 0; cudaGetDevice(&d); Prog2Ws& w = g_prog2[d]; if (!w.prof || T < 1 || T > 8) return; const size_t n = (size_t) 40 * NP * PRJ * 2; P2Prof& P = g_p2p; if (++P.skip % 8) { if (P.skip % 8 == 7) { unsigned long long t = 0; cudaMemcpy(&t, w.prof + ((size_t) (39 * NP + P_N0) * PRJ) * 2, 8, cudaMemcpyDeviceToHost); P.last = t; } return; }
    if (!P.h && cudaMallocHost((void**) &P.h, n * 8) != cudaSuccess) { P.h = nullptr; return; } cudaMemcpy(P.h, w.prof, n * 8, cudaMemcpyDeviceToHost); const unsigned long long old = P.last + 1;   // what the window before wrote is older than its last layer + 1 ms
    unsigned long long M = 0, first = 0; { const unsigned long long t = P.h[((size_t) P_N0 * PRJ) * 2]; if (t <= old) return; first = M = t; }
    for (int l = 0; l < 40; ++l) { unsigned long long bell = 0, guend = 0, tx = 0, ty = 0, dnstart = 0;
        for (int p = 0; p < P_COUNT; ++p) { const unsigned long long* q = P.h + ((size_t) (l * NP + p) * PRJ) * 2; unsigned long long fs = ~0ull, le = 0, busy = 0; int nj = 0;
            for (int j = 0; j < PRJ; ++j) { if (p == P_WAIT && j == 1) { if (q[2] >= first) { tx = q[2]; ty = q[3]; } continue; } if (q[j * 2] < first) continue; ++nj; fs = std::min(fs, q[j * 2]); le = std::max(le, q[j * 2 + 1]); busy += q[j * 2 + 1] - q[j * 2]; }
            if (!nj) continue; P2Acc& a = P.a[T][l % 4 == 3][p]; a.inc += le > M ? (double) (le - M) : 0.0; a.lag += (double) (long long) (fs - M); a.busy += (double) busy; a.span += (double) (le - fs); ++a.n; a.jobs += nj;
            if (p == P_BELL) bell = le; if (p == P_GU) guend = le; if (p == P_DN) dnstart = fs; M = std::max(M, le); }
        if (bell && guend && tx && ty) { P.gu[T] += (double) (guend - bell); P.px[T] += (double) (long long) (tx - bell); P.py[T] += (double) (long long) (ty - bell); const unsigned long long t = std::max(tx, ty); if (t > guend) { P.over[T] += (double) (t - guend); (tx > ty ? P.late_p : P.late_c)[T]++; } ++P.lay[T]; } (void) dnstart; }
    P.wall[T] += (double) (M - first); ++P.win[T];
    if (static const char* raw = std::getenv("STRATA_P2_RAW"); raw && P.win[T] >= 6 && P.win[T] < 9) { char nm[300]; std::snprintf(nm, sizeof nm, "%s/p2raw_T%d_%lld.bin", raw, T, P.win[T]); if (FILE* f = std::fopen(nm, "wb")) { std::fwrite(&first, 8, 1, f); std::fwrite(P.h, 8, n, f); std::fclose(f); } }
}
static void p2prof_report() {
    using namespace side::lp2; static const char* nm[] = {"N0", "D0", "U0", "QZ", "REC", "QA", "QP", "QS", "QT", "QR", "AT", "MG", "OUT", "N1", "D1", "U1", "RT", "BELL", "GU", "WAIT", "DN", "CB"}; P2Prof& P = g_p2p;
    for (int T = 1; T <= 8; ++T) if (P.win[T] >= 20) { const double W = (double) P.win[T]; std::fprintf(stderr, "strata p2prof T%d: %lld windows, %.0f us first job to last; a layer: experts here %.1f, the peer answers %.1f and the CPU %.1f us after the bell, %.1f us past our own experts (last: peer %lld, CPU %lld of %lld layers)\n", T, P.win[T], P.wall[T] / W * 0.01, P.gu[T] / P.lay[T] * 0.01, P.px[T] / P.lay[T] * 0.01, P.py[T] / P.lay[T] * 0.01, P.over[T] / P.lay[T] * 0.01, P.late_p[T], P.late_c[T], P.lay[T]);
        for (int k = 0; k < 2; ++k) { std::fprintf(stderr, "strata p2prof T%d %s (us a layer: adds / lag / busy share / jobs):", T, k ? "QSA" : "GDN"); double s = 0; for (int p = 0; p < P_COUNT; ++p) { const P2Acc& a = P.a[T][k][p]; if (!a.n) continue; const double c = (double) a.n, L = W * (k ? 10 : 30); s += a.inc / L * 0.01; std::fprintf(stderr, " %s %.1f/%.1f/%.2f/%.0f", nm[p], a.inc / L * 0.01, a.lag / c * 0.01, a.span > 0 ? a.busy / (a.span * 40) : 0.0, a.jobs / c); } std::fprintf(stderr, " | sum %.1f\n", s); } }
}
#else
void rdna_prog2_prof(int) {}
static void p2prof_report() {}
#endif
// the indexer after a window kept keep[0] tokens from position keep[2]: the window has pooled every block its kept tokens finish, so only the tail (an open block's keys) goes back to them
struct TailArgs { const float* raw; long long stride; const int32_t* keep; const float* snap[16]; float* tail[16]; };
__global__ void tail_commit_kernel(TailArgs a) { const int s = blockIdx.x, l = blockIdx.y, d = threadIdx.x, n = a.keep[0], p0 = a.keep[2], pe = p0 + n, c = (pe & ~3) + s; if (n < 1 || c >= pe) return; a.tail[l][s * 128 + d] = c >= p0 ? (float) (_Float16) a.raw[l * a.stride + (c - p0) * 128 + d] : a.snap[l][s * 128 + d]; }
void rdna_tail_commit(const float* raw, long long stride, const int32_t* keep, const float* const* snap, float* const* tail, int n, void* stream) {
    TailArgs a{}; a.raw = raw; a.stride = stride; a.keep = keep; for (int i = 0; i < n; ++i) { a.snap[i] = snap[i]; a.tail[i] = tail[i]; } tail_commit_kernel<<<dim3(3, n), 128, 0, (cudaStream_t) stream>>>(a); }
void rdna_prog2_keep(const int32_t* keep, void* stream) { int d = 0; cudaGetDevice(&d); side::lp2::log_keep(g_prog2[d].lgp, keep, (cudaStream_t) stream); }
void rdna_prog2_words(long long* o) { int d = 0; cudaGetDevice(&d); int l[2] = {-7, -7}; uint32_t a[3] = {0, 0, 0}; cudaDeviceSynchronize(); if (g_prog2[d].lgp) cudaMemcpy(l, g_prog2[d].lgp, 8, cudaMemcpyDeviceToHost); if (g_any.d) cudaMemcpy(a, g_any.d, 12, cudaMemcpyDeviceToHost); (void) cudaGetLastError(); o[0] = l[0]; o[1] = l[1]; o[2] = a[0]; o[3] = a[1]; o[4] = a[2]; o[5] = g_any.at; }
void rdna_prog2_dump(const char* path) {   // DIAG (gibberish 2026-12-10): what the next window reads, raw: per GDN layer its state, its half copy and its log; the n-gram ring, factors and history
    int d = 0; cudaGetDevice(&d); Prog2Ws& w = g_prog2[d]; if (w.used < 1) return; cudaDeviceSynchronize(); std::FILE* f = std::fopen(path, "wb"); if (!f) return;
    std::vector<char> b; auto put = [&](const char* nm, int l, const void* p, size_t bytes) { if (!p) return; b.resize(bytes); if (cudaMemcpy(b.data(), p, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { (void) cudaGetLastError(); return; } char h[16] = {}; std::snprintf(h, sizeof h, "%s", nm); const long long hb[2] = {l, (long long) bytes}; std::fwrite(h, 16, 1, f); std::fwrite(hb, 8, 2, f); std::fwrite(b.data(), 1, bytes, f); };
    put("lgp", -1, w.lgp, 8);
    for (int l = 0; l < 40; ++l) { const side::lp2::Args& a = w.host[0][(size_t) l]; if (a.qsa || a.lg == nullptr) continue; put("state", l, a.state, (size_t) 32 * 128 * 128 * 4); put("sh", l, a.sh, (size_t) 1 << 20); put("lg", l, a.lg, (size_t) 32 * side::lp2::LC * 256 * 4); put("lgc", l, a.lgc, (size_t) 32 * side::lp2::LC * 4); }
    const side::lp2::Args& p1 = w.host[0][1]; put("pring", -1, p1.pring, (size_t) 32 * 2048 * 4); put("pcg", -1, p1.pcg, (size_t) 32 * 4 * 4); put("phist", -1, p1.phist, (size_t) 8192 * 9 * 4);
    std::fclose(f); }
__global__ void lognan_kernel(const side::lp2::Args* tab, unsigned* out) { const side::lp2::Args& a = tab[blockIdx.y]; if (a.qsa || a.lg == nullptr) return; unsigned n = 0; for (int i = blockIdx.x * 256 + threadIdx.x; i < 32 * side::lp2::LC * 256; i += gridDim.x * 256) { const float v = a.lg[i]; n += !(v == v) || __builtin_isinf(v); } if (n) atomicAdd(out, n); }
std::string rdna_prog2_nanreport() {   // DIAG: per GDN layer: non-finite values in its state, its half copy, its log
    int d = 0; cudaGetDevice(&d); Prog2Ws& w = g_prog2[d]; std::string out; if (w.used < 1) return out; cudaDeviceSynchronize(); std::vector<float> b; std::vector<uint16_t> hb;
    for (int l = 0; l < 40; ++l) { const side::lp2::Args& a = w.host[0][(size_t) l]; if (a.qsa || a.lg == nullptr) continue; long long ns = 0, nh = 0, nl = 0;
        b.resize((size_t) 32 * 128 * 128); if (cudaMemcpy(b.data(), a.state, b.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess) for (float v : b) ns += !std::isfinite(v);
        hb.resize((size_t) 1 << 19); if (cudaMemcpy(hb.data(), a.sh, hb.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess) for (uint16_t v : hb) nh += (v & 0x7c00) == 0x7c00;
        b.resize((size_t) 32 * side::lp2::LC * 256); if (cudaMemcpy(b.data(), a.lg, b.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess) for (float v : b) nl += !std::isfinite(v);
        (void) cudaGetLastError(); if (ns || nh || nl) out += " L" + std::to_string(l) + ":s" + std::to_string(ns) + "/h" + std::to_string(nh) + "/g" + std::to_string(nl); }
    return out; }
__global__ void statenan_kernel(const side::lp2::Args* tab, unsigned* out) { const side::lp2::Args& a = tab[blockIdx.y]; if (a.qsa || a.lg == nullptr) return; unsigned n = 0, m = 0; for (int i = blockIdx.x * 256 + threadIdx.x; i < 32 * 128 * 128; i += gridDim.x * 256) { const float v = a.state[i]; n += !(v == v) || __builtin_isinf(v); } for (int i = blockIdx.x * 256 + threadIdx.x; i < 32 * side::lp2::LC; i += gridDim.x * 256) { const float v = a.lgc[i]; m += !(v == v) || __builtin_isinf(v); } if (n) atomicAdd(out, n); if (m) atomicAdd(out + 1, m); }
void rdna_prog2_statenan(long long* o) {   // DIAG: o[0] non-finite GDN state values, o[1] non-finite summed log gates, o[2..3] the log's count and next position (synchronizes)
    o[0] = o[1] = o[2] = o[3] = -1; int d = 0; cudaGetDevice(&d); Prog2Ws& w = g_prog2[d]; if (w.tab == nullptr || w.used < 1) return; static unsigned* c = nullptr; if (!c && cudaMalloc((void**) &c, 8) != cudaSuccess) { c = nullptr; return; }
    unsigned h[2] = {0, 0}; int l[2] = {0, 0}; cudaMemset(c, 0, 8); statenan_kernel<<<dim3(64, 40), 256>>>(w.tab, c); if (cudaMemcpy(h, c, 8, cudaMemcpyDeviceToHost) != cudaSuccess || cudaMemcpy(l, w.lgp, 8, cudaMemcpyDeviceToHost) != cudaSuccess) { (void) cudaGetLastError(); return; } o[0] = h[0]; o[1] = h[1]; o[2] = l[0]; o[3] = l[1]; }
long long rdna_prog2_lognan() {   // DIAG: non-finite values in the GDN layers' logs, every slot (synchronizes)
    int d = 0; cudaGetDevice(&d); Prog2Ws& w = g_prog2[d]; if (w.tab == nullptr || w.used < 1) return -1; static unsigned* c = nullptr; if (!c && cudaMalloc((void**) &c, 4) != cudaSuccess) { c = nullptr; return -1; }
    unsigned h = 0; cudaMemset(c, 0, 4); lognan_kernel<<<dim3(64, 40), 256>>>(w.tab, c); if (cudaMemcpy(&h, c, 4, cudaMemcpyDeviceToHost) != cudaSuccess) { (void) cudaGetLastError(); return -1; } return h; }
void rdna_prog2_fold(void* stream) { int d = 0; cudaGetDevice(&d); const Prog2Ws& w = g_prog2[d]; if (w.tab != nullptr && w.used > 0) side::lp2::fold_all(w.tab, 40, w.lgp, (cudaStream_t) stream); }
static void prog2_segs(Prog2Ws& w, std::vector<side::lp2::Args>& h) {
    using namespace side::lp2; std::vector<Seg> v; uint32_t at = 0; const uint32_t S = NG * prog2_pfw(); auto add = [&](const void* p, size_t n) { if (p) { v.push_back({(unsigned long long) p, at, (uint32_t) n}); at += (uint32_t) ((n + 4095) / 4096); } };
    if (h[0].pk) { add(h[0].pk, (size_t) 8192 * 8 * BB(LP_FK)); add(h[0].pv, (size_t) 2048 * 8 * BB(LP_FV)); }
    for (int l = 0; l < 40; ++l) { Args& a = h[(size_t) l]; if (!a.hc[0].down) return; a.sg0 = (int) v.size(); uint32_t* q = a.pfs; constexpr size_t M2 = (size_t) 2 << 20, K256 = (size_t) 256 << 10, HB = KF(LP_FH) ? (size_t) 8192 * BB(LP_FH) : M2, R8 = 8 * BB(LP_FO), RP = 8 * BB(LP_FP), R5 = 8 * BB(LP_FQ);
        auto hc = [&](int k, int n, int dn, int up, int next) { q[n] = at / S; add(a.hc[k].down, HB); add(a.hc[k].sd, K256); add(a.hc[k].inj, 65536); q[dn] = at / S; add(a.hc[k].up, HB); add(a.hc[k].su, K256); q[up] = at / S; (void) next; };
        hc(0, P_N0, P_D0, P_U0, 0);
        if (a.qsa) { q[P_QA] = (at + 128) / S; add(a.w8 + 257 * 2048, (size_t) 640 * 2048); if (!a.zh) add(a.q.wq, (size_t) 8192 * RP); else for (int k = 0; k < 16; ++k) add(a.q.wq + (size_t) k * 512 * RP, (size_t) 256 * RP); add(a.q.wk, (size_t) 512 * RP); add(a.q.wv, (size_t) 512 * RP); q[P_QP] = q[P_QS] = q[P_QT] = q[P_QR] = q[P_AT] = q[P_MG] = at / S; }
        else { q[P_QZ] = (at + 128) / S; add(a.wqkv, (size_t) 8192 * R5); if (!a.zh) add(a.wz, (size_t) 4096 * R5); add(a.sh, (size_t) 1 << 20); q[P_REC] = at / S; }
        q[P_OUT] = (at + 170) / S; add(a.wout, (size_t) 2048 * 2 * R8);
        hc(1, P_N1, P_D1, P_U1, 0);
        add(a.w8, (size_t) 512 << 10); q[P_RT] = q[P_BELL] = at / S; add(a.shg, (size_t) 512 * R8); add(a.shu, (size_t) 512 * R8); add(a.shd, (size_t) 2048 * 2 * BB(LP_FD)); q[P_GU] = q[P_WAIT] = q[P_DN] = q[P_CB] = at / S; }
    if (Args& a = h[40]; a.hc[0].down) { uint32_t* q = a.pfs; constexpr size_t HB = KF(LP_FH) ? (size_t) 8192 * BB(LP_FH) : (size_t) 2 << 20; a.sg0 = (int) v.size(); q[P_N0] = at / S; add(a.hc[0].down, HB); add(a.hc[0].inj, 65536); q[P_D0] = at / S; add(a.hc[0].up, HB); q[P_U0] = at / S; }
    add(g_p2tail.p, g_p2tail.n);   // the head's scan follows the last layer
    v.push_back({0, at, 0}); for (int l = 0; l < 41; ++l) h[(size_t) l].pfe = v.size() <= 1024 ? at / S : 0;
    if (!w.segs && v.size() <= 1024) { w.segs = true; cudaMemcpy(w.seg, v.data(), v.size() * sizeof(Seg), cudaMemcpyHostToDevice); std::fprintf(stderr, "strata side: waiting waves read up to %d MB ahead (%.0f MB of fixed weights a window, %zu tensors; STRATA_PF)\n", prog2_look(), at / 256.0, v.size() - 1); }
}
// What keeps the card awake behind a round also reads the next window's first weights (STRATA_PF0=<MB>): the card has nothing else to do until the host has launched that window
__global__ void __launch_bounds__(64) ahead_kernel(const side::lp2::Seg* g, uint32_t n, const volatile uint32_t* go, uint32_t want) {
    const uint32_t W = gridDim.x * 2, w = blockIdx.x * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31; const unsigned long long t0 = wall_clock64();
#pragma nounroll
    for (uint32_t c = w; c < n; c += W) {
#pragma nounroll
        while (c >= g[1].at) ++g;
        const uint32_t m = g->bytes - 4, o = (c - g->at) * 4096 + lane * 128, v = *reinterpret_cast<const volatile uint32_t*>(g->base + (o < m ? o : m)); asm volatile("" :: "v"(v)); }
    if (blockIdx.x == 0 && threadIdx.x == 0) while ((int32_t) (*go - want) < 0 && wall_clock64() - t0 < 300000ull) __builtin_amdgcn_s_sleep(4);
}
bool rdna_prog2_ahead(const uint32_t* go, uint32_t ticket, void* stream) {
    static const int mb = [] { const char* e = std::getenv("STRATA_PF0"); return e ? std::atoi(e) : 0; }(); int d = 0; if (mb <= 0 || cudaGetDevice(&d) != cudaSuccess || !g_prog2[d].segs) return false;
    ahead_kernel<<<40, 64, 0, (cudaStream_t) stream>>>(g_prog2[d].seg, (uint32_t) mb * 256, go, ticket); return true;
}
void rdna_prog2_sync() {
    int d = 0; if (!side::on(128) || cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64) return; Prog2Ws& w = g_prog2[d];
    for (int t = 0; t < w.used; ++t) if (w.dirty[t]) { const unsigned long long was = w.i8;
        for (int l = 0; l < 40; ++l) if (const side::lp2::Args& a = w.host[t][(size_t) l]; a.wrt && a.wsg && !((w.i8 >> l) & 1)) { int8_t* q = const_cast<int8_t*>(a.w8); float* s = const_cast<float*>(a.s8); w.i8 |= 1ull << l; side::lp2::to_i8<<<256, 256>>>(a.wrt, q, s); side::lp2::to_i8<<<1, 256>>>(a.wsg, q + 256 * 2048, s + 256); if (a.qsa) { side::lp2::to_i8<<<128, 256>>>(a.q.wik, q + 257 * 2048, s + 257); side::lp2::to_i8<<<512, 256>>>(a.q.wiq, q + 385 * 2048, s + 385); } }
        if (w.i8 != was) cudaDeviceSynchronize();
        if (prog2_look() > 0) prog2_segs(w, w.host[t]); cudaMemcpy(w.tab + (size_t) t * kTabL, w.host[t].data(), sizeof(side::lp2::Args) * kTabL, cudaMemcpyHostToDevice); w.dirty[t] = false; }
}
// STRATA_PEER_PROG: the helper card's window as one resident program (rdna_peer_prog.cuh)
namespace { struct PeerProgSt { side::pp::Run run; int layers; }; }
void* peer_prog_alloc(const PeerProgLayer* L, int n, bool f16) {
    using namespace side::lp2; namespace pp = side::pp; std::vector<pp::Args> t((size_t) n + 1);
    for (int i = 0; i < n; ++i) { pp::Args& a = t[(size_t) i]; const PeerProgLayer& p = L[i]; a.res = p.res; a.base = (const uint8_t*) p.base; a.slot_off = p.slot_off; a.blob = p.blob; a.up_off = p.up_off; a.down_off = p.down_off;
        a.hx = p.hx; a.hxq = (const side::Q81*) p.hxq; a.hids = p.hids; a.hw = p.hw; a.seq = p.seq; a.ymiss = p.ymiss; a.flag = p.flag; a.herr = p.herr; a.ring = p.ring; a.hot = p.hot; }
    int dp = 0, dm = -1; cudaGetDevice(&dp); char* m = gate_box(dp); bool gate = false;
    for (int i = 0; m && i < 64 && dm < 0; ++i) if (i != dp && g_prog2[i].used > 0) dm = i;
    if (m && dm >= 0 && n == 40 && g_prog2[dm].host[0][0].zh != nullptr) {
        const std::vector<Args>& src = g_prog2[dm].host[0]; constexpr size_t GB = (size_t) 4096 * 1408, RQ = 8 * BB(LP_FP), QB = 4096 * RQ; size_t tot = 0; for (int i = 0; i < n; ++i) tot += (src[(size_t) i].qsa ? QB : GB) + 4096;
        if (!g_gate.wz) {
            std::vector<char> b(tot); size_t o = 0; bool ok = true; cudaSetDevice(dm);
            for (int i = 0; i < n && ok; ++i) { const Args& s = src[(size_t) i]; g_gate.at[i] = o;
                if (!s.qsa) ok = s.wz && cudaMemcpy(b.data() + o, s.wz, GB, cudaMemcpyDeviceToHost) == cudaSuccess;
                else for (int h = 0; h < 16 && ok; ++h) ok = cudaMemcpy(b.data() + o + (size_t) h * 256 * RQ, s.q.wq + ((size_t) h * 512 + 256) * RQ, 256 * RQ, cudaMemcpyDeviceToHost) == cudaSuccess;
                o += (((s.qsa ? QB : GB) + 4095) & ~(size_t) 4095); }
            cudaSetDevice(dp); char* q = nullptr; if (ok && cudaMalloc((void**) &q, tot) == cudaSuccess && cudaMemcpy(q, b.data(), tot, cudaMemcpyHostToDevice) == cudaSuccess) g_gate.wz = q;
        }
        if (!g_gate.wz) { std::fprintf(stderr, "strata peer: STRATA_PEER_GATE: the gate rows (%.0f MB) could not be copied to the helper card\n", (double) tot / 1e6); return nullptr; }
        for (int i = 0; i < n; ++i) { pp::Args& a = t[(size_t) i]; a.wz = (const uint8_t*) g_gate.wz + g_gate.at[i]; a.zq8 = src[(size_t) i].qsa && LP_FP == 8 ? 1 : 0; a.zbytes = (uint32_t) (src[(size_t) i].qsa ? QB : GB); a.zseq = (const uint32_t*) m; a.zflag = (uint32_t*) (m + 64); a.hzx = (const side::Q81*) (m + kGateX); a.hz = (_Float16*) (m + kGateY); }
        gate = true;
    }
    static const int hotn = [] { const char* e = std::getenv("STRATA_PEER_PF"); const int v = e ? std::atoi(e) : 0; return v < 0 ? 0 : v > 32 ? 32 : v; }(); static const uint8_t* maps = nullptr; constexpr size_t MB = 256 * 2048 + 2048;
    if (const char* e = std::getenv("STRATA_PEER_MAP"); e && *e && hotn > 0 && n == 40 && !maps) {   // a file of 39 maps (a ridge fit from layer l-1's expert input to layer l's router logits): this card names the next layer's experts itself
        std::vector<char> b(39 * MB); FILE* f = std::fopen(e, "rb"); const bool ok = f && std::fread(b.data(), 1, b.size(), f) == b.size(); if (f) std::fclose(f); char* p = nullptr;
        if (!ok || cudaMalloc((void**) &p, b.size()) != cudaSuccess || cudaMemcpy(p, b.data(), b.size(), cudaMemcpyHostToDevice) != cudaSuccess) { std::fprintf(stderr, "strata peer: STRATA_PEER_MAP: %s could not be loaded\n", e); return nullptr; }
        maps = (const uint8_t*) p; std::fprintf(stderr, "strata peer: names the next layer's experts itself, %d a layer (STRATA_PEER_MAP, %.0f MB)\n", hotn, (double) b.size() / 1e6); }
    for (int i = 1; i < n && maps; ++i) t[(size_t) i].map = maps + (size_t) (i - 1) * MB;
    const size_t sz[11] = {sizeof(pp::Args) * t.size(), sizeof(Ctl) * ((size_t) n * 8 + 8), 64, 2 * 8 * 64 * 36, 64 * 16 * 36, 65 * 16, 64 * 4, 64, 8 * 256 * 4, 128, 27 * 8 * 4}; size_t tot = 0; for (size_t s : sz) tot += (s + 255) & ~(size_t) 255;
    char* p = nullptr; if (cudaMalloc((void**) &p, tot) != cudaSuccess || cudaMemset(p, 0, tot) != cudaSuccess) return nullptr;
    char* q[11]; for (int i = 0; i < 11; ++i) { q[i] = p; p += (sz[i] + 255) & ~(size_t) 255; }
    if (cudaMemcpy(q[0], t.data(), sz[0], cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    PeerProgSt* st = new PeerProgSt{}; pp::Run& r = st->run; r.tab = (const pp::Args*) q[0]; r.ctl = (Ctl*) q[1]; r.err = (uint32_t*) q[2]; r.xq = (side::Q81*) q[3]; r.hq = (side::Q81*) q[4]; r.rec = (uint4*) q[5]; r.w = (float*) q[6]; r.lead = (int32_t*) q[7]; r.pl = (float*) q[8]; r.hotd = (uint32_t*) q[9]; r.hotn = hotn; r.dbg = (uint32_t*) q[10];
    r.timeout = 100000000ull; r.s0 = gate ? pp::Q_ZB : pp::Q_BELL; r.s1 = n * 8 + r.s0; r.f16 = f16 ? (std::getenv("STRATA_RR") && std::getenv("STRATA_RR")[0] == '2' ? 3 : 1) : 0; r.groups = 28;   /* 3: the other card knows which rows to read, no marks */ st->layers = n;
    std::fprintf(stderr, "strata peer: a window runs as one resident program (STRATA_PEER_PROG; q8_1 activations %d, half-float rows %d, the mixers' gate rows %d)\n", L[0].hxq != nullptr, (int) f16, (int) gate);
    return st;
}
void peer_prog_launch(void* state, int T, void* stream) {   // the kernels take their whole argument from the launch, so nothing is captured
    static const int genv = [] { const char* e = std::getenv("STRATA_PEER_GROUPS"); return e ? std::atoi(e) : 0; }();
    static const std::vector<int> names = [] { std::vector<int> v; if (const char* e = std::getenv("STRATA_PEER_PFT")) for (const char* p = e; *p;) { char* q = nullptr; const long n = std::strtol(p, &q, 10); if (q == p) break; v.push_back((int) std::min(32l, std::max(0l, n))); p = *q == ',' ? q + 1 : q; } return v; }();   // STRATA_PEER_PFT=6,8,10,12: how many experts to name by the window's width (the last one holds for all wider ones)
    const PeerProgSt* st = (const PeerProgSt*) state; side::pp::Run r = st->run; for (int t = 0; t < 8; ++t) r.hn[t >> 2] |= (uint32_t) (!names.empty() && r.hotn > 0 ? names[std::min((size_t) t + 1, names.size()) - 1] : r.hotn) << (8 * (t & 3)); if (T == 0) { static const uint32_t* const any = any_peer(); r.any = any; } const int groups = genv > 0 ? genv : r.groups; r.T = T; r.groups = groups; static uint32_t win = 0; r.tag = ((++win) & 0x3ffffu) * 64u;
#ifdef PP_DBG
    if (win % 1024 == 0) { uint32_t v[216]; cudaDeviceSynchronize(); cudaMemcpy(v, r.dbg, sizeof v, cudaMemcpyDeviceToHost); cudaMemset(r.dbg, 0, sizeof v);
        for (int t = 1; t < 9; ++t) if (const uint32_t* q = v + t * 8; q[5] > 400) std::fprintf(stderr, "peer dbg: width %d, %u layers: %.1f experts asked, %.0f%% named ahead, waits %.0f us, works %.0f us, %.1f MB read ahead; plan out %.1f, activations in %.1f, hidden rows %.1f, rows out %.1f us after the ring; a gate/up job %.1f us (first data %.1f, walk %.1f, %.2f GHz), a down job %.1f\n", t, q[5], (double) q[0] / q[5], 100. * q[1] / std::max(1u, q[0]), q[2] * .01 / q[5], q[3] * .01 / q[5], q[4] / 256. / q[5], q[72] * .01 / q[5], q[73] * .01 / q[5], q[74] * .01 / q[5], q[75] * .01 / q[5], q[145] * .01 / std::max(1u, q[144]), q[146] * .01 / std::max(1u, q[144]), q[147] * .01 / std::max(1u, q[144]), q[148] * .1 / std::max(1u, q[145]), q[149] * .01 / std::max(1u, q[151])); }
#endif
    side::pp::reset(r.ctl, r.err, st->layers, (cudaStream_t) stream); side::pp::launch(r, groups, (cudaStream_t) stream);
}
// STRATA_SIDE & 64: the drafter's round as one resident program (rdna_side_dfprog.cuh)
namespace { struct DfProgState { side::dp::LW lw[side::dp::NL]; side::dp::Ctl ctl[side::dp::P_COUNT]; uint32_t err[16]; side::dp::Seg seg[64]; uint32_t pfs[side::dp::P_COUNT + 4]; };
// STRATA_DQ=1: what the second program keeps on the card, and behind it a layer's copies of the rings (codes, scales, values)
struct DqState { side::dq::LW lw[side::dq::NL]; side::dq::Ctl ctl[side::dq::NPH + 4]; uint32_t err[16]; side::dq::Seg seg[96]; side::dq::Pf pfs[side::dq::NPH + 1]; int32_t ns[16]; alignas(4096) long long mtag[2064]; alignas(4096) float ps[512]; float pc[512], fu[512], xd[512], yd[512], md[1536], cd[2560]; alignas(4096) int8_t c8[8 * side::dq::TN]; alignas(4096) int8_t x8[8 * side::dq::N]; int8_t y8[8 * side::dq::N], m8[8 * side::dq::I]; alignas(4096) int8_t q8[8 * side::dq::N]; alignas(4096) float4 qf[128]; alignas(4096) float2 pm[side::dq::NCH * 128]; alignas(4096) uint32_t po[side::dq::NCH * 128 * 64]; };
struct DfHost { DfProgState* d; DqState* q; side::dq::Run r; };
constexpr size_t kDqK8 = 2 * side::dq::KEYS * 128 + 4096 & ~4095, kDqKf = 2 * side::dq::KEYS * 16 + 4096 & ~4095, kDqV16 = side::dq::KEYS * 512 + 4096 & ~4095;
DqState* dq_alloc(const Df2ProgLayer* w, const void* fc, const float* g_in0, side::dq::Run& r) {
    using namespace side::dq; const size_t own = sizeof(DqState) + 4095 & ~(size_t) 4095, all = own + NL * (kDqK8 + kDqKf + kDqV16); DqState* d = nullptr; if (cudaMalloc((void**) &d, all) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; } char* c = (char*) d + own;
    DqState* h = new DqState{}; for (int l = 0; l < NL; ++l) { const Df2ProgLayer& s = w[l]; LW& t = h->lw[l]; auto u8 = [](const void* p) { return (const uint8_t*) p; };
        t.kp[0] = u8(s.akp); t.kp[1] = u8(s.mkp); t.q = u8(s.q); t.k = u8(s.k); t.v = u8(s.v); t.o = u8(s.o); t.gate = u8(s.gate); t.up = u8(s.up); t.down = u8(s.down); t.base[0] = s.base_a; t.base[1] = s.base_m; t.g_in = l ? w[l - 1].g_next : g_in0; t.g_post = s.g_post; t.g_next = s.g_next; t.gq = s.gq; t.gk = s.gk; t.kring = s.kring; t.vring = s.vring;
        t.k8 = (int8_t*) c; c += kDqK8; t.kf = (float4*) c; c += kDqKf; t.v16 = (uint32_t*) c; c += kDqV16; }
    r = Run{}; r.pfe = segments(h->lw, (const uint8_t*) fc, h->seg, h->pfs); for (int i = 0; i < 16; ++i) h->ns[i] = i;
    const bool ok = cudaMemset(d, 0, all) == cudaSuccess && cudaMemcpy(d, h, offsetof(DqState, mtag), cudaMemcpyHostToDevice) == cudaSuccess && cudaMemset((char*) d + offsetof(DqState, mtag), 0xff, sizeof(h->mtag)) == cudaSuccess; delete h; if (!ok) { cudaFree(d); return nullptr; }
    r.lw = d->lw; r.ctl = d->ctl; r.err = d->err; r.bad = d->err + 4; r.mtag = d->mtag; r.ps = d->ps; r.pc = d->pc; r.fu = d->fu; r.xd = d->xd; r.yd = d->yd; r.md = d->md; r.cd = d->cd; r.c8 = d->c8; r.x8 = d->x8; r.y8 = d->y8; r.m8 = d->m8; r.q8 = d->q8; r.qf = d->qf; r.pm = d->pm; r.po = d->po; r.seg = d->seg; r.pfs = d->pfs; r.nl = NL; r.fc = (const uint8_t*) fc; r.fn = w[NL - 1].xn_next;
    const char* e = std::getenv("STRATA_DQ_LOOK"); const int mb = e ? std::atoi(e) : 48; r.look = (uint32_t) mb * 256u / (NG * PFW); if (mb <= 0) r.seg = nullptr;
    std::fprintf(stderr, "strata side: ... and its second program (STRATA_DQ; %.1f MB of its own, weights read up to %d MB ahead)\n", all / 1048576.0, mb); return d;
} }
bool df2_prog_on() { return side::on(64); }
void* df2_prog_alloc(const Df2ProgLayer* layers, int n_layers, const void* fc, const void* head, size_t head_bytes, const float* g_in0) {
    static_assert(sizeof(Df2ProgLayer) == sizeof(side::dp::LW));
    if (n_layers != side::dp::NL) return nullptr;
    DfProgState* d = nullptr;
    if (cudaMalloc((void**) &d, sizeof(DfProgState)) != cudaSuccess) return nullptr;
    if (cudaMemset(d, 0, sizeof(DfProgState)) != cudaSuccess ||
        cudaMemcpy((char*) d + offsetof(DfProgState, lw), layers, sizeof(side::dp::LW) * side::dp::NL, cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(d); return nullptr; }
    {   // the round's weights in the order its phases read them
        using namespace side::dp; DfProgState* h = new DfProgState{}; int n = 0; uint32_t at = 0, st[P_COUNT + 1]; for (uint32_t& x : st) x = ~0u;
        auto add = [&](int p, const void* w, size_t b) { if (!w || !b) return; if (st[p] == ~0u) st[p] = at; h->seg[n++] = {(unsigned long long) w, at, (uint32_t) b}; at += (uint32_t) ((b + 4095) / 4096); }; auto q4 = [](int r, int c) { return (size_t) r * c / 2 + (size_t) r * c / 16; };
        add(P_FC, fc, q4(N, TAPN)); for (int l = 0; l < NL; ++l) { add(P_KV0 + 2 * l, layers[l].k, q4(NKV * HDM, N)); add(P_KV0 + 2 * l, layers[l].v, q4(NKV * HDM, N)); }
        for (int l = 0; l < NL; ++l) { const Df2ProgLayer& w = layers[l]; const int p = P_L0 + PL * l; add(p, w.akp, q4(DYN, N)); add(p + 2, w.q, q4(N, N)); add(p + 2, w.k, q4(NKV * HDM, N)); add(p + 2, w.v, q4(NKV * HDM, N)); add(p + 6, w.o, q4(N, N)); add(p + 8, w.mkp, q4(DYN, N)); add(p + 10, w.gate, q4(I, N)); add(p + 10, w.up, q4(I, N)); add(p + 12, w.down, q4(N, I)); }
        add(P_COUNT, head, head_bytes); h->seg[n] = {0, at, 0}; if (st[P_COUNT] == ~0u) st[P_COUNT] = at;
        for (int p = P_COUNT - 1; p >= 0; --p) if (st[p] == ~0u) st[p] = st[p + 1]; for (int p = 0; p < P_COUNT; ++p) h->pfs[p] = st[p] / (NG * 2); h->pfs[P_COUNT] = at / (NG * 2);
        cudaMemcpy((char*) d + offsetof(DfProgState, seg), (const char*) h + offsetof(DfProgState, seg), sizeof(DfProgState) - offsetof(DfProgState, seg), cudaMemcpyHostToDevice); delete h;
    }
    std::fprintf(stderr, "strata side: the drafter's round runs as one resident program (STRATA_SIDE & 64)\n");
    DfHost* s = new DfHost{d, nullptr, {}}; static const bool dq = [] { const char* e = std::getenv("STRATA_DQ"); return e && e[0] == '1'; }(); if (dq) s->q = dq_alloc(layers, fc, g_in0, s->r);
    return s;
}
void df2_prog_free(void* state) { if (DfHost* s = (DfHost*) state) { cudaFree(s->d); if (s->q) cudaFree(s->q); delete s; } }
bool df2_prog_two(const void* state) { return state && ((const DfHost*) state)->q; }
void df2_prog_fresh(void* state, const int32_t* pos, int n, void* stream) { if (DfHost* s = (DfHost*) state; s && s->q) side::dq::dq_fresh_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(s->r.mtag, pos, n); }
unsigned df2_prog_error(void* state) { unsigned e = 0; if (DfHost* s = (DfHost*) state) { cudaMemcpy(&e, s->d->err, 4, cudaMemcpyDeviceToHost); if (s->q) { uint32_t q[8] = {}; cudaMemcpy(q, s->q->err, 32, cudaMemcpyDeviceToHost); std::fprintf(stderr, "strata dflash2: the second program stood back in %u rounds%s\n", q[5] + q[4], q[0] ? " and gave up at a gate" : ""); if (!e) e = q[0]; } } return e; }
void df2_prog(const Df2Prog& p, int first, int last, void* stream) {
    DfHost* hs = (DfHost*) p.state; char* d = (char*) hs->d; side::dp::Args a{};
    const bool whole = hs->q && first == 0 && last == kDf2ProgLast && p.ring_slots == side::dq::SLOT && p.window <= 2048;
    a.lw = (const side::dp::LW*) (d + offsetof(DfProgState, lw)); a.ctl = (side::dp::Ctl*) (d + offsetof(DfProgState, ctl)); a.err = (uint32_t*) (d + offsetof(DfProgState, err));
    a.taps = p.taps; a.n = p.n; a.xqc = p.xqc; a.xdc = p.xdc; a.fc = (const uint8_t*) p.fc; a.fcy = p.fcy; a.g_hidden = p.g_hidden; a.kc = p.kc; a.vc = p.vc;
    a.pos_ctx = p.pos_ctx; a.rt_ctx = p.rt_ctx; a.tag = p.tag; a.epoch = p.epoch; a.ring_slots = p.ring_slots;
    a.h = p.h; a.xn = p.xn; a.xqp = p.xqp; a.xdp = p.xdp; a.dyn = p.dyn; a.q = p.q; a.k = p.k; a.v = p.v; a.qn = p.qn; a.kblk = p.kblk; a.o = p.o;
    a.gate = p.gate; a.up = p.up; a.mlp = p.mlp; a.part = p.part; a.rt_blk = p.rt_blk; a.anchor_pos = p.anchor_pos; a.window = p.window; a.g_in0 = p.g_in0;
    a.eps = p.eps; a.first = first; a.last = last; a.np = p.np; a.seg = (const side::dp::Seg*) (d + offsetof(DfProgState, seg)); a.pfs = (const uint32_t*) (d + offsetof(DfProgState, pfs));
    static const uint32_t ahead = [] { const char* e = std::getenv("STRATA_PF_DF"); return e ? (uint32_t) std::atoi(e) * 256u / (side::dp::NG * 2) : 0u; }(); a.ahead = ahead;
    static const int look = [] { const char* e = std::getenv("STRATA_DF2_ATTN_MODE"); return e && e[0] == 'n' ? 8 : 0; }(); a.look = look;
    if (whole) { side::dq::Run r = hs->r; r.taps = p.taps; r.np = p.np ? p.np : hs->q->ns + p.n; r.f8 = p.xqc; r.fd = p.xdc; r.g_hidden = p.g_hidden; r.pos_ctx = p.pos_ctx; r.anchor_pos = p.anchor_pos; r.epoch = p.epoch; r.rt_ctx = p.rt_ctx; r.rt_blk = p.rt_blk; r.tag = (long long*) p.tag; r.h = p.h; r.eps = p.eps; r.window = p.window; r.look_blk = look; r.seen = p.seen;
        side::dq::launch(r, (cudaStream_t) stream); a.only = r.bad; }
    side::dp::reset(a.ctl, first, last, (cudaStream_t) stream);
    side::dp::launch(a, (cudaStream_t) stream);
    if (hs->q && !whole && first == 0) df2_prog_fresh(hs, p.pos_ctx, p.n, stream);
}
bool rdna_side_experts(int64_t n_embd, int64_t n_ff, size_t gu_row, size_t d_row, size_t up_off, size_t down_off, const unsigned long long* grp_ptr,
                       const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                       const void* xq, void* hq, float* out, void* stream) {   // IQ4_XS gate/up, Q4_K down
    if (!side::on(2)) return false;
    const side::ef::ExpLayout L{(int) n_embd, (int) n_ff, gu_row, d_row, up_off, down_off};
    cudaStream_t s = (cudaStream_t) stream;
    if (n_embd != 2048 || n_ff != 512) return false;
    return side::ef::launch_exp_gu<23>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, (int) cap_groups, s) &&
           side::ef::launch_exp_down<12>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (int) cap_groups, s);
}

#else

bool rdna_side_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_side_on() { return false; }
bool rdna_side_on_bit(int) { return false; }
void rdna_prog2_formats(int* f) { f[0] = 13; f[1] = f[2] = f[3] = 8; f[4] = 0; }
bool rdna_prog_ready() { return false; }
void rdna_prog_init() {}
void rdna_prog_reset(void*) {}
unsigned rdna_prog_error() { return 0; }
void rdna_prog_launch(const LayerProg&, int, void*) {}
bool rdna_prog2_on() { return false; }
int rdna_prog2_begin(void*) { return -1; }
void rdna_prog2_layer(int, const LayerProg&, const LayerFfn&, const LayerQsa*) {}
void rdna_prog2_run(int, int, int, int, bool, const int32_t*, void*) {}
unsigned rdna_prog2_error() { return 0; }
void rdna_prog2_test() {}
void rdna_prog2_sync() {}
void rdna_prog2_keep(const int32_t*, void*) {}
void rdna_tail_commit(const float*, long long, const int32_t*, const float* const*, float* const*, int, void*) {}
void rdna_prog2_fold(void*) {}
void rdna_prog2_words(long long* o) { for (int i = 0; i < 6; ++i) o[i] = -1; }
void rdna_prog2_dump(const char*) {}
long long rdna_prog2_lognan() { return -1; }
void rdna_prog2_statenan(long long* o) { o[0] = o[1] = o[2] = o[3] = -1; }
std::string rdna_prog2_nanreport() { return {}; }
bool rdna_prog2_ple_on() { return false; }
void* rdna_prog2_ple(int, float*, const float*, const float*, const float*, const uint16_t*) { return nullptr; }
void rdna_prog2_prof(int) {}
void rdna_gate_words(uint32_t) {}
void rdna_prog2_tail(const void*, size_t) {}
bool any_init() { return false; }
const int32_t* any_width() { return nullptr; }
void any_wait(void*) {}
void any_done(void*) {}
void any_arm(uint32_t) {}
bool any_go(int, bool) { return false; }
bool rdna_prog2_ahead(const uint32_t*, uint32_t, void*) { return false; }
void* peer_prog_alloc(const PeerProgLayer*, int, bool) { return nullptr; }
void peer_prog_launch(void*, int, void*) {}
bool gstamp_on() { return false; }
void gstamp(int, void*) {}
void gstamp_report() {}
void hstamp(int) {}
bool df2_prog_on() { return false; }
void* df2_prog_alloc(const Df2ProgLayer*, int, const void*, const void*, size_t, const float*) { return nullptr; }
bool df2_prog_two(const void*) { return false; }
void df2_prog_fresh(void*, const int32_t*, int, void*) {}
void df2_prog_free(void*) {}
unsigned df2_prog_error(void*) { return 0; }
void df2_prog(const Df2Prog&, int, int, void*) {}
bool rdna_side_experts(int64_t, int64_t, size_t, size_t, size_t, size_t, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int64_t, const void*, void*, float*, void*) { return false; }
bool rdna_q6k_enabled() { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq2(int, const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q80_dpp_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }

#endif

}  // namespace strata::kernels
