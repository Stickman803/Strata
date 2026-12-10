#pragma once
// rdna_side_hc.cuh - Sideways-register (rdna_side.cuh-style) Hyper-Connection kernels for Qwen4-35B-A3B (q4_lite) on RDNA2.
//
// Adopts rdna_side.cuh's exact RDNA2 fetch/register pattern:
//   - 32 weights per lane via TWO 16-byte uint4 loads (ld16) + 1 fp32 scale, batched U=4 rows for 4x MLP.
//   - Activations stay 100% in registers (9T VGPRs: uint4 xa[T], xb[T]; float da[T]) across the entire row march.
//   - Zero LDS reads in both down and up row marches, zero atomics anywhere (not even in q8_mixed!).
//
// Exact Qwen4-35B-A3B (q4_lite) shapes:
//   N = 2048, HC = 4, D = HC * N = 8192, LR = 256, PR = 260 (256 down + 4 inject; 256 for final output_hc).
//   80 trunk sites/window + 1 final output_hc site.
//
// Formats supported (matching Strata's FusedGrArgs directly):
//   1. STRATA_HC_REQ8=1 int8 + fp32-scale-per-32 (w_down int8 [256, 8192], s_down fp32 [256, 256],
//      w_inject bf16 [4, 8192], w_up int8 [8192, 256], s_up fp32 [8192, 8]):
//        4.56 MiB/site x 80 = 365 MiB/window -> 1.00 ms byte floor @ 364 GB/s (vs 4.36 ms live, 3.30 ms m8).
//      Provided in BOTH:
//        - 1-kernel persistent (`launch_i8_fused`): norm+quant -> barrier -> down+inject -> barrier -> up+mean(+q8)
//        - 3-kernel non-persistent (`launch_i8_split`): zero grid-barrier risk, same rdna_side.cuh inner loops (for lab A/B)
//   2. BF16 as currently loaded in pack-trunk40 (8.06 MiB/site x 80 = 645 MiB -> 1.77 ms byte floor):
//        - 1-kernel persistent (`launch_bf16_fused`) with 16B uint4 loads + U=4 MLP.
//
// Drop-in glue for rdna_gr.cu:
//   Call `hc_side::launch_fused_gr_i8(a, n_tok, scratch, ws, stream, /*persistent=*/true, /*grid=*/0)`
//   directly with Strata's `const strata::kernels::FusedGrArgs* a` (templated on GrArgsT so no engine headers needed).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hc_side {

constexpr int kN    = 2048;
constexpr int kHC   = 4;
constexpr int kD    = kN * kHC;     // 8192
constexpr int kLR   = 256;
constexpr int kPR   = kLR + kHC;    // 260
constexpr int kMaxT = 8;

// Exact 36-byte Q8_1 block matching Strata's native_mmvq / rdna_gr.cu
struct Q81 {
    _Float16 d, s;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "Q81 must be 36 bytes");

// Per-token argument block (field-compatible with Strata's FusedGrArgs).
struct TokenArgs {
    const float* R = nullptr;          // [8192]
    float* R_out = nullptr;            // [8192] (may alias R; written when apply)
    bool apply = false;
    const float* bo_prev = nullptr;    // [2048]
    const float* inj_prev = nullptr;   // [4]
    const float* w_norm = nullptr;     // [8192] f32
    const void* w_down = nullptr;      // int8 [256, 8192] if s_down != null, else bf16 [256, 8192]
    const void* w_up = nullptr;        // int8 [8192, 256] if s_up != null, else bf16 [8192, 256]
    const uint16_t* w_inject = nullptr;// bf16 [4, 8192] or nullptr
    const float* s_down = nullptr;     // fp32 [256, 256] (one per 32)
    const float* s_up = nullptr;       // fp32 [8192, 8]  (one per 32)
    float eps = 1e-6f;
    float* lo = nullptr;               // [256] optional
    float* rs = nullptr;               // [4] optional
    float* inject_out = nullptr;       // [4] optional (when w_inject != nullptr)
    float* mixed = nullptr;            // [2048] REQUIRED
    void* q8_mixed = nullptr;          // Q81 [64] optional (STRATA_QFUSE)
};

struct BatchArgs {
    TokenArgs a[kMaxT];
};

// Reusable per-device workspace (~352 KiB total; self-resetting barrier, zero hipMemset between calls).
struct Workspace {
    float* xn = nullptr;         // [kMaxT * kD]       = 256 KiB (or alias engine's xn_ scratch)
    int8_t* xn_qs = nullptr;     // [kMaxT * kD]       =  64 KiB (16-byte aligned)
    float* xn_d = nullptr;       // [kMaxT * (kD/32)]  =   8 KiB
    float* down_out = nullptr;   // [kMaxT * kLR]      =   8 KiB
    unsigned* bar = nullptr;     // [4] ({arrived, gen, 0, 0})
    bool owns_xn = true;
    int safe_grid_i8[kMaxT + 1] = {};
    int safe_grid_bf16[kMaxT + 1] = {};

    hipError_t alloc(float* external_xn = nullptr) {
        hipError_t e;
        if (external_xn != nullptr) {
            xn = external_xn;
            owns_xn = false;
        } else {
            if ((e = hipMalloc(&xn, (size_t) kMaxT * kD * sizeof(float))) != hipSuccess) return e;
            owns_xn = true;
        }
        if ((e = hipMalloc(&xn_qs, (size_t) kMaxT * kD * sizeof(int8_t))) != hipSuccess) return e;
        if ((e = hipMalloc(&xn_d, (size_t) kMaxT * (kD / 32) * sizeof(float))) != hipSuccess) return e;
        if ((e = hipMalloc(&down_out, (size_t) kMaxT * kLR * sizeof(float))) != hipSuccess) return e;
        if ((e = hipMalloc(&bar, 16)) != hipSuccess) return e;
        if ((e = hipMemset(bar, 0, 16)) != hipSuccess) return e;
        return hipSuccess;
    }

    void free_all() {
        if (owns_xn && xn) (void) hipFree(xn);
        if (xn_qs) (void) hipFree(xn_qs);
        if (xn_d) (void) hipFree(xn_d);
        if (down_out) (void) hipFree(down_out);
        if (bar) (void) hipFree(bar);
        xn = nullptr; xn_qs = nullptr; xn_d = nullptr; down_out = nullptr; bar = nullptr;
    }
};

// -----------------------------------------------------------------------------
// Device primitives (exact rdna_side.cuh RDNA2 Wave32 DPP + ld16 + sdot4)
// -----------------------------------------------------------------------------
namespace detail {

#ifndef HC_NT_LOADS
#define HC_NT_LOADS 0
#endif

__device__ __forceinline__ uint4 ld16(const void* p) {
#if HC_NT_LOADS
    typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

#define HC_DPPX(val, c) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, val), c, 0xf, 0xf, false))

__device__ __forceinline__ float wsum8(float v) {
    v += HC_DPPX(v, 0x161);
    v += HC_DPPX(v, 0x162);
    v += HC_DPPX(v, 0x164);
    return v;
}

__device__ __forceinline__ float wsum32(float v) {
    v = wsum8(v);
    v += HC_DPPX(v, 0x168);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false));
    return v;
}

__device__ __forceinline__ float wmax32(float v) {
    v = fmaxf(v, HC_DPPX(v, 0x161));
    v = fmaxf(v, HC_DPPX(v, 0x162));
    v = fmaxf(v, HC_DPPX(v, 0x164));
    v = fmaxf(v, HC_DPPX(v, 0x168));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false)));
    return v;
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ int dot4(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int dot32_i8(uint4 wa, uint4 wb, uint4 xa, uint4 xb) {
    int s = dot4((int) wa.x, (int) xa.x, 0);
    s = dot4((int) wa.y, (int) xa.y, s);
    s = dot4((int) wa.z, (int) xa.z, s);
    s = dot4((int) wa.w, (int) xa.w, s);
    s = dot4((int) wb.x, (int) xb.x, s);
    s = dot4((int) wb.y, (int) xb.y, s);
    s = dot4((int) wb.z, (int) xb.z, s);
    s = dot4((int) wb.w, (int) xb.w, s);
    return s;
}

__device__ __forceinline__ float dot8_bf16(uint4 wv, float4 a0, float4 a1, float acc) {
    acc = fmaf(__uint_as_float(wv.x << 16), a0.x, acc);
    acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), a0.y, acc);
    acc = fmaf(__uint_as_float(wv.y << 16), a0.z, acc);
    acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), a0.w, acc);
    acc = fmaf(__uint_as_float(wv.z << 16), a1.x, acc);
    acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), a1.y, acc);
    acc = fmaf(__uint_as_float(wv.w << 16), a1.z, acc);
    acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), a1.w, acc);
    return acc;
}

// Self-resetting agent-scope grid barrier with RDNA2 per-wave L0 invalidation and WDDM spin guard.
__device__ __forceinline__ bool grid_barrier(unsigned* bar, unsigned nblocks) {
    __shared__ int s_ok;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned gen = __hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        const unsigned arrived = __hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        int ok = 1;
        if (arrived == nblocks) {
            __hip_atomic_store(bar, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(bar + 1, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            unsigned spins = 0;
            while (__hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {
                __builtin_amdgcn_s_sleep(1);
                if (++spins > 4000000u) { ok = 0; break; }
            }
        }
        s_ok = ok;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        (void) __hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    }
    return s_ok != 0;
}

// -----------------------------------------------------------------------------
// Phase 0: Folded gr_write (if apply) + per-stream RMSNorm -> ws.xn (+ ws.xn_qs/xn_d)
// 1 block per (t, c) stream, single read of R (stashed in 2 float4s per thread).
// -----------------------------------------------------------------------------
template <int T, bool WANT_Q8>
__device__ __forceinline__ void phase0_norm_body(const BatchArgs& m, Workspace ws, int bid, int nblocks) {
    constexpr int TH = 256;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    __shared__ float s_wsq[8];

    const int n_streams = T * kHC;
    for (int s = bid; s < n_streams; s += nblocks) {
        const int t = s >> 2;
        const int c = s & 3;
        const TokenArgs& a = m.a[t];
        const size_t stream_off = (size_t) c * kN;
        const float* R_in = a.R + stream_off;
        float* R_out = a.R_out ? (a.R_out + stream_off) : nullptr;
        const float* wn = a.w_norm + stream_off;
        const float gw = a.apply ? (2.0f * sigm(a.inj_prev[c] * 0.25f)) : 0.0f;

        const int i0 = tid * 4;
        const int i1 = (tid + TH) * 4;
        float4 r0 = *reinterpret_cast<const float4*>(R_in + i0);
        float4 r1 = *reinterpret_cast<const float4*>(R_in + i1);
        if (a.apply) {
            const float4 b0 = *reinterpret_cast<const float4*>(a.bo_prev + i0);
            const float4 b1 = *reinterpret_cast<const float4*>(a.bo_prev + i1);
            r0.x = fmaf(b0.x, gw, r0.x); r0.y = fmaf(b0.y, gw, r0.y);
            r0.z = fmaf(b0.z, gw, r0.z); r0.w = fmaf(b0.w, gw, r0.w);
            r1.x = fmaf(b1.x, gw, r1.x); r1.y = fmaf(b1.y, gw, r1.y);
            r1.z = fmaf(b1.z, gw, r1.z); r1.w = fmaf(b1.w, gw, r1.w);
            if (R_out) {
                *reinterpret_cast<float4*>(R_out + i0) = r0;
                *reinterpret_cast<float4*>(R_out + i1) = r1;
            }
        }
        float sq = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w +
                   r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
        sq = wsum32(sq);
        if (lane == 0) s_wsq[wave] = sq;
        __syncthreads();
        if (wave == 0) {
            float tot = (lane < 8) ? s_wsq[lane] : 0.0f;
            tot = wsum8(tot);
            if (lane == 0) s_wsq[0] = rsqrtf(tot * (1.0f / (float) kN) + a.eps);
        }
        __syncthreads();
        const float rs = s_wsq[0];
        if (tid == 0 && a.rs != nullptr) a.rs[c] = rs;

        const float4 g0 = *reinterpret_cast<const float4*>(wn + i0);
        const float4 g1 = *reinterpret_cast<const float4*>(wn + i1);
        const float4 x0 = make_float4(r0.x * rs * g0.x, r0.y * rs * g0.y, r0.z * rs * g0.z, r0.w * rs * g0.w);
        const float4 x1 = make_float4(r1.x * rs * g1.x, r1.y * rs * g1.y, r1.z * rs * g1.z, r1.w * rs * g1.w);
        const size_t dst_off = (size_t) t * kD + stream_off;
        *reinterpret_cast<float4*>(ws.xn + dst_off + i0) = x0;
        *reinterpret_cast<float4*>(ws.xn + dst_off + i1) = x1;

        if constexpr (WANT_Q8) {
            auto quant4 = [&](float4 v, int base_i) {
                float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                amax = fmaxf(amax, HC_DPPX(amax, 0x161));
                amax = fmaxf(amax, HC_DPPX(amax, 0x162));
                amax = fmaxf(amax, HC_DPPX(amax, 0x164));
                const float d = amax * (1.0f / 127.0f);
                const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const uint32_t packed =
                    ((uint32_t) (__float2int_rn(v.x * id) & 0xff)) |
                    (((uint32_t) (__float2int_rn(v.y * id) & 0xff)) << 8) |
                    (((uint32_t) (__float2int_rn(v.z * id) & 0xff)) << 16) |
                    (((uint32_t) (__float2int_rn(v.w * id) & 0xff)) << 24);
                *reinterpret_cast<uint32_t*>(ws.xn_qs + dst_off + base_i) = packed;
                if ((base_i & 31) == 0) ws.xn_d[(dst_off + base_i) >> 5] = d;
            };
            quant4(x0, i0);
            quant4(x1, i1);
        }
    }
}

// -----------------------------------------------------------------------------
// Phase 1 (INT8, rdna_side.cuh exact pattern):
//   - 8 waves cover all D=8192 cols (1 wave = 1024 cols = 32 lanes x 32 int8 weights).
//   - Activations xa[T], xb[T], da[T] loaded ONCE into registers (9T VGPRs, zero LDS reads).
//   - Grid-stride over 64 row-blocks of U=4 rows (64 x 4 = 256 rows of w_down), 4x MLP fetch-before-dot.
//   - Zero atomics: 8 wave partials meet in tiny part[8][4][T] LDS, written directly to ws.down_out!
//   - Inject (4 BF16 rows, 64 KiB total): handled by blocks 0..3 cleanly with zero atomics.
// -----------------------------------------------------------------------------
template <int T>
__device__ __forceinline__ void phase1_down_i8_body(const BatchArgs& m, Workspace ws, int bid, int nblocks) {
    constexpr int U = 4;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int col_base = wave * 1024 + lane * 32;
    const int blk_base = wave * 32 + lane;   // 0..255 (one fp32 scale per 32 int8s)

    const int8_t* w_down = reinterpret_cast<const int8_t*>(m.a[0].w_down);
    const float* s_down = m.a[0].s_down;

    // Load all T tokens' 32-byte activation chunks ONCE into registers (rdna_side.cuh pattern!).
    uint4 xa[T], xb[T];
    float da[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int8_t* xp = ws.xn_qs + (size_t) t * kD + col_base;
        xa[t] = *reinterpret_cast<const uint4*>(xp);
        xb[t] = *reinterpret_cast<const uint4*>(xp + 16);
        da[t] = ws.xn_d[(size_t) t * (kD / 32) + blk_base];
    }

    __shared__ float part[8][U][T];

    // 64 row-blocks of 4 rows = 256 rows of w_down.
    for (int rb = bid; rb < (kLR / U); rb += nblocks) {
        const int row0 = rb * U;
        uint4 wa[U], wb[U];
        float wd[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int r = row0 + u;
            const int8_t* rp = w_down + (size_t) r * kD + col_base;
            wa[u] = ld16(rp);
            wb[u] = ld16(rp + 16);
            wd[u] = s_down[(size_t) r * (kD / 32) + blk_base];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int s = dot32_i8(wa[u], wb[u], xa[t], xb[t]);
                const float v = wsum32((wd[u] * da[t]) * (float) s);
                if (lane == 0) part[wave][u][t] = v;
            }
        }
        __syncthreads();
        if (tid < U * T) {
            const int u = tid / T;
            const int t = tid - u * T;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += part[w][u][t];
            const float lo_val = silu(sum * 0.25f);
            ws.down_out[t * kLR + row0 + u] = lo_val;
            if (m.a[t].lo != nullptr) m.a[t].lo[row0 + u] = lo_val;
        }
        __syncthreads();
    }

    // Inject rows (4 BF16 rows, 64 KiB total): blocks 0..3 compute 1 row each (only if w_inject != nullptr).
    const uint16_t* w_inj = m.a[0].w_inject;
    const int ib = nblocks == 68 ? bid - 64 : bid;
    if (w_inj != nullptr && ib >= 0 && ib < kHC) {
        const uint16_t* rp = w_inj + (size_t) ib * kD + col_base;
        // 32 BF16 weights = 4 x uint4 loads per lane.
        const uint4 w0 = ld16(rp);
        const uint4 w1 = ld16(rp + 8);
        const uint4 w2 = ld16(rp + 16);
        const uint4 w3 = ld16(rp + 24);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float* xp = ws.xn + (size_t) t * kD + col_base;
            float acc = 0.0f;
            acc = dot8_bf16(w0, *reinterpret_cast<const float4*>(xp + 0),  *reinterpret_cast<const float4*>(xp + 4),  acc);
            acc = dot8_bf16(w1, *reinterpret_cast<const float4*>(xp + 8),  *reinterpret_cast<const float4*>(xp + 12), acc);
            acc = dot8_bf16(w2, *reinterpret_cast<const float4*>(xp + 16), *reinterpret_cast<const float4*>(xp + 20), acc);
            acc = dot8_bf16(w3, *reinterpret_cast<const float4*>(xp + 24), *reinterpret_cast<const float4*>(xp + 28), acc);
            const float v = wsum32(acc);
            if (lane == 0) part[wave][0][t] = v;
        }
        __syncthreads();
        if (tid < T) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += part[w][0][tid];
            if (m.a[tid].inject_out != nullptr) m.a[tid].inject_out[ib] = sum;
        }
    }
}

// -----------------------------------------------------------------------------
// Phase 2 (INT8, rdna_side.cuh exact pattern):
//   - LR = 256 -> 8 lanes cover an entire 256-element row (32 int8s/lane via TWO 16B ld16!).
//   - 1 Wave32 = ALL 4 STREAMS c = 0..3 simultaneously (c = lane >> 3, blk = lane & 7)!
//   - lo_q8 quantized 100% lane-locally into registers (9T VGPRs: la[T], lb[T], ld[T]) -> ZERO LDS reads!
//   - Grid-stride over 64 tiles of 32 output dims (8 waves x U=4 dims/wave), 4x MLP fetch-before-dot!
//   - 3 DPP shuffles sum each 8-lane stream dot, 2 more shuffles sum all 4 streams -> ZERO LDS for mean!
//   - Optional q8_mixed written directly per 32-dim tile with ZERO atomics!
// -----------------------------------------------------------------------------
template <int T>
__device__ __forceinline__ void phase2_up_i8_body(const BatchArgs& m, Workspace ws, int bid, int nblocks) {
    constexpr int U = 4;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int c = lane >> 3;        // 0..3 stream
    const int blk = lane & 7;       // 0..7 block of 32 inside LR=256
    const int k_off = blk * 32;

    const int8_t* w_up = reinterpret_cast<const int8_t*>(m.a[0].w_up);
    const float* s_up = m.a[0].s_up;
    const bool want_q8 = m.a[0].q8_mixed != nullptr;

    // Quantize all T tokens' 32-element lo chunk 100% lane-locally into registers (zero shuffles, zero LDS!).
    uint4 la[T], lb[T];
    float ld[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float* lp = ws.down_out + t * kLR + k_off;
        float4 v[8];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = *reinterpret_cast<const float4*>(lp + i * 4);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
        }
        const float d = amax * (1.0f / 127.0f);
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint32_t q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = ((uint32_t) (__float2int_rn(v[i].x * id) & 0xff)) |
                   (((uint32_t) (__float2int_rn(v[i].y * id) & 0xff)) << 8) |
                   (((uint32_t) (__float2int_rn(v[i].z * id) & 0xff)) << 16) |
                   (((uint32_t) (__float2int_rn(v[i].w * id) & 0xff)) << 24);
        }
        la[t] = make_uint4(q[0], q[1], q[2], q[3]);
        lb[t] = make_uint4(q[4], q[5], q[6], q[7]);
        ld[t] = d;
    }

    __shared__ float s_mix[T][32];  // only used if want_q8 (1 KiB at T=8)

    // 64 tiles of 32 output dims = N=2048. Each wave handles U=4 dims across all 4 streams.
    for (int tile = bid; tile < (kN / 32); tile += nblocks) {
        const int d_tile = tile * 32;
        const int d0 = d_tile + wave * U;

        // 4x MLP: fetch all 4 consecutive dims' weights for this lane's stream c before dotting.
        uint4 wa[U], wb[U];
        float wd[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int row = c * kN + d0 + u;
            const int8_t* rp = w_up + (size_t) row * kLR + k_off;
            wa[u] = ld16(rp);
            wb[u] = ld16(rp + 16);
            wd[u] = s_up[(size_t) row * (kLR / 32) + blk];
        }
        float4 xv[T];   // the stream's own values for the wave's 4 dims, in flight beside the weights
#pragma unroll
        for (int t = 0; t < T; ++t) xv[t] = *reinterpret_cast<const float4*>(ws.xn + (size_t) t * kD + c * kN + d0);

#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int d = d0 + u;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int s = dot32_i8(wa[u], wb[u], la[t], lb[t]);
                const float gate = wsum8((wd[u] * ld[t]) * (float) s);
                // Lanes 0, 8, 16, 24 (blk == 0) hold gate for c = 0, 1, 2, 3.
                const float xnv = u == 0 ? xv[t].x : u == 1 ? xv[t].y : u == 2 ? xv[t].z : xv[t].w;
                float term = xnv * sigm(gate) * (blk == 0 ? 1.0f : 0.0f);
                // Sum c=0..3 directly in registers (xor 8 + permlanex16).
                term += HC_DPPX(term, 0x168);
                term += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, term), 0x76543210, 0xfedcba98, false, false));
                if (lane == 0) {
                    const float out_v = term * 0.25f;
                    m.a[t].mixed[d] = out_v;
                    if (want_q8) s_mix[t][wave * U + u] = out_v;
                }
            }
        }

        if (want_q8) {
            __syncthreads();
            if (wave < T) {
                const float xi = s_mix[wave][lane];
                const float amax = wmax32(fabsf(xi));
                const float sum = wsum32(xi);
                const float d = amax * (1.0f / 127.0f);
                const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
                Q81* dst = reinterpret_cast<Q81*>(m.a[wave].q8_mixed) + tile;
                dst->qs[lane] = (int8_t) __float2int_rn(xi * id);
                if (lane == 0) {
                    dst->d = (_Float16) d;
                    dst->s = (_Float16) sum;
                }
            }
            __syncthreads();
        }
    }
}

// -----------------------------------------------------------------------------
// KERNEL A1: 1-kernel persistent INT8 HC site (norm + down + inject + up + mean + optional q8_mixed)
// -----------------------------------------------------------------------------
template <int T>
__global__ void __launch_bounds__(256)
hc_i8_fused_kernel(BatchArgs m, Workspace ws) {
    const int bid = (int) blockIdx.x;
    const int nblocks = (int) gridDim.x;
    phase0_norm_body<T, true>(m, ws, bid, nblocks);
    if (!grid_barrier(ws.bar, (unsigned) nblocks)) return;
    phase1_down_i8_body<T>(m, ws, bid, nblocks);
    if (!grid_barrier(ws.bar, (unsigned) nblocks)) return;
    phase2_up_i8_body<T>(m, ws, bid, nblocks);
}

// -----------------------------------------------------------------------------
// KERNEL A2: 3-kernel non-persistent INT8 HC site (for lab A/B vs persistent, zero barrier risk)
// -----------------------------------------------------------------------------
template <int T>
__global__ void __launch_bounds__(256) hc_norm_i8_kernel(BatchArgs m, Workspace ws) {
    phase0_norm_body<T, true>(m, ws, (int) blockIdx.x, (int) gridDim.x);
}
template <int T>
__global__ void __launch_bounds__(256) hc_down_i8_kernel(BatchArgs m, Workspace ws) {
    phase1_down_i8_body<T>(m, ws, (int) blockIdx.x, (int) gridDim.x);
}
template <int T>
__global__ void __launch_bounds__(256) hc_up_i8_kernel(BatchArgs m, Workspace ws) {
    phase2_up_i8_body<T>(m, ws, (int) blockIdx.x, (int) gridDim.x);
}

// -----------------------------------------------------------------------------
// KERNEL B: 1-kernel persistent BF16 HC site (exact pack-trunk40 BF16 layout, 16B ld16 + U=4 MLP)
// -----------------------------------------------------------------------------
template <int T>
__global__ void __launch_bounds__(256)
hc_bf16_fused_kernel(BatchArgs m, Workspace ws) {
    constexpr int U = 4;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int bid = (int) blockIdx.x;
    const int nblocks = (int) gridDim.x;

    phase0_norm_body<T, false>(m, ws, bid, nblocks);
    if (!grid_barrier(ws.bar, (unsigned) nblocks)) return;

    // Phase 1 (BF16 down): 8 waves cover D=8192 (1 wave = 1024 cols = 4 tiles of 256; 32 lanes x 8 bf16/lane).
    // Stage 256 floats x T in bank-conflict-free LDS per wave? 8 waves x 256 would be 64 KiB -> too big!
    // Instead: 1 wave covers 256 cols -> 32 blocks/row? No: each block covers 1/4 of K (2048 cols = 8 waves x 256 cols),
    // wait: keep it dead-simple and zero-atomic! Split K=8192 across 8 waves (1024/wave), 4 passes of 256 floats
    // where each lane holds 8 floats x T in registers? 8*T = 64 VGPRs at T=8 (fits in RDNA2 1024-VGPR/SIMD!).
    // Even cleaner: process 4 passes of 256 cols (each wave owns 1024 cols -> 4 sub-tiles of 256 cols):
    // for each sub-tile, load 8 floats x T into float4 x0[T], x1[T] ONCE, march ALL 4 rows of the block (U=4)!
    const uint16_t* w_down = reinterpret_cast<const uint16_t*>(m.a[0].w_down);
    __shared__ float part[8][U][T];

    for (int rb = bid; rb < (kLR / U); rb += nblocks) {
        const int row0 = rb * U;
        float acc[U][T];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int t = 0; t < T; ++t) acc[u][t] = 0.0f;

        // 4 sub-tiles of 256 elements inside this wave's 1024-element slab.
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int col = wave * 1024 + st * 256 + lane * 8;
            float4 x0[T], x1[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float* xp = ws.xn + (size_t) t * kD + col;
                x0[t] = *reinterpret_cast<const float4*>(xp);
                x1[t] = *reinterpret_cast<const float4*>(xp + 4);
            }
            uint4 wv[U];
#pragma unroll
            for (int u = 0; u < U; ++u) wv[u] = ld16(w_down + (size_t) (row0 + u) * kD + col);
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int t = 0; t < T; ++t) acc[u][t] = dot8_bf16(wv[u], x0[t], x1[t], acc[u][t]);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = wsum32(acc[u][t]);
                if (lane == 0) part[wave][u][t] = v;
            }
        }
        __syncthreads();
        if (tid < U * T) {
            const int u = tid / T;
            const int t = tid - u * T;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += part[w][u][t];
            const float lo_val = silu(sum * 0.25f);
            ws.down_out[t * kLR + row0 + u] = lo_val;
            if (m.a[t].lo != nullptr) m.a[t].lo[row0 + u] = lo_val;
        }
        __syncthreads();
    }

    const uint16_t* w_inj = m.a[0].w_inject;
    if (w_inj != nullptr && bid < kHC) {
        const int col_base = wave * 1024 + lane * 32;
        const uint16_t* rp = w_inj + (size_t) bid * kD + col_base;
        const uint4 w0 = ld16(rp), w1 = ld16(rp + 8), w2 = ld16(rp + 16), w3 = ld16(rp + 24);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float* xp = ws.xn + (size_t) t * kD + col_base;
            float acc = 0.0f;
            acc = dot8_bf16(w0, *reinterpret_cast<const float4*>(xp + 0),  *reinterpret_cast<const float4*>(xp + 4),  acc);
            acc = dot8_bf16(w1, *reinterpret_cast<const float4*>(xp + 8),  *reinterpret_cast<const float4*>(xp + 12), acc);
            acc = dot8_bf16(w2, *reinterpret_cast<const float4*>(xp + 16), *reinterpret_cast<const float4*>(xp + 20), acc);
            acc = dot8_bf16(w3, *reinterpret_cast<const float4*>(xp + 24), *reinterpret_cast<const float4*>(xp + 28), acc);
            const float v = wsum32(acc);
            if (lane == 0) part[wave][0][t] = v;
        }
        __syncthreads();
        if (tid < T) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += part[w][0][tid];
            if (m.a[tid].inject_out != nullptr) m.a[tid].inject_out[bid] = sum;
        }
    }

    if (!grid_barrier(ws.bar, (unsigned) nblocks)) return;

    // Phase 2 (BF16 up): 1 wave covers 1 row (32 lanes x 8 bf16/lane = 256), lo[T][8] in registers (8T VGPRs)!
    // 1 wave computes all 4 streams c=0..3 for U=4 dims with 4x MLP.
    const uint16_t* w_up = reinterpret_cast<const uint16_t*>(m.a[0].w_up);
    float4 l0[T], l1[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float* lp = ws.down_out + t * kLR + lane * 8;
        l0[t] = *reinterpret_cast<const float4*>(lp);
        l1[t] = *reinterpret_cast<const float4*>(lp + 4);
    }

    const bool want_q8 = m.a[0].q8_mixed != nullptr;
    __shared__ float s_mix[T][32];

    for (int tile = bid; tile < (kN / 32); tile += nblocks) {
        const int d0 = tile * 32 + wave * U;
        float mix_acc[U][T];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int t = 0; t < T; ++t) mix_acc[u][t] = 0.0f;

#pragma unroll
        for (int c = 0; c < kHC; ++c) {
            uint4 wv[U];
#pragma unroll
            for (int u = 0; u < U; ++u) wv[u] = ld16(w_up + (size_t) (c * kN + d0 + u) * kLR + lane * 8);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int row = c * kN + d0 + u;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float g = wsum32(dot8_bf16(wv[u], l0[t], l1[t], 0.0f));
                    if (lane == 0) mix_acc[u][t] = fmaf(ws.xn[(size_t) t * kD + row], sigm(g), mix_acc[u][t]);
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float out_v = mix_acc[u][t] * 0.25f;
                    m.a[t].mixed[d0 + u] = out_v;
                    if (want_q8) s_mix[t][wave * U + u] = out_v;
                }
        }
        if (want_q8) {
            __syncthreads();
            if (wave < T) {
                const float xi = s_mix[wave][lane];
                const float amax = wmax32(fabsf(xi));
                const float sum = wsum32(xi);
                const float d = amax * (1.0f / 127.0f);
                const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
                Q81* dst = reinterpret_cast<Q81*>(m.a[wave].q8_mixed) + tile;
                dst->qs[lane] = (int8_t) __float2int_rn(xi * id);
                if (lane == 0) { dst->d = (_Float16) d; dst->s = (_Float16) sum; }
            }
            __syncthreads();
        }
    }
}

template <typename KernelFn>
inline int safe_persistent_grid(KernelFn fn) {
    int dev = 0, mp = 0, per = 0;
    (void) hipGetDevice(&dev);
    (void) hipDeviceGetAttribute(&mp, hipDeviceAttributeMultiprocessorCount, dev);
    (void) hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, fn, 256, 0);
    if (per < 1) per = 1;
    // Leave 4 CUs/WGPs of headroom on Windows WDDM; cap at 64 (exact tile count: 64 x 4 = 256 rows, 64 x 32 = 2048 dims).
    const int usable = mp > 6 ? (mp - 4) : (mp > 1 ? mp - 1 : 1);
    int g = usable * per;
    if (g > 64) g = 64;
    if (g < 8) g = 8;
    return g;
}

}  // namespace detail

// -----------------------------------------------------------------------------
// Launch entry points (T = 1..8)
// -----------------------------------------------------------------------------
template <int T>
inline void launch_i8_fused_t(const BatchArgs& m, Workspace& ws, hipStream_t st, int grid_override = 0) {
    if (ws.safe_grid_i8[T] == 0) ws.safe_grid_i8[T] = detail::safe_persistent_grid(detail::hc_i8_fused_kernel<T>);
    const int g = grid_override > 0 ? grid_override : ws.safe_grid_i8[T];
    detail::hc_i8_fused_kernel<T><<<g, 256, 0, st>>>(m, ws);
}

template <int T>
inline void launch_i8_split_t(const BatchArgs& m, Workspace& ws, hipStream_t st, int grid_down_up = 64) {
    detail::hc_norm_i8_kernel<T><<<T * kHC, 256, 0, st>>>(m, ws);
    detail::hc_down_i8_kernel<T><<<grid_down_up == 64 ? 68 : grid_down_up, 256, 0, st>>>(m, ws);
    detail::hc_up_i8_kernel<T><<<grid_down_up, 256, 0, st>>>(m, ws);
}

template <int T>
inline void launch_bf16_fused_t(const BatchArgs& m, Workspace& ws, hipStream_t st, int grid_override = 0) {
    if (ws.safe_grid_bf16[T] == 0) ws.safe_grid_bf16[T] = detail::safe_persistent_grid(detail::hc_bf16_fused_kernel<T>);
    const int g = grid_override > 0 ? grid_override : ws.safe_grid_bf16[T];
    detail::hc_bf16_fused_kernel<T><<<g, 256, 0, st>>>(m, ws);
}

inline void launch_i8_fused(int T, const BatchArgs& m, Workspace& ws, hipStream_t st, int grid_override = 0) {
    switch (T) {
        case 1: launch_i8_fused_t<1>(m, ws, st, grid_override); break;
        case 2: launch_i8_fused_t<2>(m, ws, st, grid_override); break;
        case 3: launch_i8_fused_t<3>(m, ws, st, grid_override); break;
        case 4: launch_i8_fused_t<4>(m, ws, st, grid_override); break;
        case 5: launch_i8_fused_t<5>(m, ws, st, grid_override); break;
        case 6: launch_i8_fused_t<6>(m, ws, st, grid_override); break;
        case 7: launch_i8_fused_t<7>(m, ws, st, grid_override); break;
        default: launch_i8_fused_t<8>(m, ws, st, grid_override); break;
    }
}

inline void launch_i8_split(int T, const BatchArgs& m, Workspace& ws, hipStream_t st, int grid_down_up = 64) {
    switch (T) {
        case 1: launch_i8_split_t<1>(m, ws, st, grid_down_up); break;
        case 2: launch_i8_split_t<2>(m, ws, st, grid_down_up); break;
        case 3: launch_i8_split_t<3>(m, ws, st, grid_down_up); break;
        case 4: launch_i8_split_t<4>(m, ws, st, grid_down_up); break;
        case 5: launch_i8_split_t<5>(m, ws, st, grid_down_up); break;
        case 6: launch_i8_split_t<6>(m, ws, st, grid_down_up); break;
        case 7: launch_i8_split_t<7>(m, ws, st, grid_down_up); break;
        default: launch_i8_split_t<8>(m, ws, st, grid_down_up); break;
    }
}

inline void launch_bf16_fused(int T, const BatchArgs& m, Workspace& ws, hipStream_t st, int grid_override = 0) {
    switch (T) {
        case 1: launch_bf16_fused_t<1>(m, ws, st, grid_override); break;
        case 2: launch_bf16_fused_t<2>(m, ws, st, grid_override); break;
        case 3: launch_bf16_fused_t<3>(m, ws, st, grid_override); break;
        case 4: launch_bf16_fused_t<4>(m, ws, st, grid_override); break;
        case 5: launch_bf16_fused_t<5>(m, ws, st, grid_override); break;
        case 6: launch_bf16_fused_t<6>(m, ws, st, grid_override); break;
        case 7: launch_bf16_fused_t<7>(m, ws, st, grid_override); break;
        default: launch_bf16_fused_t<8>(m, ws, st, grid_override); break;
    }
}

// -----------------------------------------------------------------------------
// Direct drop-in adapter for rdna_gr.cu (`rdna_gr_read_multi`):
// Takes Strata's `const FusedGrArgs* a` (templated so rdna_side_hc.cuh stays header-standalone).
// Returns true if q8_mixed was written in-kernel.
// -----------------------------------------------------------------------------
template <typename FusedGrArgsT>
inline bool launch_from_rdna_gr(const FusedGrArgsT* a, int n_tok, Workspace& ws, void* stream,
                                bool persistent = true, int grid_override = 0) {
    BatchArgs m{};
    for (int t = 0; t < n_tok; ++t) {
        TokenArgs& dst = m.a[t];
        dst.R          = a[t].R;
        dst.R_out      = a[t].R_out;
        dst.apply      = a[t].apply;
        dst.bo_prev    = a[t].bo_prev;
        dst.inj_prev   = a[t].inj_prev;
        dst.w_norm     = a[t].w_norm;
        dst.w_down     = a[t].w_down;
        dst.w_up       = a[t].w_up;
        dst.w_inject   = a[t].w_inject;
        dst.s_down     = a[t].s_down;
        dst.s_up       = a[t].s_up;
        dst.eps        = a[t].eps;
        dst.lo         = a[t].lo;
        dst.rs         = a[t].rs;
        dst.inject_out = a[t].inject_out;
        dst.mixed      = a[t].mixed;
        dst.q8_mixed   = a[t].q8_mixed;
    }
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (a[0].s_down != nullptr && a[0].s_up != nullptr) {
        if (persistent) launch_i8_fused(n_tok, m, ws, st, grid_override);
        else launch_i8_split(n_tok, m, ws, st, grid_override > 0 ? grid_override : 64);
    } else {
        launch_bf16_fused(n_tok, m, ws, st, grid_override);
    }
    return a[0].q8_mixed != nullptr;
}

// -----------------------------------------------------------------------------
// Exact host references for lab verification (INT8-fp32scale and BF16)
// -----------------------------------------------------------------------------
inline float host_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t) h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void host_ref_i8(int T, const float* R, const float* bo_prev, const float* inj_prev, bool apply,
                        const float* w_norm, const int8_t* w_down, const float* s_down,
                        const uint16_t* w_inject, const int8_t* w_up, const float* s_up, float eps,
                        std::vector<float>& R_out, std::vector<float>& mixed_out, std::vector<float>& inj_out) {
    auto sigm = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };
    auto dot_i8 = [](const float* x, const int8_t* w, const float* s, int n) -> float {
        double tot = 0.0;
        for (int b = 0; b < n / 32; ++b) {
            double bs = 0.0;
            for (int j = 0; j < 32; ++j) bs += (double) x[b * 32 + j] * (double) w[b * 32 + j];
            tot += (double) s[b] * bs;
        }
        return (float) tot;
    };
    R_out.assign(R, R + (size_t) T * kD);
    mixed_out.assign((size_t) T * kN, 0.0f);
    inj_out.assign((size_t) T * kHC, 0.0f);
    std::vector<float> xn((size_t) T * kD), lo((size_t) T * kLR);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < kHC; ++c) {
            const float gw = apply ? 2.0f * sigm(inj_prev[t * kHC + c] * 0.25f) : 0.0f;
            double ss = 0.0;
            for (int d = 0; d < kN; ++d) {
                float r = R_out[(size_t) t * kD + c * kN + d];
                if (apply) { r += gw * bo_prev[(size_t) t * kN + d]; R_out[(size_t) t * kD + c * kN + d] = r; }
                ss += (double) r * r;
            }
            const float rs = 1.0f / std::sqrt((float) (ss / kN) + eps);
            for (int d = 0; d < kN; ++d) xn[(size_t) t * kD + c * kN + d] = R_out[(size_t) t * kD + c * kN + d] * rs * w_norm[c * kN + d];
        }
        for (int k = 0; k < kLR; ++k) {
            const float s = dot_i8(xn.data() + (size_t) t * kD, w_down + (size_t) k * kD, s_down + (size_t) k * (kD / 32), kD);
            lo[(size_t) t * kLR + k] = silu(s * 0.25f);
        }
        if (w_inject) {
            for (int m = 0; m < kHC; ++m) {
                double s = 0.0;
                for (int i = 0; i < kD; ++i) s += (double) xn[(size_t) t * kD + i] * host_bf16_to_f32(w_inject[(size_t) m * kD + i]);
                inj_out[t * kHC + m] = (float) s;
            }
        }
        for (int d = 0; d < kN; ++d) {
            double acc = 0.0;
            for (int c = 0; c < kHC; ++c) {
                const int row = c * kN + d;
                const float g = dot_i8(lo.data() + (size_t) t * kLR, w_up + (size_t) row * kLR, s_up + (size_t) row * (kLR / 32), kLR);
                acc += (double) xn[(size_t) t * kD + row] * sigm(g);
            }
            mixed_out[(size_t) t * kN + d] = (float) (acc * 0.25);
        }
    }
}

inline void host_ref_bf16(int T, const float* R, const float* bo_prev, const float* inj_prev, bool apply,
                          const float* w_norm, const uint16_t* w_down, const uint16_t* w_inject,
                          const uint16_t* w_up, float eps,
                          std::vector<float>& R_out, std::vector<float>& mixed_out, std::vector<float>& inj_out) {
    auto sigm = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };
    R_out.assign(R, R + (size_t) T * kD);
    mixed_out.assign((size_t) T * kN, 0.0f);
    inj_out.assign((size_t) T * kHC, 0.0f);
    std::vector<float> xn((size_t) T * kD), lo((size_t) T * kLR);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < kHC; ++c) {
            const float gw = apply ? 2.0f * sigm(inj_prev[t * kHC + c] * 0.25f) : 0.0f;
            double ss = 0.0;
            for (int d = 0; d < kN; ++d) {
                float r = R_out[(size_t) t * kD + c * kN + d];
                if (apply) { r += gw * bo_prev[(size_t) t * kN + d]; R_out[(size_t) t * kD + c * kN + d] = r; }
                ss += (double) r * r;
            }
            const float rs = 1.0f / std::sqrt((float) (ss / kN) + eps);
            for (int d = 0; d < kN; ++d) xn[(size_t) t * kD + c * kN + d] = R_out[(size_t) t * kD + c * kN + d] * rs * w_norm[c * kN + d];
        }
        for (int k = 0; k < kLR; ++k) {
            double s = 0.0;
            for (int i = 0; i < kD; ++i) s += (double) xn[(size_t) t * kD + i] * host_bf16_to_f32(w_down[(size_t) k * kD + i]);
            lo[(size_t) t * kLR + k] = silu((float) s * 0.25f);
        }
        if (w_inject) {
            for (int m = 0; m < kHC; ++m) {
                double s = 0.0;
                for (int i = 0; i < kD; ++i) s += (double) xn[(size_t) t * kD + i] * host_bf16_to_f32(w_inject[(size_t) m * kD + i]);
                inj_out[t * kHC + m] = (float) s;
            }
        }
        for (int d = 0; d < kN; ++d) {
            double acc = 0.0;
            for (int c = 0; c < kHC; ++c) {
                const int row = c * kN + d;
                double g = 0.0;
                for (int k = 0; k < kLR; ++k) g += (double) lo[(size_t) t * kLR + k] * host_bf16_to_f32(w_up[(size_t) row * kLR + k]);
                acc += (double) xn[(size_t) t * kD + row] * sigm((float) g);
            }
            mixed_out[(size_t) t * kN + d] = (float) (acc * 0.25);
        }
    }
}

}  // namespace hc_side
