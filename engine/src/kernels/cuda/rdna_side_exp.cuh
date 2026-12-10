// rdna_side_exp.cuh - routed-expert kernels for gfx1031/gfx1032, built on rdna_side.cuh's fetch / decode / registers idea.
//
// One launch covers a layer's whole hit list (blockIdx.y = group, as the engine's grouped kernels), with the same
// arguments as native_gu_fused_kernel / native_down_lds_kernel in iq_kernels.cu, so they drop into native_expert_grouped:
//
//   exp_gu<FMT>    gate + up + SwiGLU + q8_1 in one pass.  A block takes 64 h rows of one expert: its 8 waves are
//                  {2 row groups of 32} x {gate, up} x {2 slabs of 1024 input columns}.  Each lane holds 32 activations
//                  per entry in registers, loaded once, then marches down 32 rows with one 16-byte weight load (32
//                  weights) and one 8-byte header load a row.  The 8 partial sums meet in LDS; then one wave per
//                  (entry, 32 h values) does SwiGLU and writes a finished q8_1 block.  512 x 2048 gate/up = 8 blocks.
//   exp_down<FMT>  the down projection (n_ff = 512 = 2 superblocks a row).  A wave carries TWO rows side by side, 16 lanes
//                  each, so a row's whole dot is one 16-lane reduction: no LDS, no barrier.  h (q8_1) sits in registers.
//                  2048 rows = 8 blocks at R = 16.
//
// Up to NT = 4 entries (tokens hitting the same expert) ride one march; more run in chunks of 4.
// Requires n_embd == 2048 for exp_gu (2 slabs), n_ff % 64 == 0, and n_ff == 512 for exp_down; the launchers return
// false otherwise so the caller keeps its old path.  Layouts are the GGUF's (IQ4_XS 136 B, Q4_K 144 B, ...), no repack.
// Sums are grouped differently from the engine's kernels: equal to float rounding, not bit for bit, and a rounding
// tie in the q8_1 step can move one code by 1.
#pragma once

#include "rdna_side.cuh"

#include <cmath>
#include <cstring>
#include <vector>

namespace strata::kernels::side::ef {

struct ExpLayout {            // the fields of the engine's NativeExpertLayout these kernels read
    int n_embd, n_ff;
    size_t gu_row, d_row;     // bytes a row
    size_t up_off, down_off;  // byte offsets inside the expert's blob (gate rows start at 0)
};

__device__ __forceinline__ float wmax32(float v) {
    v = fmaxf(v, STRATA_SIDE_DPP(v, 0x161)); v = fmaxf(v, STRATA_SIDE_DPP(v, 0x162)); v = fmaxf(v, STRATA_SIDE_DPP(v, 0x164)); v = fmaxf(v, STRATA_SIDE_DPP(v, 0x168));
    return fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false)));
}
__device__ __forceinline__ float wsum16(float v) {   // sum of the lane's half of the wave (lanes 0-15 or 16-31)
    v += STRATA_SIDE_DPP(v, 0x161); v += STRATA_SIDE_DPP(v, 0x162); v += STRATA_SIDE_DPP(v, 0x164); v += STRATA_SIDE_DPP(v, 0x168);
    return v;
}

// a lane's activations for NTC columns: the 32 that meet its 32 weights, their scales, and (K-quants) the min term
template <int NTC> struct XR { uint4 xa[NTC], xb[NTC]; float da[NTC], db[NTC], ms[NTC]; };

template <int FMT, int NTC, class XF>   // xf(c) = the 8 q8_1 blocks of column c that face this lane's superblock
__device__ __forceinline__ void load_x(XR<NTC>& X, int sub, XF&& xf) {
    constexpr bool KQ = FMT == 13 || FMT == 12;
    int ba, la, bb, lb;
    where<FMT>(sub, ba, la, bb, lb);
#pragma unroll
    for (int c = 0; c < NTC; ++c) {
        const Q81* xc = xf(c);
        X.xa[c] = *reinterpret_cast<const uint4*>(xc[ba].qs + 16 * la);
        X.xb[c] = *reinterpret_cast<const uint4*>(xc[bb].qs + 16 * lb);
        X.da[c] = (float) xc[ba].d;
        X.db[c] = (float) xc[bb].d;
        X.ms[c] = 0.f;
        if constexpr (KQ) {   // sum of block 2g + l (both halves) times its scale: this lane carries that block's min term
            const Q81& q = xc[ba + (sub & 1)];
            const uint4 u = *reinterpret_cast<const uint4*>(q.qs), v = *reinterpret_cast<const uint4*>(q.qs + 16);
            const int one = 0x01010101;
            int s = dot4(one, u.x, 0); s = dot4(one, u.y, s); s = dot4(one, u.z, s); s = dot4(one, u.w, s);
            s = dot4(one, v.x, s); s = dot4(one, v.y, s); s = dot4(one, v.z, s); s = dot4(one, v.w, s);
            X.ms[c] = (float) s * (float) q.d;
        }
    }
}

template <int FMT, int NTC>   // one lane's share of (row . column c), before the lane reduction
__device__ __forceinline__ void dot_row(const Dec& d, const XR<NTC>& X, float (&t)[NTC]) {
    constexpr bool KQ = FMT == 13 || FMT == 12;
    constexpr bool ONE = FMT == 23 || FMT == 8;
#pragma unroll
    for (int c = 0; c < NTC; ++c) {
        int sa = dot4(d.wa[0], X.xa[c].x, 0); sa = dot4(d.wa[1], X.xa[c].y, sa); sa = dot4(d.wa[2], X.xa[c].z, sa); sa = dot4(d.wa[3], X.xa[c].w, sa);
        int s2 = dot4(d.wb[0], X.xb[c].x, ONE ? sa : 0); s2 = dot4(d.wb[1], X.xb[c].y, s2); s2 = dot4(d.wb[2], X.xb[c].z, s2); s2 = dot4(d.wb[3], X.xb[c].w, s2);
        float v;
        if constexpr (ONE) v = (float) s2 * (d.fa * X.da[c]);
        else v = fmaf((float) s2, d.fb * X.db[c], (float) sa * (d.fa * X.da[c]));
        if constexpr (KQ) v = fmaf(-d.ga, X.ms[c], v);
        t[c] = v;
    }
}

// ---------------------------------------------------------------------------------------------- gate + up + SwiGLU
template <int FMT, int NTC, int R, int U, int NT, class XF>
__device__ __forceinline__ void gu_march(const uint8_t* p, size_t rb, int sub, int lane, XF&& xf, float (*part)[NT]) {
    XR<NTC> X;
    load_x<FMT, NTC>(X, sub, xf);
    for (int r = 0; r < R; r += U) {
        Raw raw[U];
#pragma unroll
        for (int u = 0; u < U; ++u) raw[u] = fetch<FMT>(p + (size_t) u * rb, sub);
        p += (size_t) U * rb;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const Dec d = decode<FMT>(raw[u], sub);
            float t[NTC];
            dot_row<FMT, NTC>(d, X, t);
#pragma unroll
            for (int c = 0; c < NTC; ++c) t[c] = wsum32(t[c]);
            if (lane == 0) {
#pragma unroll
                for (int c = 0; c < NTC; ++c) part[r + u][c] = t[c];
            }
        }
    }
}

template <int FMT, int U = 4>
__global__ void __launch_bounds__(256) exp_gu(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                              const Q81* __restrict__ xq, ExpLayout L, Q81* __restrict__ hq) {
    constexpr int R = 32, NT = 4;
    __shared__ float part[8][R][NT];   // [row group x {gate, up} x slab][row][entry]
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int rg = wave >> 2, mat = (wave >> 1) & 1, slab = wave & 1;
    const int sub = lane & 7, sb = slab * 4 + (lane >> 3);
    const int xbt = L.n_embd / 32, hb = L.n_ff / 32;
    const int r0 = blockIdx.x * 2 * R;   // this block's h rows [r0, r0 + 64)
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint8_t* p0 = blob + (mat ? L.up_off : 0) + (size_t) (r0 + rg * R) * L.gu_row + (size_t) sb * Fm<FMT>::B;
    for (int c0 = e0; c0 < e1; c0 += NT) {
        const int cn = e1 - c0 < NT ? e1 - c0 : NT;
        auto xf = [&](int c) -> const Q81* { return xq + (size_t) ent_tok[c0 + c] * xbt + sb * 8; };
        switch (cn) {
            case 1: gu_march<FMT, 1, R, U, NT>(p0, L.gu_row, sub, lane, xf, part[wave]); break;
            case 2: gu_march<FMT, 2, R, U, NT>(p0, L.gu_row, sub, lane, xf, part[wave]); break;
            case 3: gu_march<FMT, 3, R, U, NT>(p0, L.gu_row, sub, lane, xf, part[wave]); break;
            default: gu_march<FMT, 4, R, U, NT>(p0, L.gu_row, sub, lane, xf, part[wave]); break;
        }
        __syncthreads();
        const int j = wave >> 1, q = wave & 1;   // now: one wave per (entry j, row group q), a lane per h value
        if (j < cn) {
            const float gg = part[q * 4 + 0][lane][j] + part[q * 4 + 1][lane][j];
            const float uu = part[q * 4 + 2][lane][j] + part[q * 4 + 3][lane][j];
            const float xi = (gg / (1.0f + expf(-gg))) * uu;
            const float amax = wmax32(fabsf(xi)), sum = wsum32(xi);
            float d = amax / 127.0f;
            d = d > 65504.0f ? 65504.0f : d;
            float qv = amax == 0.0f ? 0.0f : roundf(xi / d);
            qv = qv > 127.0f ? 127.0f : (qv < -127.0f ? -127.0f : qv);
            Q81* y = hq + (size_t) (c0 + j) * hb + (r0 / 32 + q);
            y->qs[lane] = (int8_t) qv;
            if (lane == 0) {
                y->d = (_Float16) d;
                y->s = (_Float16) (fabsf(sum) > 65504.0f ? copysignf(65504.0f, sum) : sum);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------- down
template <int FMT, int NTC, int R, int U, class XF>
__device__ __forceinline__ void down_march(const uint8_t* p, size_t rb2, int sub, int lane, XF&& xf, float* __restrict__ out,
                                           const int32_t* __restrict__ dst, int n_embd, int row) {
    XR<NTC> X;
    load_x<FMT, NTC>(X, sub, xf);
    size_t o[NTC];
#pragma unroll
    for (int c = 0; c < NTC; ++c) o[c] = (size_t) dst[c] * (size_t) n_embd;
    for (int r = 0; r < R; r += U) {
        Raw raw[U];
#pragma unroll
        for (int u = 0; u < U; ++u) raw[u] = fetch<FMT>(p + (size_t) u * rb2, sub);
        p += (size_t) U * rb2;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const Dec d = decode<FMT>(raw[u], sub);
            float t[NTC];
            dot_row<FMT, NTC>(d, X, t);
#pragma unroll
            for (int c = 0; c < NTC; ++c) t[c] = wsum16(t[c]);
            if ((lane & 15) == 0) {
#pragma unroll
                for (int c = 0; c < NTC; ++c) out[o[c] + (size_t) (row + 2 * (r + u))] = t[c];
            }
        }
    }
}

template <int FMT, int R = 16, int U = 4>   // a wave: R steps of two rows
__global__ void __launch_bounds__(256) exp_down(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                const Q81* __restrict__ hq, ExpLayout L, float* __restrict__ out) {
    constexpr int NT = 4;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int sub = lane & 7, sb = (lane >> 3) & 1;
    const int hb = L.n_ff / 32;
    const int wrow = (int) (blockIdx.x * 8 + wave) * 2 * R;   // the wave's rows [wrow, wrow + 2R)
    if (wrow >= L.n_embd) return;                             // launcher: n_embd % (2R) == 0, so a wave is whole or absent
    const int row = wrow + (lane >> 4);                       // lanes 0-15 take the even rows, 16-31 the odd ones
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint8_t* p0 = blob + L.down_off + (size_t) row * L.d_row + (size_t) sb * Fm<FMT>::B;
    for (int c0 = e0; c0 < e1; c0 += NT) {
        const int cn = e1 - c0 < NT ? e1 - c0 : NT;
        auto xf = [&](int c) -> const Q81* { return hq + (size_t) (c0 + c) * hb + sb * 8; };
        switch (cn) {
            case 1: down_march<FMT, 1, R, U>(p0, 2 * L.d_row, sub, lane, xf, out, ent_dst + c0, L.n_embd, row); break;
            case 2: down_march<FMT, 2, R, U>(p0, 2 * L.d_row, sub, lane, xf, out, ent_dst + c0, L.n_embd, row); break;
            case 3: down_march<FMT, 3, R, U>(p0, 2 * L.d_row, sub, lane, xf, out, ent_dst + c0, L.n_embd, row); break;
            default: down_march<FMT, 4, R, U>(p0, 2 * L.d_row, sub, lane, xf, out, ent_dst + c0, L.n_embd, row); break;
        }
    }
}

// ---------------------------------------------------------------------------------------------- launchers
// cap_groups = the grid's group rows (the engine's cap_groups); *n_groups on the device says how many are live.
template <int FMT>
inline bool launch_exp_gu(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                          const void* xq, const ExpLayout& L, void* hq, int cap_groups, cudaStream_t s) {
    if (L.n_embd != 2048 || L.n_ff % 64 != 0 || L.gu_row != (size_t) (L.n_embd / 256) * Fm<FMT>::B) return false;
    exp_gu<FMT><<<dim3((unsigned) (L.n_ff / 64), (unsigned) cap_groups), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok,
                                                                                       (const Q81*) xq, L, (Q81*) hq);
    return true;
}
template <int FMT, int R = 16>
inline bool launch_exp_down(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const void* hq, const ExpLayout& L, float* out, int cap_groups, cudaStream_t s) {
    if (L.n_ff != 512 || L.n_embd % (2 * R) != 0 || L.d_row != (size_t) 2 * Fm<FMT>::B) return false;
    exp_down<FMT, R><<<dim3((unsigned) ((L.n_embd + 16 * R - 1) / (16 * R)), (unsigned) cap_groups), 256, 0, s>>>(
        grp_ptr, grp_start, n_groups, ent_dst, (const Q81*) hq, L, out);
    return true;
}

// ---------------------------------------------------------------------------------------------- host references (lab)
inline float ref_h2f(const uint8_t* p) { _Float16 h; memcpy(&h, p, 2); return (float) h; }
// one row of IQ4_XS (FMT 23) or Q4_K (FMT 12), n weights, dequantized
inline void ref_row(int fmt, const uint8_t* b, int n, float* w) {
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int s = 0; s < n / 256; ++s, w += 256) {
        if (fmt == 23) {
            const float d = ref_h2f(b);
            uint16_t sh; memcpy(&sh, b + 2, 2);
            const uint8_t *sl = b + 4, *qs = b + 8;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
                const float dl = d * (float) (ls - 32);
                for (int j = 0; j < 16; ++j) { w[32 * ib + j] = dl * kv[qs[16 * ib + j] & 0xf]; w[32 * ib + 16 + j] = dl * kv[qs[16 * ib + j] >> 4]; }
            }
            b += 136;
        } else {
            const float d = ref_h2f(b), dm = ref_h2f(b + 2);
            const uint8_t *q = b + 4, *qs = b + 16;
            auto scm = [&](int j, int& sc, int& m) {
                if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
                else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
            };
            for (int p = 0; p < 4; ++p) {
                int s1, m1, s2, m2; scm(2 * p, s1, m1); scm(2 * p + 1, s2, m2);
                for (int l = 0; l < 32; ++l) {
                    w[64 * p + l] = d * s1 * (qs[32 * p + l] & 0xF) - dm * m1;
                    w[64 * p + 32 + l] = d * s2 * (qs[32 * p + l] >> 4) - dm * m2;
                }
            }
            b += 144;
        }
    }
}
inline double ref_dot(const float* w, const Q81* x, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += (double) w[i] * (double) (float) x[i / 32].d * (double) x[i / 32].qs[i % 32];
    return s;
}
// h[n_ff] = silu(gate . x) * (up . x) for one expert blob and one token's q8_1 activations (exact, not quantized).
// Check the kernel's hq against it as |d * q - h| <= d (one code) per value.
inline void ref_gu_host(int fmt, const uint8_t* blob, const ExpLayout& L, const Q81* x, float* h) {
    std::vector<float> w(L.n_embd);
    for (int r = 0; r < L.n_ff; ++r) {
        ref_row(fmt, blob + (size_t) r * L.gu_row, L.n_embd, w.data());
        const double g = ref_dot(w.data(), x, L.n_embd);
        ref_row(fmt, blob + L.up_off + (size_t) r * L.gu_row, L.n_embd, w.data());
        const double u = ref_dot(w.data(), x, L.n_embd);
        h[r] = (float) (g / (1.0 + std::exp(-g)) * u);
    }
}
// out[n_embd] = down . hq for one entry's q8_1 h (feed it the kernel's own hq: then this is a float-rounding check)
inline void ref_down_host(int fmt, const uint8_t* blob, const ExpLayout& L, const Q81* hq, float* out) {
    std::vector<float> w(L.n_ff);
    for (int r = 0; r < L.n_embd; ++r) {
        ref_row(fmt, blob + L.down_off + (size_t) r * L.d_row, L.n_ff, w.data());
        out[r] = (float) ref_dot(w.data(), hq, L.n_ff);
    }
}

}  // namespace strata::kernels::side::ef
