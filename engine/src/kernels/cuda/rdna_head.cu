// rdna_head.cu - see rdna_head.hpp
#include "strata/kernels/rdna_head.hpp"
#include "strata/kernels/rdna_prog.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace strata::kernels {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {
typedef uint32_t u32;
constexpr int CAP = 5120, NS = 4096, KTH = 12, QL = 64, RC = 128;   // candidates a token; sampled rows, and which of their estimates is the threshold; a wave's list a token; rows a claim
struct Q81 { _Float16 d, s; int8_t qs[32]; };
struct Work {
    u32 claim[16];
    u32 cnt[8]; u32 n0; u32 pad[7];
    float thr[8], off[8];
    float sc[8][32];             // 2 x the scale of a token's 64 columns
    int8_t x[8][2048];
    float est[8][NS];
    u32 list[8][CAP];
    float ex[8][CAP];
};
#define H2_DPP(val, c) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, val), c, 0xf, 0xf, false))
__device__ __forceinline__ float x16(float v) { return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false)); }
__device__ __forceinline__ float wsum(float v) { v += H2_DPP(v, 0x161); v += H2_DPP(v, 0x162); v += H2_DPP(v, 0x164); v += H2_DPP(v, 0x168); return v + x16(v); }
__device__ __forceinline__ float wmax(float v) { v = fmaxf(v, H2_DPP(v, 0x161)); v = fmaxf(v, H2_DPP(v, 0x162)); v = fmaxf(v, H2_DPP(v, 0x164)); v = fmaxf(v, H2_DPP(v, 0x168)); return fmaxf(v, x16(v)); }
__device__ __forceinline__ int dot4(int w, int a, int acc) { return __builtin_amdgcn_sdot4(w, a, acc, false); }
__device__ __forceinline__ u32 first(u32 v) { return (u32) __builtin_amdgcn_readfirstlane((int) v); }
constexpr float INF = __builtin_inff();

// ---- a token's activations times the column scales, int8 with a scale per 64 columns; the counters back to zero
// (`any` in the kernels below: the window's width on the card, for a window that was launched before the host knew it; null: T)
__global__ void __launch_bounds__(256) h2_prep(const float* __restrict__ mixed, const float* __restrict__ csd, Work* __restrict__ w, int T, uint32_t* nf, int nfb, const int32_t* any) {
    const int t = blockIdx.x, i = threadIdx.x, wv = i >> 5; if (any) T = (int) first((u32) *any);
    __shared__ float so[8]; __shared__ u32 sb[8];
    if (i == 0) { w->cnt[t] = first(w->n0); if (t == 0) w->claim[0] = 0; }   // (a list starts with the words that are always computed)
    float v[8];
    u32 bad = 0;
    if (t < T) {
        const float4* m = reinterpret_cast<const float4*>(mixed + (size_t) t * 2048 + 8 * i);
        const float4* c = reinterpret_cast<const float4*>(csd + 8 * i);
        const float4 a = m[0], b = m[1], p = c[0], q = c[1];
        const float z = (a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w) * 0.f;
        bad = !(z == 0.f);
        v[0] = a.x * p.x; v[1] = a.y * p.y; v[2] = a.z * p.z; v[3] = a.w * p.w; v[4] = b.x * q.x; v[5] = b.y * q.y; v[6] = b.z * q.z; v[7] = b.w * q.w;
    } else for (int j = 0; j < 8; ++j) v[j] = 0.f;
    float mx = 0.f;
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
    mx = fmaxf(mx, H2_DPP(mx, 0x161)); mx = fmaxf(mx, H2_DPP(mx, 0x162)); mx = fmaxf(mx, H2_DPP(mx, 0x164));
    const float s = mx > 0.f ? mx / 127.f : 0.f, inv = mx > 0.f ? 127.f / mx : 0.f;
    u32 lo = 0, hi = 0; int sum = 0;
    for (int j = 0; j < 4; ++j) { const int a = (int) rintf(v[j] * inv), b = (int) rintf(v[j + 4] * inv); sum += a + b; lo |= (u32) (a & 255) << (8 * j); hi |= (u32) (b & 255) << (8 * j); }
    reinterpret_cast<uint2*>(w->x[t])[i] = make_uint2(lo, hi);
    if ((i & 7) == 0) w->sc[t][i >> 3] = 2.f * s;
    const float o = wsum(-3.f * s * (float) sum);
    const u32 wb = __builtin_amdgcn_ballot_w32(bad != 0);
    if ((i & 31) == 0) { so[wv] = o; sb[wv] = wb; }
    __syncthreads();
    if (i == 0) { float f = 0.f; for (int k = 0; k < 8; ++k) f += so[k]; w->off[t] = f; }
    if (t < T && nf != nullptr && i < nfb) { u32 b = 0; for (int k = 0; k < 8; ++k) b |= sb[k]; nf[t * nfb + i] = b ? 1u : 0u; }
}

// ---- estimates: TT tokens x R = 32 / TT rows at a time, lane r * TT + t ends with row r, token t
template <int TT> struct Xr { int x[TT][16]; float s[TT]; };
template <int TT> __device__ __forceinline__ void loadx(const Work* w, int lane, Xr<TT>& o) {
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const uint4* p = reinterpret_cast<const uint4*>(w->x[t] + 64 * lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint4 a = p[k]; o.x[t][4 * k] = (int) a.x; o.x[t][4 * k + 1] = (int) a.y; o.x[t][4 * k + 2] = (int) a.z; o.x[t][4 * k + 3] = (int) a.w; }
        o.s[t] = w->sc[t][lane];
    }
}
template <int D> __device__ __forceinline__ void half(float* p, int lane) {
    const bool b = (lane & D) != 0;
#pragma unroll
    for (int j = 0; j < D; ++j) {
        const float keep = b ? p[j + D] : p[j], send = b ? p[j] : p[j + D];
        if constexpr (D == 16) p[j] = keep + x16(send);
        else p[j] = keep + H2_DPP(send, 0x160 | D);
    }
}
template <int TT> __device__ __forceinline__ float batch(const uint4* d, const Xr<TT>& X, int lane) {
    constexpr int R = 32 / TT;
    float p[32];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const u32 dw[4] = {d[r].x, d[r].y, d[r].z, d[r].w};
        int acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = (int) ((dw[q] >> (2 * k)) & 0x03030303u);
#pragma unroll
                for (int t = 0; t < TT; ++t) acc[t] = dot4(c, X.x[t][4 * q + k], acc[t]);
            }
#pragma unroll
        for (int t = 0; t < TT; ++t) p[r * TT + t] = (float) acc[t] * X.s[t];
    }
    half<16>(p, lane); half<8>(p, lane); half<4>(p, lane); half<2>(p, lane); half<1>(p, lane);
    return p[0];
}
template <int TT> struct Rows { uint4 d[32 / TT]; float a; };
template <int TT> __device__ __forceinline__ void loadr(const uint8_t* plane, const float* rs, int row, int lane, Rows<TT>& o) {
    const uint4* p = reinterpret_cast<const uint4*>(plane + (size_t) row * 512) + lane;
#pragma unroll
    for (int r = 0; r < 32 / TT; ++r) o.d[r] = p[32 * r];
    o.a = rs[row + lane / TT];
}

template <int TT> __device__ __forceinline__ void sample_body(const uint8_t* plane, const float* rs, Work* w, int stride, int g) {
    constexpr int R = 32 / TT;
    const int lane = threadIdx.x;
    Xr<TT> X; loadx<TT>(w, lane, X);
    Rows<TT> o; loadr<TT>(plane, rs, g * stride, lane, o);
    const float e = (batch<TT>(o.d, X, lane) + w->off[lane % TT]) * o.a;
    w->est[lane % TT][g * R + lane / TT] = e;
}
template <int TT> __global__ void __launch_bounds__(32) h2_sample(const uint8_t* __restrict__ plane, const float* __restrict__ rs, Work* __restrict__ w, int stride) { sample_body<TT>(plane, rs, w, stride, blockIdx.x); }
__global__ void __launch_bounds__(32) h2_sample_any(const uint8_t* __restrict__ plane, const float* __restrict__ rs, Work* __restrict__ w, int n_out, const int32_t* any) {
    const int T = (int) first((u32) *any), g = blockIdx.x;
    if (T > 4) sample_body<8>(plane, rs, w, n_out / (NS / 4), g);
    else if (T > 0 && g < NS / 8) sample_body<4>(plane, rs, w, n_out / (NS / 8), g);
}

// ---- a token's threshold: the KTH largest of its sampled estimates
__global__ void __launch_bounds__(256) h2_thr(Work* __restrict__ w, int T, int kth, const int32_t* any) {
    const int t = blockIdx.x, i = threadIdx.x, wv = i >> 5; if (any) T = (int) first((u32) *any);
    if (t >= T) { if (i == 0) w->thr[t] = INF; return; }
    __shared__ float g[8];
    float v[NS / 256];
    const float4* p = reinterpret_cast<const float4*>(w->est[t]) + (NS / 1024) * i;
#pragma unroll
    for (int j = 0; j < NS / 1024; ++j) { const float4 a = p[j]; v[4 * j] = a.x; v[4 * j + 1] = a.y; v[4 * j + 2] = a.z; v[4 * j + 3] = a.w; }
    float cur = INF;
    for (int k = 0; k < kth; ++k) {
        float m = -INF;
#pragma unroll
        for (int j = 0; j < NS / 256; ++j) m = fmaxf(m, v[j] < cur ? v[j] : -INF);
        m = wmax(m);
        if ((i & 31) == 0) g[wv] = m;
        __syncthreads();
        m = g[0];
#pragma unroll
        for (int q = 1; q < 8; ++q) m = fmaxf(m, g[q]);
        cur = m;
        __syncthreads();
    }
    if (i == 0) w->thr[t] = cur;
}

// ---- every row: 40 groups of 8 waves claim 128 rows at a time; a wave keeps its finds in LDS and appends them to the tokens' lists
template <int TT> __device__ __forceinline__ void scan_body(const uint8_t* plane, const float* rs, Work* w, int nch, u32* bufs) {
    constexpr int R = 32 / TT, CB = RC / R;
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5, tk = lane % TT;
    u32* const buf = bufs + wv * TT * QL;
    Xr<TT> X; loadx<TT>(w, lane, X);
    const float thr = w->thr[tk], off = w->off[tk];
    int n[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) n[t] = 0;
    u32 nx = 0;
    if (lane == 0) nx = atomicAdd(&w->claim[0], 1u);
    int ch = (int) first(nx);
    if (lane == 0) nx = atomicAdd(&w->claim[0], 1u);
    int b = 0, r1 = ch < nch ? ch * RC : -1;
    Rows<TT> D1;
    if (r1 >= 0) loadr<TT>(plane, rs, r1, lane, D1);
    while (r1 >= 0) {
        const Rows<TT> D0 = D1; const int r0 = r1;
        if (++b == CB) { b = 0; ch = (int) first(nx); if (ch < nch) { if (lane == 0) nx = atomicAdd(&w->claim[0], 1u); } }
        r1 = ch < nch ? ch * RC + b * R : -1;
        if (r1 >= 0) loadr<TT>(plane, rs, r1, lane, D1);
        const float e = (batch<TT>(D0.d, X, lane) + off) * D0.a;
        const bool hit = e > thr;
        const u32 m = __builtin_amdgcn_ballot_w32(hit);
        int fl = r1 < 0;
        if (m != 0) {
            int pos = 0, full = 0;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const u32 mt = m & ((TT == 4 ? 0x11111111u : 0x01010101u) << t);
                const int at = n[t] + (int) __builtin_amdgcn_mbcnt_lo(mt, 0);
                pos = tk == t ? at : pos;
                n[t] += __builtin_popcount(mt);
                full |= n[t] > QL - R;
            }
            if (hit) buf[tk * QL + pos] = (u32) (r0 + lane / TT);
            fl |= full;
        }
        if (fl) {
            int a = 0; u32 bs = 0;
#pragma unroll
            for (int t = 0; t < TT; ++t) a = lane == t ? n[t] : a;
            if (lane < TT) bs = atomicAdd(&w->cnt[lane], (u32) a);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const u32 base = (u32) __builtin_amdgcn_readlane((int) bs, t);
                for (int e2 = lane; e2 < n[t]; e2 += 32) if (base + e2 < CAP) w->list[t][base + e2] = buf[t * QL + e2];
                n[t] = 0;
            }
        }
    }
}
template <int TT> __global__ void __launch_bounds__(256) h2_scan(const uint8_t* __restrict__ plane, const float* __restrict__ rs, Work* __restrict__ w, int nch) { __shared__ u32 buf[8 * TT * QL]; scan_body<TT>(plane, rs, w, nch, buf); }
__global__ void __launch_bounds__(256) h2_scan_any(const uint8_t* __restrict__ plane, const float* __restrict__ rs, Work* __restrict__ w, int nch, const int32_t* any) {
    __shared__ u32 buf[8 * 8 * QL]; const int T = (int) first((u32) *any);
    if (T > 4) scan_body<8>(plane, rs, w, nch, buf); else if (T > 0) scan_body<4>(plane, rs, w, nch, buf);
}

// ---- the exact logit of every candidate, Q6_K x q8_1: a wave a candidate
struct Dq { int wa[4], wb[4]; float fa, fb; };
__device__ __forceinline__ float hf(u32 x) { return (float) __builtin_bit_cast(_Float16, (uint16_t) x); }
__global__ void __launch_bounds__(32) h2_exact(const uint8_t* __restrict__ W, const Q81* __restrict__ xq, Work* __restrict__ w, int T, int G, u32 n_out, const int32_t* any) {
    if (any) T = (int) first((u32) *any);
    const int lane = threadIdx.x, g = blockIdx.x, sb = lane >> 3, sub = lane & 7, h = sub >> 2, i = (sub >> 1) & 1, l = sub & 1;
    u32 n[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) n[t] = first(w->cnt[t]);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= T) break;
        const u32 m = n[t] < CAP ? n[t] : CAP;
        for (u32 e = (u32) ((g + t * 211) % G); e < m; e += G) {
            const u32 row = first(w->list[t][e]);
            if (row >= n_out) { if (lane == 0) w->ex[t][e] = -INF; continue; }   // a row that only fills the last claim
            float s = 0.f;
            uint4 qa[2], qb[2], xa[2], xb[2]; uint2 sc[2]; u32 dd[2]; _Float16 da[2], db[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint8_t* p = W + (size_t) row * 1680 + (size_t) (sb + 4 * k) * 210;
                qa[k] = *reinterpret_cast<const uint4*>(p + 64 * h + 32 * i + 16 * l);
                qb[k] = *reinterpret_cast<const uint4*>(p + 128 + 32 * h + 16 * l);
                sc[k] = *reinterpret_cast<const uint2*>(p + 192 + 8 * h);
                dd[k] = *reinterpret_cast<const uint16_t*>(p + 208);
                const Q81* x = xq + t * 64 + (sb + 4 * k) * 8 + 4 * h + i;
                xa[k] = *reinterpret_cast<const uint4*>(x[0].qs + 16 * l); da[k] = x[0].d;
                xb[k] = *reinterpret_cast<const uint4*>(x[2].qs + 16 * l); db[k] = x[2].d;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const u32 a[4] = {qa[k].x, qa[k].y, qa[k].z, qa[k].w}, q[4] = {qb[k].x, qb[k].y, qb[k].z, qb[k].w};
                const u32 u[4] = {xa[k].x, xa[k].y, xa[k].z, xa[k].w}, v[4] = {xb[k].x, xb[k].y, xb[k].z, xb[k].w};
                int A = 0, B = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    A = dot4((int) ((a[j] & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000F0E0u, (q[j] >> (2 * i)) & 0x03030303u)), (int) u[j], A);
                    B = dot4((int) (((a[j] >> 4) & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000F0E0u, (q[j] >> (2 * i + 4)) & 0x03030303u)), (int) v[j], B);
                }
                const int sh = 8 * (2 * i + l);
                const float d = hf(dd[k]);
                s += d * ((float) (int) (int8_t) (sc[k].x >> sh) * (float) da[k] * (float) A + (float) (int) (int8_t) (sc[k].y >> sh) * (float) db[k] * (float) B);
            }
            const float y = wsum(s);
            if (lane == 0) w->ex[t][e] = y;
        }
    }
}

// ---- the sampler's chain on the candidates (sampler.cu: the same order, arithmetic and draws)
__device__ __forceinline__ float philox(uint64_t seed, uint64_t counter) {
    u32 c0 = (u32) counter, c1 = (u32) (counter >> 32), c2 = (u32) seed, c3 = (u32) (seed >> 32);
    for (int i = 0; i < 10; ++i) {
        const u32 hi0 = __umulhi(0x9E3779B9u, c0), hi1 = __umulhi(0xBB67AE85u, c2), lo0 = 0x9E3779B9u * c0, lo1 = 0xBB67AE85u * c2;
        const u32 n0 = hi1 ^ c1 ^ (u32) i, n1 = lo1, n2 = hi0 ^ c3, n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ double gumbel_e(uint64_t seed, uint64_t counter, u32 token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return -log(((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0));
}
template <int C> __device__ __forceinline__ uint64_t kmax(uint64_t b) {
    const u32 h = (u32) __builtin_amdgcn_update_dpp(0, (int) (b >> 32), C, 0xf, 0xf, false), l = (u32) __builtin_amdgcn_update_dpp(0, (int) b, C, 0xf, 0xf, false);
    const uint64_t o = ((uint64_t) h << 32) | l;
    return o > b ? o : b;
}
__global__ void __launch_bounds__(256) h2_pick(Work* __restrict__ w, H2Shared* m, int nv, int32_t* out, const int32_t* any) {
    const int t = blockIdx.x, i = threadIdx.x, lane = i & 31, wv = i >> 5; if (any && t >= (int) first((u32) *any)) return;
    __shared__ uint64_t wl[8];
    __shared__ float sv[64]; __shared__ int si[64]; __shared__ double ex[64]; __shared__ double gs; __shared__ int gk;
    __shared__ int32_t sh_hid[kH2MaxHist];
    const H2Params p = m->p;
    const u32 n = first(w->cnt[t]);
    if (n == 0 || n > CAP) { if (i == 0) { out[t] = 0; m->state[t] = ~0u; } return; }
    const int hlen = (int) first((u32) p.hist_len);
    if (hlen > 0) {
        if (i < hlen) sh_hid[i] = m->hist[t][i];
        __syncthreads();
    }
    // value and id as one 64-bit key: larger first, then the lower id
    uint64_t key[CAP / 256];
    const int rows = (int) ((n + 255) >> 8);
#pragma unroll
    for (int j = 0; j < CAP / 256; ++j) {
        key[j] = 0;
        if (j < rows) {
            const u32 e = i + 256 * j;
            if (e < n) {
                const u32 id = w->list[t][e];
                float val = w->ex[t][e];
                if (hlen > 0) {
                    int cnt = 0;
                    for (int h = 0; h < hlen; ++h) cnt += (sh_hid[h] == (int32_t) id);
                    if (cnt > 0) {
                        val = val <= 0.0f ? val * p.penalty_repeat : val / p.penalty_repeat;
                        val -= (float) cnt * p.penalty_freq + p.penalty_present;
                    }
                }
                const u32 b = __builtin_bit_cast(u32, val);
                key[j] = ((uint64_t) ((b >> 31) ? ~b : (b | 0x80000000u)) << 32) | (u32) ~id;
            }
        }
    }
    const bool greedy = first((u32) (p.greedy || !(p.temperature > 0.f))) != 0;
    const int tk = (int) first((u32) p.top_k), want = (int) first((u32) p.want);
    const int K = greedy ? 1 : (tk > 0 && tk < 64 ? tk : 64), KL = K > want ? K : want;
    uint64_t pk = ~0ull;
    for (int k = 0; k < KL; ++k) {
        uint64_t b = 0;
#pragma unroll
        for (int j = 0; j < CAP / 256; ++j) if (j < rows) b = key[j] < pk && key[j] > b ? key[j] : b;
        b = kmax<0x161>(b); b = kmax<0x162>(b); b = kmax<0x164>(b); b = kmax<0x168>(b);
        { const u32 h = (u32) __builtin_amdgcn_permlanex16(0, (int) (b >> 32), 0x76543210, 0xfedcba98, false, false), l = (u32) __builtin_amdgcn_permlanex16(0, (int) b, 0x76543210, 0xfedcba98, false, false); const uint64_t o = ((uint64_t) h << 32) | l; b = o > b ? o : b; }
        if (lane == 0) wl[wv] = b;
        __syncthreads();
        b = wl[lane & 7];
        b = kmax<0x161>(b); b = kmax<0x162>(b); b = kmax<0x164>(b);
        pk = ((uint64_t) first((u32) (b >> 32)) << 32) | first((u32) b);
        if (i == 0) { const u32 h = (u32) (pk >> 32); sv[k] = pk ? __builtin_bit_cast(float, (h >> 31) ? (h & 0x7fffffffu) : ~h) : -INF; si[k] = pk ? (int) ~(u32) pk : 0; }
        __syncthreads();
    }
    if (wv != 0) return;
    if (lane < want && lane < kH2Top) { m->top[t][lane][0] = si[lane]; m->top[t][lane][1] = __builtin_bit_cast(int, sv[lane]); }
    if (greedy) { if (lane == 0) { out[t] = si[0]; __threadfence_system(); m->state[t] = n; } return; }
    const float inv_t = 1.0f / p.temperature;
    int keep = K;
    if (p.top_p < 1.0f) {
        for (int k = lane; k < K; k += 32) ex[k] = exp((double) sv[k] - (double) sv[0]);
        __syncwarp();
        if (lane == 0) { double s = 0.0; for (int k = 0; k < K; ++k) s += ex[k]; gs = s; }
        __syncwarp();
        for (int k = lane; k < K; k += 32) ex[k] = ex[k] / gs;
        __syncwarp();
        if (lane == 0) { int cut = K; double cum = 0.0; for (int k = 0; k < K; ++k) { cum += ex[k]; if (cum >= (double) p.top_p) { cut = k + 1; break; } } gk = cut; }
        __syncwarp();
        keep = (int) first((u32) gk);
        if (keep < p.min_keep) keep = p.min_keep < K ? p.min_keep : K;
        __syncwarp();
    }
    if (p.min_p > 0.0f) {
        const float th = sv[0] + logf(p.min_p);
        for (int k = 0; k < keep; ++k) if (sv[k] < th) { keep = k; break; }
    }
    const float smx = sv[0] * inv_t;
    for (int k = lane; k < keep; k += 32) ex[k] = exp((double) (sv[k] * inv_t) - (double) smx);
    __syncwarp();
    if (lane == 0) { double s = 0.0; for (int k = 0; k < keep; ++k) s += ex[k]; gs = s; }
    __syncwarp();
    for (int k = lane; k < keep; k += 32) ex[k] = p.gumbel ? ex[k] / gs / gumbel_e(p.seed, p.counter + (uint64_t) t, (u32) si[k]) : ex[k] / gs;
    __syncwarp();
    if (lane == 0) {
        int pick = si[keep > 0 ? keep - 1 : 0];
        if (p.gumbel) { double best = -1.0; for (int k = 0; k < keep; ++k) if (ex[k] > best) { best = ex[k]; pick = si[k]; } }
        else { const float u = philox(p.seed, p.counter + (uint64_t) t); double cum = 0.0; for (int k = 0; k < keep; ++k) { cum += ex[k]; if ((double) u < cum) { pick = si[k]; break; } } }
        out[t] = pick; __threadfence_system(); m->state[t] = n;
    }
}
// ---- the drafter's lists: each state's 16 best candidates, best first
__global__ void __launch_bounds__(256) h2_list16(Work* __restrict__ w, const int32_t* ids, float* val, int32_t* tok) {
    const int t = blockIdx.x, i = threadIdx.x, lane = i & 31, wv = i >> 5; __shared__ uint64_t wl[8]; u32 n = first(w->cnt[t]); n = n < CAP ? n : CAP; uint64_t key[CAP / 256], pk = ~0ull; const int rows = (int) ((n + 255) >> 8);
#pragma unroll
    for (int j = 0; j < CAP / 256; ++j) { key[j] = 0; const u32 e = i + 256 * j; if (j < rows && e < n) { const u32 b = __builtin_bit_cast(u32, w->ex[t][e]); key[j] = ((uint64_t) ((b >> 31) ? ~b : (b | 0x80000000u)) << 32) | (u32) ~w->list[t][e]; } }
    float last = 0.f; int best = 0;
    for (int k = 0; k < 16; ++k) {
        uint64_t b = 0;
#pragma unroll
        for (int j = 0; j < CAP / 256; ++j) if (j < rows) b = key[j] < pk && key[j] > b ? key[j] : b;
        b = kmax<0x161>(b); b = kmax<0x162>(b); b = kmax<0x164>(b); b = kmax<0x168>(b);
        { const u32 h = (u32) __builtin_amdgcn_permlanex16(0, (int) (b >> 32), 0x76543210, 0xfedcba98, false, false), l = (u32) __builtin_amdgcn_permlanex16(0, (int) b, 0x76543210, 0xfedcba98, false, false); const uint64_t o = ((uint64_t) h << 32) | l; b = o > b ? o : b; }
        if (lane == 0) wl[wv] = b;
        __syncthreads();
        b = wl[lane & 7]; b = kmax<0x161>(b); b = kmax<0x162>(b); b = kmax<0x164>(b);
        const uint64_t q = ((uint64_t) first((u32) (b >> 32)) << 32) | first((u32) b);
        if (i == 0) { if (q) { const u32 h = (u32) (q >> 32); last = __builtin_bit_cast(float, (h >> 31) ? (h & 0x7fffffffu) : ~h); const int r = (int) ~(u32) q; best = ids ? ids[r] : r; } else last -= 30.f; val[t * 16 + k] = last; tok[t * 16 + k] = best; }   // (fewer than 16: the last one again, far below)
        if (q) pk = q; else pk = 0;
        __syncthreads();
    }
}
void h2_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void dequant_q6k(const uint8_t* b, float* y) {   // one superblock of 256
    const uint8_t *ql = b, *qh = b + 128; const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    _Float16 hd; std::memcpy(&hd, b + 208, 2); const float d = (float) hd;
    for (int j = 0; j < 2; ++j, ql += 64, qh += 32, sc += 8, y += 128)
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            y[l] = d * sc[is] * (float) ((int) ((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32);
            y[l + 32] = d * sc[is + 2] * (float) ((int) ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32);
            y[l + 64] = d * sc[is + 4] * (float) ((int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            y[l + 96] = d * sc[is + 6] * (float) ((int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        }
}
}  // namespace

struct H2Head { const uint8_t* w = nullptr; uint8_t* plane = nullptr; float *rs = nullptr, *csd = nullptr; Work* work = nullptr; int n_out = 0; };

bool h2_enabled() { static const bool on = [] { const char* e = std::getenv("STRATA_H2"); return e != nullptr && e[0] == '1'; }(); return on; }

H2Head* h2_create(int type, const void* weights, int n_in, int n_out, size_t* bytes) {
    if (!h2_enabled()) return nullptr;
    const int n_pad = (n_out + RC - 1) / RC * RC; const bool main = n_out > 100000;
    if (type != 14 || n_in != 2048 || n_out < 2 * NS) { std::fprintf(stderr, "strata h2: off (type %d, %d x %d)\n", type, n_out, n_in); return nullptr; }
    const size_t RB = 1680;
    std::vector<uint8_t> q((size_t) n_out * RB), pl((size_t) n_pad * 512, 0);
    std::vector<float> rs((size_t) n_pad), mu(2048), sd(2048);
    if (cudaMemcpy(q.data(), weights, q.size(), cudaMemcpyDeviceToHost) != cudaSuccess) { (void) cudaGetLastError(); std::fprintf(stderr, "strata h2: off (reading the head back failed)\n"); return nullptr; }
    const int nt = (int) std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    auto par = [&](auto&& f) { std::vector<std::thread> th; for (int k = 0; k < nt; ++k) th.emplace_back([&, k] { f(k); }); for (auto& t : th) t.join(); };
    std::vector<std::vector<double>> a1(nt, std::vector<double>(2048)), a2 = a1;
    std::vector<double> cn(nt);
    par([&](int k) {
        float y[2048];
        for (int r = 8 * k; r < n_out; r += 8 * nt) { for (int b = 0; b < 8; ++b) dequant_q6k(q.data() + (size_t) r * RB + b * 210, y + 256 * b); for (int c = 0; c < 2048; ++c) { a1[k][c] += y[c]; a2[k][c] += (double) y[c] * y[c]; } cn[k] += 1; }
    });
    double N = 0; for (double c : cn) N += c;
    for (int c = 0; c < 2048; ++c) { double s = 0, s2 = 0; for (int k = 0; k < nt; ++k) { s += a1[k][c]; s2 += a2[k][c]; } mu[c] = (float) (s / N); sd[c] = (float) std::sqrt(std::max(s2 / N - (s / N) * (s / N), 1e-20)); }
    std::vector<double> err(nt); std::vector<float> len((size_t) n_out);
    par([&](int k) {
        float y[2048];
        const int lo = (int) ((int64_t) n_out * k / nt), hi = (int) ((int64_t) n_out * (k + 1) / nt);
        for (int r = lo; r < hi; ++r) {
            for (int b = 0; b < 8; ++b) dequant_q6k(q.data() + (size_t) r * RB + b * 210, y + 256 * b);
            double s2 = 0, l2 = 0; for (int c = 0; c < 2048; ++c) { y[c] -= mu[c]; l2 += (double) y[c] * y[c]; y[c] /= sd[c]; s2 += (double) y[c] * y[c]; } len[r] = (float) l2;
            const float D = 0.9957f * (float) std::sqrt(s2 / 2048);
            uint32_t* o = reinterpret_cast<uint32_t*>(pl.data() + (size_t) r * 512);
            double wv = 0;
            for (int c = 0; c < 2048; ++c) {
                const int z = y[c] < -D ? 0 : y[c] < 0.f ? 1 : y[c] < D ? 2 : 3, u = c & 63;
                wv += (double) y[c] * (2 * z - 3);
                o[(c >> 6) * 4 + (u >> 4)] |= (uint32_t) z << (8 * (u & 3) + 2 * ((u >> 2) & 3));
            }
            rs[r] = wv > 0 ? (float) (s2 / wv) : 0.f;
            err[k] += s2 > 0 ? 1.0 - wv * wv / (s2 * 1.0) / [&] { double vv = 0; for (int c = 0; c < 2048; ++c) { const int z = y[c] < -D ? 0 : y[c] < 0.f ? 1 : y[c] < D ? 2 : 3; vv += (2 * z - 3) * (2 * z - 3); } return vv; }() : 0.0;
        }
    });
    H2Head* h = new H2Head; h->w = static_cast<const uint8_t*>(weights); h->n_out = n_out;
    bool ok = cudaMalloc((void**) &h->plane, pl.size()) == cudaSuccess && cudaMalloc((void**) &h->rs, rs.size() * 4) == cudaSuccess && cudaMalloc((void**) &h->csd, 2048 * 4) == cudaSuccess && cudaMalloc((void**) &h->work, sizeof(Work)) == cudaSuccess;
    ok = ok && cudaMemcpy(h->plane, pl.data(), pl.size(), cudaMemcpyHostToDevice) == cudaSuccess && cudaMemcpy(h->rs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemcpy(h->csd, sd.data(), 2048 * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    if (!ok) { (void) cudaGetLastError(); h2_destroy(h); std::fprintf(stderr, "strata h2: off (no memory for the 2-bit copy)\n"); return nullptr; }
    // The common words have the longest rows, and the 2-bit copy reads exactly those too low: about one text word in 10,000 was not even a candidate though it was the likeliest (many languages; h3chk.py).  They are always computed.
    { static const int nx = [] { const char* e = std::getenv("STRATA_H2_ALWAYS"); const int v = e ? std::atoi(e) : 2048; return v < 0 ? 0 : v > CAP / 2 ? CAP / 2 : v; }(); static const int nd = [] { const char* e = std::getenv("STRATA_DF2_H2_ALWAYS"); const int v = e ? std::atoi(e) : 0; return v < 0 ? 0 : v > CAP / 2 ? CAP / 2 : v; }();
      const int n0 = main ? nx : nd; std::vector<uint32_t> id((size_t) n_out); for (int r = 0; r < n_out; ++r) id[r] = (uint32_t) r; if (n0) std::partial_sort(id.begin(), id.begin() + n0, id.end(), [&](uint32_t a, uint32_t b) { return len[a] > len[b] || (len[a] == len[b] && a < b); });
      const uint32_t n = (uint32_t) n0; bool k = cudaMemcpy(&h->work->n0, &n, 4, cudaMemcpyHostToDevice) == cudaSuccess; for (int t = 0; t < 8 && n0; ++t) k = k && cudaMemcpy(h->work->list[t], id.data(), (size_t) n0 * 4, cudaMemcpyHostToDevice) == cudaSuccess; if (!k) { (void) cudaGetLastError(); h2_destroy(h); std::fprintf(stderr, "strata h2: off (the list of common words did not arrive)\n"); return nullptr; }
      if (n0) std::fprintf(stderr, "strata h2: the %d longest rows are always computed\n", n0); }
    if (main) rdna_prog2_tail(h->plane, pl.size());
    double e = 0; for (double v : err) e += v;
    if (bytes) *bytes = pl.size() + rs.size() * 4 + 8192 + sizeof(Work);
    std::fprintf(stderr, main ? "strata h2: the head is a search now: a 2-bit copy of %d rows (%.0f MiB, %.3f of a row's energy lost)\n" : "strata h2: so is the drafter's: %d rows (%.0f MiB, %.3f lost)\n", n_out, pl.size() / 1048576.0, e / n_out);
    return h;
}
// The count first (the host writes it last), then the rest: a block read while the host stages it is either the old count or whole.  consume: a block is
// kept once - its count goes back to 0 before *ack says it was read, so a commit that runs again or before the host staged it keeps nothing (gibberish
// 2026-12-10: a window that gave up waiting let the commit behind it run on the last window's block, and that commit kept those tokens a second time)
__global__ void __launch_bounds__(32) take_kernel(int32_t* dst, volatile int32_t* src, int n, volatile int32_t* ack, int consume) {
    __shared__ int v0;
    if (threadIdx.x == 0) { v0 = src[0]; __threadfence_system(); }
    __syncthreads();
    const int v = v0;
    for (int i = threadIdx.x; i < n; i += 32) dst[i] = i == 0 ? v : src[i];
    __syncthreads();
    if (threadIdx.x == 0) { if (consume && v != 0) src[0] = 0; __threadfence_system(); *ack = v; __threadfence_system(); }
}
__global__ void __launch_bounds__(32) spin_kernel(const volatile uint32_t* go, uint32_t want) {
    if (threadIdx.x != 0) return;
    const unsigned long long t0 = wall_clock64();
    while ((int32_t) (*go - want) < 0 && wall_clock64() - t0 < 300000ull) __builtin_amdgcn_s_sleep(4);
}
void behind_take(int32_t* dst, const int32_t* src, int n, int32_t* ack, void* stream, bool consume) { take_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(dst, (int32_t*) src, n, ack, consume ? 1 : 0); h2_check("behind_take"); }
void behind_spin(const uint32_t* go, uint32_t ticket, void* stream) { spin_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(go, ticket); h2_check("behind_spin"); }
void h2_destroy(H2Head* h) { if (!h) return; for (void* p : {(void*) h->plane, (void*) h->rs, (void*) h->csd, (void*) h->work}) if (p) cudaFree(p); delete h; }

void h2_run(H2Head* h, const float* mixed, const void* xq, int T, H2Shared* m, int32_t* out, uint32_t* nf, int nfb, void* stream, const int32_t* any) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int TT = T <= 4 ? 4 : 8, R = 32 / TT, nb = NS / R, G = 640;
    if (any) {
        h2_prep<<<8, 256, 0, s>>>(mixed, h->csd, h->work, 8, nf, nfb, any); h2_sample_any<<<NS / 4, 32, 0, s>>>(h->plane, h->rs, h->work, h->n_out, any); h2_thr<<<8, 256, 0, s>>>(h->work, 8, KTH, any);
        h2_scan_any<<<40, 256, 0, s>>>(h->plane, h->rs, h->work, h->n_out / RC, any); h2_exact<<<G, 32, 0, s>>>(h->w, static_cast<const Q81*>(xq), h->work, 8, G, (u32) h->n_out, any); h2_pick<<<8, 256, 0, s>>>(h->work, m, h->n_out, out, any); h2_check("h2_run any");
        return;
    }
    h2_prep<<<TT, 256, 0, s>>>(mixed, h->csd, h->work, T, nf, nfb, nullptr); h2_check("h2_prep");
    if (TT == 4) h2_sample<4><<<nb, 32, 0, s>>>(h->plane, h->rs, h->work, h->n_out / nb); else h2_sample<8><<<nb, 32, 0, s>>>(h->plane, h->rs, h->work, h->n_out / nb);
    h2_check("h2_sample");
    h2_thr<<<TT, 256, 0, s>>>(h->work, T, KTH, nullptr); h2_check("h2_thr");
    if (TT == 4) h2_scan<4><<<40, 256, 0, s>>>(h->plane, h->rs, h->work, h->n_out / RC); else h2_scan<8><<<40, 256, 0, s>>>(h->plane, h->rs, h->work, h->n_out / RC);
    h2_check("h2_scan");
    h2_exact<<<G, 32, 0, s>>>(h->w, static_cast<const Q81*>(xq), h->work, T, G, (u32) h->n_out, nullptr); h2_check("h2_exact");
    h2_pick<<<T, 256, 0, s>>>(h->work, m, h->n_out, out, nullptr); h2_check("h2_pick");
}
void h2_top16(H2Head* h, const float* x, const void* xq, int rows, const int32_t* ids, float* val, int32_t* tok, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream; const int nb = NS / 4, np = (h->n_out + RC - 1) / RC, G = 640;
    static const int kth = [] { const char* e = std::getenv("STRATA_DF2_H2_KTH"); const int v = e ? std::atoi(e) : 28; return v < 4 ? 4 : v > 200 ? 200 : v; }();
    h2_prep<<<8, 256, 0, s>>>(x, h->csd, h->work, rows, nullptr, 0, nullptr);
    h2_sample<8><<<nb, 32, 0, s>>>(h->plane, h->rs, h->work, h->n_out / nb);
    h2_thr<<<8, 256, 0, s>>>(h->work, rows, kth, nullptr);
    h2_scan<8><<<40, 256, 0, s>>>(h->plane, h->rs, h->work, np);
    h2_exact<<<G, 32, 0, s>>>(h->w, static_cast<const Q81*>(xq), h->work, rows, G, (u32) h->n_out, nullptr);
    h2_list16<<<rows, 256, 0, s>>>(h->work, ids, val, tok); h2_check("h2_top16");
}
#else
void h2_top16(H2Head*, const float*, const void*, int, const int32_t*, float*, int32_t*, void*) {}
bool h2_enabled() { return false; }
H2Head* h2_create(int, const void*, int, int, size_t*) { return nullptr; }
void h2_destroy(H2Head*) {}
void behind_take(int32_t*, const int32_t*, int, int32_t*, void*, bool) {}
void behind_spin(const uint32_t*, uint32_t, void*) {}
void h2_run(H2Head*, const float*, const void*, int, H2Shared*, int32_t*, uint32_t*, int, void*, const int32_t*) {}
#endif
}  // namespace strata::kernels
