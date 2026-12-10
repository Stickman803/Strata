// rdna_prog.cuh - a GDN layer's dense half as ONE resident program (RDNA2, wave32): hyper-connection read, qkv + z, conv + a/b + recurrence,
// out projection, hyper-connection read.  40 groups of 8 waves (one a compute unit) step through 9 phases of 32 or 40 jobs (4 T for the norms).
//
//  - No deadlock when only part of the launch is resident: jobs are claimed from a counter, one phase ahead, and a group that is
//    stuck at a gate takes jobs nobody claimed.
//  - The next phase's weights are already in flight while a group waits at the gate, so the memory bus does not drain between phases.
//  - Gates are polled through the scalar cache path (s_load glc dlc), which does not queue behind the vector loads.
//  - Code size is the budget: a phase runs once a layer, so straight-line code is paid for in instruction-cache misses (32 KB a WGP).
//    Loops over tokens stay rolled wherever the weights, not the activations, sit in registers.
// Include after rdna_side.cuh, in its namespace.
#pragma once
#include "strata/kernels/gdn_pairing.hpp"
#if defined(STRATA_GDN_PAIR_GROUPED)
#define LP_OWNER(qh) ((qh) * 2)
#else
#define LP_OWNER(qh) (qh)
#endif
extern "C" { __device__ float __ocml_native_exp_f32(float); __device__ float __ocml_native_recip_f32(float); __device__ float __ocml_native_rsqrt_f32(float); }
namespace strata::kernels::side::lp {
constexpr int NG = 40;
struct Ctl { u32 next, done, pad[14]; };
enum { P_N0, P_D0, P_U0, P_QZ, P_REC, P_OUT, P_N1, P_D1, P_U1, P_COUNT };
struct HcW { const float* norm; const int8_t* down; const float* sd; const int8_t* up; const float* su; const uint16_t* inj; };
struct Args {
    HcW hc[2];
    float* R;                       // T x 8192, written back when a pending block output is applied
    const float* bo_prev;           // T x 2048: the previous layer's FFN output, applied by the first read when apply0
    const float* inj_prev;          // T x 4
    float* inj[2];                  // T x 4: each read's inject row dots
    float* mixed;                   // T x 2048, both reads
    float* tap; int tap_stride;     // the drafter's copy of the first read (or null)
    Q81* xq[2];                     // each read's q8_1 image
    const uint8_t *wqkv, *wz, *wout;
    float *qkv, *z, *bo;
    float* hist; const float* wconv; float* h;
    const uint16_t *wa, *wb; const float *dt, *ssa; float *gate, *beta;
    float* state; const float* gamma; Q81* yq;
    float* xn; int8_t* xnq; float* xnd; float* lo;   // T x 8192, T x 8192, T x 256, T x 256
    Ctl* ctl; u32* err;
    float eps; int apply0, commit, first, last;
#ifdef LP_PROF
    unsigned long long* prof;       // [phase][job]{gate open, job done, core clock at done, 0}
#endif
};
__device__ __forceinline__ unsigned long long sld2(const void* p) { unsigned long long v; asm volatile("s_load_dwordx2 %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory"); return v; }
__device__ __forceinline__ void inv() { asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory"); }
// LDS-only group barrier: outstanding vector loads stay in flight
__device__ __forceinline__ void lbar() { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); }
// the group's stores are in L2
__device__ __forceinline__ void sbar() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); }
template <int B> __device__ __forceinline__ float dx(float v) {   // the value of lane ^ B
    if constexpr (B == 16) return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false));
    else return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 + B, 0xf, 0xf, false));
}
template <int N> __device__ __forceinline__ float share(float v) { return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x150 + N, 0xf, 0xf, false)); }   // lane N of each 16
__device__ __forceinline__ float wsum8(float v) { v += dx<1>(v); v += dx<2>(v); v += dx<4>(v); return v; }
__device__ __forceinline__ float ws32(float v) { v = wsum8(v); v += dx<8>(v); v += dx<16>(v); return v; }
__device__ __forceinline__ float wmax8(float v) { v = fmaxf(v, dx<1>(v)); v = fmaxf(v, dx<2>(v)); v = fmaxf(v, dx<4>(v)); return v; }
__device__ __forceinline__ float wmax32(float v) { v = wmax8(v); v = fmaxf(v, dx<8>(v)); return fmaxf(v, dx<16>(v)); }
// N sums at once: lane k returns the sum over the wave of v[k % N].  Each level halves the registers instead of summing every value alone.
template <int B, int N> __device__ __forceinline__ void lev(float* v, bool o) {
#pragma unroll
    for (int i = 0; i < N; i += 2 * B) { const float a = v[i], b = v[i + B]; v[i] = (o ? b : a) + dx<B>(o ? a : b); }
}
template <int N> __device__ __forceinline__ float tsum(float* v, int lane) {
    if constexpr (N > 1) lev<1, N>(v, (lane & 1) != 0); if constexpr (N > 2) lev<2, N>(v, (lane & 2) != 0); if constexpr (N > 4) lev<4, N>(v, (lane & 4) != 0); if constexpr (N > 8) lev<8, N>(v, (lane & 8) != 0); if constexpr (N > 16) lev<16, N>(v, (lane & 16) != 0);
    float r = v[0]; if constexpr (N <= 1) r += dx<1>(r); if constexpr (N <= 2) r += dx<2>(r); if constexpr (N <= 4) r += dx<4>(r); if constexpr (N <= 8) r += dx<8>(r); if constexpr (N <= 16) r += dx<16>(r); return r;
}
constexpr int p2(int n) { int k = 1; while (k < n) k *= 2; return k; }
__device__ __forceinline__ float nsig(float x) { return __ocml_native_recip_f32(1.0f + __ocml_native_exp_f32(-x)); }
__device__ __forceinline__ float nsilu(float x) { return x * nsig(x); }
__device__ __forceinline__ float fin(float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); }
__device__ __forceinline__ float inv127(float m) { return m > 0.f ? 127.0f * __ocml_native_recip_f32(m) : 0.f; }
__device__ __forceinline__ int q1(float x, float id) { return (int) __builtin_rintf(x * id); }   // |x * id| <= 127 by construction
__device__ __forceinline__ u32 q4(float4 v, float id) { return ((u32) q1(v.x, id) & 0xffu) | ((u32) q1(v.y, id) & 0xffu) << 8 | ((u32) q1(v.z, id) & 0xffu) << 16 | (u32) q1(v.w, id) << 24; }
__device__ __forceinline__ float amax4(float4 v) { return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))); }
__device__ __forceinline__ float4 ldf4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ uint4 ldu4(const void* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ float bf8(uint4 w, float4 a, float4 b, float s) {
    s = fmaf(__uint_as_float(w.x << 16), a.x, s); s = fmaf(__uint_as_float(w.x & 0xffff0000u), a.y, s); s = fmaf(__uint_as_float(w.y << 16), a.z, s); s = fmaf(__uint_as_float(w.y & 0xffff0000u), a.w, s);
    s = fmaf(__uint_as_float(w.z << 16), b.x, s); s = fmaf(__uint_as_float(w.z & 0xffff0000u), b.y, s); s = fmaf(__uint_as_float(w.w << 16), b.z, s); return fmaf(__uint_as_float(w.w & 0xffff0000u), b.w, s);
}
__device__ __forceinline__ int dot32(uint4 a, uint4 b, uint4 x, uint4 y) { int s = dot4(a.x, x.x, 0); s = dot4(a.y, x.y, s); s = dot4(a.z, x.z, s); s = dot4(a.w, x.w, s); s = dot4(b.x, y.x, s); s = dot4(b.y, y.y, s); s = dot4(b.z, y.z, s); return dot4(b.w, y.w, s); }
// a q8_1 block from the 32 values of a wave
__device__ __forceinline__ void q81(Q81* y, float x, int lane) { const float m = wmax32(fabsf(x)), sum = ws32(x), d = fin(m * (1.0f / 127.0f)); y->qs[lane] = (int8_t) (int) fminf(fmaxf(__builtin_rintf(x * (m > 0.f ? __ocml_native_recip_f32(d) : 0.f)), -127.f), 127.f); if (lane == 0) { y->d = (_Float16) d; y->s = (_Float16) fin(sum); } }

__device__ __forceinline__ unsigned long long rtc() { unsigned long long v; asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) :: "memory"); return v; }
__device__ __forceinline__ unsigned long long cclk() { unsigned long long v; asm volatile("s_memtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) :: "memory"); return v; }
struct Cx { unsigned long long t0; Ctl* ctl; u32* err; int* sd; int tid, lane, wave, q, Jq; bool open; int steal; };
// the gate: phase q is complete.  false: cx.steal is a job of phase q that nobody had claimed (or -2: give up)
__device__ __forceinline__ bool pass(Cx& c) {
    if (!c.open) {
        if (c.wave == 0) {
            int dec = -1; u32 spin = 0; Ctl* k = c.ctl + c.q;
            for (;;) {
                const unsigned long long v = sld2(k);
                if ((int) (v >> 32) >= c.Jq) break;
                if (++spin > 100u && (int) (u32) v < c.Jq) {
                    int j = 0; if (c.lane == 0) j = (int) __hip_atomic_fetch_add(&k->next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    j = __builtin_amdgcn_readfirstlane(j); if (j < c.Jq) { dec = j; break; }
                }
                if (spin > 400000u) { dec = -2; break; }
            }
            if (c.tid == 0) *c.sd = dec;
        }
        lbar();
        c.steal = __builtin_amdgcn_readfirstlane(*c.sd);
        lbar();
        if (c.steal != -1) return false;
    }
#ifdef LP_PROF
    c.t0 = rtc();
#endif
    inv();
    return true;
}

// ---- the pending write, the per-stream norm, the q8 image of the normed streams: one job a (token, stream)
template <int T> __device__ __forceinline__ bool hc_norm(Cx& c, const Args& a, int h, int job, float* lds) {
    const int t = job >> 2, s = job & 3; const float* wn = a.hc[h].norm + s * 2048 + c.tid * 4; float4 g[2] = {ldf4(wn), ldf4(wn + 1024)}, r[2];
    if (!pass(c)) return false;
    if (T == 1 && h && a.commit)   // a kept token's conv history moves here, after every recurrence job has read it
#pragma nounroll
        for (int i = s * 2048 + c.tid; i < (s + 1) * 2048; i += 256) { float* q = a.hist + i * 3; const float u = q[1], v = q[2], x = a.qkv[i]; q[0] = u; q[1] = v; q[2] = x; }
    const size_t o = (size_t) t * 8192 + s * 2048 + c.tid * 4; float* R = a.R + o; r[0] = ldf4(R); r[1] = ldf4(R + 1024);
    if (h || a.apply0) {
        const float* bo = (h ? a.bo : a.bo_prev) + t * 2048 + c.tid * 4; const float4 b[2] = {ldf4(bo), ldf4(bo + 1024)}; const float gw = 2.0f * nsig((h ? a.inj[0] : a.inj_prev)[t * 4 + s] * 0.25f);
#pragma unroll
        for (int k = 0; k < 2; ++k) { r[k].x = fmaf(b[k].x, gw, r[k].x); r[k].y = fmaf(b[k].y, gw, r[k].y); r[k].z = fmaf(b[k].z, gw, r[k].z); r[k].w = fmaf(b[k].w, gw, r[k].w); *reinterpret_cast<float4*>(R + 1024 * k) = r[k]; }
    }
    const float sq = ws32(r[0].x * r[0].x + r[0].y * r[0].y + r[0].z * r[0].z + r[0].w * r[0].w + r[1].x * r[1].x + r[1].y * r[1].y + r[1].z * r[1].z + r[1].w * r[1].w);
    if (c.lane == 0) lds[c.wave] = sq;
    lbar();
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) tot += lds[k];
    const float rs = __ocml_native_rsqrt_f32(tot * (1.0f / 2048.0f) + a.eps);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float4 x = make_float4(r[k].x * rs * g[k].x, r[k].y * rs * g[k].y, r[k].z * rs * g[k].z, r[k].w * rs * g[k].w); const size_t i = o + 1024 * k;
        *reinterpret_cast<float4*>(a.xn + i) = x; const float m = wmax8(amax4(x)); *reinterpret_cast<u32*>(a.xnq + i) = q4(x, inv127(m)); if ((c.lane & 7) == 0) a.xnd[i >> 5] = m * (1.0f / 127.0f); }
    return true;
}
// ---- down: 8 rows of 8192 a job, one wave a 1024-column slab, the rows in registers, the tokens in a loop
template <int T> __device__ __forceinline__ bool hc_down(Cx& c, const Args& a, int h, int job, float* lds) {
    constexpr int U = 8; const HcW& w = a.hc[h]; const int col = c.wave * 1024 + c.lane * 32, blk = c.wave * 32 + c.lane, row0 = job * U;
    uint4 wa[U], wb[U]; float wd[U];
#pragma unroll
    for (int u = 0; u < U; ++u) { const int8_t* p = w.down + (size_t) (row0 + u) * 8192 + col; wa[u] = ldu4(p); wb[u] = ldu4(p + 16); wd[u] = w.sd[(size_t) (row0 + u) * 256 + blk]; }
    if (!pass(c)) return false;
    const int8_t* xp = a.xnq + col; const float* dp = a.xnd + blk; uint4 xa = ldu4(xp), xb = ldu4(xp + 16); float da = *dp;
#pragma nounroll
    for (int t = 0; t < T; ++t) {
        uint4 na = xa, nb = xb; float nd = da; xp += 8192; dp += 256; if (t + 1 < T) { na = ldu4(xp); nb = ldu4(xp + 16); nd = *dp; }
        float v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = (wd[u] * da) * (float) dot32(wa[u], wb[u], xa, xb);
        const float r = tsum<U>(v, c.lane); if (c.lane < U) lds[t * 64 + c.lane * 8 + c.wave] = r;
        xa = na; xb = nb; da = nd;
    }
    lbar();
    if (c.tid < 8 * T) { float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += lds[c.tid * 8 + k];
        a.lo[(c.tid >> 3) * 256 + row0 + (c.tid & 7)] = nsilu(s * 0.25f); }
    return true;
}
// ---- an inject row (bf16) a job, beside the down rows
template <int T> __device__ __forceinline__ bool hc_inj(Cx& c, const Args& a, int h, int row, float* lds) {
    const int col = c.wave * 1024 + c.lane * 32; uint4 w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = ldu4(a.hc[h].inj + (size_t) row * 8192 + col + 8 * k);
    if (!pass(c)) return false;
    const float* fp = a.xn + col;
#pragma nounroll
    for (int t = 0; t < T; ++t, fp += 8192) { float s = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) s = bf8(w[k], ldf4(fp + 8 * k), ldf4(fp + 8 * k + 4), s);
        s = ws32(s); if (c.lane == 0) lds[t * 8 + c.wave] = s; }
    lbar();
    if (c.tid < T) { float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += lds[c.tid * 8 + k];
        a.inj[h][c.tid * 4 + row] = s; }
    return true;
}
// ---- up: 64 output dims a job, 8 a wave, 8 lanes a stream's row; the mix over the 4 streams and its q8_1 image
template <int T> __device__ __forceinline__ bool hc_up(Cx& c, const Args& a, int h, int job, float* lds) {
    constexpr int U = 8; const HcW& w = a.hc[h]; const int s = c.lane >> 3, b = c.lane & 7, d0 = job * 64 + c.wave * U;
    uint4 wa[U], wb[U]; float wd[U];
#pragma unroll
    for (int u = 0; u < U; ++u) { const size_t row = (size_t) s * 2048 + d0 + u; const int8_t* p = w.up + row * 256 + b * 32; wa[u] = ldu4(p); wb[u] = ldu4(p + 16); wd[u] = w.su[row * 8 + b]; }
    if (!pass(c)) return false;
    u32* lq = reinterpret_cast<u32*>(lds); float* mx = lds + 72 * T;
#pragma nounroll
    for (int t = c.wave >> 1; t < T; t += 4) { const int i = (c.wave & 1) * 32 + c.lane; const float4 v = ldf4(a.lo + t * 256 + i * 4); const float m = wmax8(amax4(v)); lq[t * 72 + i] = q4(v, inv127(m)); if ((i & 7) == 0) lds[t * 72 + 64 + (i >> 3)] = m * (1.0f / 127.0f); }
    lbar();
    const float* xp = a.xn + s * 2048 + d0 + b; float x = *xp;
#pragma nounroll
    for (int t = 0; t < T; ++t) {
        xp += 8192; const float nx = t + 1 < T ? *xp : 0.f; const u32* l = lq + t * 72 + b * 8; const uint4 la = make_uint4(l[0], l[1], l[2], l[3]), lb = make_uint4(l[4], l[5], l[6], l[7]); const float ld = lds[t * 72 + 64 + b];
        float v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = (wd[u] * ld) * (float) dot32(wa[u], wb[u], la, lb);
        const bool o1 = (c.lane & 1) != 0, o2 = (c.lane & 2) != 0, o4 = (c.lane & 4) != 0; lev<1, 8>(v, o1); lev<2, 8>(v, o2); lev<4, 8>(v, o4);   // lane b: the gate of dim d0 + b, this stream
        float m = x * nsig(v[0]); m += dx<8>(m); m += dx<16>(m); m *= 0.25f;
        if (c.lane < 8) { a.mixed[t * 2048 + d0 + b] = m; mx[t * 64 + c.wave * 8 + b] = m; if (h == 0 && a.tap) a.tap[(size_t) t * a.tap_stride + d0 + b] = m; }
        x = nx;
    }
    lbar();
#pragma nounroll
    for (int k = c.wave; k < 2 * T; k += 8) { const int t = k >> 1, bl = k & 1; q81(a.xq[h] + t * 64 + job * 2 + bl, mx[t * 64 + bl * 32 + c.lane], c.lane); }
    return true;
}
// ---- sideways GEMV over the rows of one or two matrices that share the input: 8 / S row teams a group, rows split evenly in steps of U
template <int FMT, int T, int S, int U, int N1, int N2> __device__ __forceinline__ bool gemv(Cx& c, int job, const uint8_t* w1, float* y1, const uint8_t* w2, float* y2, const Q81* x, int n_in, float* lds) {
    constexpr int G = 8 / S, NT = NG * G, Q = (N1 + N2) / U, RR = (Q + NT - 1) / NT * U, NV = p2(U * T); constexpr bool KQ = FMT == 13 || FMT == 12, ONE = FMT == 23 || FMT == 8;
    const int slab = c.wave % S, grp = c.wave / S, team = job * G + grp, sub = c.lane & 7, sb = slab * 4 + (c.lane >> 3), q0 = team * Q / NT, q1_ = (team + 1) * Q / NT; const size_t rb = (size_t) (n_in >> 8) * Fm<FMT>::B;
    w1 += (size_t) sb * Fm<FMT>::B; w2 += (size_t) sb * Fm<FMT>::B; auto at = [&](int q) { return q * U < N1 ? w1 + (size_t) (q * U) * rb : w2 + (size_t) (q * U - N1) * rb; };
    int ba, la, bb, lb; where<FMT>(sub, ba, la, bb, lb);
    Raw raw[U]; const uint8_t* p = at(q0);
#pragma unroll
    for (int u = 0; u < U; ++u) raw[u] = fetch<FMT>(p + (size_t) u * rb, sub);
    if (!pass(c)) return false;
    uint4 xa[T], xb[T]; float da[T], db[T], ms[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { const Q81* xc = x + (size_t) t * (n_in >> 5) + sb * 8; xa[t] = ldu4(xc[ba].qs + 16 * la); xb[t] = ldu4(xc[bb].qs + 16 * lb); da[t] = (float) xc[ba].d; db[t] = ONE ? da[t] : (float) xc[bb].d; }
    if constexpr (KQ) {
#pragma unroll
        for (int t = 0; t < T; ++t) { const Q81& q = (x + (size_t) t * (n_in >> 5) + sb * 8)[ba + (sub & 1)]; const uint4 one = make_uint4(0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u); ms[t] = (float) dot32(one, one, ldu4(q.qs), ldu4(q.qs + 16)) * (float) q.d; } }
    float* o = lds + c.wave * RR * T;
#pragma nounroll
    for (int q = q0;;) {
        float v[NV];
#pragma unroll
        for (int u = 0; u < U; ++u) { const Dec d = decode<FMT>(raw[u], sub);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int sa = dot4(d.wa[0], xa[t].x, 0); sa = dot4(d.wa[1], xa[t].y, sa); sa = dot4(d.wa[2], xa[t].z, sa); sa = dot4(d.wa[3], xa[t].w, sa);
                int s2 = dot4(d.wb[0], xb[t].x, ONE ? sa : 0); s2 = dot4(d.wb[1], xb[t].y, s2); s2 = dot4(d.wb[2], xb[t].z, s2); s2 = dot4(d.wb[3], xb[t].w, s2);
                float f; if constexpr (ONE) f = (float) s2 * (d.fa * da[t]); else f = fmaf((float) s2, d.fb * db[t], (float) sa * (d.fa * da[t])); if constexpr (KQ) f = fmaf(-d.ga, ms[t], f); v[u * T + t] = f; } }
#pragma unroll
        for (int k = U * T; k < NV; ++k) v[k] = 0.f;
        ++q; if (q < q1_) { p = at(q);
#pragma unroll
            for (int u = 0; u < U; ++u) raw[u] = fetch<FMT>(p + (size_t) u * rb, sub); }
        const float r = tsum<NV>(v, c.lane); if (c.lane < U * T) o[c.lane] = r;
        o += U * T; if (q >= q1_) break;
    }
    lbar();
    const int nr = (q1_ - q0) * U;
#pragma nounroll
    for (int i = slab * 32 + c.lane; i < nr * T; i += S * 32) { const int r = i / T, t = i - r * T, row = q0 * U + r; float s = 0.f;
#pragma unroll
        for (int k = 0; k < S; ++k) s += lds[(grp * S + k) * RR * T + i];
        if (row < N1) y1[(size_t) t * N1 + row] = s; else y2[(size_t) t * N2 + row - N1] = s; }
    return true;
}
// ---- conv, the q / k norms, the a / b rows, the recurrence, the output norm and its q8_1 image: one job a value head
template <int R0, int N> struct Rows {   // 16 rows whose k (q) values sit across the lanes of one register
    __device__ static __forceinline__ float dot(const float* s, float k, float v) { v = fmaf(share<N>(k), s[R0 + N], v); if constexpr (N < 15) return Rows<R0, N + 1>::dot(s, k, v); else return v; }
    __device__ static __forceinline__ float step(float* s, float k, float q, float g, float dl, float o) { s[R0 + N] = fmaf(share<N>(k), dl, g * s[R0 + N]); o = fmaf(share<N>(q), s[R0 + N], o); if constexpr (N < 15) return Rows<R0, N + 1>::step(s, k, q, g, dl, o); else return o; }
};
template <int T> __device__ __forceinline__ bool rec(Cx& c, const Args& a, int head, float* lds) {
    constexpr int S = 128, HVN = 32, QK = 2048, C = 8192, RP = 64;
    const int col = c.tid & 127, half = c.tid >> 7, w4 = c.wave & 3, qh = STRATA_GDN_QH(head, 16, 32); const bool own = head == LP_OWNER(qh);
    float s[RP]; float* base = a.state + ((size_t) (half * RP) * HVN + head) * S + col;
#pragma unroll
    for (int r = 0; r < RP; ++r) s[r] = base[(size_t) r * HVN * S];
    const uint16_t* wr = (half ? a.wb : a.wa) + (size_t) head * 2048 + col * 16; const uint4 g0 = ldu4(wr), g1 = ldu4(wr + 8);
    const int c1 = half ? QK + qh * S + col : qh * S + col, c2 = 2 * QK + head * S + col; const float4 k1 = ldf4(a.wconv + c1 * 4), k2 = ldf4(a.wconv + c2 * 4);
    float h1[3], h2[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) { h1[j] = a.hist[c1 * 3 + j]; h2[j] = a.hist[c2 * 3 + j]; }
    if (!pass(c)) return false;
    // a token's LDS: q, k, v, z (128 each), the output sums (256), 8 + 8 wave sums, 4 norm sums, exp(gate), beta
    constexpr int L = 4 * S + 2 * S + 22; float* rk = lds + L * T;
    struct In { float x1, x2, z; float4 m[4]; }; auto load = [&](int t) { In i; i.x1 = a.qkv[(size_t) t * C + c1]; i.x2 = a.qkv[(size_t) t * C + c2]; i.z = a.z[(size_t) t * 4096 + head * S + col]; const float* m = a.mixed + t * 2048 + col * 16;
#pragma unroll
        for (int k = 0; k < 4; ++k) i.m[k] = ldf4(m + 4 * k); return i; };
    In cur = load(0);
#pragma nounroll
    for (int t = 0; t < T; ++t) {
        In nx = cur; if (t + 1 < T) nx = load(t + 1);
        const float y1 = nsilu(h1[0] * k1.x + h1[1] * k1.y + h1[2] * k1.z + cur.x1 * k1.w), y2 = nsilu(h2[0] * k2.x + h2[1] * k2.y + h2[2] * k2.z + cur.x2 * k2.w);
        h1[0] = h1[1]; h1[1] = h1[2]; h1[2] = cur.x1; h2[0] = h2[1]; h2[1] = h2[2]; h2[2] = cur.x2;
        float* l = lds + t * L; l[half * S + col] = y1; if (half) l[3 * S + col] = cur.z; else l[2 * S + col] = y2;
        float v[2] = {y1 * y1, bf8(g1, cur.m[2], cur.m[3], bf8(g0, cur.m[0], cur.m[1], 0.f))}; const float r = tsum<2>(v, c.lane); if (c.lane < 2) l[6 * S + c.lane * 8 + c.wave] = r;
        cur = nx;
    }
    lbar();
#pragma nounroll
    for (int t = 0; t < T; ++t) {
        float* l = lds + t * L; const float* n = l + 6 * S + half * 4; const float y1 = l[half * S + col] * __ocml_native_rsqrt_f32(n[0] + n[1] + n[2] + n[3] + a.eps); l[half * S + col] = y1;
        if (own) a.h[(size_t) t * C + c1] = y1; if (half == 0) a.h[(size_t) t * C + c2] = l[2 * S + col];
        if (c.tid == t) { const float* g = l + 6 * S + 8; const float v = g[0] + g[1] + g[2] + g[3] + a.dt[head], ga = (v > 20.0f ? v : log1pf(__expf(v))) * a.ssa[head], be = nsig(g[4] + g[5] + g[6] + g[7]); l[6 * S + 20] = __expf(ga); l[6 * S + 21] = be; a.gate[t * HVN + head] = ga; a.beta[t * HVN + head] = be; }
    }
    lbar();
#pragma nounroll
    for (int t = 0; t < T; ++t) {
        float* l = lds + t * L; float *r2 = rk + (t & 1) * 2 * S; const float eg = l[6 * S + 20], be = l[6 * S + 21]; float k[4], q[4], kv = 0.f, o = 0.f; const int e = half * RP + (c.lane & 15);
#pragma unroll
        for (int j = 0; j < 4; ++j) { k[j] = l[S + e + 16 * j]; q[j] = l[e + 16 * j]; }
        kv = Rows<48, 0>::dot(s, k[3], Rows<32, 0>::dot(s, k[2], Rows<16, 0>::dot(s, k[1], Rows<0, 0>::dot(s, k[0], kv))));
        r2[half * S + col] = kv;
        lbar();
        const float dl = (l[2 * S + col] - eg * (r2[col] + r2[S + col])) * be;
        o = Rows<0, 0>::step(s, k[0], q[0], eg, dl, o); o = Rows<16, 0>::step(s, k[1], q[1], eg, dl, o); o = Rows<32, 0>::step(s, k[2], q[2], eg, dl, o); o = Rows<48, 0>::step(s, k[3], q[3], eg, dl, o);
        l[4 * S + half * S + col] = o;
    }
    lbar();
#pragma nounroll
    for (int t = half; t < T; t += 2) { float* l = lds + t * L; const float oc = (l[4 * S + col] + l[5 * S + col]) * 0.08838834764831845f, n = ws32(oc * oc); l[4 * S + col] = oc; if (c.lane == 0) l[6 * S + 16 + w4] = n; }
    lbar();
    const float gm = a.gamma[col];
#pragma nounroll
    for (int t = half; t < T; t += 2) { const float *l = lds + t * L, *n = l + 6 * S + 16; q81(a.yq + t * 128 + head * 4 + w4, l[4 * S + col] * __ocml_native_rsqrt_f32((n[0] + n[1] + n[2] + n[3]) * (1.0f / 128.0f) + a.eps) * gm * nsig(l[3 * S + col]), c.lane); }
    if (T == 1 && a.commit) {
#pragma unroll
        for (int r = 0; r < RP; ++r) base[(size_t) r * HVN * S] = s[r]; }
    return true;
}

template <int T> __global__ void __launch_bounds__(256) prog_kernel(Args a) {
    __shared__ float lds[790 * T + 512]; __shared__ int sd[4];
    Cx c; c.ctl = a.ctl; c.err = a.err; c.sd = sd; c.tid = threadIdx.x; c.lane = c.tid & 31; c.wave = c.tid >> 5; c.steal = -1;
    auto J = [](int p) { return p == P_N0 || p == P_N1 ? 4 * T : p == P_QZ || p == P_OUT ? NG : p == P_D0 || p == P_D1 ? 36 : 32; };
    auto claim = [&](int p) { int j = 0; if (c.tid == 0) { j = (int) __hip_atomic_fetch_add(&a.ctl[p].next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); } return j; };
    auto cast = [&](int v) { if (c.tid == 0) sd[1] = v; lbar(); v = __builtin_amdgcn_readfirstlane(sd[1]); lbar(); return v; };
    const int first = a.first, last = a.last;
    int p = first, job = cast(claim(first)), held = -1, rp = -1, rj = 0, rh = -1;
    for (;;) {
        if (job < J(p)) {
            int nx = held; const bool ahead = held < 0 && p < last; if (ahead) nx = claim(p + 1);
            c.open = p == first || rp >= 0; c.q = p - 1; c.Jq = J(p - 1); c.steal = -1;
            bool ok = true;
            switch (p) {
                case P_N0: case P_N1: ok = hc_norm<T>(c, a, p == P_N1, job, lds); break;
                case P_D0: case P_D1: ok = job < 32 ? hc_down<T>(c, a, p == P_D1, job, lds) : hc_inj<T>(c, a, p == P_D1, job - 32, lds); break;
                case P_U0: case P_U1: ok = hc_up<T>(c, a, p == P_U1, job, lds); break;
                case P_QZ: ok = gemv<13, T, 2, 4, 8192, 4096>(c, job, a.wqkv, a.qkv, a.wz, a.z, a.xq[0], 2048, lds); break;
                case P_REC: ok = rec<T>(c, a, job, lds); break;
                default: ok = gemv<8, T, 4, 2, 2048, 0>(c, job, a.wout, a.bo, a.wout, a.bo, a.yq, 4096, lds); break;
            }
            if (ok) { sbar();
#ifdef LP_PROF
                { const unsigned long long t1 = rtc(), k1 = cclk(); if (c.tid == 0 && a.prof) { unsigned long long* q = a.prof + (p * NG + job) * 4; q[0] = c.t0; q[1] = t1; q[2] = k1; } }
#endif
                if (c.tid == 0) (void) __hip_atomic_fetch_add(&a.ctl[p].done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
            if (ahead) held = cast(nx);
            if (!ok) {
                if (c.steal == -2) { if (c.tid == 0 && a.err) *a.err = 0x100u + p; return; }
                rp = p; rj = job; rh = held; p = p - 1; job = c.steal; held = 0x7fffffff; continue;   // run the orphan, then come back
            }
            if (rp >= 0) { p = rp; job = rj; held = rh; rp = -1; continue; }
        }
        if (p == last) { job = cast(claim(last)); held = -1; if (job >= J(last)) return; continue; }   // the claim is the test: a look by each wave on its own can split the group
        if (held < 0) held = cast(claim(p + 1));
        ++p; job = held; held = -1;
    }
}
inline void launch(const Args& a, int T, hipStream_t s) {
    switch (T) {
#define LP_C(t) case t: prog_kernel<t><<<NG, 256, 0, s>>>(a); break;
        LP_C(1) LP_C(2) LP_C(3) LP_C(4) LP_C(5) LP_C(6) LP_C(7) default: prog_kernel<8><<<NG, 256, 0, s>>>(a); break;
#undef LP_C
    }
}
}  // namespace strata::kernels::side::lp
