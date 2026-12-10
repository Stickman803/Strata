// dp2.h - the DFlash2 drafter's round, second program (RDNA2, wave32): the context update and the five block layers in one launch of 40 groups.
// rdna_side_dfprog.cuh (the first one) took 1,030 us for 172 MB: 14 phases a layer, attention in floats, nobody reading ahead.  Here:
//  - Fixed roles.  All 40 groups check in (0.5 ms, else everybody leaves, *bad is set and the first program, launched behind, runs the round).  No claims.
//    They fill the card's registers, so nothing that waits may come before them: *seen tells the host they are in (then it launches the next window).
//  - 8 phases a layer.  A norm's factor is a scalar a row, so codes are made from the unnormed values and the factor joins at the reader, from each
//    32-block's sum of squares; a group that makes the rows c of a matrix also convolves, adds and quantizes columns c.
//  - The rings have a copy of their own: keys as int8 (128 bytes and two scales), values as halfs, two slots side by side.  Scores are integer dots against
//    scalar registers (a lane is a key), value sums are fdot2 (a lane is 4 dims).  A slot whose tag differs from the copy's is converted at a round's start.
//  - Waves 1 .. PFW of a waiting group read the weights ahead, in the order of use.
// Fixed shape: hidden 2048, inter 6144, 16 heads / 2 K/V heads x 128, conv groups of 16, 5 layers, 5 taps, 8 block rows, 2064 ring slots, tiled Q4_0.
#pragma once
extern "C" { __device__ float __ocml_native_exp_f32(float); __device__ float __ocml_native_recip_f32(float); __device__ float __ocml_native_rsqrt_f32(float); }
namespace strata::kernels::side::dq {
constexpr int N = 2048, I = 6144, TN = 10240, NL = 5, NG = 40, SLOT = 2064, KEYS = SLOT + 8, NCH = 17, PFW = 2, NPH = 3 + 8 * NL + 1, IN = NPH;
struct Ctl { u32 done, pad[15]; };
struct Seg { unsigned long long base; u32 at, bytes; };
struct Pf { u32 x, y; };
struct LW {
    const uint8_t *kp[2], *q, *k, *v, *o, *gate, *up, *down;      // tiled Q4_0: the nibble plane, its fp16 scales right behind
    const float *base[2], *g_in, *g_post, *g_next, *gq, *gk;      // [4][2048] conv taps; this layer's input norm, its second norm, the next layer's (or the final) norm
    float *kring, *vring;                                         // the engine's rings [2][2064][128], kept up to date
    int8_t* k8; float4* kf; u32* v16;                             // the copies: [2][2072][128] codes, [2][2072] {d, s} a half; [2][1036][128] pairs of halfs.  The last 8 keys are the block's
};
struct Run {
    const LW* lw; Ctl* ctl; u32 *err, *bad; unsigned long long* prof; volatile int32_t* seen;
    const float* taps; const int32_t* np;                         // [8][10240]; how many of them are new (< 0: no round)
    int8_t* c8; float* cd;                                        // the taps' codes [8][10240], [8][320]
    int8_t* f8; float *fu, *fd;                                   // the context rows' codes [8][2048], their scales [8][64] before and after the norm (f8 and fd: what the engine logs)
    const uint8_t* fc; const float* g_hidden; const int32_t *pos_ctx, *anchor_pos, *epoch; const float *rt_ctx, *rt_blk; long long *tag, *mtag;
    float *h, *fn; int8_t *x8, *y8, *m8; float *xd, *yd, *md;     // [8][2048], [8][2048]; codes [8][2048] x 2, [8][6144]
    float *ps, *pc;                                               // [8][64]: a 32-block's sum of squares, block rows and context rows
    int8_t* q8; float4* qf; u32* po; float2* pm;                  // queries [8][16][128], {d, s} x 2; a chunk's value sums [17][2][64][64] pairs of halfs, {max, sum}
    const Seg* seg; const Pf* pfs; u32 look, pfe; float eps; int window, look_blk, nl;
};
typedef const __attribute__((address_space(4))) Run KRun; typedef const __attribute__((address_space(4))) LW KLW; typedef const __attribute__((address_space(4))) Seg KSeg; typedef __attribute__((address_space(3))) float LF;
typedef u32 S16 __attribute__((ext_vector_type(16))); typedef const __attribute__((address_space(4))) S16 KS16; typedef u32 U4 __attribute__((ext_vector_type(4))); typedef float F4 __attribute__((ext_vector_type(4))); typedef const __attribute__((address_space(4))) F4 KF4; typedef const __attribute__((address_space(4))) Pf KPf;
typedef _Float16 H2 __attribute__((ext_vector_type(2))); typedef __attribute__((address_space(1))) char GM;
#define DQ_FN static __device__ __attribute__((noinline, not_tail_called))
#define DQ_I __device__ __forceinline__
DQ_I uint4 sld4(const void* p) { uint4 v; asm volatile("s_load_dwordx4 %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory"); return v; }
DQ_I void inv() { asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory"); }
DQ_I void lbar() { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); }
DQ_I void sbar() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); }
DQ_I unsigned long long rtc() { unsigned long long v; asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) :: "memory"); return v; }
DQ_I int rfl(int v) { return __builtin_amdgcn_readfirstlane(v); }
template <class P> DQ_I unsigned long long rflp(P* p) { const unsigned long long v = (unsigned long long) p; return (unsigned long long) (u32) rfl((int) (u32) v) | (unsigned long long) (u32) rfl((int) (u32) (v >> 32)) << 32; }
template <int B> DQ_I float dx(float v) {   // the value of lane ^ B
    const int i = __builtin_bit_cast(int, v);
    if constexpr (B == 16) return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, i, 0x76543210, 0xfedcba98, false, false)); else return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, i, 0x160 + B, 0xf, 0xf, false)); }
DQ_I float ws32(float v) { v += dx<1>(v); v += dx<2>(v); v += dx<4>(v); v += dx<8>(v); v += dx<16>(v); return v; }
DQ_I float wmax16(float v) { v = fmaxf(v, dx<1>(v)); v = fmaxf(v, dx<2>(v)); v = fmaxf(v, dx<4>(v)); return fmaxf(v, dx<8>(v)); }
DQ_I float wmax32(float v) { v = wmax16(v); return fmaxf(v, dx<16>(v)); }
template <int B, int M> DQ_I void lev(float* v, bool o) {
#pragma unroll
    for (int i = 0; i < M; i += 2 * B) { const float a = v[i], b = v[i + B]; v[i] = (o ? b : a) + dx<B>(o ? a : b); } }
template <int M> DQ_I float tsum(float* v, int lane) {   // lane k: the wave's sum of v[k % M]
    if constexpr (M > 1) lev<1, M>(v, (lane & 1) != 0); if constexpr (M > 2) lev<2, M>(v, (lane & 2) != 0); if constexpr (M > 4) lev<4, M>(v, (lane & 4) != 0); if constexpr (M > 8) lev<8, M>(v, (lane & 8) != 0); if constexpr (M > 16) lev<16, M>(v, (lane & 16) != 0);
    float r = v[0]; if constexpr (M <= 8) r += dx<8>(r); if constexpr (M <= 16) r += dx<16>(r); return r; }
template <class V> DQ_I V ld(const void* b, u32 o, int imm = 0) { return *reinterpret_cast<const V*>((const char*) (GM*) b + (size_t) o + imm); }
template <class V> DQ_I void st(void* b, u32 o, V v, int imm = 0) { *reinterpret_cast<V*>((char*) (GM*) b + (size_t) o + imm) = v; }
DQ_I u32 opq(u32 v) { asm("" : "+v"(v)); return v; }
DQ_I float hfl(u32 x) { return (float) __builtin_bit_cast(_Float16, (uint16_t) x); }
DQ_I u32 h2(float a, float b) { const H2 v = {(_Float16) a, (_Float16) b}; return __builtin_bit_cast(u32, v); }
DQ_I float fd2(u32 a, u32 b, float s) { return __builtin_amdgcn_fdot2(__builtin_bit_cast(H2, a), __builtin_bit_cast(H2, b), s, false); }
DQ_I float inv127(float m) { return m > 0.f ? 127.0f * __ocml_native_recip_f32(m) : 0.f; }
DQ_I int q1(float x, float id) { return (int) __builtin_rintf(x * id); }
DQ_I void qb(float v, int8_t* x, u32 at, float* d, u32 di, int lane) { const float m = wmax32(fabsf(v)); st<int8_t>(x, at + lane, (int8_t) q1(v, inv127(m))); if (lane == 0) st<float>(d, di * 4, m * (1.0f / 127.0f)); }   // a 32-block to codes and a scale

DQ_I int jobs(int ph) { if (ph >= 3 && ph < NPH - 1) return (int) (0x2028202020222820ull >> (8 * ((ph - 3) & 7))) & 255; return ph == 0 ? 40 : ph == 2 ? 21 : 32; }   // A 32, B 40, C 34, D 32, E 32, F 32, G 40, H 32
// every job of phase ph - 1 is done.  sd[0]: ph * 4 + 1 not yet, + 2 open; sd[1]: the group; sd[4 ..]: how far each reading wave has come
DQ_FN void gate(int tid, int ph_, KRun* run_, LF* lds_) {
    const int ph = rfl(ph_); KRun& r = *(KRun*) rflp(run_); volatile int* sd = (volatile int*) (float*) lds_;
    if (tid < 32) {
        u32 k = 0; const int J = jobs(ph - 1);
#pragma nounroll
        while ((int) sld4(r.ctl + ph - 1).x < J) { if (k == 0u && tid == 0) sd[0] = ph * 4 + 1; if (++k > 3000000u || ((k & 1023u) == 0u && sld4(r.err).x)) { if (tid == 0) *r.err = 0x100u + ph; break; } }
        if (tid == 0) sd[0] = ph * 4 + 2;
    } else if (tid < 32 + 32 * PFW && r.seg) {
        const int w = rfl(tid >> 5) - 1, lane = tid & 31; const u32 k = rfl(sd[1]) * PFW + w; KPf& t0 = ((KPf*) r.pfs)[ph]; KSeg* g = (KSeg*) r.seg + t0.y; u32 pos = rfl(sd[4 + w]), end = t0.x + r.look, sink = 0; if (pos < t0.x) pos = t0.x; if (end > r.pfe) end = r.pfe; int f;
#pragma nounroll
        while ((f = rfl(sd[0])) < ph * 4 + 1) {}
#pragma nounroll
        while (f == ph * 4 + 1 && pos < end) {
            const u32 c = pos * (NG * PFW) + k;
#pragma nounroll
            while (c >= g[1].at) ++g;
            const u32 m = g->bytes - 4, o = (c - g->at) * 4096 + lane * 128; asm volatile("global_load_dword %0, %1, %2\n\ts_waitcnt vmcnt(1)" : "+v"(sink) : "v"(o < m ? o : m), "s"(g->base) : "memory");
            ++pos; f = rfl(sd[0]); }
        asm volatile("s_waitcnt vmcnt(0)" :: "v"(sink) : "memory"); if (lane == 0) sd[4 + w] = pos; }
    lbar(); inv();
}
// 4 x steps rows of a tiled Q4_0 matrix (rows x K) from row on, against the 8 columns of one 1024-wide slab of activations: out[(4 step + u) * 8 + column]
// First the gate of phase ph (0: none).  t: six rows of floats the caller's tail needs (64 of each: entries lane and 32 + lane), asked for behind the weights and handed back.
struct T12 { float v[6][2]; };
__forceinline__ __device__ float max3(float a, float b, float c) { asm("v_max3_f32 %0, %0, %1, %2" : "+v"(a) : "v"(b), "v"(c)); return a; }
DQ_FN T12 march(int tid, int ph, KRun* run_, LF* lds_, const uint8_t* w_, int rows_, const int8_t* x_, const float* d_, int K_, int slab_, int row_, int steps_, LF* out_, const float* t0, const float* t1, const float* t2, const float* t3, const float* t4, const float* t5) {
    if (rfl(ph)) gate(tid, ph, run_, lds_);
    const int lane = tid & 31, slab = rfl(slab_), steps = rfl(steps_); const uint8_t* w = (const uint8_t*) rflp(w_); const int8_t* x = (const int8_t*) rflp(x_); const float* d = (const float*) rflp(d_); const u32 K = rfl(K_); u32 row = rfl(row_), oo = (u32) lane * 4;
    const u32 s2 = slab * 2 + (lane >> 4), lo = opq(s2 * 2048 + (lane & 15) * 16), ls = opq((u32) rfl(rows_) * (K >> 1) + s2 * 256 + (lane & 15) * 2), xo = (slab * 32 + lane) * 32, xe = (slab * 32 + lane) * 4; char* out = (char*) (float*) out_;
    uint4 a[4], b[4]; u32 da[4], db[4], X[8][8]; float xs[8];
    auto get = [&](uint4* q, u32* e, u32 rw) { const u32 g = rw >> 3, o = opq(g * 4 * K + (rw & 4) * 256 + lo), p = opq(g * (K >> 1) + (rw & 4) * 32 + ls);
#pragma unroll
        for (int u = 0; u < 4; ++u) { q[u] = ld<uint4>(w, o, u * 256); e[u] = ld<uint16_t>(w, p, u * 32); } };
    get(a, da, row);
#pragma unroll
    for (int c = 0; c < 8; ++c) { const u32 o = opq(c * K + xo); const uint4 p = ld<uint4>(x, o), q = ld<uint4>(x, o, 16); xs[c] = ld<float>(d, c * (K >> 3) + xe); X[c][0] = p.x; X[c][1] = p.y; X[c][2] = p.z; X[c][3] = p.w; X[c][4] = q.x; X[c][5] = q.y; X[c][6] = q.z; X[c][7] = q.w; }
    T12 T; { const float* t[6] = {t0, t1, t2, t3, t4, t5};
#pragma unroll
        for (int i = 0; i < 6; ++i) { const float* p = (const float*) rflp(t[i]); T.v[i][0] = ld<float>(p, lane * 4); T.v[i][1] = ld<float>(p, lane * 4, 128); } }
#pragma nounroll
    for (int s = 0; s < steps; ++s) {
        if (s + 1 < steps) row += 4; get(b, db, row); float v[32];
#pragma unroll
        for (int u = 0; u < 4; ++u) { const float dw = hfl(da[u]) * 0.0625f; const u32 q[4] = {a[u].x, a[u].y, a[u].z, a[u].w}; int wl[4], wh[4];   // code - 8 as a signed nibble, in a byte's upper half: 16 times the weight
#pragma unroll
            for (int k = 0; k < 4; ++k) { const u32 t = q[k] ^ 0x88888888u; wl[k] = (int) ((t << 4) & 0xf0f0f0f0u); wh[k] = (int) (t & 0xf0f0f0f0u); }
#pragma unroll
            for (int c = 0; c < 8; ++c) { int i = dot4(wl[0], X[c][0], 0); i = dot4(wh[0], X[c][1], i); i = dot4(wl[1], X[c][2], i); i = dot4(wh[1], X[c][3], i); i = dot4(wl[2], X[c][4], i); i = dot4(wh[2], X[c][5], i); i = dot4(wl[3], X[c][6], i); i = dot4(wh[3], X[c][7], i); v[u * 8 + c] = (dw * xs[c]) * (float) i; } }
        *(float*) (out + oo) = tsum<32>(v, lane); oo += 128;
#pragma unroll
        for (int u = 0; u < 4; ++u) { a[u] = b[u]; da[u] = db[u]; }
    }
    return T;
}
#define DQ_N6 r.ps, r.ps, r.ps, r.ps, r.ps, r.ps
// a key (its 4 values in this lane: dims lane + 32 i) as codes: the two halves are dims 32 j .. + 31 with 64 + 32 j .. + 31, as the block's groups make them
DQ_I void key8(KLW& w, int kv, u32 slot, const float* o, float eps, int lane) {
    const u32 e = kv * KEYS + slot; float2 f[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) { const float m = wmax32(fmaxf(fabsf(o[j]), fabsf(o[j + 2]))), id = inv127(m); st<int8_t>(w.k8, e * 128 + lane, (int8_t) q1(o[j], id), j * 64); st<int8_t>(w.k8, e * 128 + lane, (int8_t) q1(o[j + 2], id), j * 64 + 32); f[j] = make_float2(m * (1.0f / 127.0f), j ? 0.0f : 128.0f * (1.0f - eps)); }
    if (lane == 0) st<float4>(w.kf, e * 16, make_float4(f[0].x, f[0].y, f[1].x, f[1].y)); }
DQ_I void val16(KLW& w, int kv, u32 slot, const float* o, int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) st<_Float16>(w.v16, ((kv * (KEYS / 2) + (slot >> 1)) * 128 + lane) * 4 + (slot & 1) * 2, (_Float16) o[i], i * 128); }
// a slot others have written: its rows into the copies
DQ_FN void mirror(int tid, int slot_, KRun* run_) {
    KRun& r = *(KRun*) rflp(run_); const int slot = rfl(slot_), lane = tid & 31;
#pragma nounroll
    for (int i = 0; i < 2 * NL; ++i) { KLW& w = ((KLW*) r.lw)[i >> 1]; const int kv = i & 1; const u32 o = ((kv * SLOT + slot) * 128 + lane) * 4; float k[4], v[4]; const float *kr = w.kring, *vr = w.vring;
#pragma unroll
        for (int j = 0; j < 4; ++j) { k[j] = ld<float>(kr, o, j * 128); v[j] = ld<float>(vr, o, j * 128); }
        key8(w, kv, slot, k, r.eps, lane); val16(w, kv, slot, v, lane); }
    if (lane == 0) st<long long>(r.mtag, slot * 8, ld<long long>(r.tag, slot * 8));
}

constexpr int L_FIN = 16, L_RS = 80, L_B = 96, L_S = L_B, L_P = L_S + 64 * 128, L_M = L_P + 64 * 64, LDSN = L_M + 256;
__global__ void __launch_bounds__(256) dq_kernel(Run) {
    __shared__ __align__(16) float lds[LDSN]; KRun* run = (KRun*) __builtin_amdgcn_kernarg_segment_ptr(); KRun& r = *run; LF* l3 = (LF*) lds; int* sd = (int*) lds; float* B = lds + L_B;
    const int tid = threadIdx.x, lane = tid & 31, wave = rfl(tid >> 5), gi = blockIdx.x, n = rfl(*r.np); const float eps = r.eps; if (n < 0) return;
    if (tid < 16) sd[tid] = tid == 1 ? gi : 0; lbar();
    if (tid == 0) { u32* w = &r.ctl[IN].done; (void) __hip_atomic_fetch_add(w, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); const unsigned long long t0 = rtc(); int all = 0;
#pragma nounroll
        for (;;) { u32 v = __hip_atomic_load(w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); if ((v & 0xffffu) >= (u32) NG || (v >> 16)) { all = v == (u32) NG; break; }
            if (rtc() - t0 > 50000ull) (void) __hip_atomic_compare_exchange_strong(w, &v, v | 0x10000u, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
        if (!all) *r.bad = 1u; else if (gi == 0 && r.seen) *r.seen = 1; sd[8] = all; }
    lbar(); if (!rfl(sd[8])) return;
    auto tell = [&](int ph) { sbar();
#ifdef DP_PROF
        { const unsigned long long t1 = rtc(); if (tid == 0 && r.prof) r.prof[ph * 64 + gi] = t1; }
#endif
        if (tid == 0) (void) __hip_atomic_fetch_add(&r.ctl[ph].done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); };
#ifdef DP_PROF
#define DQ_T(k) if (lm == 4) { const unsigned long long t_ = rtc(); if (tid == 0 && r.prof) r.prof[(NPH + 1 + (k)) * 64 + gi] = t_; }
#else
#define DQ_T(k)
#endif
    auto rms = [&](const float* p) { const u32 o = (wave * 64 + lane) * 4; return __ocml_native_rsqrt_f32(ws32(ld<float>(p, o) + ld<float>(p, o, 128)) * (1.0f / N) + eps); };   // a row's factor from its blocks' sums (wave = row)
    auto sum2 = [&](int at, int half, int x, int b) { return B[at + x * 8 + b] + B[at + half + x * 8 + b]; };
    {   // 0: the taps' codes, the embeddings' sums and codes, slots others have written
        const u32 bl = gi * 8 + wave; float v[8]; const float* tp = r.taps;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = ld<float>(tp, (k * TN + bl * 32 + lane) * 4);
#pragma nounroll
        for (u32 j = bl; j < 512; j += 320) { const u32 b = j >> 6, c = (j & 63) * 32; const float x = ld<float>(r.h, (b * N + c + lane) * 4), g = ld<float>(((KLW*) r.lw)->g_in, (c + lane) * 4), s = ws32(x * x); if (lane == 0) st<float>(r.ps, j * 4, s); qb(x * g, r.x8, b * N + c, r.xd, j, lane); }
        int8_t* c8 = r.c8; float* cd = r.cd;
#pragma unroll
        for (int k = 0; k < 8; ++k) qb(v[k], c8, k * TN + bl * 32, cd, k * 320 + bl, lane);
        if (tid < 64) { const int sl = gi + NG * tid, s1 = sl < SLOT ? sl : 0; const long long a = ld<long long>(r.tag, s1 * 8), b = ld<long long>(r.mtag, s1 * 8); bool need = sl < SLOT && a != b;
#pragma nounroll
            for (u32 m; (m = __builtin_amdgcn_ballot_w32(need)) != 0u;) { const int f = __builtin_ctz(m); mirror(tid, gi + NG * (wave * 32 + f), run); if (lane == f) need = false; } }
        tell(0);
    }
    if (gi < 32) {   // 1: fc, 64 rows a group, 10 slabs: each wave one whole slab and a quarter of another
        const T12 T = march(tid, 1, run, l3, r.fc, N, r.c8, r.cd, TN, wave, 64 * gi, 16, (LF*) (B + wave * 512), r.g_hidden + 64 * gi, r.ps, r.ps, r.ps, r.ps, r.ps); (void) march(tid, 0, run, l3, r.fc, N, r.c8, r.cd, TN, 8 + (wave >> 2), 64 * gi + 16 * (wave & 3), 4, (LF*) (B + (8 + (wave >> 2)) * 512 + (wave & 3) * 128), DQ_N6); lbar();
#pragma unroll
        for (int k = 0; k < 2; ++k) { const u32 c = 64 * gi + 32 * k, bl = wave * 64 + 2 * gi + k; float y = 0.f;
#pragma nounroll
            for (int s = 0; s < 10; ++s) y += B[(s * 64 + 32 * k + lane) * 8 + wave];
            const float q = ws32(y * y); if (lane == 0) st<float>(r.pc, bl * 4, q); qb(y * T.v[0][k], r.f8, wave * N + c, r.fu, bl, lane); }
        tell(1);
    }
    if (gi < 21) {   // 2: the context rows' keys and values, a head of a layer a group; the logged scales
        if (gi == 20) { gate(tid, 2, run, l3); const float rc = rms(r.pc); const u32 o = (wave * 64 + lane) * 4; st<float>(r.fd, o, ld<float>(r.fu, o) * rc); st<float>(r.fd, o + 128, ld<float>(r.fu, o + 128) * rc); }
        else { KLW& w = ((KLW*) r.lw)[gi >> 2]; const int kv = gi & 1; const bool isv = gi & 2; const T12 T = march(tid, 2, run, l3, isv ? w.v : w.k, 256, r.f8, r.fu, N, wave & 1, kv * 128 + (wave >> 1) * 32, 8, (LF*) (B + (wave & 1) * 1024 + (wave >> 1) * 256), r.pc + wave * 64, r.ps, r.ps, r.ps, r.ps, r.ps); lbar(); const float rc = __ocml_native_rsqrt_f32(ws32(T.v[0][0] + T.v[0][1]) * (1.0f / N) + eps);
            if (wave < n) { const int pos = rfl(ld<int>(r.pos_ctx, wave * 4)); const u32 slot = (u32) pos % SLOT, o = ((kv * SLOT + slot) * 128 + lane) * 4; float x[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) x[i] = sum2(0, 1024, lane + 32 * i, wave) * rc;
                float* ring = isv ? w.vring : w.kring;
                if (!isv) { const float* g = w.gk; const float rs = __ocml_native_rsqrt_f32(ws32(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) * (1.0f / 128.0f) + eps); const float* rt = r.rt_ctx; const u32 t = (wave * 128 + lane) * 4;
#pragma unroll
                    for (int i = 0; i < 4; ++i) x[i] *= rs * ld<float>(g, lane * 4, i * 128);
#pragma unroll
                    for (int i = 0; i < 2; ++i) { const float cs = ld<float>(rt, t, i * 128), sn = ld<float>(rt, t, 256 + i * 128), a = x[i], b = x[i + 2]; x[i] = a * cs - b * sn; x[i + 2] = b * cs + a * sn; }
                    key8(w, kv, slot, x, eps, lane);
                } else val16(w, kv, slot, x, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) st<float>(ring, o, x[i], i * 128);
                if (gi == 0 && lane == 0) { const long long t = ((long long) ld<int>(r.epoch, 0) << 32) | (long long) pos; st<long long>(r.tag, slot * 8, t); st<long long>(r.mtag, slot * 8, t); } } }
        tell(2);
    }
#pragma nounroll
    for (int lm = 0; lm < 2 * r.nl; ++lm) { KLW& w = ((KLW*) r.lw)[lm >> 1]; const int m = lm & 1, p0 = 3 + 4 * (lm & ~1); const float* base = w.base[m]; T12 F;
        if (gi < 32) {   // A, F: 4 conv groups' taps (rows gi * 4 .. + 3 of each 128), then their 64 columns convolved to codes; the finish taps stay in LDS
            const float *g = m ? w.g_post : w.g_in, *h0 = r.h + wave * N + 64 * gi; const T12 T = march(tid, p0 + 5 * m, run, l3, w.kp[m], 512, r.x8, r.xd, N, wave & 1, (wave >> 1) * 128 + 4 * gi, 1, (LF*) (B + (wave & 1) * 128 + (wave >> 1) * 32), r.ps + wave * 64, h0, wave ? h0 - N : h0, g + 64 * gi, base + 64 * gi, base + N + 64 * gi);
            const float rs = __ocml_native_rsqrt_f32(ws32(T.v[0][0] + T.v[0][1]) * (1.0f / N) + eps); if (lane == 0) lds[L_RS + wave] = rs; lbar();
            if (tid < 64) lds[L_FIN + tid] = (B[64 + tid] + B[192 + tid]) * lds[L_RS + (tid & 7)];
            const float rp = wave ? lds[L_RS + wave - 1] : 0.f;
#pragma unroll
            for (int k = 0; k < 2; ++k) { const int u = k * 2 + (lane >> 4); const float D0 = sum2(0, 128, u, wave) * rs, D1 = sum2(32, 128, u, wave) * rs; qb(((T.v[4][k] + D0) * (T.v[1][k] * rs) + (T.v[5][k] + D1) * (T.v[2][k] * rp)) * T.v[3][k], r.y8, wave * N + 64 * gi + 32 * k, r.yd, wave * 64 + 2 * gi + k, lane); }
            tell(p0 + 5 * m);
        }
        if (m == 0) {
            {   // B: 64 rows a group: half of a query or key head (dims 32 j .. and 64 + 32 j ..: rope's pairs), or 64 value rows
                const int kd = gi < 32 ? 0 : gi < 36 ? 1 : 2, j = gi & 1, hd = (kd == 0 ? gi : kd == 1 ? gi - 32 : gi - 36) >> 1, t = wave >> 1;
                (void) march(tid, p0 + 1, run, l3, kd == 0 ? w.q : kd == 1 ? w.k : w.v, kd == 0 ? N : 256, r.y8, r.yd, N, wave & 1, kd == 2 ? (gi - 36) * 64 + 16 * t : hd * 128 + 32 * j + 16 * (t & 1) + 64 * (t >> 1), 4, (LF*) (B + (wave & 1) * 512 + t * 128), DQ_N6); lbar();
                float a = sum2(0, 512, lane, wave), b = sum2(0, 512, 32 + lane, wave);
                if (kd < 2) { const float sq = ws32(a * a + b * b), *g = kd ? w.gk : w.gq, *rt = r.rt_blk; const u32 d0 = (32 * j + lane) * 4, t0 = wave * 512 + d0, e = kd ? hd * KEYS + SLOT + wave : wave * 16 + hd; a *= ld<float>(g, d0); b *= ld<float>(g, d0, 256); const float cs = ld<float>(rt, t0), sn = ld<float>(rt, t0, 256), o0 = a * cs - b * sn, o1 = b * cs + a * sn, mx = wmax32(fmaxf(fabsf(o0), fabsf(o1))), id = inv127(mx);
                    int8_t* c8 = kd ? w.k8 : r.q8; float4* f = kd ? w.kf : r.qf; st<int8_t>(c8, e * 128 + j * 64 + lane, (int8_t) q1(o0, id)); st<int8_t>(c8, e * 128 + j * 64 + lane, (int8_t) q1(o1, id), 32); if (lane == 0) st<float2>(f, e * 16 + j * 8, make_float2(mx * (1.0f / 127.0f), sq));
                } else { const u32 o = ((hd * (KEYS / 2) + ((SLOT + wave) >> 1)) * 128 + j * 64 + lane) * 4 + (wave & 1) * 2; st<_Float16>(w.v16, o, (_Float16) a); st<_Float16>(w.v16, o, (_Float16) b, 128); }
                tell(p0 + 1);
            }
            if (gi < 34) {   // C: 128 keys of a K/V head against its 64 queries
                gate(tid, p0 + 2, run, l3); DQ_T(0) const int kv = gi & 1, ch = gi >> 1, kb = ch * 128, kk = (wave & 3) * 32 + lane, sl = kb + kk, qh = (wave >> 2) * 32, s = rfl(ld<int>(r.anchor_pos, 0)), ep = rfl(ld<int>(r.epoch, 0)); const u32 e = kv * KEYS + (sl < KEYS ? sl : 0); u32 K[32]; const int8_t* k8 = w.k8;
#pragma unroll
                for (int i = 0; i < 8; ++i) { const uint4 q = ld<uint4>(k8, e * 128, i * 16); K[i * 4] = q.x; K[i * 4 + 1] = q.y; K[i * 4 + 2] = q.z; K[i * 4 + 3] = q.w; }
                const float4 f = ld<float4>(w.kf, e * 16); const long long tg = ld<long long>(r.tag, (sl < SLOT ? sl : 0) * 8); int lo = 0, hi = -1;   // the rows that see this key
                const char* q8 = (const char*) r.q8 + (wave >> 2) * 8192 + kv * 1024; const float4 qf = ld<float4>(r.qf, ((((wave >> 2) * 4 + (lane >> 3)) * 16 + kv * 8) + (lane & 7)) * 16);   // lane: one of this wave's 32 queries
                asm volatile("s_dcache_inv" ::: "memory");   // the queries come through the scalar cache: all their lines at once, or the loop would wait for each
#pragma nounroll
                for (u32 o = 0; o < 8192u; o += 2048u) { const char* p = q8 + o;
#pragma unroll
                    for (int i = 0; i < 16; ++i) asm volatile("s_load_dword s101, %0, %1" :: "s"(p), "i"(i * 64) : "s101", "memory"); }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                if (sl < SLOT) { if ((int) (tg >> 32) == ep && (int) tg < s) hi = (int) tg - s + r.window - 1; } else if (sl < KEYS) { lo = sl - SLOT - r.look_blk; hi = 7; }
                const float rk = __builtin_amdgcn_rsqf((f.y + f.w) * (1.0f / 128.0f) + eps) * 0.08838834764831845f, f0 = f.x * rk, f1 = f.z * rk, rq = __builtin_amdgcn_rsqf((qf.y + qf.w) * (1.0f / 128.0f) + eps), g0 = qf.x * rq, g1 = qf.z * rq; float* LS = lds + L_S + qh * 128 + kk;
#pragma nounroll
                for (int b4 = 0; b4 < 4; ++b4) { const int b = (wave >> 2) * 4 + b4; const float no = b < lo || b > hi ? -1e30f : 0.f;
#pragma nounroll
                    for (int hd = 0; hd < 8; ++hd) { const char* p = q8 + b4 * 2048 + hd * 128; const S16 a0 = *(KS16*) p, a1 = *(KS16*) (p + 64); int s0 = 0, s1 = 0;
#pragma unroll
                        for (int i = 0; i < 16; ++i) { s0 = dot4((int) a0[i], (int) K[i], s0); s1 = dot4((int) a1[i], (int) K[16 + i], s1); }
                        const float u0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, g0), b4 * 8 + hd)), u1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, g1), b4 * 8 + hd));
                        LS[(b4 * 8 + hd) * 128] = fmaf(f0 * (float) s0, u0, fmaf(f1 * (float) s1, u1, no)); } }
                DQ_T(1) lbar(); DQ_T(2)
                { const float4* q = (const float4*) (lds + L_S + (tid & 63) * 128 + (tid >> 6) * 32); float mx = -3e30f;   // a query's maximum: 4 lanes, 32 keys each
#pragma unroll
                    for (int i = 0; i < 8; ++i) { const float4 v = q[i]; mx = max3(max3(mx, v.x, v.y), v.z, v.w); }
                    lds[L_M + (tid & 63) * 4 + (tid >> 6)] = mx; }
                lbar();
                if (tid < 64) { const float4 mm = *(const float4*) (lds + L_M + tid * 4); lds[L_M + tid * 4] = fmaxf(fmaxf(mm.x, mm.y), fmaxf(mm.z, mm.w)); }
                lbar();
#pragma nounroll
                for (int q = 0; q < 32; ++q) ((_Float16*) (lds + L_P))[(qh + q) * 128 + kk] = (_Float16) __ocml_native_exp_f32(LS[q * 128] - lds[L_M + (qh + q) * 4]);   // (a chunk nobody sees: its maximum says so at the merge)
                lbar(); DQ_T(3)
                const u32* P = (const u32*) (lds + L_P) + wave * 512; float ac[8][4], l8[8]; const u32* v16 = w.v16; const u32 vo = ((kv * (KEYS / 2) + kb / 2) * 128 + lane * 4) * 4, vm = (kv * (KEYS / 2) + KEYS / 2 - 4) * 512 + lane * 16;
#pragma unroll
                for (int h = 0; h < 8; ++h) { l8[h] = fd2(P[h * 64 + lane], 0x3c003c00u, fd2(P[h * 64 + 32 + lane], 0x3c003c00u, 0.f)); ac[h][0] = ac[h][1] = ac[h][2] = ac[h][3] = 0.f; }
                const float l = tsum<8>(l8, lane); U4 v[2][4] = {};   // loads in asm: the compiler would drop the second buffer and wait for each
                auto gv = [&](U4* q, int pr) { u32 o = vo + pr * 512; if (o > vm) o = vm; asm volatile("global_load_dwordx4 %0, %4, %5\n\tglobal_load_dwordx4 %1, %4, %5 offset:512\n\tglobal_load_dwordx4 %2, %4, %5 offset:1024\n\tglobal_load_dwordx4 %3, %4, %5 offset:1536" : "+&v"(q[0]), "+&v"(q[1]), "+&v"(q[2]), "+&v"(q[3]) : "v"(o), "s"(v16) : "memory"); };
                gv(v[0], 0);
#pragma nounroll
                for (int pr = 0; pr < 64; pr += 8) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) { const int p0_ = pr + 4 * i, p1 = p0_ + 4; U4* q = v[i]; gv(v[i ^ 1], p1 < 64 ? p1 : 60); asm volatile("s_waitcnt vmcnt(4)" : "+v"(q[0]), "+v"(q[1]), "+v"(q[2]), "+v"(q[3]) :: "memory");
#pragma unroll
                        for (int h = 0; h < 8; ++h) { const uint4 p = *(const uint4*) (P + h * 64 + p0_); const u32 pp[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
                            for (int u = 0; u < 4; ++u) { ac[h][0] = fd2(pp[u], q[u].x, ac[h][0]); ac[h][1] = fd2(pp[u], q[u].y, ac[h][1]); ac[h][2] = fd2(pp[u], q[u].z, ac[h][2]); ac[h][3] = fd2(pp[u], q[u].w, ac[h][3]); } } } }
                asm volatile("s_waitcnt vmcnt(0)" : "+v"(v[0][0]), "+v"(v[0][1]), "+v"(v[0][2]), "+v"(v[0][3]) :: "memory");
                DQ_T(4) const u32 c0 = (ch * 2 + kv) * 64 + wave * 8; u32* po = r.po;
#pragma unroll
                for (int h = 0; h < 8; ++h) st<uint2>(po, c0 * 256 + lane * 8, make_uint2(h2(ac[h][0], ac[h][1]), h2(ac[h][2], ac[h][3])), h * 256);
                if (lane < 8) st<float2>(r.pm, (c0 + lane) * 8, make_float2(lds[L_M + (wave * 8 + lane) * 4], l));
                tell(p0 + 2);
            }
            if (gi < 32) {   // D: the chunks' parts of 4 queries, to the codes of the output rows
                gate(tid, p0 + 3, run, l3); const int qq = gi * 4 + (wave >> 1), kv = qq >> 6, qz = qq & 63, b = qz >> 3, hd = kv * 8 + (qz & 7), dw = (wave & 1) * 32 + lane; float2 ml[NCH]; u32 o[NCH]; const float2* pm = r.pm; const u32* po = r.po;
#pragma unroll
                for (int c = 0; c < NCH; ++c) { const u32 i = (c * 2 + kv) * 64 + qz; ml[c] = ld<float2>(pm, opq(i * 8)); o[c] = ld<u32>(po, opq(i * 256 + dw * 4)); }
                float M = -1e30f, L = 0.f, x = 0.f, y = 0.f;
#pragma unroll
                for (int c = 0; c < NCH; ++c) M = fmaxf(M, ml[c].x);
#pragma unroll
                for (int c = 0; c < NCH; ++c) { const float t = __ocml_native_exp_f32(ml[c].x - M); L += t * ml[c].y; x = fmaf(t, hfl(o[c]), x); y = fmaf(t, hfl(o[c] >> 16), y); }
                const float rl = L > 0.f ? __ocml_native_recip_f32(L) : 0.f; x *= rl; y *= rl; const float mx = wmax16(fmaxf(fabsf(x), fabsf(y))), id = inv127(mx);
                st<uint16_t>(r.y8, b * N + hd * 128 + dw * 2, (uint16_t) ((q1(x, id) & 255) | q1(y, id) << 8)); if ((lane & 15) == 0) st<float>(r.yd, (b * 64 + hd * 4 + (dw >> 4)) * 4, mx * (1.0f / 127.0f));
                tell(p0 + 3);
            }
            if (gi < 32) F = march(tid, p0 + 4, run, l3, w.o, N, r.y8, r.yd, N, wave & 1, 64 * gi + 16 * (wave >> 1), 4, (LF*) (B + (wave & 1) * 512 + (wave >> 1) * 128), w.g_post + 64 * gi, base + 2 * N + 64 * gi, base + 3 * N + 64 * gi, r.h + wave * N + 64 * gi, r.ps, r.ps);   // E
        } else {
            {   // G: 4 or 5 blocks of 32 hidden units a group, gate and up, then silu(gate) * up to codes
                const int nb = gi < 32 ? 5 : 4, b0 = gi < 32 ? 5 * gi : 4 * gi + 32, t = wave >> 1;
                (void) march(tid, p0 + 6, run, l3, t & 2 ? w.up : w.gate, I, r.y8, r.yd, N, wave & 1, b0 * 32 + (t & 1) * nb * 16, nb * 4, (LF*) (B + (wave & 1) * 2560 + (t >> 1) * 1280 + (t & 1) * nb * 128), DQ_N6); lbar();
#pragma nounroll
                for (int k = 0; k < nb; ++k) { const float g = sum2(0, 2560, 32 * k + lane, wave), u = sum2(1280, 2560, 32 * k + lane, wave); qb(g * __ocml_native_recip_f32(1.0f + __ocml_native_exp_f32(-g)) * u, r.m8, wave * I + (b0 + k) * 32, r.md, wave * 192 + b0 + k, lane); }
                tell(p0 + 6);
            }
            if (gi < 32) {   // H: 64 rows a group, 6 slabs: waves 0 - 5 take 48 rows of theirs, waves 6 and 7 the last 16 rows of three each
                int sb = wave < 6 ? wave : wave * 3 - 18, ro = wave < 6 ? 0 : 48;
#pragma nounroll
                for (int k = 0; k < (wave < 6 ? 1 : 3); ++k, ++sb) F = march(tid, k ? 0 : p0 + 7, run, l3, w.down, N, r.m8, r.md, I, sb, 64 * gi + ro, wave < 6 ? 12 : 4, (LF*) (B + (sb * 64 + ro) * 8), w.g_next + 64 * gi, base + 2 * N + 64 * gi, base + 3 * N + 64 * gi, r.h + wave * N + 64 * gi, r.ps, r.ps); }
        }
        if (gi < 32) {   // E, H: the finish taps over the new rows, into the residual; its sums and codes for the next read
            lbar(); float* h = r.h;
#pragma unroll
            for (int k = 0; k < 2; ++k) { const int x = 32 * k + lane, u = x >> 4; float a = 0.f, p = 0.f;
#pragma nounroll
                for (int s = 0; s < (m ? 6 : 2); ++s) { a += B[(s * 64 + x) * 8 + wave]; p += wave ? B[(s * 64 + x) * 8 + wave - 1] : 0.f; }
                const float v = F.v[3][k] + (F.v[1][k] + lds[L_FIN + u * 8 + wave]) * a + (F.v[2][k] + lds[L_FIN + 32 + u * 8 + wave]) * p, q = ws32(v * v); st<float>(h, (wave * N + 64 * gi + x) * 4, v); if (lane == 0) st<float>(r.ps, (wave * 64 + 2 * gi + k) * 4, q);
                qb(v * F.v[0][k], r.x8, wave * N + 64 * gi + 32 * k, r.xd, wave * 64 + 2 * gi + k, lane); }
            tell(p0 + 4 + 3 * m);
        }
    }
    if (gi < 32) {   // the final norm
        gate(tid, 3 + 8 * r.nl, run, l3); const float rs = rms(r.ps), *g = ((KLW*) r.lw)[r.nl - 1].g_next; const u32 c = (64 * gi + lane) * 4, o = c + wave * N * 4; const float a = ld<float>(r.h, o) * ld<float>(g, c), b = ld<float>(r.h, o, 128) * ld<float>(g, c, 128);
        st<float>(r.fn, o, a * rs); st<float>(r.fn, o, b * rs, 128); tell(3 + 8 * r.nl);
    }
}
__global__ void __launch_bounds__(256) dq_reset_kernel(Ctl* c, u32* bad, long long* mtag) {   // (after a round of the first program the copies may lag behind rings with the same tags)
    const u32 t = threadIdx.x; if (*bad) for (u32 s = t; s < (u32) SLOT; s += 256u) mtag[s] = -1; if (t <= (u32) IN) c[t].done = 0u; __syncthreads(); if (t == 0u) { if (*bad) ++bad[1]; *bad = 0u; } }
__global__ void __launch_bounds__(256) dq_fresh_kernel(long long* mtag, const int32_t* pos, int n) {   // others have written the rings: n rows at pos, or (pos null) everything
    if (pos) { for (int i = threadIdx.x; i < n; i += 256) mtag[(u32) pos[i] % (u32) SLOT] = -1; } else for (int s = threadIdx.x; s < SLOT; s += 256) mtag[s] = -1; }
inline void launch(const Run& r, hipStream_t s) { dq_reset_kernel<<<1, 256, 0, s>>>(r.ctl, r.bad, r.mtag); dq_kernel<<<NG, 256, 0, s>>>(r); }

// the round's weights in the order its phases read them.  seg: at least 64, pfs: NPH + 1
inline u32 segments(const LW* lw, const uint8_t* fc, Seg* seg, Pf* pfs) {
    int n = 0; u32 at = 0; auto q4 = [](int rows, int cols) { return (size_t) rows * cols / 2 + (size_t) rows * cols / 16; }; auto ph = [&](int p) { pfs[p] = Pf{at / (NG * PFW), (u32) n}; }; auto add = [&](const uint8_t* w, size_t b) { seg[n++] = {(unsigned long long) w, at, (u32) b}; at += (u32) ((b + 4095) / 4096); };
    ph(0); ph(1); add(fc, q4(N, TN)); ph(2); for (int l = 0; l < NL; ++l) { add(lw[l].k, q4(256, N)); add(lw[l].v, q4(256, N)); }
    for (int l = 0; l < NL; ++l) { const LW& w = lw[l]; const int p = 3 + 8 * l; ph(p); add(w.kp[0], q4(512, N)); ph(p + 1); add(w.q, q4(N, N)); add(w.k, q4(256, N)); add(w.v, q4(256, N)); ph(p + 2); add((const uint8_t*) w.k8, 2 * KEYS * 128); add((const uint8_t*) w.kf, 2 * KEYS * 16); add((const uint8_t*) w.v16, KEYS * 512); ph(p + 3); ph(p + 4); add(w.o, q4(N, N)); ph(p + 5); add(w.kp[1], q4(512, N)); ph(p + 6); add(w.gate, q4(I, N)); add(w.up, q4(I, N)); ph(p + 7); add(w.down, q4(N, I)); }
    ph(NPH - 1); ph(NPH); seg[n] = {0, ~0u, 0}; return at / (NG * PFW);
}
}  // namespace strata::kernels::side::dq
