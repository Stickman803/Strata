// rdna_prog2.cuh - whole layers as ONE resident program (RDNA2, wave32): hyper-connection read, GDN mixer, hyper-connection read, router, doorbell,
// expert plan, shared and routed experts, the helpers' rows, combine - and on into the next layer, inside one launch.
// 40 groups of 8 waves (one a compute unit) step through phases of claimed jobs.
//
//  - No deadlock when only part of the launch is resident: jobs are claimed from a counter, one phase ahead, and a group that is
//    stuck at a gate takes jobs nobody claimed.
//  - The next phase's weights are already in flight while a group waits at the gate, so the memory bus does not drain between phases.
//  - Gates are polled through the scalar cache path (s_load glc dlc), which does not queue behind the vector loads.
//  - Code size is the budget: a phase runs once a layer, so straight-line code is paid for in instruction-cache misses (32 KB a WGP).
//    Loops over tokens stay rolled wherever the weights, not the activations, sit in registers.
//  - A step is (layer, phase) = layer * 16 + phase; its control words are zeroed once a window.  Each layer's pointers sit in a device table.
// Include after rdna_side.cuh, in its namespace.
#pragma once
extern "C" { __device__ float __ocml_native_exp_f32(float); __device__ float __ocml_native_recip_f32(float); __device__ float __ocml_native_rsqrt_f32(float); }
namespace strata::kernels::side::lp2 {
constexpr int NG = 40, NP = 32, SHJ = 8, RXJ = 5;    // groups, steps a layer, jobs of the shared expert's gate / up, jobs that send the activations (beside the router's 33)
constexpr u32 SELW = 2051, SELS = 552, PCH = 17, PST = 20;   // cells a query attends to; words of a selection (zeros after it; the last: its count); 128-cell pieces of it, and their stride
constexpr int PRJ = 256;                     // LP_PROF: jobs a step keeps
constexpr int LN = 24, LC = 32, STALE = 1 << 16;                // GDN: kept tokens a window may find in the log; the log's slots
constexpr u32 PEER_HALF = 0x7fa5c0dfu;      // in word 1024 of a helper row: the row is 2048 half floats
constexpr u32 PEER_SKIP = 0x7fa5c0deu;      // kPeerSumSkip: a helper row whose value rides in its token's leader row
#ifndef LP_FQ
#define LP_FQ 13
#define LP_FO 8
#define LP_FP 8
#define LP_FD 8
#define LP_FH 0
#endif
#ifndef LP_FK
#define LP_FK 12
#define LP_FV 13
#endif
// the dense matrices' formats (LP_FK, LP_FV: the n-gram block's key and value; 13 Q5_K, 12 Q4_K, 8 Q8_0): LP_FQ qkv and z, LP_FO the output projections and the shared expert's gate and up, LP_FP QSA's q, k and v, LP_FD the shared down, LP_FH the hyper-connection pair (0: int8 rows with a scale every 32 columns)
constexpr u32 BB(int f) { return f == 13 ? 176 : f == 8 ? 272 : 144; }   // bytes a 256 columns
constexpr bool KF(int f) { return f == 13 || f == 12; }
constexpr int RU(int f) { return f == 12 ? 4 : 2; }                     // rows a step
constexpr u32 XS = 8192;                                                 // behind the normed streams' scales: each 32 columns' sum
struct Ctl { u32 next, done, J, pad[13]; }; // J: set by the program where the job count depends on the routing
enum { P_N0, P_D0, P_U0, P_QZ, P_REC, P_QA, P_QP, P_QS, P_QT, P_QR, P_AT, P_MG, P_OUT, P_N1, P_D1, P_U1, P_RT, P_BELL, P_GU, P_WAIT, P_DN, P_CB, P_COUNT, P_RX = P_COUNT, P_RTC, P_FE, P_PL };   // a GDN layer runs QZ REC, a QSA layer QA .. MG; RX, RTC, FE only count: the activations that are out; (layer 0) the window's claims on the free slots; each fetching group's finished halves of experts, a byte a group; PL (layer 0): the n-gram block's rows
struct HcW { const float* norm; const int8_t* down; const float* sd; const int8_t* up; const float* su; const uint16_t* inj; };
struct Qsa {                        // a sparse-attention layer
    const uint8_t *wq, *wk, *wv;    // Q8_0: 8192 (16 heads of query | gate), 512, 512 rows of 2048; the output matrix is Args::wout
    const uint16_t *wik, *wiq;      // the indexer, bf16: 128 and 512 rows of 2048
    const float *gq, *gk, *giq, *gik;   // norm weights: 256, 256, 128, 128
    float *qfull, *kcur, *vcur, *iraw, *qidx, *qcur;   // T x 8192, T x 512, T x 512, T x 128 (the commit reads them again), T x 512; qcur: 8 x 16 x {256 high, 256 low bytes}, then 8 x 16 scales
    float *tail, *dead, *pooled, *snap; int32_t* bpos; // the indexer's state; snap: its tail before the window
    int8_t *kq, *vq; uint16_t *ks, *vs; int32_t* table;                // K/V in VRAM: [page][K/V head][4 cells][256]; block -> page or -1
    int8_t *hkq, *hvq; uint16_t *hks, *hvs;                           // the host's copy, by block
    int32_t *sblock, *sstamp, *sref, *mctl, *mblock, *mslot;          // the residency map (kv_stream.hpp)
    float* scores; u32* sel; float *part, *pm, *pl;                   // T x max_blocks (and 512 spare); T x SELS words (block << 3 | cells); 16 T x 8 x PST x 32, and 16 T x PST twice
    const int32_t* mtab; const u32* inv; int n_slots, max_blocks, max_cells;   // inv: each pair's turns a position, 0.32
};
struct Args {                       // one a layer, in device memory
    HcW hc[2];
    float* R;                       // T x 8192, written back when a pending block output is applied
    float* bo;                      // T x 2048: a block's output (mixer, then FFN), applied by the next read
    float* inj[2];                  // T x 4: each read's inject row dots; inj[1] is the pending FFN write's
    float* mixed;                   // T x 2048, both reads
    float* tap; long long tap_stride; // the drafter's copy of the first read (or null)
    Q81* xq[2];                     // each read's q8_1 image
    const uint8_t *wqkv, *wz, *wout;
    float *qkv, *z, *hist; const float* wconv; float* h;
    const uint16_t *wa, *wb; const float *dt, *ssa; float *gate, *beta;
    float* state; _Float16* sh; const float* gamma; Q81* yq;   // sh: the state rounded to halfs, [head][half][wave of 4][8][lane][8 rows]: what a window reads; made anew whenever the log is folded into the state
    const int* lgp; float *lg, *lgc; // the log: kept tokens in it; [head][slot][256] a key and its delta; [head][slot] the summed log gates
    float* xn; int8_t* xnq; float* xnd; float* lo;   // T x 8192, T x 8192, T x 256, T x 256
    // FFN
    const uint16_t *wrt, *wsg;      // the router (256 x 2048) and the shared expert's gate row, bf16 ...
    const int8_t* w8; const float* s8;   // ... and what the program reads: int8 rows of 2048 with a scale each: the router's 256, the shared gate, the indexer's 128 key and 512 query rows
    const uint8_t *shg, *shu, *shd; // the shared expert, Q8_0
    float *logits, *sg, *w;         // T x 256, T, T x 8
    const int32_t* res; const uint8_t* base; const unsigned long long* slot_off; long long blob; long long up_off, down_off;   // expert -> slot (or -1) -> blob
    uint4* rec;                     // [64] {blob address, mask of the window's entries (token * 8 + rank)}, [64] = {experts, 0, mask of the entries no slot holds}
    Q81 *hq, *hqs;                  // the experts' hidden rows by entry (64 x 16 blocks), the shared expert's by token
    float *acc, *hs;                // T x 2048 each: this card's share of the FFN output, the helpers' share
    uint2* hl;                      // the helpers' rows: [0].x = count, then {entry, weight}
    float* hx; int32_t* hids; float* hw; u32* seq;                                    // mapped: the doorbell
    Q81* hxq;                       // mapped: the doorbell's q8_1 image (or null)
    const u32 *fpeer, *fcpu; u32* herr; const float* ymiss;                           // mapped: the answers
    const uint8_t* ram; long long rstride;                                            // or null: this layer's experts in pinned host memory, an expert every rstride bytes: what no card holds (loc) is read from there
    const u32* fsl; u32* rtl;                                                         // mapped, or null (STRATA_RT): this card's free slots (a count, then up to 64), and what the window put into them (1 << 31 | layer << 8 | expert)
    const u32* loc; int32_t* hlog;                                                    // mapped, resident routing only (or null): the experts a card holds (8 words); the window's picks (64) and the ones it went without (a bit an expert, 8 words a token)
    Q81* zx; u32* zseq; const _Float16* zh; const u32* zflag;                         // mapped, or null: the mixer's gate rows (4096 a token) are the other card's work: the read's q8_1 image and its doorbell, the rows and their flag
    float eps; int apply0; u32 ring;                                                  // apply0: 1 = bo is pending, 2 = acc + hs is
    int qsa; Qsa q;
    // The n-gram block in front of layer 1 (PLE), in layers 0 and 1, or null: its key (8192 rows of 2048) and value (2048 rows), the n-gram embeddings as q8_1, T x 8192 key rows, the value rows by position (a ring of 32 x 2048) and their factors (x 4),
    // the engine's history (8192 x 9), the norms' weights (8192 each) and the convolution's (8192 x 4 halfs)
    const uint8_t *pk, *pv; const Q81* px; float *pkey, *pring, *pcg, *phist; const float *pgk, *pgq, *pgc; const uint16_t* pcw;
    u32 pfs[24], pfe; int sg0;      // by phase: the stripe where a wave waiting for that phase begins; the stream's end; the layer's first segment
};
typedef const __attribute__((address_space(4))) Args KA;
typedef const __attribute__((address_space(4))) Qsa KQ;
// The weights every window reads, in the order it reads them, as one stream of 4 KB chunks: the waves that only wait at a gate walk ahead on it, so the memory bus keeps working while the
// card thinks, and the phases after find their rows in the Infinity Cache (96 MB, 900 GB/s against the memory's 345).
// Run::pfw waves a group (1 .. PFW), each its own chunk of every NG x pfw.
constexpr int PFW = 2, ZW = 8 + 1024 + 8192;   // ZW: the LDS word that remembers the last layer whose gate rows this group saw arrive
struct Seg { unsigned long long base; u32 at, bytes; };   // a tensor: its first chunk in the stream, its size
typedef const __attribute__((address_space(4))) Seg KSeg;
struct Run { const Args* tab; Ctl* ctl; u32* err; unsigned long long* prof; const int32_t* step; int s0, s1, commit; const Seg* seg; u32 look, near, pfm, pfw, crew, deep; int T; const int32_t* any; };   // T: the window's width, or 0: *any holds it (0 there: the window was called off)
//   // step: T x {position, cells, blocks, width}; look: stripes of NG x pfw chunks; near: no new chunk once this few jobs are left; pfm: the phases whose gates read ahead

__device__ __forceinline__ uint4 sld4(const void* p) { uint4 v; asm volatile("s_load_dwordx4 %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory"); return v; }
__device__ __forceinline__ void inv() { asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory"); }
// LDS-only group barrier: outstanding vector loads stay in flight
__device__ __forceinline__ void lbar() { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); }
__device__ __forceinline__ void vsc() { asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory"); }
// the group's stores are in L2 (or on their way to the host)
__device__ __forceinline__ void sbar() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); }
template <int B> __device__ __forceinline__ int dxi(int v) {   // the value of lane ^ B
    if constexpr (B == 16) return __builtin_amdgcn_permlanex16(0, v, 0x76543210, 0xfedcba98, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + B, 0xf, 0xf, false);
}
template <int B> __device__ __forceinline__ float dx(float v) { return __builtin_bit_cast(float, dxi<B>(__builtin_bit_cast(int, v))); }
template <int N> __device__ __forceinline__ float share(float v) { return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x150 + N, 0xf, 0xf, true)); }   // lane N of each 16
__device__ __forceinline__ float wsum8(float v) { v += dx<1>(v); v += dx<2>(v); v += dx<4>(v); return v; }
__device__ __forceinline__ float ws32(float v) { v = wsum8(v); v += dx<8>(v); v += dx<16>(v); return v; }
__device__ __forceinline__ float wmax8(float v) { v = fmaxf(v, dx<1>(v)); v = fmaxf(v, dx<2>(v)); v = fmaxf(v, dx<4>(v)); return v; }
__device__ __forceinline__ float wmax32(float v) { v = wmax8(v); v = fmaxf(v, dx<8>(v)); return fmaxf(v, dx<16>(v)); }
__device__ __forceinline__ int rfl(int v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ uint4 rfl4(uint4 v) { return make_uint4(rfl(v.x), rfl(v.y), rfl(v.z), rfl(v.w)); }
__device__ __forceinline__ void ladd(float* p, float v) { (void) __builtin_amdgcn_ds_faddf((__attribute__((address_space(3))) float*) p, v, 0, 0, false); }
// N sums at once: lane k returns the sum over the wave of v[k % N].  Each level halves the registers instead of summing every value alone.
template <int B, int N> __device__ __forceinline__ void lev(float* v, bool o) {
#pragma unroll
    for (int i = 0; i < N; i += 2 * B) { const float a = v[i], b = v[i + B]; v[i] = (o ? b : a) + dx<B>(o ? a : b); }
}
template <int N> __device__ __forceinline__ float tsum(float* v, int lane) {
    if constexpr (N > 1) lev<1, N>(v, (lane & 1) != 0); if constexpr (N > 2) lev<2, N>(v, (lane & 2) != 0); if constexpr (N > 4) lev<4, N>(v, (lane & 4) != 0); if constexpr (N > 8) lev<8, N>(v, (lane & 8) != 0); if constexpr (N > 16) lev<16, N>(v, (lane & 16) != 0);
    float r = v[0]; if constexpr (N <= 1) r += dx<1>(r); if constexpr (N <= 2) r += dx<2>(r); if constexpr (N <= 4) r += dx<4>(r); if constexpr (N <= 8) r += dx<8>(r); if constexpr (N <= 16) r += dx<16>(r); return r;
}
__device__ __forceinline__ float t4s16(float* v, int lane) { lev<1, 4>(v, (lane & 1) != 0); lev<2, 4>(v, (lane & 2) != 0); float r = v[0]; r += dx<4>(r); return r + dx<8>(r); }   // 4 sums over each half wave
constexpr int p2(int n) { int k = 1; while (k < n) k *= 2; return k; }
__device__ __forceinline__ float nsig(float x) { return __ocml_native_recip_f32(1.0f + __ocml_native_exp_f32(-x)); }
__device__ __forceinline__ float nsilu(float x) { return x * nsig(x); }
__device__ __forceinline__ float fin(float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); }
__device__ __forceinline__ float inv127(float m) { return m > 0.f ? 127.0f * __ocml_native_recip_f32(m) : 0.f; }
__device__ __forceinline__ int q1(float x, float id) { return (int) __builtin_rintf(x * id); }   // |x * id| <= 127 by construction
__device__ __forceinline__ u32 q4(float4 v, float id) { return ((u32) q1(v.x, id) & 0xffu) | ((u32) q1(v.y, id) & 0xffu) << 8 | ((u32) q1(v.z, id) & 0xffu) << 16 | (u32) q1(v.w, id) << 24; }
__device__ __forceinline__ float amax4(float4 v) { return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))); }
// memory is addressed as (uniform base, 32-bit byte offset, small constant): one scalar pair and one vector register an access, no 64-bit vector math
typedef __attribute__((address_space(1))) char GM;   // the round trip tells the compiler it is never LDS or scratch
template <class V> __device__ __forceinline__ V ld(const void* b, u32 o, int imm = 0) { return *reinterpret_cast<const V*>((const char*) (GM*) b + (size_t) o + imm); }
template <class V> __device__ __forceinline__ void st(void* b, u32 o, V v, int imm = 0) { *reinterpret_cast<V*>((char*) (GM*) b + (size_t) o + imm) = v; }
__device__ __forceinline__ u32 opq(u32 v) { asm("" : "+v"(v)); return v; }      // keeps a sum in one 32-bit register
__device__ __forceinline__ u32 opqs(u32 v) { asm("" : "+s"(v)); return v; }
__device__ __forceinline__ u32 div5(u32 x) { return (x * 52429u) >> 18; }       // x < 81920
// the weights of a row as signed bytes, and their scales; small code: no branches, constants in scalar registers
struct KC { u32 a, m0, m2, sh, al, shl; };                                      // where a lane's 6-bit scale and min sit in a K-quant header
__device__ __forceinline__ KC kc(int sub) { const bool hi = sub > 3; const u32 sh = (sub & 2) * 8, l = (sub & 1) * 8; KC k; k.sh = opq(sh); k.a = opq(sh + (hi ? 2u : 0u)); k.m0 = opq(hi ? 0x30303030u : 0x3f3f3f3fu); k.m2 = opq(hi ? 0x0f0f0f0fu : 0u); k.al = opq(k.a + l); k.shl = opq(sh + l + 4); return k; }
// IQ4's 16 levels from two byte permutes without masks: selectors 8 .. 15 yield a sign or a constant, and the other table's entry is stored xor-ed with exactly that
__device__ __forceinline__ u32 iq4(u32 c) { return __builtin_amdgcn_perm(0x091522cfu, 0x40529881u, c) ^ __builtin_amdgcn_perm(0x8ea6ba35u, 0x26190dfeu, c ^ 0x08080808u); }
template <int FMT> __device__ __forceinline__ Dec dec(const Raw& r, int sub, const KC& k) {
    Dec o; const u32 a[4] = {r.a.x, r.a.y, r.a.z, r.a.w}, q[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (FMT == 8) { o.wa[i] = (int) a[i]; o.wb[i] = (int) q[i]; }
        else { u32 va = a[i] & 0x0f0f0f0fu, vb = (a[i] >> 4) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) { const u32 t = q[i] >> (sub & 6); va |= (t << 4) & 0x10101010u; vb |= (t << 3) & 0x10101010u; }
            if constexpr (FMT == 23) { va = iq4(va); vb = iq4(vb); }
            o.wa[i] = (int) va; o.wb[i] = (int) vb; } }
    o.ga = 0.f;
    if constexpr (FMT == 13 || FMT == 12) {
        const u32 sc = ((r.h.y >> k.a) & k.m0) | ((r.h.w >> k.sh) & k.m2), mn = ((r.h.z >> k.al) & k.m0) | ((r.h.w >> k.shl) & k.m2); const float d = hf(r.h.x), dm = hf(r.h.x >> 16);
        o.fa = d * (float) (sc & 0xffu); o.fb = d * (float) ((sc >> 8) & 0xffu); o.ga = dm * (float) (mn & 0xffu);
    } else if constexpr (FMT == 23) { const int ls = ((r.h.y >> (4 * sub)) & 0xf) | (((r.h.x >> (16 + 2 * sub)) & 3) << 4); o.fa = o.fb = hf(r.h.x) * (float) (ls - 32); }
    else o.fa = o.fb = hf(r.h.x);
    return o;
}
// a lane's weights of one row: o = the superblock's byte offset
template <int FMT> __device__ __forceinline__ Raw get(const uint8_t* b, u32 o, int sub, int imm = 0) {
    Raw r;
    if constexpr (FMT == 13) { r.a = ld<uint4>(b, o + 16 * sub, 48 + imm); r.b = ld<uint4>(b, o + 16 * (sub & 1), 16 + imm); r.h = ld<uint4>(b, o, imm); }
    else if constexpr (FMT == 12) { r.a = ld<uint4>(b, o + 16 * sub, 16 + imm); r.h = ld<uint4>(b, o, imm); }
    else if constexpr (FMT == 23) { r.a = ld<uint4>(b, o + 16 * sub, 8 + imm); const uint2 s = ld<uint2>(b, o, imm); r.h.x = s.x; r.h.y = s.y; }
    else { const u32 q = o + 34 * sub; r.a = ld<uint4>(b, q, 2 + imm); r.b = ld<uint4>(b, q, 18 + imm); r.h.x = ld<uint16_t>(b, q, imm); }
    return r;
}
__device__ __forceinline__ float bf8(uint4 w, float4 a, float4 b, float s) {
    s = fmaf(__uint_as_float(w.x << 16), a.x, s); s = fmaf(__uint_as_float(w.x & 0xffff0000u), a.y, s); s = fmaf(__uint_as_float(w.y << 16), a.z, s); s = fmaf(__uint_as_float(w.y & 0xffff0000u), a.w, s);
    s = fmaf(__uint_as_float(w.z << 16), b.x, s); s = fmaf(__uint_as_float(w.z & 0xffff0000u), b.y, s); s = fmaf(__uint_as_float(w.w << 16), b.z, s); return fmaf(__uint_as_float(w.w & 0xffff0000u), b.w, s);
}
__device__ __forceinline__ int dot16(const int* w, uint4 x, int s) { s = dot4(w[0], x.x, s); s = dot4(w[1], x.y, s); s = dot4(w[2], x.z, s); return dot4(w[3], x.w, s); }
__device__ __forceinline__ int dot32(uint4 a, uint4 b, uint4 x, uint4 y) { int s = dot4(a.x, x.x, 0); s = dot4(a.y, x.y, s); s = dot4(a.z, x.z, s); s = dot4(a.w, x.w, s); s = dot4(b.x, y.x, s); s = dot4(b.y, y.y, s); s = dot4(b.z, y.z, s); return dot4(b.w, y.w, s); }
// a q8_1 block from the 32 values of a wave
__device__ __forceinline__ void q81(Q81* y, u32 block, float x, int lane) { const u32 o = block * 36; const float m = wmax32(fabsf(x)), sum = ws32(x), d = fin(m * (1.0f / 127.0f)); st<int8_t>(y, o + lane, (int8_t) (int) fminf(fmaxf(__builtin_rintf(x * (m > 0.f ? __ocml_native_recip_f32(d) : 0.f)), -127.f), 127.f), 4); if (lane == 0) st<u32>(y, o, __builtin_bit_cast(uint16_t, (_Float16) d) | (u32) __builtin_bit_cast(uint16_t, (_Float16) fin(sum)) << 16); }
__device__ __forceinline__ unsigned long long rtc() { unsigned long long v; asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) :: "memory"); return v; }

typedef float FV32 __attribute__((ext_vector_type(32))); typedef u32 UV32 __attribute__((ext_vector_type(32)));   // 32 registers read with a uniform index: one v_movrels
// Each phase is a real function with one signature: its registers, its branches and its returns stay its own (inlined, the loop carried 95 registers of constants and 5 KB of branch bookkeeping).
typedef __attribute__((address_space(3))) float LF;
typedef const __attribute__((address_space(4))) Run KRun;
constexpr int P_STOP = 26;   // (of layer 0) x: the window is called off; y: the clock when it began (zero_ctl)
// A group that Windows froze leaves the others waiting.  Whoever stands at a gate looks at the clock once in 1,024 looks: a window 1.3 s old is called off, and every other wait looks for that.  The host hears of it (herr) and runs the window again
__device__ __forceinline__ bool over(KRun& r) { const uint4 v = sld4(r.ctl + P_STOP); return v.x || (u32) rtc() - v.y > 130000000u; }
__device__ __forceinline__ void off(KRun& r, u32 why) { *(volatile u32*) r.err = why; *(volatile u32*) &r.ctl[P_STOP].next = 1u; if (u32* h = ((KA*) r.tab)->herr) *(volatile u32*) h = 2u; }
#define LP_STOPPED(run, k) if ((++(k) & 255u) == 0u && sld4(run.ctl + P_STOP).x) break;
constexpr int OPEN = 1 << 20, LONG = 1 << 21, CREW = 1 << 22;   // in s: no gate (a taken-over job, or the launch's first step); the window's last token has more cells than it attends to; every group of the launch is here, so no job is ever an orphan
#define LP_SIG int tid, int s_, int job_, KRun* run_, LF* lds_
#define LP_ARG tid, s_, job_, run_, lds_
#define LP_FN template <int T> static __device__ __attribute__((noinline, minsize, not_tail_called))
#define LP_PRO const int step = rfl(s_) & (OPEN - 1), job0 = rfl(job_), p = step & 31, lane = tid & 31, wave = rfl(tid >> 5); KRun& run = *(KRun*) rflp(run_); KA& a = ((KA*) run.tab)[step >> 5]; float* lds = (float*) lds_ + 8; (void) job0; (void) p; (void) lane; (void) wave; (void) run; (void) a; (void) lds;
#define LP_GATE { const int g_ = rfl(gate<T>(LP_ARG)); if (g_ != -1) return g_; }
template <class P> __device__ __forceinline__ unsigned long long rflp(P* p) { const unsigned long long v = (unsigned long long) p; return (unsigned long long) (u32) rfl((int) (u32) v) | (unsigned long long) (u32) rfl((int) (u32) (v >> 32)) << 32; }
// jobs a phase, a byte each (255: the program decides)
template <int T> __device__ __forceinline__ int Jst(int p) {
    constexpr unsigned long long N = 4 * T, j0 = N | 36ull << 8 | 32ull << 16 | (unsigned long long) NG << 24 | 32ull << 32 | 120ull << 40 | (3ull * T + 1) << 48 | 32ull << 56,
        j1 = T | 1ull << 8 | 255ull << 16 | 16ull * T << 24 | (unsigned long long) NG << 32 | N << 40 | 36ull << 48 | 32ull << 56, j2 = (33ull + RXJ) | 2ull << 8 | 255ull << 16 | 1ull << 24 | 40ull << 32 | 32ull << 40;
    return (int) ((p & 16 ? j2 : p & 8 ? j1 : j0) >> (8 * (p & 7))) & 255; }
typedef u32 V16 __attribute__((ext_vector_type(16))); typedef u32 V32 __attribute__((ext_vector_type(32)));   // registers a uniform index can walk (a plain array would live in scratch memory)
typedef _Float16 H2 __attribute__((ext_vector_type(2))); typedef float F8 __attribute__((ext_vector_type(8)));
template <int N> __device__ __forceinline__ u32 share8(u32 v) { return opq(__builtin_amdgcn_mov_dpp8(v, N * 0x249249)); }   // lane N of each 8
__device__ __forceinline__ float fd2(u32 a, u32 b, float s) { return __builtin_amdgcn_fdot2(__builtin_bit_cast(H2, a), __builtin_bit_cast(H2, b), s, false); }
template <int B, int N> __device__ __forceinline__ void ilev(int* v, bool o) {
#pragma unroll
    for (int i = 0; i < N; i += 2 * B) { const int a = v[i], b = v[i + B]; v[i] = (o ? b : a) + dxi<B>(o ? a : b); }
}
// Reads 4 KB chunks into the card's cache: c, c + inc, ... below e (numbers in the stream that the segments from g on make up), until the group's word sd[4] is odd.  dp 0, 1, 2, 3: one, two, four, eight loads in
// flight a wave.  All of it in one piece of assembly.  The compiler does not know that such a load is under way: it once used the register for half an address meanwhile, and the card hung.  And its own look at sd[4], a flat
// load, waits for every load before it: one in flight, whatever dp said.  Returns how many chunks it read
__device__ __forceinline__ u32 rahead(KSeg* g, u32 c, u32 e, u32 inc, int lane, u32 dp, LF* lds_) {
    u32 n = 0, gi = 0, x, y, v, o; unsigned long long b;
    asm volatile("s_waitcnt vmcnt(0)\n.Lra%=_1:\n\ts_cmp_ge_u32 %[c], %[e]\n\ts_cbranch_scc1 .Lra%=_9\n\tds_read_b32 %[o], %[w] offset:16\n\ts_waitcnt lgkmcnt(0)\n\tv_readfirstlane_b32 %[x], %[o]\n\ts_bitcmp1_b32 %[x], 0\n\ts_cbranch_scc1 .Lra%=_9\n"
        ".Lra%=_2:\n\ts_load_dword %[x], %[g], %[gi] offset:0x18\n\ts_waitcnt lgkmcnt(0)\n\ts_cmp_lt_u32 %[c], %[x]\n\ts_cbranch_scc1 .Lra%=_3\n\ts_add_u32 %[gi], %[gi], 16\n\ts_branch .Lra%=_2\n"
        ".Lra%=_3:\n\ts_load_dwordx2 %[b], %[g], %[gi]\n\ts_load_dword %[x], %[g], %[gi] offset:0x8\n\ts_load_dword %[y], %[g], %[gi] offset:0xc\n\ts_waitcnt lgkmcnt(0)\n\ts_sub_u32 %[x], %[c], %[x]\n\ts_lshl_b32 %[x], %[x], 12\n\ts_sub_u32 %[y], %[y], 4\n\tv_or_b32_e32 %[o], %[x], %[l]\n\tv_min_u32_e32 %[o], %[y], %[o]\n\t"
        "global_load_dword %[v], %[o], %[b]\n\ts_add_u32 %[n], %[n], 1\n\ts_add_u32 %[c], %[c], %[i]\n\ts_cmp_gt_u32 %[d], 1\n\ts_cbranch_scc1 .Lra%=_5\n\ts_cmp_eq_u32 %[d], 1\n\ts_cbranch_scc1 .Lra%=_4\n\ts_waitcnt vmcnt(0)\n\ts_branch .Lra%=_1\n"
        ".Lra%=_4:\n\ts_waitcnt vmcnt(1)\n\ts_branch .Lra%=_1\n.Lra%=_5:\n\ts_cmp_gt_u32 %[d], 2\n\ts_cbranch_scc1 .Lra%=_6\n\ts_waitcnt vmcnt(3)\n\ts_branch .Lra%=_1\n.Lra%=_6:\n\ts_waitcnt vmcnt(7)\n\ts_branch .Lra%=_1\n.Lra%=_9:\n\ts_waitcnt vmcnt(0)"
        : [n] "+s"(n), [gi] "+s"(gi), [c] "+s"(c), [x] "=&s"(x), [y] "=&s"(y), [b] "=&s"(b), [v] "=&v"(v), [o] "=&v"(o) : [g] "s"(g), [e] "s"(e), [i] "s"(inc), [d] "s"(dp), [l] "v"((u32) lane * 128u), [w] "v"((u32) (uintptr_t) lds_) : "scc", "memory");
    return n;
}
constexpr int NXT = ZW + 1;   // the LDS word where a job of a many-job phase leaves the job its group runs next.  It is claimed after the gate: claimed before it, the first groups to arrive took two each and the rest stood by
#define LP_NEXT int nj_ = 0; if (tid == 0 && !(rfl(s_) & OPEN) && multi(step & 31)) nj_ = (int) __hip_atomic_fetch_add(&run.ctl[step].next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#define LP_LEFT if (tid == 0) ((int*) lds_)[NXT] = nj_;
#ifdef LP_PROF
#define LP_T(k) { const unsigned long long t_ = rtc(); if (tid == 0 && run.prof) { unsigned long long* q_ = run.prof + ((size_t) step * PRJ + 200 + (k)) * 2; q_[0] = q_[1] = t_; } }   // where a job's time goes (wave 0's clock; jobs 200 .. of the phase)
#else
#define LP_T(k) {}
#endif
__device__ __forceinline__ bool multi(int p) { return (1u << p) & (1u << P_QA | 1u << P_AT | 1u << P_MG | 1u << P_GU); }   // more jobs than groups: a group stays until they run out
// the steps that job of step s needs are complete: -1.  Else a step with jobs nobody has claimed (or -2: give up).  Only wave 0 looks; the group acts on its word.
LP_FN int gate(LP_SIG) {
    const int s = rfl(s_); int* sd = (int*) lds_;
    if (!(s & OPEN)) {
        if (tid < 32) {
            KRun& r = *(KRun*) rflp(run_); Ctl* ctl = r.ctl; const int st_ = s & (OPEN - 1), p = s & 31, jb = rfl(job_), q = st_ - (p == P_N0 ? NP - P_DN : p == P_QA || (p == P_GU && jb < SHJ) || (p == P_QR && !(s & LONG)) ? 3 : p == P_WAIT || (p == P_DN && jb < 32) ? 2 : p == P_OUT && !((KA*) r.tab)[st_ >> 5].qsa ? P_OUT - P_REC : 1); int dec = -1; u32 spin = 0; const int nr = r.near; bool far = true; const bool own = p == P_GU && jb >= SHJ, up = p == P_U0 || p == P_U1;
            if (p == P_N0 || p == P_N1) { const int d = st_ - (p == P_N1 ? P_N1 - P_D0 : NP - P_D1);   // the inject rows of the read before: long done
#pragma nounroll
                while (d >= r.s0 && (int) sld4(ctl + d).y < 32 + 4 * 64) LP_STOPPED(r, spin)
                spin = 0; }   // a routed expert's job: the plan sets the phase's job count when it is written
#pragma nounroll
            for (;;) {
                const uint4 v = sld4(ctl + (own ? st_ : q)); const int m = v.z ? (int) v.z : Jst<T>(q & 31), n = p == P_BELL ? 33 : up ? 32 : m;
                if (own) { if (v.z) break; if (spin > 100u && !(s & CREW)) { const uint4 rt = sld4(ctl + q - 1); if ((int) rt.x < 33 + RXJ) { if ((int) sld4(ctl + q - 2).y >= 32) { dec = q - 1; break; } } else if ((int) rt.y >= 33 && (int) sld4(ctl + q).x < 2) { dec = q; break; } } }
                else if (n != 255) { const int y = (int) (up ? v.y & 63u : v.y); if (y >= n) break; if (far && n > nr && y + nr >= n) { far = false; if (tid == 0) *(volatile int*) (sd + 4) = 1; } if (spin > 100u && !(s & CREW) && (int) v.x < m && (p != P_BELL || (int) sld4(ctl + q - 1).y >= 32)) { dec = q; break; } }   // (a bell job waits here before the router's phase is open)
                if (spin == 0u && far && tid == 0) *(volatile int*) (sd + 4) = 2;   // not there yet
                if (__builtin_expect((++spin & 1023u) == 0u, 0) && over(r)) { if (tid == 0) off(r, 0x1000u + st_); dec = -2; break; }
            }
            if (tid == 0) { *sd = dec; *(volatile int*) (sd + 4) = 1; }
        } else if (tid < 32 + 32 * PFW) {
            KRun& r = *(KRun*) rflp(run_); const Seg* sg = r.seg; const u32 pw = r.pfw; if (sg && (u32) rfl(tid >> 5) <= pw && ((r.pfm >> (s & 31)) & 1u)) {
                const int w = rfl(tid >> 5); KA& a = ((KA*) r.tab)[(s & (OPEN - 1)) >> 5]; const u32 at = a.pfs[s & 31], k = rfl(sd[7]) * pw + w - 1; u32 pos = rfl(sd[4 + w]), end = at + r.look; KSeg* g = (KSeg*) sg + a.sg0;
                if (pos < at) pos = at; if (end > a.pfe) end = a.pfe;
                if (r.pfm >> 31)   // a gate that is already open reads nothing ahead
#pragma nounroll
                    while (rfl(*(volatile int*) (sd + 4)) == 0) {}
                pos += rahead(g, pos * (NG * pw) + k, end * (NG * pw), NG * pw, tid & 31, r.deep, lds_);
                if ((tid & 31) == 0) sd[4 + w] = pos; } }
        lbar(); const int d = rfl(*sd); lbar(); if (tid == 0) sd[4] = 0;
        if (d != -1) return d;
    }
#ifdef LP_PROF
    { const unsigned long long t = rtc(); if (tid == 0) *(unsigned long long*) (sd + 2) = t; }
#endif
    inv();
    return -1;
}

// the mixer's gate rows on the other card (STRATA_PEER_GATE): the activations and the bell go out beside this card's rows ...
template <int T> __device__ __forceinline__ void ring_z(KA& a, int tid) {
    constexpr int M = (576 * T + 255) / 256; u32 v[M]; const Q81* x = a.xq[0]; Q81* h = a.zx;
#pragma unroll
    for (int k = 0; k < M; ++k) { v[k] = 0; if (tid + k * 256 < 576 * T) v[k] = ld<u32>(x, (tid + k * 256) * 4); }
#pragma unroll
    for (int k = 0; k < M; ++k) if (tid + k * 256 < 576 * T) st(h, (tid + k * 256) * 4, v[k]);
    sbar(); if (tid == 0) { *(volatile u32*) a.zseq = a.ring; vsc(); }
}
// ... and the mixer's last step waits for them (a group asks once a layer)
__device__ __forceinline__ void wait_z(KRun& run, KA& a, int tid, LF* lds_) {
    int* sz = (int*) lds_ + ZW; const u32 want = a.ring; const bool seen = (u32) rfl(*(volatile int*) sz) == want; lbar(); if (seen) return;
    if (tid < 32) { u32 k = 0; const u32* f = a.zflag;
#pragma nounroll
        while ((u32) rfl(*(const volatile u32*) f) < want) { (void) rtc(); LP_STOPPED(run, k) }
        if (tid == 0) *(volatile int*) sz = (int) want; }
    lbar(); inv();
}

// inside a job: the jobs of a step are done (wave 0 looks, the others stand at the barrier); and this job's part of a step is
__device__ __forceinline__ void ready(KRun& run, int step, u32 mask, int n, int tid, LF* lds_) {
    if (tid < 32) { u32 k = 0;
#pragma nounroll
        while ((int) (sld4(run.ctl + step).y & mask) < n) LP_STOPPED(run, k) }
    lbar(); inv();
#ifdef LP_PROF
    { const unsigned long long t = rtc(); if (tid == 0) *(unsigned long long*) ((int*) lds_ + 2) = t; }
#endif
}
__device__ __forceinline__ void tell(KRun& run, int step, int job, int tid, LF* lds_) {
    sbar();
#ifdef LP_PROF
    { const unsigned long long t = rtc(); if (tid == 0 && run.prof) { unsigned long long* q = run.prof + ((size_t) step * PRJ + job) * 2; q[0] = *(unsigned long long*) ((int*) lds_ + 2); q[1] = t; } }
#endif
    if (tid == 0) (void) __hip_atomic_fetch_add(&run.ctl[step].done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// the other card has answered: each of the groups that fetch its rows looks itself
__device__ __forceinline__ void answered(KRun& run, KA& a, int tid, LF* lds_) {
    if (tid < 32) { u32 k = 0; const u32 *f = a.fpeer, want = a.ring;
#pragma nounroll
        while ((u32) rfl(*(const volatile u32*) f) < want) { (void) rtc(); LP_STOPPED(run, k) } }
    lbar(); inv();
#ifdef LP_PROF
    { const unsigned long long t = rtc(); if (tid == 0) *(unsigned long long*) ((int*) lds_ + 2) = t; }
#endif
}
// each of the 4 fetching groups has finished this many halves of experts (gate and up, then down; a byte a group)
__device__ __forceinline__ void fetched(KRun& run, int fe, u32 need, int tid) {
    if (tid < 32) { u32 k = 0;
#pragma nounroll
        while ((((sld4(run.ctl + fe).y | 0x80808080u) - need * 0x01010101u) & 0x80808080u) != 0x80808080u) LP_STOPPED(run, k) }
    lbar();
}
// ---- the pending write, the per-stream norm, the q8 image of the normed streams: one job a (token, stream)
template <int T> __device__ __forceinline__ void norm_body(KA& a, int commit, int h, int job, int tid, int lane, int wave, float* lds, const float4* g) {
    const u32 t = job >> 2, s = job & 3, wo = s * 8192 + tid * 16; float4 r[2];
    if (T == 1 && h && commit && !a.qsa) { float *hi = a.hist; const float* qk = a.qkv;  // a kept token's conv history moves here, after every recurrence job has read it
#pragma nounroll
        for (u32 i = s * 2048 + tid; i < (s + 1) * 2048; i += 256) { const float u = ld<float>(hi, i * 12, 4), v = ld<float>(hi, i * 12, 8), x = ld<float>(qk, i * 4); st(hi, i * 12, u); st(hi, i * 12, v, 4); st(hi, i * 12, x, 8); } }
    const u32 o = t * 32768 + wo; float* R = a.R; r[0] = ld<float4>(R, o); r[1] = ld<float4>(R, o + 4096);
    if (h || a.apply0) {
        const bool split = h == 0 && a.apply0 == 2; const float *bo = split ? a.acc : a.bo, *hs = a.hs; const u32 bb = t * 8192 + tid * 16; float4 b[2] = {ld<float4>(bo, bb), ld<float4>(bo, bb + 4096)};
        if (split)
#pragma unroll
            for (int k = 0; k < 2; ++k) { const float4 e = ld<float4>(hs, bb + 4096 * k); b[k].x += e.x; b[k].y += e.y; b[k].z += e.z; b[k].w += e.w; }
        const float gw = 2.0f * nsig(ld<float>(a.inj[h ^ 1], t * 16 + s * 4) * 0.25f);
#pragma unroll
        for (int k = 0; k < 2; ++k) { r[k].x = fmaf(b[k].x, gw, r[k].x); r[k].y = fmaf(b[k].y, gw, r[k].y); r[k].z = fmaf(b[k].z, gw, r[k].z); r[k].w = fmaf(b[k].w, gw, r[k].w); st(R, o + 4096 * k, r[k]); }
    }
    const float sq = ws32(r[0].x * r[0].x + r[0].y * r[0].y + r[0].z * r[0].z + r[0].w * r[0].w + r[1].x * r[1].x + r[1].y * r[1].y + r[1].z * r[1].z + r[1].w * r[1].w);
    if (lane == 0) lds[wave] = sq;
    lbar();
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) tot += lds[k];
    const float rs = __ocml_native_rsqrt_f32(tot * (1.0f / 2048.0f) + a.eps); float *xn = a.xn, *xnd = a.xnd; int8_t* xnq = a.xnq;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float4 x = make_float4(r[k].x * rs * g[k].x, r[k].y * rs * g[k].y, r[k].z * rs * g[k].z, r[k].w * rs * g[k].w); const u32 i = o + 4096 * k;
        st(xn, i, x); const float m = wmax8(amax4(x)), xd = m * (1.0f / 127.0f); const u32 c = q4(x, inv127(m)); st(xnq, i >> 2, c); if ((lane & 7) == 0) st(xnd, i >> 5, xd);
        if constexpr (KF(LP_FH)) { const float sm = wsum8((float) dot4((int) c, 0x01010101, 0)) * xd; if ((lane & 7) == 0) st(xnd, (i >> 5) + XS, sm); } }
}
// ---- the n-gram block: R += gate * value + silu(conv over the normed gated rows 9, 6 and 3 positions back and this one), one job a (token, stream).  The gate is the (normed) key's dot product with the (normed) stream.
// A gated row's norm is one factor a stream (the gates are small, 0.0003 to 0.04: eps counts), so the history is the value rows and these factors by position: a commit moves nothing.  A token past the third waits for the factor of the one three before it.
LP_FN int ple_mix(LP_SIG) {
    LP_PRO const u32 t = job0 >> 2, s = job0 & 3, wo = s * 8192 + tid * 16, o = t * 32768 + wo, bo = t * 8192 + tid * 16, cp = s * 16384 + tid * 32;
    ready(run, P_PL, ~0u, NG, tid, lds_);
    const u32 pos = (u32) sld4(run.step).x + t; const float *ky = a.pkey, *rg = a.pring, *gk = a.pgk, *gq = a.pgq, *gc = a.pgc, *ac = a.acc, *hs = a.hs; float* cg = a.pcg; const uint16_t* cw = a.pcw; float* R = a.R; float4 k[2], x[2], y[2], c[2], v[4][2]; uint4 w[2][2];
#pragma unroll
    for (int e = 0; e < 2; ++e) { k[e] = ld<float4>(ky, o + 4096 * e); x[e] = ld<float4>(gk, wo + 4096 * e); y[e] = ld<float4>(gq, wo + 4096 * e); c[e] = ld<float4>(gc, wo + 4096 * e); w[e][0] = ld<uint4>(cw, cp + 8192 * e); w[e][1] = ld<uint4>(cw, cp + 8192 * e, 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i][e] = ld<float4>(rg, ((pos - 9 + 3 * i) & 31u) * 8192 + tid * 16 + 4096 * e); }
    LP_GATE
    const float gw = 2.0f * nsig(ld<float>(a.inj[1], t * 16 + s * 4) * 0.25f); float4 r[2]; float q[4] = {};
    auto sq = [](const float4& f) { return f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w; };
#pragma unroll
    for (int e = 0; e < 2; ++e) { r[e] = ld<float4>(R, o + 4096 * e); const float4 b = ld<float4>(ac, bo + 4096 * e), h = ld<float4>(hs, bo + 4096 * e); r[e].x = fmaf(b.x + h.x, gw, r[e].x); r[e].y = fmaf(b.y + h.y, gw, r[e].y); r[e].z = fmaf(b.z + h.z, gw, r[e].z); r[e].w = fmaf(b.w + h.w, gw, r[e].w);
        q[0] += sq(k[e]); q[1] += sq(r[e]); q[2] += k[e].x * x[e].x * (r[e].x * y[e].x) + k[e].y * x[e].y * (r[e].y * y[e].y) + k[e].z * x[e].z * (r[e].z * y[e].z) + k[e].w * x[e].w * (r[e].w * y[e].w); q[3] += sq(v[3][e]); }
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float z = ws32(q[i]); if (lane == 0) lds[wave * 4 + i] = z; }
    lbar();
#pragma unroll
    for (int i = 0; i < 4; ++i) { float z = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) z += lds[j * 4 + i];
        q[i] = z; }
    constexpr float M = 1.0f / 2048.0f; const float eps = 1e-6f, d = q[2] * __ocml_native_rsqrt_f32(q[0] * M + eps) * __ocml_native_rsqrt_f32(q[1] * M + eps) * 0.022097086912079608f, g = nsig(copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)); float n[4]; n[3] = g * __ocml_native_rsqrt_f32(g * g * q[3] * M + eps);
    if (tid == 0) { cg[(pos & 31u) * 4 + s] = n[3]; vsc(); (void) __hip_atomic_fetch_or(&run.ctl[P_PL].pad[0], 1u << job0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
    if (t > 2) { const u32 need = (1u << (job0 - 12)) | (t > 5 ? 1u << (job0 - 24) : 0u);
        if (tid < 32) { u32 i = 0;
#pragma nounroll
            while ((sld4(run.ctl + P_PL).w & need) != need) LP_STOPPED(run, i) }
        lbar(); inv(); }
#pragma unroll
    for (int i = 0; i < 3; ++i) n[i] = ld<float>(cg, ((pos - 9 + 3 * i) & 31u) * 16 + s * 4);
#pragma unroll
    for (int e = 0; e < 2; ++e) { const float f[4][4] = {{v[0][e].x, v[0][e].y, v[0][e].z, v[0][e].w}, {v[1][e].x, v[1][e].y, v[1][e].z, v[1][e].w}, {v[2][e].x, v[2][e].y, v[2][e].z, v[2][e].w}, {v[3][e].x, v[3][e].y, v[3][e].z, v[3][e].w}}; const u32 h[8] = {w[e][0].x, w[e][0].y, w[e][0].z, w[e][0].w, w[e][1].x, w[e][1].y, w[e][1].z, w[e][1].w}; const float m[4] = {c[e].x, c[e].y, c[e].z, c[e].w}; float u[4] = {r[e].x, r[e].y, r[e].z, r[e].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float z = (f[0][j] * n[0] * hf(h[2 * j]) + f[1][j] * n[1] * hf(h[2 * j] >> 16) + f[2][j] * n[2] * hf(h[2 * j + 1]) + f[3][j] * n[3] * hf(h[2 * j + 1] >> 16)) * m[j]; u[j] += f[3][j] * g + nsilu(z); }
        st(R, o + 4096 * e, make_float4(u[0], u[1], u[2], u[3])); }
    return -1;
}
LP_FN int hc_norm(LP_SIG) {
    LP_PRO const int h = p == P_N1, job = job0, commit = run.commit; const u32 wo = (job & 3) * 8192 + tid * 16; const float* wn = a.hc[h].norm;
    if (!h && a.pcw) { const int g_ = rfl(ple_mix<T>(LP_ARG)); if (g_ != -1) return g_; } else LP_GATE
    const float4 g[2] = {ld<float4>(wn, wo), ld<float4>(wn, wo + 4096)}; norm_body<T>(a, commit, h, job, tid, lane, wave, lds, g);
    return -1;
}
// ---- down: 8 rows of 8192 a job, one wave a 1024-column slab, the rows in registers, the tokens in a loop
LP_FN int hc_down(LP_SIG) {
    LP_PRO const int h = p == P_D1, job = job0;
    constexpr int U = 8; const u32 row0 = job * U; const int8_t* dw = a.hc[h].down;
    if constexpr (KF(LP_FH)) {   // K blocks: a lane holds half of two neighbouring groups of 32, and takes care of one group's min
        constexpr int F = LP_FH; constexpr u32 bb = BB(F), rb = 32 * bb; const int sub = tid & 7; const u32 sk = tid >> 3, w0 = row0 * rb + sk * bb; Raw r[U]; Dec d[U];
#pragma unroll
        for (int u = 0; u < U; ++u) r[u] = get<F>((const uint8_t*) dw, w0 + u * rb, sub);
        const KC k = kc(sub);
#pragma unroll
        for (int u = 0; u < U; ++u) d[u] = dec<F>(r[u], sub, k);
        LP_GATE
        const int8_t* xq = a.xnq; const float* xd = a.xnd; const u32 c0 = sk * 256 + (sub & 6) * 32 + (sub & 1) * 16, b0 = (sk * 8 + (sub & 6)) * 4, m0 = (sk * 8 + sub) * 4 + XS; UV32 va, vb; FV32 vd;   // every token's activations in flight at once
#pragma unroll
        for (int t = 0; t < T; ++t) { const u32 o = c0 + t * 8192; const uint4 x = ld<uint4>(xq, o), y = ld<uint4>(xq, o, 32); const float2 e = ld<float2>(xd, b0 + t * 1024); va[t * 4] = x.x; va[t * 4 + 1] = x.y; va[t * 4 + 2] = x.z; va[t * 4 + 3] = x.w; vb[t * 4] = y.x; vb[t * 4 + 1] = y.y; vb[t * 4 + 2] = y.z; vb[t * 4 + 3] = y.w; vd[t * 4] = e.x; vd[t * 4 + 1] = e.y; vd[t * 4 + 2] = ld<float>(xd, m0 + t * 1024); }
#pragma nounroll
        for (u32 t = 0; t < T; ++t) {
            const int i = rfl((int) t * 4); const uint4 xa = make_uint4(va[i], va[i + 1], va[i + 2], va[i + 3]), xb = make_uint4(vb[i], vb[i + 1], vb[i + 2], vb[i + 3]); const float2 ds = make_float2(vd[i], vd[i + 1]); const float ms = vd[i + 2]; float v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = fmaf(-d[u].ga, ms, fmaf((float) dot16(d[u].wb, xb, 0), d[u].fb * ds.y, (float) dot16(d[u].wa, xa, 0) * (d[u].fa * ds.x)));
            const float s = tsum<U>(v, lane); if (lane < U) lds[t * 64 + lane * 8 + wave] = s; }
    } else {
    const u32 col = tid * 32, blk = tid * 4; const float* sw = a.hc[h].sd;
    uint4 wa[U], wb[U]; float wd[U]; const u32 wo = row0 * 8192 + col, so = row0 * 1024 + blk;
#pragma unroll
    for (int u = 0; u < U; ++u) { wa[u] = ld<uint4>(dw, wo + u * 8192); wb[u] = ld<uint4>(dw, wo + u * 8192, 16); wd[u] = ld<float>(sw, so + (u >> 1) * 2048, (u & 1) * 1024); }
    LP_GATE
    const int8_t* xq = a.xnq; const float* xd = a.xnd; uint4 xa = ld<uint4>(xq, col), xb = ld<uint4>(xq, col, 16); float da = ld<float>(xd, blk);
#pragma nounroll
    for (u32 t = 0; t < T; ++t) {
        uint4 na = xa, nb = xb; float nd = da; if (t + 1 < T) { const u32 o = col + (t + 1) * 8192; na = ld<uint4>(xq, o); nb = ld<uint4>(xq, o, 16); nd = ld<float>(xd, o >> 3); }
        float v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = (wd[u] * da) * (float) dot32(wa[u], wb[u], xa, xb);
        const float r = tsum<U>(v, lane); if (lane < U) lds[t * 64 + lane * 8 + wave] = r;
        xa = na; xb = nb; da = nd;
    } }
    lbar();
    if (tid < 8 * T) { float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += lds[tid * 8 + k];
        st(a.lo, ((tid >> 3) * 256 + row0 + (tid & 7)) * 4, nsilu(s * 0.25f)); }
    return -1;
}
// ---- a bf16 inject row of 8192 a job, beside the down rows
LP_FN int bf_rows(LP_SIG) {
    LP_PRO const int h = p == P_D1, job = job0 - 32; const u32 col = tid * 32; const uint16_t* wp = a.hc[h].inj; uint4 w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = ld<uint4>(wp, col * 2 + job * 16384, 16 * k);
    LP_GATE
    const float* fp = a.xn; u32 o = col * 4;
#pragma nounroll
    for (int t = 0; t < T; ++t, o += 32768) { float s = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) s = bf8(w[k], ld<float4>(fp, o, 32 * k), ld<float4>(fp, o, 32 * k + 16), s);
        s = ws32(s); if (lane == 0) lds[t * 8 + wave] = s; }
    lbar();
    if (tid < T) { float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += lds[tid * 8 + k];
        st(a.inj[h], tid * 16 + job * 4, s); }
    return -1;
}
__device__ __forceinline__ void i8f8(uint2 r, float* w) {   // 8 signed bytes as floats
#pragma unroll
    for (int k = 0; k < 4; ++k) { w[k] = (float) (int) (int8_t) (r.x >> (8 * k)); w[4 + k] = (float) (int) (int8_t) (r.y >> (8 * k)); }
}
// ---- 8 int8 rows of 2048 a job: the router's (job 32: the shared expert's gate) or the indexer's; 8 columns a lane, and every token's 8 activations in flight at once
LP_FN int bf_sq(LP_SIG) {
    LP_PRO const bool ix = p == P_QA, sg = !ix && job0 == 32; u32 row = job0 * 8, ldo = 256, at = 0; const int8_t* wp = a.w8; float* out = a.logits;   // (at: where these rows begin among w8's)
    if (ix) { at = 257; out = a.q.iraw; ldo = 128; if (job0 > 15) { out = a.q.qidx; ldo = 512; row -= 128; at = 257 + 128; } }
    const u32 r0 = sg ? 256u : at + row, rs = sg ? 0u : 2048u, wo = tid * 8 + r0 * 2048u; uint2 r[8]; float w[8][8]; const float sc = ld<float>(a.s8, (r0 + (sg ? 0u : (u32) (tid & 7))) * 4);
#pragma unroll
    for (int u = 0; u < 8; ++u) r[u] = ld<uint2>(wp, wo + u * rs);
#pragma unroll
    for (int u = 0; u < 8; ++u) i8f8(r[u], w[u]);
    LP_GATE LP_NEXT
    const float* fp = a.mixed; FV32 xa, xb;
#pragma unroll
    for (int t = 0; t < T; ++t) { const float4 x = ld<float4>(fp, tid * 32 + t * 8192), y = ld<float4>(fp, tid * 32 + t * 8192, 16); xa[t * 4] = x.x; xa[t * 4 + 1] = x.y; xa[t * 4 + 2] = x.z; xa[t * 4 + 3] = x.w; xb[t * 4] = y.x; xb[t * 4 + 1] = y.y; xb[t * 4 + 2] = y.z; xb[t * 4 + 3] = y.w; }
    if (ix && job0 == 0 && a.zh != nullptr && !(rfl(s_) & CREW)) ring_z<T>(a, tid);
#pragma nounroll
    for (int t = 0; t < T; ++t) { const int o = rfl(t * 4); const float x[8] = {xa[o], xa[o + 1], xa[o + 2], xa[o + 3], xb[o], xb[o + 1], xb[o + 2], xb[o + 3]}; float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) { float s = w[u][0] * x[0];
#pragma unroll
            for (int k = 1; k < 8; ++k) s = fmaf(w[u][k], x[k], s);
            v[u] = s; }
        const float s = tsum<8>(v, lane); if (lane < 8) lds[t * 64 + lane * 8 + wave] = s; }
    lbar();
    if (tid < 8 * T) { float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += lds[tid * 8 + k];
        s *= sc; if (!sg) st(out, ((tid >> 3) * ldo + row + (tid & 7)) * 4, s); else if ((tid & 7) == 0) st(a.sg, (tid >> 3) * 4, nsig(s)); }
    LP_LEFT return -1;
}
// ---- up: 64 output dims a job, 8 a wave, 8 lanes a stream's row; the mix over the 4 streams and its q8_1 image (the second read also goes to the doorbell)
LP_FN int hc_up(LP_SIG) {
    LP_PRO const int h = p == P_U1, job = job0;
    constexpr bool KU = KF(LP_FH); constexpr int U = 8, LW = KU ? 80 : 72; const u32 s = lane >> 3, b = lane & 7, d0 = job * 64 + wave * U, row = s * 2048 + d0, wo = row * 256 + b * 32, so = row * 32 + b * 4; const int8_t* uw = a.hc[h].up; const float* sw = a.hc[h].su;
    uint4 wa[U], wb[U]; float wd[U]; Dec dk[U];
    if constexpr (KU) { constexpr u32 bb = BB(LP_FH); Raw r[U];
#pragma unroll
        for (int u = 0; u < U; ++u) r[u] = get<LP_FH>((const uint8_t*) uw, row * bb, b, u * bb);
        const KC k = kc(b);
#pragma unroll
        for (int u = 0; u < U; ++u) dk[u] = dec<LP_FH>(r[u], b, k);
    } else
#pragma unroll
    for (int u = 0; u < U; ++u) { wa[u] = ld<uint4>(uw, wo, u * 256); wb[u] = ld<uint4>(uw, wo, u * 256 + 16); wd[u] = ld<float>(sw, so, u * 32); }
    LP_GATE
    u32* lq = reinterpret_cast<u32*>(lds); float* mx = lds + LW * T; const u32 xo = (row + b) * 4; const float* xn = a.xn; float xs __attribute__((ext_vector_type(8)));
#pragma unroll
    for (int t = 0; t < T; ++t) xs[t] = ld<float>(xn, xo + t * 32768);
#pragma nounroll
    for (u32 t = wave >> 1; t < T; t += 4) { const u32 i = (wave & 1) * 32 + lane; const float4 v = ld<float4>(a.lo, t * 1024 + i * 16); const float m = wmax8(amax4(v)); const u32 c = q4(v, inv127(m)); lq[t * LW + i] = c; if ((i & 7) == 0) lds[t * LW + 64 + (i >> 3)] = m * (1.0f / 127.0f);
        if constexpr (KU) { const float sm = wsum8((float) dot4((int) c, 0x01010101, 0)) * (m * (1.0f / 127.0f)); if ((i & 7) == 0) lds[t * LW + 72 + (i >> 3)] = sm; } }
    lbar();
    float *tap = h ? nullptr : a.tap, *mo = a.mixed; const u32 ts = a.tap_stride;
#pragma nounroll
    for (u32 t = 0; t < T; ++t) {
        const float x = xs[rfl(t)]; float v[U];
        if constexpr (KU) { const u32* l = lq + t * LW + (b & 6) * 8 + (b & 1) * 4; const uint4 la = make_uint4(l[0], l[1], l[2], l[3]), lb = make_uint4(l[8], l[9], l[10], l[11]); const float *ld_ = lds + t * LW + 64, da = ld_[b & 6], db = ld_[(b & 6) + 1], ms = ld_[8 + b];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = fmaf(-dk[u].ga, ms, fmaf((float) dot16(dk[u].wb, lb, 0), dk[u].fb * db, (float) dot16(dk[u].wa, la, 0) * (dk[u].fa * da)));
        } else { const u32* l = lq + t * LW + b * 8; const uint4 la = make_uint4(l[0], l[1], l[2], l[3]), lb = make_uint4(l[4], l[5], l[6], l[7]); const float d = lds[t * LW + 64 + b];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = (wd[u] * d) * (float) dot32(wa[u], wb[u], la, lb); }
        lev<1, 8>(v, (lane & 1) != 0); lev<2, 8>(v, (lane & 2) != 0); lev<4, 8>(v, (lane & 4) != 0);   // lane b: the gate of dim d0 + b, this stream
        float m = x * nsig(v[0]); m += dx<8>(m); m += dx<16>(m); m *= 0.25f;
        if (lane < 8) { st(mo, (t * 2048 + d0 + b) * 4, m); mx[t * 64 + wave * 8 + b] = m; if (tap) st(tap, (t * ts + d0 + b) * 4, m); }
    }
    lbar();
    Q81* xq = a.xq[h];
#pragma nounroll
    for (u32 k = wave; k < 2 * T; k += 8) { const u32 t = k >> 1, bl = k & 1; const float v = mx[t * 64 + bl * 32 + lane]; q81(xq, t * 64 + job * 2 + bl, v, lane); }
    return -1;
}
// ---- a whole hyper-connection read by a crew of 32 groups: 8 down rows, 64 up dims (and 8 router rows) each, and at wide windows a norm job.  A step's weights fly while the step before it ends; no claims, no calls in between.
LP_FN int crew_d(LP_SIG) {
    LP_PRO const int h = p == P_N1, job = job0;
    if constexpr (KF(LP_FH)) {
        if (T > 2 && !h && 8 + job < 4 * T && a.pcw) { const int g_ = rfl(ple_mix<T>(tid, s_, 8 + job, run_, lds_)); if (g_ != -1) return g_; }   // (first: nothing sits in registers yet)
        constexpr int F = LP_FH, U = 8, LW = 80; constexpr u32 bb = BB(F), rb = 32 * bb; const int sub = tid & 7; const u32 sk = tid >> 3; const uint8_t* dw = (const uint8_t*) a.hc[h].down; const KC k = kc(sub); Dec d[U];
        { Raw r[U]; const u32 w0 = job * U * rb + sk * bb;
#pragma unroll
            for (int u = 0; u < U; ++u) r[u] = get<F>(dw, w0 + u * rb, sub);
#pragma unroll
            for (int u = 0; u < U; ++u) d[u] = dec<F>(r[u], sub, k); }
        if (T > 2 && 8 + job < 4 * T) { const int nj = 8 + job; const u32 wo = (nj & 3) * 8192 + tid * 16; const float* wn = a.hc[h].norm;
            LP_GATE const float4 g[2] = {ld<float4>(wn, wo), ld<float4>(wn, wo + 4096)}; norm_body<T>(a, run.commit, h, nj, tid, lane, wave, lds, g); tell(run, step, nj, tid, lds_); ready(run, step, ~0u, 4 * T, tid, lds_);
        } else { const int g_ = rfl(gate<T>(tid, (s_ & ~OPEN) + 1, job_, run_, lds_)); if (g_ != -1) return g_; }
        { const int8_t* xq = a.xnq; const float* xd = a.xnd; const u32 c0 = sk * 256 + (sub & 6) * 32 + (sub & 1) * 16, b0 = (sk * 8 + (sub & 6)) * 4, m0 = (sk * 8 + sub) * 4 + XS; UV32 va, vb; FV32 vd;
#pragma unroll
            for (int t = 0; t < T; ++t) { const u32 o = c0 + t * 8192; const uint4 x = ld<uint4>(xq, o), y = ld<uint4>(xq, o, 32); const float2 e = ld<float2>(xd, b0 + t * 1024); va[t * 4] = x.x; va[t * 4 + 1] = x.y; va[t * 4 + 2] = x.z; va[t * 4 + 3] = x.w; vb[t * 4] = y.x; vb[t * 4 + 1] = y.y; vb[t * 4 + 2] = y.z; vb[t * 4 + 3] = y.w; vd[t * 4] = e.x; vd[t * 4 + 1] = e.y; vd[t * 4 + 2] = ld<float>(xd, m0 + t * 1024); }
#pragma nounroll
            for (u32 t = 0; t < T; ++t) {
                const int i = rfl((int) t * 4); const uint4 xa = make_uint4(va[i], va[i + 1], va[i + 2], va[i + 3]), xb = make_uint4(vb[i], vb[i + 1], vb[i + 2], vb[i + 3]); const float2 ds = make_float2(vd[i], vd[i + 1]); const float ms = vd[i + 2]; float v[U];
#pragma unroll
                for (int u = 0; u < U; ++u) v[u] = fmaf(-d[u].ga, ms, fmaf((float) dot16(d[u].wb, xb, 0), d[u].fb * ds.y, (float) dot16(d[u].wa, xa, 0) * (d[u].fa * ds.x)));
                const float s = tsum<U>(v, lane); if (lane < U) lds[t * 64 + lane * 8 + wave] = s; } }
        // the up rows and the router's fly while the down step ends
        const u32 ss = lane >> 3, b = sub, d0 = job * 64 + wave * U, row = ss * 2048 + d0; const uint8_t* uw = (const uint8_t*) a.hc[h].up; Raw ru[U]; uint2 rr[U]; float rs;
#pragma unroll
        for (int u = 0; u < U; ++u) ru[u] = get<F>(uw, row * bb, b, u * bb);
        { const int8_t* wp = a.w8; const u32 wo = h ? tid * 8 + job * 16384 : 0u, ws = h ? 2048u : 0u;   // (no branch: the registers' merge behind it would wait for these loads)
#pragma unroll
            for (int u = 0; u < U; ++u) rr[u] = ld<uint2>(wp, wo + u * ws);
            rs = ld<float>(a.s8, (job * 8 + (tid & 7)) * 4); }
        lbar();
        if (tid < 8 * T) { float s = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) s += lds[tid * 8 + i];
            st(a.lo, ((tid >> 3) * 256 + job * U + (tid & 7)) * 4, nsilu(s * 0.25f)); }
        tell(run, step + 1, job, tid, lds_); Dec dk[U];
#pragma unroll
        for (int u = 0; u < U; ++u) dk[u] = dec<F>(ru[u], b, k);
        ready(run, step + 1, 63u, 32, tid, lds_);
        { u32* lq = reinterpret_cast<u32*>(lds); float* mx = lds + LW * T; const u32 xo = (row + b) * 4; const float* xn = a.xn; float xs __attribute__((ext_vector_type(8)));
#pragma unroll
            for (int t = 0; t < T; ++t) xs[t] = ld<float>(xn, xo + t * 32768);
#pragma nounroll
            for (u32 t = wave >> 1; t < T; t += 4) { const u32 i = (wave & 1) * 32 + lane; const float4 v = ld<float4>(a.lo, t * 1024 + i * 16); const float m = wmax8(amax4(v)); const u32 c = q4(v, inv127(m)); lq[t * LW + i] = c; const float sm = wsum8((float) dot4((int) c, 0x01010101, 0)) * (m * (1.0f / 127.0f)); if ((i & 7) == 0) { lds[t * LW + 64 + (i >> 3)] = m * (1.0f / 127.0f); lds[t * LW + 72 + (i >> 3)] = sm; } }
            lbar();
            float *tap = h ? nullptr : a.tap, *mo = a.mixed; const u32 ts = a.tap_stride;
#pragma nounroll
            for (u32 t = 0; t < T; ++t) {
                const float x = xs[rfl(t)]; float v[U]; const u32* l = lq + t * LW + (b & 6) * 8 + (b & 1) * 4; const uint4 la = make_uint4(l[0], l[1], l[2], l[3]), lb = make_uint4(l[8], l[9], l[10], l[11]); const float *ld_ = lds + t * LW + 64, da = ld_[b & 6], db = ld_[(b & 6) + 1], ms = ld_[8 + b];
#pragma unroll
                for (int u = 0; u < U; ++u) v[u] = fmaf(-dk[u].ga, ms, fmaf((float) dot16(dk[u].wb, lb, 0), dk[u].fb * db, (float) dot16(dk[u].wa, la, 0) * (dk[u].fa * da)));
                lev<1, 8>(v, (lane & 1) != 0); lev<2, 8>(v, (lane & 2) != 0); lev<4, 8>(v, (lane & 4) != 0);
                float m = x * nsig(v[0]); m += dx<8>(m); m += dx<16>(m); m *= 0.25f;
                if (lane < 8) { st(mo, (t * 2048 + d0 + b) * 4, m); mx[t * 64 + wave * 8 + b] = m; if (tap) st(tap, (t * ts + d0 + b) * 4, m); }
            }
            lbar();
            Q81* xq = a.xq[h];
#pragma nounroll
            for (u32 i = wave; i < 2 * T; i += 8) { const u32 t = i >> 1, bl = i & 1; const float v = mx[t * 64 + bl * 32 + lane]; q81(xq, t * 64 + job * 2 + bl, v, lane); } }
        tell(run, step + 2, job, tid, lds_);
        if (!h) return -1;
        ready(run, step + 2, ~0u, 32, tid, lds_);
        { const float* fp = a.mixed; FV32 xa, xb; float w[U][8];
#pragma unroll
            for (int t = 0; t < T; ++t) { const float4 x = ld<float4>(fp, tid * 32 + t * 8192), y = ld<float4>(fp, tid * 32 + t * 8192, 16); xa[t * 4] = x.x; xa[t * 4 + 1] = x.y; xa[t * 4 + 2] = x.z; xa[t * 4 + 3] = x.w; xb[t * 4] = y.x; xb[t * 4 + 1] = y.y; xb[t * 4 + 2] = y.z; xb[t * 4 + 3] = y.w; }
#pragma unroll
            for (int u = 0; u < U; ++u) i8f8(rr[u], w[u]);
#pragma nounroll
            for (int t = 0; t < T; ++t) { const int o = rfl(t * 4); const float x[8] = {xa[o], xa[o + 1], xa[o + 2], xa[o + 3], xb[o], xb[o + 1], xb[o + 2], xb[o + 3]}; float v[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) { float s = w[u][0] * x[0];
#pragma unroll
                    for (int i = 1; i < 8; ++i) s = fmaf(w[u][i], x[i], s);
                    v[u] = s; }
                const float s = tsum<8>(v, lane); if (lane < 8) lds[t * 64 + lane * 8 + wave] = s; }
            lbar();
            if (tid < 8 * T) { float s = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) s += lds[tid * 8 + i];
                st(a.logits, ((tid >> 3) * 256 + job * 8 + (tid & 7)) * 4, s * rs); } }
        tell(run, step + 3, job, tid, lds_);
    }
    return -1;
}
// ---- sideways rows: a wave takes one 1024-column slab, NC columns of activations in registers, and walks down its rows U at a time
template <int NC> struct XR { uint4 a[NC], b[NC]; float da[NC], db[NC], ms[NC]; };
template <int FMT, int NC, class F> __device__ __forceinline__ void loadx(XR<NC>& x, const Q81* q, int sub, F&& at) {   // at(k): the byte offset of the 8 q8_1 blocks of column k that face this lane's superblock
    constexpr bool KQ = FMT == 13 || FMT == 12, ONE = FMT == 23 || FMT == 8; int ba, la, bb, lb; where<FMT>(sub, ba, la, bb, lb); const u32 oa = ba * 36 + la * 16, od = ba * 36;
#pragma unroll
    for (int t = 0; t < NC; ++t) { const u32 o = at(t), pa = opq(o + oa), pd = opq(o + od); x.a[t] = ld<uint4>(q, pa, 4); x.b[t] = ld<uint4>(q, pa, ONE ? 20 : 40); x.da[t] = (float) ld<_Float16>(q, pd); x.db[t] = ONE ? x.da[t] : (float) ld<_Float16>(q, pd, 36); }
    if constexpr (KQ) { const u32 om = (ba + (sub & 1)) * 36;
#pragma unroll
        for (int t = 0; t < NC; ++t) { const u32 o = opq(at(t) + om), i1 = opqs(0x01010101u); const uint4 one = make_uint4(i1, i1, i1, i1); x.ms[t] = (float) dot32(one, one, ld<uint4>(q, o, 4), ld<uint4>(q, o, 20)) * (float) ld<_Float16>(q, o); } }
}
template <int FMT, int NC, int U, int NV> __device__ __forceinline__ void dots(const Raw* raw, const XR<NC>& x, int sub, const KC& k, float (&v)[NV]) {
    constexpr bool KQ = FMT == 13 || FMT == 12, ONE = FMT == 23 || FMT == 8;
#pragma unroll
    for (int u = 0; u < U; ++u) { const Dec d = dec<FMT>(raw[u], sub, k);
#pragma unroll
        for (int t = 0; t < NC; ++t) {
            const int sa = dot16(d.wa, x.a[t], 0), s2 = dot16(d.wb, x.b[t], ONE ? sa : 0);
            float f; if constexpr (ONE) f = (float) s2 * (d.fa * x.da[t]); else f = fmaf((float) s2, d.fb * x.db[t], (float) sa * (d.fa * x.da[t])); if constexpr (KQ) f = fmaf(-d.ga, x.ms[t], f); v[u * NC + t] = f; } }
}
template <int FMT, int NC, int U, class P> __device__ __forceinline__ void walk(Raw* raw, const XR<NC>& x, int sub, int lane, int q, int q1_, P&& rows, float* o) {   // steps [q, q1_) of U rows; raw = step q's rows; rows(q, raw) fetches
    constexpr int NV = p2(U * NC); KC k{}; if constexpr (FMT == 13 || FMT == 12) k = kc(sub);
#pragma nounroll
    for (;;) {
        float v[NV]; dots<FMT, NC, U>(raw, x, sub, k, v);
#pragma unroll
        for (int k = U * NC; k < NV; ++k) v[k] = 0.f;
        ++q; if (q < q1_) rows(q, raw);
        const float r = tsum<NV>(v, lane); if (lane < U * NC) o[lane] = r;
        o += U * NC; if (q >= q1_) break;
    }
}
// the same with two sets of registers: while one step is computed the next one's rows are on their way
template <int FMT, int NC, int U, class P> __device__ __forceinline__ void walk2(const XR<NC>& x, int sub, int lane, int n, P&& rows, Raw* A, Raw* B, float* o) {   // n even; A, B: steps 0 and 1, already asked for
    constexpr int NV = p2(U * NC); KC k{}; if constexpr (FMT == 13 || FMT == 12) k = kc(sub); int q = 2;
    auto step = [&](Raw* w) { float v[NV]; dots<FMT, NC, U>(w, x, sub, k, v);
#pragma unroll
        for (int i = U * NC; i < NV; ++i) v[i] = 0.f;
        if (q < n) rows(q, w); ++q; const float r = tsum<NV>(v, lane); if (lane < U * NC) o[lane] = r; o += U * NC; };
#pragma nounroll
    do { step(A); step(B); } while (q < n + 2);
}
// The routed experts' down rows (Q4_K): 2 U rows a wave of every expert in turn, summed by token into ac (lane & 15 = u, lane >> 4 = which of the pair).  The expert at work is held decoded; the next one's
// rows and the next hidden row are in flight meanwhile.  (Asking for every expert's rows at once is slower: loads return in order, so all of the arithmetic would wait for the last of them.)
template <int U, class P, class W> __device__ __forceinline__ void dn_walk(F8& ac, int E, uint4 r4, Raw* w, P&& plan, const Q81* hq, u32 off, int lane, W&& weight) {   // w: the first expert's rows, already asked for; plan(g): its record
    struct XP { uint4 a, b; _Float16 da, db; }; const int sub = lane & 7, sb = (lane >> 3) & 1; const KC k = kc(sub); const bool odd = (lane & 1) != 0, five = (lane & 15) == 4; int ba, la, bb, lb; where<12>(sub, ba, la, bb, lb); const u32 oa = (sb * 8 + ba) * 36 + la * 16, od = (sb * 8 + ba) * 36; const int i1 = (int) opqs(0x01010101u), ones[4] = {i1, i1, i1, i1};
    auto fx = [&](int i) { XP p; const u32 pa = opq(i * 576 + oa), pd = opq(i * 576 + od); p.a = ld<uint4>(hq, pa, 4); p.b = ld<uint4>(hq, pa, 40); p.da = ld<_Float16>(hq, pd); p.db = ld<_Float16>(hq, pd, 36); return p; };
    auto ask = [&](const uint4& q, Raw* o) { const uint8_t* p = (const uint8_t*) (q.x | (unsigned long long) q.y << 32);
#pragma unroll
        for (int u = 0; u < U; ++u) o[u] = get<12>(p, off, sub, u * 576); };
    uint4 rn = r4; if (E > 1) { rn = plan(1); } unsigned long long m = r4.z | (unsigned long long) r4.w << 32; int g = 0, i = __builtin_ctzll(m); m &= m - 1; XP c = fx(i), d = c; Dec e[U];
#pragma unroll
    for (int u = 0; u < U; ++u) e[u] = dec<12>(w[u], sub, k);
    if (E > 1) ask(rn, w);
#pragma nounroll
    for (;;) {
        const unsigned long long mn = rn.z | (unsigned long long) rn.w << 32; const int j = m ? __builtin_ctzll(m) : g + 1 < E ? __builtin_ctzll(mn) : -1; if (j >= 0) d = fx(j);
        const float da = (float) c.da, db = (float) c.db; int sm[2] = {dot16(ones, c.a, 0), dot16(ones, c.b, 0)}; ilev<1, 2>(sm, odd); const float ms = (float) sm[0] * (odd ? db : da); float v[U];   // a group's 32 codes sit in two neighbouring lanes
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = fmaf(-e[u].ga, ms, fmaf((float) dot16(e[u].wb, c.b, 0), e[u].fb * db, (float) dot16(e[u].wa, c.a, 0) * (e[u].fa * da)));
        float y = 0.f; if constexpr (U == 5) { y = v[4]; y += dx<1>(y); y += dx<2>(y); y += dx<4>(y); y += dx<8>(y); } const float z = t4s16(v, lane); ac[i >> 3] += (U == 5 && five ? y : z) * weight(i);
        if (j < 0) break;
        if (m) m &= m - 1;
        else { m = mn & (mn - 1); ++g;
#pragma unroll
            for (int u = 0; u < U; ++u) e[u] = dec<12>(w[u], sub, k);
            if (g + 1 < E) { rn = plan(g + 1); ask(rn, w); } }
        i = j; c = d;
    }
}
// ---- the mixer's activations and the bell for its gate rows, by one fixed group that has waited for them; once on stale data first: a phase run by one group always finds its code cold, and on a busy bus that costs microseconds
LP_FN int ringz(LP_SIG) {
    LP_PRO constexpr int M = (576 * T + 255) / 256; const Q81* x = a.xq[0]; Q81* h = a.zx; u32* zs = a.zseq; const u32 ring = a.ring;
#pragma nounroll
    for (int go = 0; go < 2; ++go) {
        if (go) { LP_GATE }
        u32 v[M];
#pragma unroll
        for (int k = 0; k < M; ++k) { v[k] = 0; if (tid + k * 256 < 576 * T) v[k] = ld<u32>(x, (tid + k * 256) * 4); }
#pragma unroll
        for (int k = 0; k < M; ++k) if (tid + k * 256 < 576 * T) st(h, (tid + k * 256) * 4, v[k]);
        sbar(); if (tid == 0 && go) *(volatile u32*) zs = ring; }
    if (!a.qsa) tell(run, step, 0, tid, lds_);
    return -1;
}
// qkv and z share their input: one row space of 12288, 160 teams of two slabs
LP_FN int gemv_qz(LP_SIG) {
    LP_PRO const bool off = a.zh != nullptr; if (off && job0 == 0) { LP_GATE ring_z<T>(a, tid); return -1; }   // (crews: ringz)
    const u32 job = job0 - off;
    // Of two groups on a WGP the one launched first gets the arithmetic units first: at wide windows its rows take 20 us, the other's 31.  Jobs 1-19 are the older groups' (fixed crews): more rows for them, so that both end together.
    constexpr int AS[9] = {0, 26, 28, 30, 32, 33, 34, 35, 36}, AO = AS[T], AY = ((4096 - 76 * AO) * 1024 + 79) / 80; auto at = [](int t) { return t < 76 ? t * AO : 76 * AO + (((t - 76) * AY) >> 10); };
    constexpr int F = LP_FQ, U = RU(F), N1 = 8192, N2 = 4096, RR = 80; constexpr u32 bb = BB(F), rb = 8 * bb;   // 6144 steps over 160 teams: 38.4 each; without z 4096 over 156: 26.3
    const int slab = wave & 1, grp = wave >> 1, team = job * 4 + grp, sub = lane & 7, sb = slab * 4 + (lane >> 3), q0 = rfl(off ? at(team) : div5(team * (384 / U))), q1_ = rfl(off ? at(team + 1) : div5((team + 1) * (384 / U))); const uint8_t *w1 = a.wqkv, *w2 = a.wz;
    auto rows = [&](int q, Raw* raw) { const bool z = q * U >= N1; const uint8_t* w = z ? w2 : w1; const u32 o = (u32) (q * U - (z ? N1 : 0)) * rb + sb * bb; raw[0] = get<F>(w, o, sub); raw[1] = get<F>(w, o, sub, rb); if constexpr (U == 4) { raw[2] = get<F>(w, o + 2 * rb, sub); raw[3] = get<F>(w, o + 2 * rb, sub, rb); } };
    Raw raw[U]; rows(q0, raw);
    LP_GATE
    XR<T> x; loadx<F>(x, a.xq[0], sub, [&](int t) { return (u32) (t * 64 + sb * 8) * 36; });
    walk<F, T, U>(raw, x, sub, lane, q0, q1_, rows, lds + wave * RR * T);
    lbar();
    const int nr = (q1_ - q0) * U; float *y1 = a.qkv, *y2 = a.z; const float* l = lds + grp * 2 * RR * T;
#pragma nounroll
    for (int i = slab * 32 + lane; i < nr * T; i += 64) { const u32 r = ((u32) i * (65536u / T + 1)) >> 16, t = i - r * T, row = q0 * U + r; const float s = l[i] + l[RR * T + i]; if (row < N1) st(y1, (t * N1 + row) * 4, s); else st(y2, (t * N2 + row - N1) * 4, s); }
    return -1;
}
// Q8_0 rows: the out projection (2048 rows of 4096, 80 teams of four slabs), or 64 hidden rows of the shared expert (gate and up, two slabs each)
LP_FN int gemv_8(LP_SIG) {
    LP_PRO const bool out = p == P_OUT; const u32 job = job0;
    constexpr int F = LP_FO, U = RU(F), RR = 32; constexpr u32 bb = BB(F);
    const int slab = out ? wave & 3 : wave & 1, grp = wave >> 2, team = job * 2 + grp, sub = lane & 7, sb = slab * 4 + (lane >> 3), q0 = rfl(out ? div5(team * (128 / U)) : (job * 64 + grp * 32) / U), q1_ = rfl(out ? div5((team + 1) * (128 / U)) : q0 + 32 / U);
    const u32 rb = out ? 16 * bb : 8 * bb; const uint8_t* w = out ? a.wout : (wave & 2) ? a.shu : a.shg; auto rows = [&](int q, Raw* raw) { const u32 o = (u32) (q * U) * rb + sb * bb;
#pragma unroll
        for (int u = 0; u < U; ++u) raw[u] = get<F>(w, o + u * rb, sub); };
    Raw raw[U]; rows(q0, raw);
    LP_GATE LP_NEXT
    const u32 ldq = out ? 128 * 36 : 64 * 36; XR<T> x; loadx<F>(x, out ? a.yq : a.xq[1], sub, [&](int t) { return t * ldq + sb * 8 * 36; });
    walk<F, T, U>(raw, x, sub, lane, q0, q1_, rows, lds + wave * RR * T);
    lbar();
    if (out) { const int nr = (q1_ - q0) * U; const float* l = lds + grp * 4 * RR * T; float* y = a.bo;
#pragma nounroll
        for (int i = slab * 32 + lane; i < nr * T; i += 128) { const u32 r = ((u32) i * (65536u / T + 1)) >> 16, t = i - r * T; st(y, (t * 2048 + q0 * U + r) * 4, l[i] + l[RR * T + i] + l[2 * RR * T + i] + l[3 * RR * T + i]); }
    } else { Q81* hq = a.hqs;
#pragma nounroll
        for (u32 k = wave; k < 2 * T; k += 8) { const u32 t = k >> 1, g = k & 1; const float* l = lds + g * 4 * RR * T + lane * T + t; q81(hq, t * 16 + job * 2 + g, nsilu(l[0] + l[RR * T]) * (l[2 * RR * T] + l[3 * RR * T]), lane); } }
    LP_LEFT return -1;
}
// the key and value rows of the n-gram embeddings: 8 jobs of 256 value rows, then 32 of key rows; four teams a job, two slabs a team
template <int T, int F> __device__ __forceinline__ void ple_gemv(const uint8_t* w, const Q81* px, u32 r0, int lane, int wave, float* lds) {
    constexpr int U = RU(F); constexpr u32 bb = BB(F), rb = 8 * bb; const int sub = lane & 7, sb = (wave & 1) * 4 + (lane >> 3), q0 = rfl((int) ((r0 + (wave >> 1) * 64) / U));
    auto rows = [&](int q, Raw* raw) { const u32 o = (u32) (q * U) * rb + sb * bb;
#pragma unroll
        for (int u = 0; u < U; ++u) raw[u] = get<F>(w, o + u * rb, sub); };
    Raw raw[U]; rows(q0, raw); XR<T> x; loadx<F>(x, px, sub, [&](int t) { return (u32) (t * 64 + sb * 8) * 36; });
    walk<F, T, U>(raw, x, sub, lane, q0, q0 + 64 / U, rows, lds + wave * 64 * T);
}
LP_FN int ple_rows(LP_SIG) {
    LP_PRO const bool val = job0 < 8; const u32 r0 = (val ? job0 : job0 - 8) * 256; const u32 pos = (u32) sld4(run.step).x; float *rg = a.pring, *ky = a.pkey;
#ifdef LP_PROF
    { const unsigned long long t0 = rtc(); if (tid == 0) *(unsigned long long*) ((int*) lds_ + 2) = t0; }
#endif
    if (val && (int) sld4(a.lgp).x >= STALE) {   // somebody else has changed the history: its 9 rows (a value row times the stream's factor and weights) become what the ring holds: the last stream's without its weights, and the streams' factors against that one's
        const float *gc = a.pgc, *hs = a.phist; const u32 c = r0 + tid; float g[4];
#pragma unroll
        for (u32 k = 0; k < 4; ++k) g[k] = 1.f / ld<float>(gc, (k * 2048 + c) * 4);
#pragma nounroll
        for (u32 i = 0; i < 9; ++i) { float z[4]; const u32 row = (pos - 9 + i) & 31u;
#pragma unroll
            for (u32 k = 0; k < 4; ++k) z[k] = ld<float>(hs, ((k * 2048 + c) * 9 + i) * 4) * g[k];
            st(rg, (row * 2048 + c) * 4, z[3]); if (job0) continue;
            const bool neg = z[3] < 0.f;
#pragma unroll
            for (u32 k = 0; k < 4; ++k) { const float y = ws32(neg ? -z[k] : z[k]); if (lane == 0) lds[wave * 4 + k] = y; }
            lbar();
            if (tid < 4) { float y = 0.f, d = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) { y += lds[j * 4 + tid]; d += lds[j * 4 + 3]; }
                a.pcg[row * 4 + tid] = d > 0.f ? y / d : 0.f; }
            lbar(); }
    }
    if (val) ple_gemv<T, LP_FV>(a.pv, a.px, r0, lane, wave, lds); else ple_gemv<T, LP_FK>(a.pk, a.px, r0, lane, wave, lds);
    lbar();
    const int grp = wave >> 1; const float* l = lds + grp * 128 * T;
#pragma nounroll
    for (int i = (wave & 1) * 32 + lane; i < 64 * T; i += 64) { const u32 r = ((u32) i * (65536u / T + 1)) >> 16, t = i - r * T, row = r0 + grp * 64 + r; const float z = l[i] + l[64 * T + i]; if (val) st(rg, (((pos + t) & 31u) * 2048 + row) * 4, z); else st(ky, (t * 8192 + row) * 4, z); }
    return -1;
}
// ---- conv, the q / k norms, the a / b rows, the recurrence, the output norm and its q8_1 image: one job a value head.
// The state in memory is the one of P kept tokens ago; since then S = e^C S0 + sum_s e^(C - C_s) k_s d_s (C: the summed log gates).  So a window only reads S0 (one pass, 2 T products), a kept token
// costs nothing but its place in the log, and the log is folded into the state once it holds more than LN tokens.
template <int R0, int N> struct Rows {   // 16 rows whose k (q) values sit across the lanes of one register
    __device__ static __forceinline__ void dot(const float* s, float k, float q, float& a, float& b) { a = fmaf(share<N>(k), s[R0 + N], a); b = fmaf(share<N>(q), s[R0 + N], b); if constexpr (N < 15) Rows<R0, N + 1>::dot(s, k, q, a, b); }
    __device__ static __forceinline__ void add(float* s, float k, float d) { s[R0 + N] = fmaf(share<N>(k), d, s[R0 + N]); if constexpr (N < 15) Rows<R0, N + 1>::add(s, k, d); }
};
__device__ __forceinline__ float nexp(float x) { return __ocml_native_exp_f32(x); }
__device__ __forceinline__ void fold(float* s, const float* lg, const float* lc, int P, u32 head, int tid, float* lds) {   // s: 64 rows of (half, column)
    const u32 col = tid & 127, half = tid >> 7; const int lane = tid & 31; const float cv = ld<float>(lc, (head * LC + lane) * 4);
#pragma unroll
    for (int i = 0; i < LC; ++i) lds[i * 256 + tid] = ld<float>(lg, (head * LC * 256 + tid) * 4, i * 1024);
    lbar();
    const float c0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, cv), P - 1)), e0 = nexp(c0), wv = nexp(c0 - cv);
#pragma unroll
    for (int r = 0; r < 64; ++r) s[r] *= e0;
#pragma nounroll
    for (int i = 0; i < P; ++i) { const float* l = lds + i * 256; const float d = l[128 + col] * __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, wv), i)); const int e = half * 64 + (lane & 15); float k[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) k[j] = l[e + 16 * j];
        Rows<0, 0>::add(s, k[0], d); Rows<16, 0>::add(s, k[1], d); Rows<32, 0>::add(s, k[2], d); Rows<48, 0>::add(s, k[3], d); }
}
LP_FN int rec(LP_SIG) {
    LP_PRO const int head = job0; const bool off = a.zh != nullptr;
    constexpr int S = 128, HVN = 32, QK = 2048, C = 8192, RP = 64, NV = p2(2 * T);
    const u32 col = tid & 127, half = tid >> 7, w4 = wave & 3, qh = STRATA_GDN_QH(head, 16, 32);
    float s[RP]; float *sp = a.state, *lg = a.lg, *lc = a.lgc; const u32 so = ((half * RP * HVN + head) * S + col) * 4, lo = (u32) head * LC * 1024, ho = ((head * 2 + half) * 4 + w4) * 4096 + lane * 16, ho2 = opq(ho + 2048); _Float16* sh = a.sh; uint4 hf[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) hf[k] = ld<uint4>(sh, k < 4 ? ho : ho2, (k & 3) * 512);
    const uint16_t* wr = half ? a.wb : a.wa; const u32 ao = head * 4096 + col * 32; const uint4 g0 = ld<uint4>(wr, ao), g1 = ld<uint4>(wr, ao, 16);
    const u32 c1 = half ? QK + qh * S + col : qh * S + col, c2 = 2 * QK + head * S + col; const float *wc = a.wconv, *hi = a.hist; const float4 k1 = ld<float4>(wc, c1 * 16), k2 = ld<float4>(wc, c2 * 16);
    float3 h1 = ld<float3>(hi, c1 * 12), h2 = ld<float3>(hi, c2 * 12);
    int P = (int) sld4(a.lgp).x; float pd[LN / 2]; float4 pk[LN / 8]; float cv = 0.f, c0 = 0.f;
    if (P > LN) {   // the log is full, or somebody else has changed the state (P = STALE: nothing to fold): the state itself, and its halfs anew
#pragma unroll
        for (int r = 0; r < RP; ++r) s[r] = ld<float>(sp, so + r * HVN * S * 4);
        if (P < STALE) { fold(s, lg, lc, P, head, tid, lds);
#pragma unroll
            for (int r = 0; r < RP; ++r) st(sp, so + r * HVN * S * 4, s[r]); }
#pragma unroll
        for (int k = 0; k < 8; ++k) { const float* f = s + 8 * k; auto two = [](float x, float y) { H2 h; h.x = (_Float16) x; h.y = (_Float16) y; return __builtin_bit_cast(u32, h); }; st(sh, (k < 4 ? ho : ho2) + (k & 3) * 512, make_uint4(two(f[0], f[1]), two(f[2], f[3]), two(f[4], f[5]), two(f[6], f[7]))); }
        P = 0;
#pragma unroll
        for (int i = 0; i < LN / 2; ++i) pd[i] = 0.f;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) { const u32 w[4] = {hf[k].x, hf[k].y, hf[k].z, hf[k].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) { const H2 h = __builtin_bit_cast(H2, w[i]); s[8 * k + 2 * i] = (float) h.x; s[8 * k + 2 * i + 1] = (float) h.y; } }
#pragma unroll
        for (int i = 0; i < LN / 2; ++i) pd[i] = (int) half + 2 * i < P ? ld<float>(lg, lo + (half + 2 * i) * 1024 + 512 + col * 4) : 0.f;   // only the kept tokens' slots: a slot past P holds whatever an older window left there (a NaN there times its weight 0 is NaN: gibberish 2026-12-10)
#pragma unroll
        for (int i = 0; i < LN / 8; ++i) pk[i] = (int) wave + 8 * i < P ? ld<float4>(lg, lo + (wave + 8 * i) * 1024 + lane * 16) : make_float4(0.f, 0.f, 0.f, 0.f);
        cv = ld<float>(lc, (head * LC + lane) * 4); if (P > 0) c0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, cv), P - 1)); }
    LP_GATE
    // a token's LDS: q, k, v, z (128 each), both halves' sums for the delta and for the output (4 x 128), 8 + 8 wave sums, 4 norm sums, the log gate, beta; then W[slot][2 T]
    constexpr int L = 8 * S + 22; float* W = lds + L * T; const float *qk = a.qkv, *zp = a.z, *mp = a.mixed;
#pragma nounroll
    for (u32 t = 0; t < T; ++t) {
        const float x1 = ld<float>(qk, (t * C + c1) * 4), x2 = ld<float>(qk, (t * C + c2) * 4), z = off ? 0.f : ld<float>(zp, (t * 4096 + head * S + col) * 4); const u32 mo = t * 8192 + col * 64; const float4 m0 = ld<float4>(mp, mo), m1 = ld<float4>(mp, mo, 16), m2 = ld<float4>(mp, mo, 32), m3 = ld<float4>(mp, mo, 48);
        const float y1 = nsilu(h1.x * k1.x + h1.y * k1.y + h1.z * k1.z + x1 * k1.w), y2 = nsilu(h2.x * k2.x + h2.y * k2.y + h2.z * k2.z + x2 * k2.w);
        h1.x = h1.y; h1.y = h1.z; h1.z = x1; h2.x = h2.y; h2.y = h2.z; h2.z = x2;
        float* l = lds + t * L; l[half * S + col] = y1; if (half) l[3 * S + col] = z; else l[2 * S + col] = y2;
        float v[2] = {y1 * y1, bf8(g1, m2, m3, bf8(g0, m0, m1, 0.f))}; const float r = tsum<2>(v, lane); if (lane < 2) l[8 * S + lane * 8 + wave] = r;
    }
    lbar();
#pragma nounroll
    for (u32 t = 0; t < T; ++t) {
        float* l = lds + t * L; const float* n = l + 8 * S + half * 4; l[half * S + col] *= __ocml_native_rsqrt_f32(n[0] + n[1] + n[2] + n[3] + a.eps);
        if (tid == (int) t) { const float* g = l + 8 * S + 8; const float v = g[0] + g[1] + g[2] + g[3] + ld<float>(a.dt, head * 4); l[8 * S + 20] = (v > 20.0f ? v : log1pf(__expf(v))) * ld<float>(a.ssa, head * 4); l[8 * S + 21] = nsig(g[4] + g[5] + g[6] + g[7]); }
    }
    lbar();
    // every slot's key against every token's k and q: one wave a slot
    float ct[T], lt = 0.f, lj = 0.f; { float c = c0;
#pragma unroll
        for (int t = 0; t < T; ++t) { c += lds[t * L + 8 * S + 20]; ct[t] = c; if ((lane >> 1) == t) lt = c; if (wave == t) lj = c; } }
    const float4* lf = reinterpret_cast<const float4*>(lds);
    auto key = [&](int slot, float4 k, float cs) { float v[NV];
#pragma unroll
        for (int t = 0; t < NV / 2; ++t) { v[2 * t] = v[2 * t + 1] = 0.f; if (t < T) { const float* l = lds + t * L + lane * 4; v[2 * t] = k.x * l[S] + k.y * l[S + 1] + k.z * l[S + 2] + k.w * l[S + 3]; v[2 * t + 1] = k.x * l[0] + k.y * l[1] + k.z * l[2] + k.w * l[3]; } }
        const float r = tsum<NV>(v, lane); if (lane < 2 * T) W[slot * 2 * T + lane] = r * nexp(lt - cs); };
#pragma nounroll
    for (int i = 0; i < LN / 8; ++i) { const int sl = wave + 8 * i; if (sl < P) { const float4 k = i == 0 ? pk[0] : i == 1 ? pk[1] : pk[2]; key(sl, k, __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, cv), sl))); } else if (lane < 2 * T) W[sl * 2 * T + lane] = 0.f; }
    if (wave < T) { const float* l = lds + wave * L + S + lane * 4; key(LN + wave, make_float4(l[0], l[1], l[2], l[3]), lj); }
    lbar(); (void) lf;
    // the state's and the log's share of S^T k and S^T q
#pragma nounroll
    for (int t = 0; t < T; ++t) {
        float* l = lds + t * L; float k[4], q[4], x = 0.f, y = 0.f; const int e = half * RP + (lane & 15);
#pragma unroll
        for (int j = 0; j < 4; ++j) { k[j] = l[S + e + 16 * j]; q[j] = l[e + 16 * j]; }
        Rows<0, 0>::dot(s, k[0], q[0], x, y); Rows<16, 0>::dot(s, k[1], q[1], x, y); Rows<32, 0>::dot(s, k[2], q[2], x, y); Rows<48, 0>::dot(s, k[3], q[3], x, y);
        c0 += l[8 * S + 20]; const float et = nexp(c0), *w = W + half * 2 * T + 2 * t; x *= et; y *= et;
#pragma unroll
        for (int i = 0; i < LN / 2; ++i) { x = fmaf(w[i * 4 * T], pd[i], x); y = fmaf(w[i * 4 * T + 1], pd[i], y); }
        l[(4 + half) * S + col] = x; l[(6 + half) * S + col] = y;
    }
    lbar();
    // the window's own tokens, one after the other: a column needs no other column
    if (half == 0) { float dw[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float* l = lds + t * L; float x = l[4 * S + col] + l[5 * S + col], y = l[6 * S + col] + l[7 * S + col];
#pragma unroll
            for (int j = 0; j < t; ++j) { const float* w = W + (LN + j) * 2 * T + 2 * t; x = fmaf(w[0], dw[j], x); y = fmaf(w[1], dw[j], y); }
            const float d = (l[2 * S + col] - x) * l[8 * S + 21]; dw[t] = d; y = fmaf(W[(LN + t) * 2 * T + 2 * t + 1], d, y) * 0.08838834764831845f; st(lg, lo + (P + t) * 1024 + 512 + col * 4, d);
            l[4 * S + col] = y; const float n = ws32(y * y); if (lane == 0) l[8 * S + 16 + w4] = n; }
    } else
#pragma unroll
        for (int t = 0; t < T; ++t) { st(lg, lo + (P + t) * 1024 + col * 4, lds[t * L + S + col]); if (col == t) st(lc, (head * LC + P + t) * 4, ct[t]); }
    lbar();
    const float gm = ld<float>(a.gamma, col * 4); Q81* yq = a.yq;
    if (off) { wait_z(run, a, tid, lds_); constexpr int M = (T + 1) / 2; const _Float16* zh = a.zh; _Float16 zq[M];
#pragma unroll
        for (u32 k = 0; k < M; ++k) { zq[k] = 0; if (half + 2 * k < T) zq[k] = ld<_Float16>(zh, ((half + 2 * k) * 4096 + head * S + col) * 2); }
#pragma unroll
        for (u32 k = 0; k < M; ++k) if (half + 2 * k < T) lds[(half + 2 * k) * L + 3 * S + col] = (float) zq[k]; }
#pragma nounroll
    for (u32 t = half; t < T; t += 2) { const float *l = lds + t * L, *n = l + 8 * S + 16; q81(yq, t * 128 + head * 4 + w4, l[4 * S + col] * __ocml_native_rsqrt_f32((n[0] + n[1] + n[2] + n[3]) * (1.0f / 128.0f) + a.eps) * gm * nsig(l[3 * S + col]), lane); }
    return -1;
}
// ---- QSA: query | gate, key and value rows: 9216 Q8_0 rows over 160 teams of two slabs (after 80 jobs of indexer rows, bf_rows)
LP_FN int qsa_proj(LP_SIG) {
    LP_PRO const u32 job = job0 - 80; const bool off = a.zh != nullptr;
    constexpr int F = LP_FP, U = RU(F), RR = 64; constexpr u32 bb = BB(F), rb = 8 * bb;   // 4608 steps over 160 teams: 28.8 each
    const int slab = wave & 1, grp = wave >> 1, team = job * 4 + grp, sub = lane & 7, sb = slab * 4 + (lane >> 3), q0 = rfl(off ? team * 16 : div5(team * (288 / U))), q1_ = rfl(off ? team * 16 + 16 : div5((team + 1) * (288 / U))); const uint8_t *w1 = a.q.wq, *w2 = a.q.wk, *w3 = a.q.wv;
    auto at = [&](u32 r) { return !off ? r : r < 4096 ? (r & ~255u) << 1 | (r & 255u) : r + 4096; };   // without the gate rows: 16 x 256 query rows, the keys, the values
    auto rows = [&](int q, Raw* raw) { const u32 r = at(q * U); const uint8_t* w = r < 8192 ? w1 : r < 8704 ? w2 : w3; const u32 o = (r < 8192 ? r : r & 511) * rb + sb * bb;
#pragma unroll
        for (int u = 0; u < U; ++u) raw[u] = get<F>(w, o + u * rb, sub); };
    Raw raw[U]; rows(q0, raw);
    LP_GATE LP_NEXT
    XR<T> x; loadx<F>(x, a.xq[0], sub, [&](int t) { return (u32) (t * 64 + sb * 8) * 36; });
    walk<F, T, U>(raw, x, sub, lane, q0, q1_, rows, lds + wave * RR * T);
    lbar();
    const int nr = (q1_ - q0) * U; float *y1 = a.q.qfull, *y2 = a.q.kcur, *y3 = a.q.vcur; const float* l = lds + grp * 2 * RR * T;
#pragma nounroll
    for (int i = slab * 32 + lane; i < nr * T; i += 64) { const u32 r = ((u32) i * (65536u / T + 1)) >> 16, t = i - r * T, row = at(q0 * U + r); const float s = l[i] + l[RR * T + i]; if (row < 8192) st(y1, (t * 8192 + row) * 4, s); else st(row < 8704 ? y2 : y3, (t * 512 + (row & 511)) * 4, s); }
    LP_LEFT return -1;
}
// turns of pair i at a cell, exact to 2^-15 at any context length: a 32-bit phase wraps by itself
__device__ __forceinline__ void rope(float& x, float& y, u32 cell, int pair, KQ& q) {
    const int32_t* mt = q.mtab; u32 p = cell; if (mt) p = ld<u32>(mt, (cell * 3 + pair - 3 * ((pair * 43) >> 7)) * 4);
    const float f = (float) (int) (p * ld<u32>(q.inv, pair * 4)) * (1.0f / 4294967296.0f), c = __builtin_amdgcn_cosf(f), s = __builtin_amdgcn_sinf(f), a = x; x = a * c - y * s; y = a * s + y * c;
}
// one vector a wave, lane i holding dims i, i + 32, ...: 16 T queries, 4 T indexer queries (norm, rope), 2 T keys (norm, rope, the cache's int8), 2 T values (int8)
LP_FN int qsa_vec(LP_SIG) {
    LP_PRO LP_GATE KQ& q = a.q; const u32 k = job0 * 8 + wave; const int kind = k < 16 * T ? 0 : k < 20 * T ? 1 : k < 22 * T ? 2 : 3;
    const u32 i = k - (kind == 0 ? 0 : kind == 1 ? 16 * T : kind == 2 ? 20 * T : 22 * T), sh = kind == 0 ? 4 : kind == 1 ? 2 : 1, t = i >> sh, h = i & ((1u << sh) - 1); const int n = kind == 1 ? 4 : 8;
    const float* in = kind == 0 ? q.qfull : kind == 1 ? q.qidx : kind == 2 ? q.kcur : q.vcur; const u32 io = (kind == 0 ? t * 8192 + h * 512 : t * 512 + h * (kind == 1 ? 128 : 256)) * 4 + lane * 4; float v[8], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = ld<float>(in, io, j * 128);
#pragma unroll
    for (int j = 4; j < 8; ++j) v[j] = 0.f;
    if (n == 8)
#pragma unroll
        for (int j = 4; j < 8; ++j) v[j] = ld<float>(in, io, j * 128);
    const u32 pos = rfl(ld<u32>(run.step, t * 16));
    if (kind != 3) {
        const float* g = kind == 0 ? q.gq : kind == 1 ? q.giq : q.gk;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss += v[j] * v[j];
        const float rs = __ocml_native_rsqrt_f32(ws32(ss) * (kind == 1 ? 1.0f / 128 : 1.0f / 256) + a.eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= rs * ld<float>(g, lane * 4, j * 128);
        if (n == 8)
#pragma unroll
            for (int j = 4; j < 8; ++j) v[j] *= rs * ld<float>(g, lane * 4, j * 128);
        rope(v[0], v[1], pos, lane, q);
        if (kind == 1) { const u32 oo = (t * 512 + h * 128) * 4 + lane * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) st(q.qidx, oo, v[j], j * 128);
            return -1; }
        if (kind == 0) { float m = 0.f; float* o = q.qcur; const u32 oo = i * 512 + lane;
#pragma unroll
            for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(v[j]));
            m = wmax32(m); const float id = m > 0.f ? 32639.0f * __ocml_native_recip_f32(m) : 0.f; if (lane == 0) st(o, 65536 + i * 4, m * (0.0625f / 32639.0f));
#pragma unroll
            for (int j = 0; j < 8; ++j) { const int x = (int) __builtin_rintf(v[j] * id); st<int8_t>(o, oo, (int8_t) ((x + 128) >> 8), j * 32); st<int8_t>(o, oo, (int8_t) x, 256 + j * 32); }
            return -1; }
    }
    const int pg = rfl(ld<int>(q.table, (pos >> 2) * 4)); const u32 c = h * 4 + (pos & 3), rh = (pos >> 2) * 8 + c, rv = pg * 8 + c; int8_t *hq = kind == 2 ? q.hkq : q.hvq, *vq = kind == 2 ? q.kq : q.vq; uint16_t *hs = kind == 2 ? q.hks : q.hvs, *vs = kind == 2 ? q.ks : q.vs;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const _Float16 sc = (_Float16) (wmax32(fmaxf(fabsf(v[2 * g]), fabsf(v[2 * g + 1]))) * (1.0f / 127.0f)); const float f = (float) sc, id = f > 0.f ? __ocml_native_recip_f32(f) : 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) { const int8_t b = (int8_t) (int) fminf(fmaxf(__builtin_rintf(v[2 * g + j] * id), -127.f), 127.f); const u32 o = (2 * g + j) * 32 + lane; st<int8_t>(hq, rh * 256 + o, b); if (pg >= 0) st<int8_t>(vq, rv * 256 + o, b); }
        if (lane == 0) { st<_Float16>(hs, (rh * 4 + g) * 2, sc); if (pg >= 0) st<_Float16>(vs, (rv * 4 + g) * 2, sc); }
    }
    return -1;
}
// the indexer's raw keys join its tail; a block's fourth key makes its pooled key (native_qsa_indexer.cu): one wave, token by token
LP_FN int qsa_app(LP_SIG) {
    LP_PRO LP_GATE KQ& q = a.q; if (wave) return -1;
    float tl[3][4], dd[4]; float *tp = q.tail, *sn = q.snap, *dp = q.dead, *pl = q.pooled; const u32 lo = lane * 4;
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) { tl[j][k] = ld<float>(tp, lo, j * 512 + k * 128); }
#pragma unroll
    for (int k = 0; k < 4; ++k) dd[k] = ld<float>(dp, lo, k * 128);
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) st(sn, lo, tl[j][k], j * 512 + k * 128);
#pragma nounroll
    for (u32 t = 0; t < T; ++t) {
        const u32 pos = rfl(ld<u32>(run.step, t * 16)), slot = pos & 3, b = pos >> 2; float x[4]; if (pos >= (u32) q.max_cells) continue;
#pragma unroll
        for (int k = 0; k < 4; ++k) x[k] = (float) (_Float16) ld<float>(q.iraw, t * 512 + lo, k * 128);
        if (pos == 0 || slot == 3) { float m[4], ss = 0.f; const bool z = pos == 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) { m[k] = z ? x[k] : 0.25f * (tl[0][k] + tl[1][k] + tl[2][k] + x[k]); ss += m[k] * m[k]; }
            const float rs = __ocml_native_rsqrt_f32(ws32(ss) * (1.0f / 128) + a.eps);
#pragma unroll
            for (int k = 0; k < 4; ++k) m[k] *= rs * ld<float>(q.gik, lo, k * 128);
            if (!z) rope(m[0], m[1], b * 4, lane, q);
#pragma unroll
            for (int k = 0; k < 4; ++k) { st(pl, b * 512 + lo, m[k], k * 128); if (z) { dd[k] = m[k]; st(dp, lo, m[k], k * 128); } else st(pl, b * 512 + lo, dd[k], 512 + k * 128); }
            if (lane == 0 && !z) st(q.bpos, 0, (int) (b * 4)); }
#pragma unroll
        for (int k = 0; k < 4; ++k) { if (slot == 0) tl[0][k] = x[k]; if (slot == 1) tl[1][k] = x[k]; if (slot == 2) tl[2][k] = x[k]; }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) st(tp, lo, tl[j][k], j * 512 + k * 128);
    return -1;
}
// the sum of v over the lanes before this one, in the whole group; w: 8 words of LDS, left holding each wave's sum
__device__ __forceinline__ u32 gscan(u32 v, u32* w, int lane, int wave) {
    u32 tot = v, pre = 0; auto up = [&](u32 o, bool hi) { if (hi) pre += o; tot += o; };
    up(dxi<1>(tot), lane & 1); up(dxi<2>(tot), lane & 2); up(dxi<4>(tot), lane & 4); up(dxi<8>(tot), lane & 8); up(dxi<16>(tot), lane & 16);
    if (lane == 0) w[wave] = tot;
    lbar();
#pragma unroll
    for (int k = 0; k < 7; ++k) if (k < wave) pre += w[k];
    return pre;
}
// past SELW cells: every block's score against every token's indexer query (a relu a head, then their sum); the unfinished block scores the spare key and always wins
LP_FN int qsa_score(LP_SIG) {
    LP_PRO LP_GATE KQ& q = a.q; const u32 nk = sld4(run.step + (T - 1) * 4).y, nb = (nk >> 2) + 1, b0 = nb * job0 >> 5, b1 = nb * (job0 + 1) >> 5, mb = q.max_blocks; const float *qi = q.qidx, *pl = q.pooled; float4* l4 = reinterpret_cast<float4*>(lds); float* out = q.scores;
#pragma nounroll
    for (u32 i = tid; i < 128 * T; i += 256) l4[i] = ld<float4>(qi, i * 16);
    const float4 kd = ld<float4>(q.dead, lane * 16); u32 b = b0 + wave; float4 kn = ld<float4>(pl, b * 512 + lane * 16);
    lbar();
#pragma nounroll
    for (; b < b1; b += 8) { const float4 kp = kn; if (b + 8 < b1) kn = ld<float4>(pl, (b + 8) * 512 + lane * 16);
#pragma nounroll
        for (u32 t = 0; t < T; ++t) { const u32 n = nk - (T - 1 - t), bi = n >> 2; if (b > bi) continue; const bool tl = b == bi; float4 k; k.x = tl ? kd.x : kp.x; k.y = tl ? kd.y : kp.y; k.z = tl ? kd.z : kp.z; k.w = tl ? kd.w : kp.w; float v[4];
#pragma unroll
            for (int h = 0; h < 4; ++h) { const float4 x = l4[t * 128 + h * 32 + lane]; v[h] = k.x * x.x + k.y * x.y + k.z * x.z + k.w * x.w; }
            float r = fmaxf(tsum<4>(v, lane), 0.f); r += dx<1>(r); r += dx<2>(r); if (lane == 0) st(out, (t * mb + b) * 4, tl && (n & 3) ? r + 1e9f : r); } }
    return -1;
}
// a token's SELW best cells as blocks, ascending: the unfinished block, 512 whole ones, what is left of the budget from the next (ties: the lower index)
LP_FN int qsa_topk(LP_SIG) {
    LP_PRO LP_GATE KQ& q = a.q; const u32 t = job0, nk = sld4(run.step + (T - 1) * 4).y - (T - 1 - t), n = nk >> 2, r = nk & 3, P = 3 - r; u32 K = 512 + (P ? 1 : 0); u32* sel = q.sel; const u32 so = t * SELS * 4; u32 *hist = reinterpret_cast<u32*>(lds), *w8 = hist + 256, *pk = hist + 264, *ls = hist + 512;   // ls: the list's blocks
    if (nk <= SELW) { K = n;
#pragma nounroll
        for (u32 i = tid; i < n; i += 256) { st(sel, so + i * 4, i << 3 | 4); ls[i] = i; } }
    else { const u32 per = (n + 255) >> 8, rb = wave * per, sco = t * q.max_blocks * 4; const float* sc = q.scores; V16 key; u32 thr = 0, above = 0, gt = 0, eq = 0, held = ~0u;
#pragma nounroll
        for (int ps = 0; ps < 6; ++ps) {   // the threshold's four digits; each wave's blocks above it and on it; the list
            const int sh = 24 - 8 * ps; const u32 E = K - above;
            if (ps < 4) { hist[tid] = 0; lbar(); }
#pragma nounroll
            for (u32 s = 0; s < per; s += 16) {
                if (held != s) { held = s; const u32 o = opq(sco + (rb + s) * 128 + lane * 4);
#pragma unroll
                    for (u32 k = 0; k < 16; ++k) key[k] = ld<u32>(sc, o, k * 128); }
#pragma nounroll
                for (u32 k = 0; k < 16 && s + k < per; ++k) { const u32 b = (rb + s + k) * 32 + lane, v = b < n ? key[k] + 1 : 0u;   // 0: no block
                    if (ps < 4) { if (v && ((v ^ thr) >> sh >> 8) == 0) (void) __hip_atomic_fetch_add(hist + ((v >> sh) & 255), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); continue; }
                    const u32 me = __builtin_amdgcn_ballot_w32(v == thr), rk = eq + __builtin_amdgcn_mbcnt_lo(me, 0); const bool se = v == thr && (ps == 5 && rk < E), g = v > thr || se; const u32 ms = __builtin_amdgcn_ballot_w32(g);
                    if (ps == 5 && g) { const u32 at = gt + __builtin_amdgcn_mbcnt_lo(ms, 0); st(sel, so + at * 4, b << 3 | (se && P && rk == E - 1 ? P : 4u)); ls[at] = b; }
                    gt += __builtin_popcount(ms); eq += __builtin_popcount(me); } }
            if (ps < 4) { lbar(); const u32 v = hist[255 - tid], ex = above + gscan(v, w8, lane, wave); if (ex < K && (ex + v >= K || tid == 255)) { pk[0] = 255 - tid; pk[1] = ex; } lbar(); thr |= rfl(pk[0]) << sh; above = rfl(pk[1]); lbar(); }
            else if (ps == 4) { if (lane == 0) { hist[wave] = gt; hist[8 + wave] = eq; } lbar(); gt = eq = 0;   // where this wave's part of the list starts
#pragma nounroll
                for (int k = 0; k < wave; ++k) { gt += rfl(hist[k]); eq += rfl(hist[8 + k]); }
                gt += eq < E ? eq : E; } } }
    if (tid < 32) { const bool f = tid == 0 && r; st(sel, so + (K + tid) * 4, f ? n << 3 | r : 0u); if (f) ls[K] = n; if (tid == 0) st(sel, so + (SELS - 1) * 4, K + (r ? 1 : 0)); }
    if (!(rfl(s_) & LONG)) return -1;
    // the list's blocks are marked as used here, every token's at the same time.  Where none is missing the last token's group does what is left of the next phase, too, and its job finds nothing to do
    lbar(); const u32 cnt = K + (r ? 1 : 0); int32_t *mc = q.mctl, *tb = q.table, *stp = q.sstamp, *rf = q.sref, *mb = q.mblock; const int ep = rfl(ld<int>(mc, 0)) + 1; u32 b[3]; int sl[3]; Ctl* qr = run.ctl + step + 1;
#pragma unroll
    for (int k = 0; k < 3; ++k) { const u32 i = tid + 256 * k; b[k] = i < cnt ? ls[i] : ~0u; sl[k] = ld<int>(tb, i < cnt ? b[k] * 4 : 0u); }
#pragma unroll
    for (int k = 0; k < 3; ++k) if (b[k] != ~0u) {
        if (sl[k] >= 0) { st(stp, sl[k] * 4, ep); st(rf, sl[k] * 4, 1); }
        else if (sl[k] == -1) { int want = -1; if (__hip_atomic_compare_exchange_strong(tb + b[k], &want, -2, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) st(mb, (__hip_atomic_fetch_add(&qr->pad[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) & 0xffffu) * 4, (int) b[k]); } }
    sbar();
    if (tid == 0) { const u32 o = __hip_atomic_fetch_add(&qr->pad[0], 0x10000u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);   // low half: missing blocks, high half: tokens done
        if (o == (u32) (T - 1) << 16) { *(volatile u32*) &qr[1].J = 2 * T * PCH; st(mc, 0, ep); st(mc, 8, 0); st(mc, 24, ld<unsigned long long>(mc, 24) + 513ull * T); st(mc, 32, ld<unsigned long long>(mc, 32) + 1ull); vsc(); (void) __hip_atomic_fetch_add(&qr->done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); } }
    return -1;
}
// every block the window attends to gets a place in VRAM (kv_stream.cu's clock), the missing ones are copied from the host; then the attention's job count is known
LP_FN int qsa_res(LP_SIG) {
    LP_PRO LP_GATE KQ& q = a.q; const bool lng = rfl(s_) & LONG; const u32 nk = sld4(run.step + (T - 1) * 4).y, miss = sld4(run.ctl + step).w & 0xffffu; if (lng && !miss) return -3;
    u32 *w8 = reinterpret_cast<u32*>(lds), *nm = w8 + 8, mx = 0, seen = 0; int32_t *mc = q.mctl, *tb = q.table, *stp = q.sstamp, *rf = q.sref, *sb = q.sblock, *mb = q.mblock, *ms = q.mslot; const int ep = rfl(ld<int>(mc, 0)) + 1;
    if (tid < 2) nm[tid] = 0; lbar();
#pragma nounroll
    for (u32 t = 0; t < (lng ? 0 : 1); ++t) { const u32 cnt = (nk + 3) >> 2; mx = cnt > mx ? cnt : mx; seen += cnt;
#pragma nounroll
        for (u32 i = tid; i < cnt; i += 256) { const u32 b = i; const int sl = ld<int>(tb, b * 4);
            if (sl >= 0) { st(stp, sl * 4, ep); st(rf, sl * 4, 1); }
            else if (sl == -1) { int want = -1; if (__hip_atomic_compare_exchange_strong(tb + b, &want, -2, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) st(mb, __hip_atomic_fetch_add(nm, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP) * 4, (int) b); } } }
    if (lng) { mx = PCH * 32; seen = 513 * T; }
    sbar(); inv(); const int need = lng ? (int) miss : rfl(nm[0]), n = q.n_slots; int hand = rfl(ld<int>(mc, 4)), got = 0;
    if (need) {
#pragma nounroll
        for (int sc = 0; got < need && sc < 3 * n; sc += 256) {
            int j = hand + tid; if (j >= n) j -= n; const bool mine = ld<int>(stp, j * 4) == ep, cand = !mine && (ld<int>(sb, j * 4) < 0 || ld<int>(rf, j * 4) == 0); const int want = need - got, rk = gscan(cand, w8, lane, wave); int tot = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) tot += rfl(w8[k]);
            if (tid == 0) nm[1] = 256; lbar(); if (cand && rk == want - 1) nm[1] = tid + 1; lbar(); const int cut = rfl(nm[1]);
            if (cand && rk < want) { st(ms, (got + rk) * 4, j); st(stp, j * 4, ep); } else if (tid < cut && !mine) st(rf, j * 4, 0);
            got += tot < want ? tot : want; hand += cut; if (hand >= n) hand -= n; sbar(); inv();
        }
        const int placed = got < need ? got : need;
#pragma nounroll
        for (int k = tid; k < need; k += 256) { const int b = ld<int>(mb, k * 4); if (k >= placed) { st(tb, b * 4, -1); continue; } const int sl = ld<int>(ms, k * 4), old = ld<int>(sb, sl * 4); if (old >= 0) st(tb, old * 4, -1); st(sb, sl * 4, b); st(stp, sl * 4, ep); st(rf, sl * 4, 1); st(tb, b * 4, sl); }
        const u32 hf_ = tid >> 7, o = (tid & 127) * 16; const int8_t* hc = hf_ ? q.hvq : q.hkq; int8_t* vc = hf_ ? q.vq : q.kq; const u32 sf = tid >> 2, so = (tid & 3) * 16; const uint16_t* hs = sf ? q.hvs : q.hks; uint16_t* vs = sf ? q.vs : q.ks;
#pragma nounroll
        for (int k = 0; k < placed; k += 4) { uint4 d[4], e[4]; int sl[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) if (k + m < placed) { const u32 b = ld<u32>(mb, (k + m) * 4); sl[m] = ld<int>(ms, (k + m) * 4); d[m] = ld<uint4>(hc, b * 2048 + o); if (tid < 8) e[m] = ld<uint4>(hs, b * 64 + so); }
#pragma unroll
            for (int m = 0; m < 4; ++m) if (k + m < placed) { st(vc, sl[m] * 2048 + o, d[m]); if (tid < 8) st(vs, sl[m] * 64 + so, e[m]); } }
        if (tid == 0) { st(mc, 4, hand); if (placed < need) st(mc, 12, ld<int>(mc, 12) + 1); st(mc, 16, ld<unsigned long long>(mc, 16) + placed); }
        got = placed;
    }
    if (tid == 0) { st(mc, 0, ep); st(mc, 8, got); st(mc, 24, ld<unsigned long long>(mc, 24) + seen); st(mc, 32, ld<unsigned long long>(mc, 32) + 1ull); (run.ctl + step + 1)->J = 2 * T * ((mx + 31) >> 5); }
    return -1;
}
// 128 cells (32 blocks) of one token and K/V head for its 8 query heads: scores, this piece's softmax, its value sums.  A wave takes 4 blocks and fetches all it needs at once.
// Queries are 16-bit in two bytes, so a score is integer dot products; values go two cells at a time through a half-float dot product with 32-bit sums (a value byte b enters as 1152 + b).
// The waves' sums meet in a tree: LDS float atomics run at two clocks a LANE on this chip.
LP_FN int qsa_att(LP_SIG) {
    LP_PRO LP_GATE if (job0 >= (int) sld4(run.ctl + step).z) return -3;
    LP_NEXT
    KQ& q = a.q; const u32 c = (job0 * (65536u / (2 * T) + 1)) >> 16, tg = job0 - c * 2 * T, t = tg >> 1, g = tg & 1, nk = sld4(run.step + (T - 1) * 4).y - (T - 1 - t), i0 = c * 32 + wave * 4 + (lane & 3), half = lane >> 4, l16 = lane & 15, l8 = lane & 7; u32 e;
    if (rfl(s_) & LONG) e = ld<u32>(q.sel, (t * SELS + i0) * 4); else { const int n = (int) (nk - 4 * i0); e = n > 0 ? i0 << 3 | (n < 4 ? n : 4) : 0u; }
    const int8_t* qc = reinterpret_cast<const int8_t*>(q.qcur); const u32 qo = opq(tg * 4096 + l16 * 16 + 2048); uint4 qh[8], ql[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) { qh[h] = ld<uint4>(qc, qo, h * 512 - 2048); ql[h] = ld<uint4>(qc, qo, h * 512 - 1792); }
    const float qs = ld<float>(qc, 65536 + (tg * 8 + l8) * 4); const int pg = ld<int>(q.table, (e >> 3) * 4); const int r = pg < 0 ? 0 : (int) ((u32) pg << 3 | (e & 7));
    V32 k, v; V16 ks, vs; u32 M = 0; const int8_t *kq = q.kq, *vq = q.vq; const uint16_t *kz = q.ks, *vz = q.vs;
#pragma unroll
    for (u32 m = 0; m < 4; ++m) { const u32 x = __builtin_amdgcn_readlane(r, m), p4 = (x >> 3) * 2 + g, ko = opq(p4 * 1024 + half * 256 + l16 * 16), vo = opq(p4 * 1024 + lane * 8), kso = opq(p4 * 32 + half * 8 + (l16 >> 2) * 2), vso = opq(p4 * 32 + (lane >> 3) * 2); M |= ((1u << (x & 7)) - 1) << (4 * m);
#pragma unroll
        for (u32 j = 0; j < 2; ++j) { const uint4 w = ld<uint4>(kq, ko, j * 512); const u32 n = m * 8 + j * 4; k[n] = w.x; k[n + 1] = w.y; k[n + 2] = w.z; k[n + 3] = w.w; ks[m * 2 + j] = ld<uint16_t>(kz, kso, j * 16); }
#pragma unroll
        for (u32 j = 0; j < 4; ++j) { const uint2 w = ld<uint2>(vq, vo, j * 256); v[m * 8 + j * 2] = w.x; v[m * 8 + j * 2 + 1] = w.y; vs[m * 4 + j] = ld<uint16_t>(vz, vso, j * 8); } }
    float* sp = lds + wave * 128;   // 128 cells x 8 heads
#pragma nounroll
    for (u32 i = 0; i < 8; ++i) { const int k0 = k[i * 4], k1 = k[i * 4 + 1], k2 = k[i * 4 + 2], k3 = k[i * 4 + 3]; int x[8];   // two cells, half a wave each
#pragma unroll
        for (int h = 0; h < 8; ++h) { int s = dot4(k0, qh[h].x, 0); s = dot4(k1, qh[h].y, s); s = dot4(k2, qh[h].z, s); s = dot4(k3, qh[h].w, s) << 8; s = dot4(k0, ql[h].x, s); s = dot4(k1, ql[h].y, s); s = dot4(k2, ql[h].z, s); x[h] = dot4(k3, ql[h].w, s); }
        ilev<1, 8>(x, (lane & 1) != 0); ilev<2, 8>(x, (lane & 2) != 0); const float z = hf(ks[i]); const bool o = (lane & 4) != 0; const float f0 = (float) x[0] * z, f1 = (float) x[4] * z; float y = (o ? f1 : f0) + dx<4>(o ? f0 : f1); y += dx<8>(y);
        const u32 cell = i * 2 + half; if (!(lane & 8)) sp[cell * 8 + l8] = (M >> cell) & 1 ? y * qs : -3.4e38f; }
    lbar();
    { float w[4], m, l = 0.f; const u32 po = ((tg * 8 + wave) * PST + c) * 4;   // a head a wave
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = lds[(j * 32 + lane) * 8 + wave];
        m = fmaxf(wmax32(fmaxf(fmaxf(w[0], w[1]), fmaxf(w[2], w[3]))), -1e30f);
#pragma unroll
        for (int j = 0; j < 4; ++j) { w[j] = __ocml_native_exp_f32(w[j] - m); l += w[j]; lds[(j * 32 + lane) * 8 + wave] = w[j] * 32768.0f; }
        l = ws32(l); if (lane == 0) { st(q.pm, po, m); st(q.pl, po, l); } }
    lbar(); float y[8][8], bs = 0.f;
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int d = 0; d < 8; ++d) y[h][d] = 0.f;
    const u32 X = opqs(0x80808080u), B = opqs(0x64006400u);
#pragma nounroll
    for (u32 i = 0; i < 8; ++i) { const u32 a0 = v[i * 4] ^ X, a1 = v[i * 4 + 1] ^ X, b0 = v[i * 4 + 2] ^ X, b1 = v[i * 4 + 3] ^ X; const float* pp = sp + i * 16 + l8; const u32 pk = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(pp[0] * hf(vs[i * 2]), pp[8] * hf(vs[i * 2 + 1]))), ph[8] = {share8<0>(pk), share8<1>(pk), share8<2>(pk), share8<3>(pk), share8<4>(pk), share8<5>(pk), share8<6>(pk), share8<7>(pk)};
#pragma unroll
        for (u32 d = 0; d < 4; ++d) { const u32 sel = 0x0c040c00u + d * 0x10001u, z0 = __builtin_amdgcn_perm(b0, a0, sel) | B, z1 = __builtin_amdgcn_perm(b1, a1, sel) | B;
#pragma unroll
            for (int h = 0; h < 8; ++h) { y[h][d] = fd2(ph[h], z0, y[h][d]); y[h][4 + d] = fd2(ph[h], z1, y[h][4 + d]); } }
        bs = fd2(pk, 0x64806480u, bs); }
    const float bh[8] = {(float) __uint_as_float(share8<0>(__float_as_uint(bs))), __uint_as_float(share8<1>(__float_as_uint(bs))), __uint_as_float(share8<2>(__float_as_uint(bs))), __uint_as_float(share8<3>(__float_as_uint(bs))), __uint_as_float(share8<4>(__float_as_uint(bs))), __uint_as_float(share8<5>(__float_as_uint(bs))), __uint_as_float(share8<6>(__float_as_uint(bs))), __uint_as_float(share8<7>(__float_as_uint(bs)))};
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int d = 0; d < 8; ++d) y[h][d] -= bh[h];
#pragma nounroll
    for (int b = 1, sh = 1; b < 8; b += b, ++sh) { const bool act = !(wave & (b - 1)), give = (wave & b) != 0; float4* l4 = reinterpret_cast<float4*>(lds + 1024) + (wave >> sh) * 512 + lane;
        if (act && give)
#pragma unroll
            for (int j = 0; j < 16; ++j) { const float* f = &y[j >> 1][(j & 1) * 4]; l4[j * 32] = make_float4(f[0], f[1], f[2], f[3]); }
        lbar();
        if (act && !give)
#pragma unroll
            for (int j = 0; j < 16; ++j) { const float4 x = l4[j * 32]; float* f = &y[j >> 1][(j & 1) * 4]; f[0] += x.x; f[1] += x.y; f[2] += x.z; f[3] += x.w; }
        lbar(); }
    if (wave == 0) { float* pt = q.part;
#pragma unroll
        for (int h = 0; h < 8; ++h) { const u32 o = opq((((tg * 8 + h) * 8 + (lane >> 2)) * PST + c) * 128 + (lane & 3) * 32); st(pt, o, make_float4(y[h][0], y[h][1], y[h][2], y[h][3])); st(pt, o, make_float4(y[h][4], y[h][5], y[h][6], y[h][7]), 16); } }
    LP_LEFT return -1;
}
// 32 dims of a head a wave: the pieces joined, the gate, the q8_1 image the output matrix reads
LP_FN int qsa_mrg(LP_SIG) {
    LP_PRO LP_GATE LP_NEXT const bool off = a.zh != nullptr; if (off) wait_z(run, a, tid, lds_);
    KQ& q = a.q; const u32 u = job0 * 8 + wave, t = u >> 7, hd = u >> 3, NC = (sld4(run.ctl + step - 1).z * (65536u / (2 * T) + 1)) >> 16, po = opq((u * PST * 32 + lane) * 4 + 1024); const float* pt = q.part; float x[PCH], m = -3e38f, l = 0.f, s = 0.f;
#pragma unroll
    for (u32 c = 0; c < PCH; ++c) x[c] = ld<float>(pt, po, (int) c * 128 - 1024);
    float gt = 0.f; _Float16 gh = 0; if (!off) gt = ld<float>(q.qfull, (hd * 512 + 256 + (u & 7) * 32 + lane) * 4); if ((u32) lane < NC) { const u32 o = (hd * PST + lane) * 4; m = ld<float>(q.pm, o); l = ld<float>(q.pl, o); }
    if (off) gh = ld<_Float16>(a.zh, (hd * 256 + (u & 7) * 32 + lane) * 2);
    const float e = __ocml_native_exp_f32(m - wmax32(m)), L = ws32(e * l); const int w = __float_as_int(L > 0.f ? e * __ocml_native_recip_f32(L) * (1.0f / 32768.0f) : 0.f);
#pragma unroll
    for (u32 c = 0; c < PCH; ++c) s = fmaf(__int_as_float(__builtin_amdgcn_readlane(w, c)), x[c], s);
    q81(a.yq, t * 128 + (u & 127), s * nsig(off ? (float) gh : gt), lane);
    LP_LEFT return -1;
}
// ---- the top 8 of every token, then two ways: job 0 plans the experts this card holds and opens their phase, job 1 tells the other card (ids, weights, the doorbell) and stays to wait for its answer.
// Both jobs rehearse on whatever lies in the logits while the router still runs: only one group runs this code, so it comes from memory line by line, 3 us a KB while the others read ahead.
template <int R> __device__ __forceinline__ float turn8(float v) { constexpr u32 S = (R & 7) | ((1 + R) & 7) << 3 | ((2 + R) & 7) << 6 | ((3 + R) & 7) << 9 | ((4 + R) & 7) << 12 | ((5 + R) & 7) << 15 | ((6 + R) & 7) << 18 | ((7 + R) & 7) << 21; return __uint_as_float(__builtin_amdgcn_mov_dpp8(__float_as_uint(v), S)); }   // lane l of each 8 gets lane l + R
template <int R> __device__ __forceinline__ int above(float x, int l) { const float y = turn8<R>(x); const int n = y > x || (y == x && ((l + R) & 7) < l); if constexpr (R < 7) return n + above<R + 1>(x, l); else return n; }
LP_FN int bell(LP_SIG) {
    LP_PRO Ctl* gu = run.ctl + step + 1; const bool ring = job0 != 0; const u32* lp = a.loc; const uint8_t* rp = a.ram; const int i = tid, n = 8 * T;
    int* sid = reinterpret_cast<int*>(lds); float* sw = lds + 64; u32 *occ = reinterpret_cast<u32*>(lds) + 128, *led = reinterpret_cast<u32*>(lds) + 640, *here = led + 8; int* ti = sid + 704; float* tv = lds + 768;
    u32* tl = reinterpret_cast<u32*>(lds) + 1024; (void) here;   // where each expert lies (bit 0: in host memory; 0: on the other card)
    if (!ring) { const int sl = ld<int>(a.res, i * 4); unsigned long long q = 0; const u32 oth = lp ? (ld<u32>(lp, (i >> 5) * 4) >> (i & 31)) & 1u : 0u; if (sl >= 0) q = (unsigned long long) a.base + (a.slot_off ? a.slot_off[sl] : (unsigned long long) sl * a.blob); else if (rp && !oth) q = ((unsigned long long) rp + (unsigned long long) i * a.rstride) | 1ull; tl[i] = (u32) q; tl[256 + i] = (u32) (q >> 32); }
    const u32* fsl = (rfl(s_) & CREW) ? a.fsl : nullptr; u32* fl = tl + 512;   // the free slots' addresses, and how many there are
    if (!ring && fsl) { if (i < 64) { const u32 sl = ld<u32>(fsl, 4 + i * 4); const unsigned long long q = (unsigned long long) a.base + (a.slot_off ? a.slot_off[sl] : (unsigned long long) sl * a.blob); fl[i] = (u32) q; fl[64 + i] = (u32) (q >> 32); } if (i == 64) fl[128] = ld<u32>(fsl, 0); }
    u32 go = opqs((rfl(s_) & OPEN) ? 1u : 0u);
#pragma nounroll
    for (;;) {
        if (go) { LP_GATE if (!ring) LP_T(0) }
        if (wave < T) {
            float v[8], M = -3.4e38f, th = -3.4e38f; const float* lg = a.logits + wave * 256 + lane; int q[8], lo = -1, hi = 1 << 30, c = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) { v[k] = ld<float>(lg, 0, k * 128); v[k] = v[k] == v[k] ? v[k] : -3.4e38f; }
#pragma unroll
            for (int k = 0; k < 8; ++k) M = fmaxf(M, v[k]);
            M = wmax32(M);   // the distance to the largest in fixed point (0 at 32 below it); a threshold with 8 above it, searched with scalar counts
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = (int) ((v[k] - M) * 33554432.f) + (1 << 30);
#pragma nounroll
            while (hi - lo > 1) { const int x = (lo + hi) >> 1; int s = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) s += __builtin_popcount(__builtin_amdgcn_ballot_w32(q[k] > x));
                if (s > 8) lo = x; else { hi = x; if (s == 8) break; } }
            int A = hi, B = 0x7fffffff;
#pragma nounroll
            for (;;) {   // those above the threshold; if they are fewer than 8 (equal logits), the ones at it, then the rest
#pragma unroll
                for (int k = 0; k < 8; ++k) { const u32 m = __builtin_amdgcn_ballot_w32(q[k] > A && q[k] <= B); const int r = c + (int) __builtin_amdgcn_mbcnt_lo(m, 0u); if (((m >> lane) & 1u) && r < 8) { ti[wave * 8 + r] = lane + k * 32; tv[wave * 8 + r] = v[k]; } c += __builtin_popcount(m); }
                if (c >= 8) break;
                B = A; A = A == hi ? lo : -2147483647 - 1; }
            const float x = *(volatile float*) (tv + wave * 8 + (lane & 7)); const int id = *(volatile int*) (ti + wave * 8 + (lane & 7)), rk = above<1>(x, lane & 7); (void) th;   // heaviest first: the other card scales its sum by its first one's weight
            const float e = lane < 8 ? __ocml_native_exp_f32(x - M) : 0.f, sum = fmaxf(ws32(e), 6.103515625e-5f); if (lane < 8) { sid[wave * 8 + rk] = id; sw[wave * 8 + rk] = e / sum; }
        }
        lbar(); if (go && !ring) LP_T(1)
        int e = 0; if (i < n) e = sid[i];
        if (ring) {
            if (go) { if (i < n) { a.hids[i] = e; a.hw[i] = sw[i]; if (lp) { a.hlog[i] = e; a.hlog[64 + i] = 0; } }
                sbar();
                if (i < 32) { u32 k = 0;   // the activations are out, too
#pragma nounroll
                    while ((int) sld4(run.ctl + step + P_RX - P_BELL).y < RXJ) LP_STOPPED(run, k) }
                if (i == 0) *(volatile u32*) a.seq = a.ring; LP_T(5) return -1; }
        } else {
            uint2 pt = make_uint2(0, 0); bool rm = false; if (i < n) { pt = make_uint2(tl[e], tl[256 + e]); rm = pt.x & 1u; occ[e * 2] = 0; occ[e * 2 + 1] = 0; } if (i < 8) led[i] = 0;
            lbar(); if (go) LP_T(2)
            if (i < n) { (void) __hip_atomic_fetch_or(occ + e * 2 + (i >> 5), 1u << (i & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
            lbar();
            unsigned long long m = 0; bool first = false;
            if (i < n) { m = occ[e * 2] | (unsigned long long) occ[e * 2 + 1] << 32; const bool own = (pt.x | pt.y) != 0; first = __builtin_ctzll(m) == i && own; if (first || !own) (void) __hip_atomic_fetch_or(led + (first ? 0 : 2) + (i >> 5), 1u << (i & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); if (first && rm) (void) __hip_atomic_fetch_or(led + 4 + (i >> 5), 1u << (i & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
            lbar(); if (go) LP_T(3)
            const unsigned long long L = led[0] | (unsigned long long) led[1] << 32, LR = led[4] | (unsigned long long) led[5] << 32; const int E = __builtin_popcountll(L), nr = __builtin_popcountll(LR); uint4 rc = make_uint4(0, 0, 0, 0); int at = 0, k0 = 0, c = 0;
            if (go && fsl && rfl(nr)) {   // experts in host memory: each gets a free slot of this card while there are any, comes over (fetch) while the others are computed, and goes last
                if (i == 0) led[6] = __hip_atomic_fetch_add(&run.ctl[P_RTC].next, (u32) nr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                lbar(); k0 = rfl((int) led[6]); lbar(); c = rfl((int) fl[128]) - k0; c = c < 0 ? 0 : c > nr ? nr : c; }
            if (first) { const unsigned long long bl = (1ull << i) - 1; const int ir = __builtin_popcountll(LR & bl), ot = __builtin_popcountll(L & bl);
                if (rm && ir < c) { const int k = k0 + ir; at = E - c + ir; rc = make_uint4(fl[k], fl[64 + k], (u32) m, (u32) (m >> 32)); a.rec[65 + ir] = make_uint4(pt.x & ~1u, pt.y, rc.x, rc.y); a.rtl[k] = 0x80000000u | (u32) (step >> 5) << 8 | (u32) e; }
                else { at = ot - (ir < c ? ir : c); rc = make_uint4(pt.x & ~1u, pt.y, (u32) m, (u32) (m >> 32)); } }
            uint2 hl = make_uint2(0, 0); if (lp && i < T) { const u32 b = (u32) ((led[2] | (unsigned long long) led[3] << 32) >> (8 * i)) & 255u, l = b ? i * 8 + __builtin_ctz(b) : 0xffffffffu; hl = make_uint2(l, b ? __float_as_uint(sw[l]) : 0u); }   // the other card sums a token's picks into the first one's row
            if (go) {
                if (i < n) a.w[i] = sw[i]; if (first) a.rec[at] = rc; if (lp && i < T) a.hl[i] = hl; if (i == 0) { a.rec[64] = make_uint4(E, c, led[2], led[3]); *(volatile u32*) &gu->pad[0] = c; }
                sbar(); if (i == 0) *(volatile u32*) &gu->J = SHJ + 8 * E;   // opens the routed jobs
                LP_T(4) return -1; }
        }
        lbar(); go = opqs(1u);
    }
}
// ---- the experts the plan found in host memory come over whole into free slots of this card, which keep them (a.rtl tells the host).  Four groups on two WGPs of their own:
// a load from the host holds up every later load of its compute units, and while the experts' own jobs read from there, half the card stood still for 70 to 120 us.
LP_FN int fetch(LP_SIG) {
    LP_PRO int* sd = (int*) lds_;
    if (tid < 32) { uint4 v; u32 k = 0;
#pragma nounroll
        for (;;) { v = sld4(run.ctl + step); if (v.z) break; LP_STOPPED(run, k) }
        if (tid == 0) *sd = (int) v.w; }
    lbar(); const int R = rfl(*sd); lbar(); if (!R) return -1;
    inv(); Ctl* fc = run.ctl + step + P_FE - P_GU;
#ifdef LP_PROF
    const unsigned long long t0 = rtc();
#endif
#pragma nounroll
    for (int q = 0; q < 2 * R; ++q) {   // 104 rows of 16 KB an expert, 4 KB a group: gate and up are the first 68
        const uint4 d = rfl4(ld<uint4>(a.rec, (65 + (q >> 1)) * 16)); const uint8_t* s = (const uint8_t*) (d.x | (unsigned long long) d.y << 32); uint8_t* t = (uint8_t*) (d.z | (unsigned long long) d.w << 32); const u32 n = q & 1 ? 104 : 68, o0 = job0 * 4096 + tid * 16; u32 u = q & 1 ? 68 : 0; uint4 x[4], y[4];
        auto in = [&](u32 r, uint4* v) {
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = ld<uint4>(s, o0 + (r + k) * 16384); };
        auto out = [&](u32 r, const uint4* v) {
#pragma unroll
            for (int k = 0; k < 4; ++k) st<uint4>(t, o0 + (r + k) * 16384, v[k]); };
        in(u, x);
#pragma nounroll
        for (;;) { if (u + 4 < n) in(u + 4, y); out(u, x); u += 4; if (u >= n) break; if (u + 4 < n) in(u + 4, x); out(u, y); u += 4; if (u >= n) break; }
        sbar(); if (tid == 0) (void) __hip_atomic_fetch_add(&fc->done, 1u << (8 * job0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
#ifdef LP_PROF
    { const unsigned long long t1 = rtc(); if (tid == 0 && run.prof) { unsigned long long* q = run.prof + ((size_t) (step + P_FE - P_GU) * PRJ + job0) * 2; q[0] = t0; q[1] = t1; } }
#endif
    return -1;
}
// ---- 64 hidden rows of one routed expert: gate and up (IQ4_XS), SwiGLU, q8_1; its tokens two at a time
LP_FN int gu_job(LP_SIG) {
    LP_PRO LP_GATE const uint4 gv = sld4(run.ctl + step); const int J = (int) gv.z, fq = ((job0 - J) >> 3) + (int) gv.w; if (job0 >= J) return -3;
    LP_NEXT const u32 job = job0 - SHJ; if (fq >= 0) fetched(run, step + P_FE - P_GU, 2 * fq + 1, tid);   // the last ones may still be on their way from host memory
    constexpr int U = 4, rb = 8 * 136; const int b = job & 7, grp = wave >> 2, sub = lane & 7, sb = (wave & 1) * 4 + (lane >> 3);
    const uint4 e4 = rfl4(ld<uint4>(a.rec, (job >> 3) * 16)); const uint8_t* w = (const uint8_t*) (e4.x | (unsigned long long) e4.y << 32); const u32 w0 = ((wave & 2) ? (u32) a.up_off : 0u) + (b * 64 + grp * 32) * rb + sb * 136;
    auto rows = [&](int q, Raw* raw) { const u32 o = w0 + (u32) (q * U) * rb, o2 = opq(o + 2 * rb); raw[0] = get<23>(w, o, sub); raw[1] = get<23>(w, o, sub, rb); raw[2] = get<23>(w, o2, sub); raw[3] = get<23>(w, o2, sub, rb); };
    const Q81* xq = a.xq[1]; Q81* hq = a.hq; unsigned long long m = e4.z | (unsigned long long) e4.w << 32;
#pragma nounroll
    do {
        int e[2]; e[0] = __builtin_ctzll(m); m &= m - 1; e[1] = m ? __builtin_ctzll(m) : e[0]; if (m) m &= m - 1;
        Raw ra[U], rc[U]; rows(0, ra); rows(1, rc);
        XR<2> x; loadx<23>(x, xq, sub, [&](int k) { return (u32) ((e[k] >> 3) * 64 + sb * 8) * 36; });
        walk2<23, 2, U>(x, sub, lane, 32 / U, rows, ra, rc, lds + wave * 64);
        lbar();
        if (wave < 4) { const int k = wave >> 1, g = wave & 1; const float* l = lds + g * 256 + lane * 2 + k; q81(hq, (k ? e[1] : e[0]) * 16 + b * 2 + g, nsilu(l[0] + l[64]) * (l[128] + l[192]), lane); }
        lbar();
    } while (m);
    if (nj_ >= J) nj_ = 0x7fffffff;   // nothing left: straight on to the down rows
    LP_LEFT return -1;
}
// ---- 64 output dims of every expert (shared Q8_0, routed Q4_K), weighted and summed by token
LP_FN int down(LP_SIG) {
    LP_PRO const int job = job0;
    constexpr int U = 4; const int sub = lane & 7, sb = (lane >> 3) & 1, hi = lane >> 4, row = job * 64 + wave * 8 + hi, dim = wave * 8 + 2 * (lane & 3) + hi; const bool wr = (lane & 12) == 0; float v[U]; F8 ac;
    Raw s[U]; const uint8_t* ps = a.shd; constexpr u32 sbb = BB(LP_FD); const u32 so = row * 2 * sbb + sb * sbb;
    if constexpr (KF(LP_FD)) {
#pragma unroll
        for (int u = 0; u < U; ++u) s[u] = get<LP_FD>(ps, so, sub, u * 4 * sbb);
    } else { s[0] = get<8>(ps, so, sub); s[1] = get<8>(ps, so, sub, 1088); s[2] = get<8>(ps, so + 2176, sub); s[3] = get<8>(ps, so + 2176, sub, 1088); }
    // the plan is final (this group came through GU's gate): the first expert's rows fly while the last hidden rows are written (from host memory they take a while)
    uint4* lr = reinterpret_cast<uint4*>(lds + 512); float* lw = lds + 768; const uint2 er = ld<uint2>(a.rec, 64 * 16); const int E = rfl((int) er.x), fr = rfl((int) er.y); const u32 off = (u32) a.down_off + row * 288 + sb * 144; uint4 r4 = make_uint4(0, 0, 0, 0); Raw w[U];
    auto rows = [&](const uint4& q, Raw* o) { const uint8_t* p = (const uint8_t*) (q.x | (unsigned long long) q.y << 32);
#pragma unroll
        for (int u = 0; u < U; ++u) o[u] = get<12>(p, off, sub, u * 576); };
    if (fr) fetched(run, step + P_FE - P_DN, 2 * fr, tid);
    if (E) { r4 = rfl4(ld<uint4>(a.rec, 0)); rows(r4, w); }
    if (tid < 65) lr[tid] = ld<uint4>(a.rec, tid * 16); if (tid < 8 * T) lw[4 + tid] = ld<float>(a.w, tid * 4); const Q81 *hs = a.hqs, *hq = a.hq; const float* sg = a.sg;
    LP_GATE
#pragma nounroll
    for (int t = 0; t < T; ++t) {
        if constexpr (KF(LP_FD)) { XR<1> x; loadx<LP_FD>(x, hs, sub, [&](int) { return (u32) (t * 16 + sb * 8) * 36; }); const float g = ld<float>(sg, t * 4); const KC k0 = kc(sub); dots<LP_FD, 1, U>(s, x, sub, k0, v);
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] *= g;
        } else { const u32 q = (t * 16 + (lane & 15)) * 36; const uint4 xa = ld<uint4>(hs, q, 4), xb = ld<uint4>(hs, q, 20); const float d = (float) ld<_Float16>(hs, q) * ld<float>(sg, t * 4);
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = (float) dot32(s[u].a, s[u].b, xa, xb) * (hf(s[u].h.x) * d); }
        ac[t] = t4s16(v, lane); }
    lbar();
    if (E) dn_walk<U>(ac, E, r4, w, [&](int g) { return rfl4(lr[g]); }, hq, off, lane, [&](int i) { return lw[4 + i]; });
#pragma nounroll
    for (int t = 0; t < T; ++t) { const float y = ac[t]; if (wr) lds[t * 64 + dim] = y; }
    lbar();
#pragma nounroll
    for (u32 i = tid; i < 64 * T; i += 256) st(a.acc, ((i >> 6) * 2048 + job * 64 + (i & 63)) * 4, lds[i]);
    return -1;
}
// ---- the other card and the CPU have answered: which rows carry a value
LP_FN int helpers(LP_SIG) {
    LP_PRO
    LP_GATE
    if (a.loc) {   // only the other card answers, and the doorbell's job knows which rows
        if (wave == 0) { u32 k = 0; const u32* f = a.fpeer; const u32 want = a.ring;
#pragma nounroll
            while ((u32) rfl(*(const volatile u32*) f) < want) { (void) rtc(); LP_STOPPED(run, k) } }
        lbar(); return -1; }
    u32* hit = reinterpret_cast<u32*>(lds); const int i = tid; if (i < 2) hit[i] = 0;
    if (wave == 0) { u32 k = 0;
#ifdef LP_PROF
        unsigned long long tx = 0, ty = 0;
#endif
#pragma nounroll
        for (;;) { const u32 x = rfl(*(const volatile u32*) a.fpeer), y = rfl(*(const volatile u32*) a.fcpu);
#ifdef LP_PROF
            if (!tx && x >= a.ring) tx = rtc(); if (!ty && y >= a.ring) ty = rtc();
            if (i == 0 && run.prof && tx && ty) { unsigned long long* q = run.prof + ((size_t) step * PRJ + 1) * 2; q[0] = tx; q[1] = ty; }
#endif
            if (x >= a.ring && y >= a.ring) break; (void) rtc(); LP_STOPPED(run, k) } }
    lbar();
    bool live = false, half = false; if (i < 8 * T) { const uint4 ms = a.rec[64]; const u32 w0 = *(const volatile u32*) (a.ymiss + (size_t) i * 2048), w1 = *(const volatile u32*) (a.ymiss + (size_t) i * 2048 + 1024); live = (((i < 32 ? ms.z : ms.w) >> (i & 31)) & 1u) && w0 != PEER_SKIP; half = w1 == PEER_HALF; if (live) (void) __hip_atomic_fetch_or(hit + (i >> 5), 1u << (i & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
    lbar();
    const unsigned long long m = hit[0] | (unsigned long long) hit[1] << 32; if (live) a.hl[1 + __builtin_popcountll(m & ((1ull << i) - 1))] = make_uint2(i | (half ? 256 : 0), __float_as_uint(a.w[i])); if (i == 0) a.hl[0] = make_uint2(__builtin_popcountll(m), 0);
    return -1;
}
// 256 dims of the helpers' rows, weighted and summed by token: PCIe reads, so they run beside the down rows
LP_FN int helped(LP_SIG) {
    LP_PRO const u32 job = job0 - 32, d = (wave & 3) * 64 + lane * 2;
    if (a.loc) {   // a row a token, every read in flight at once
        if (rfl(s_) & CREW) answered(run, a, tid, lds_); else LP_GATE
        constexpr int M = (T + 1) / 2; const float* ym = a.ymiss; const uint2* hl = a.hl; float* hs = a.hs; const u32 h = wave >> 2; uint2 r[M]; H2 q[M];
#pragma unroll
        for (int k = 0; k < M; ++k) r[k] = ld<uint2>(hl, h * 8, k * 16);
#pragma unroll
        for (int k = 0; k < M; ++k) { const int e = rfl(r[k].x); q[k] = H2{0, 0}; if (h + 2 * k < T && e != -1) q[k] = ld<H2>(ym, opq((u32) e * 8192 + (job * 256 + d) * 2)); }
#pragma unroll
        for (int k = 0; k < M; ++k) if (h + 2 * k < T) { const float w = __uint_as_float(rfl(r[k].y)); st(hs, ((h + 2 * k) * 2048 + job * 256 + d) * 4, make_float2((float) q[k].x * w, (float) q[k].y * w)); }
        return -1; }
#pragma nounroll
    for (int i = tid; i < 512 * T; i += 256) lds[i] = 0.f;
    LP_GATE
    lbar();
    const int n = rfl(ld<u32>(a.hl, 0)); const float* ym = a.ymiss; const uint2* hl = a.hl; float* lh = lds + (wave >> 2) * 256 * T;   // the two halves of the group take different rows: sums of their own
#pragma nounroll
    for (int i = wave >> 2; i < n; i += 2) { const uint2 h = ld<uint2>(hl, i * 8, 8); const u32 e = rfl(h.x) & 255, hf_ = rfl(h.x) >> 8; const float k = __uint_as_float(rfl(h.y)); float2 v;
        if (hf_) { const H2 q = ld<H2>(ym, opq(e * 8192 + (job * 256 + d) * 2)); v.x = (float) q.x; v.y = (float) q.y; } else v = ld<float2>(ym, opq((e * 2048 + job * 256 + d) * 4));
        float* l = lh + (e >> 3) * 256 + d; l[0] += v.x * k; l[1] += v.y * k; }
    lbar();
#pragma nounroll
    for (u32 i = tid; i < 256 * T; i += 256) st(a.hs, ((i >> 8) * 2048 + job * 256 + (i & 255)) * 4, lds[i] + lds[256 * T + i]);
    return -1;
}
// a launch that ends with the FFN leaves its output whole
LP_FN int combine(LP_SIG) {
    LP_PRO LP_GATE const float *ac = a.acc, *hs = a.hs; float* bo = a.bo;
#pragma nounroll
    for (u32 i = job0 * 256 + tid; i < 2048 * T; i += 32 * 256) st(bo, i * 4, ld<float>(ac, i * 4) + ld<float>(hs, i * 4));
    return -1;
}
// the activations on their way to the other card
LP_FN int ringx(LP_SIG) {
    LP_PRO LP_GATE if (job0 == 33) LP_T(7) const float* m = a.mixed; float* hx = a.hx;
    if (!(a.loc && a.hxq))   // (with resident routing nobody reads the floats)
#pragma nounroll
    for (u32 i = (job0 - 33) * 256 + tid; i < 512 * T; i += RXJ * 256) st(hx, i * 16, ld<float4>(m, i * 16));
    const Q81* x = a.xq[1]; Q81* hq = a.hxq;
    if (hq)
#pragma nounroll
        for (u32 i = (job0 - 33) * 256 + tid; i < 576 * T; i += RXJ * 256) { const u32 v = ld<u32>(x, i * 4);
#ifdef LP_PROF
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); if (job0 == 33) LP_T(8)
#endif
            st(hq, i * 4, v); }
#ifdef LP_PROF
    vsc(); if (job0 == 33) LP_T(9)
#endif
    return -1;
}

template <int T> __device__ __forceinline__ void prog_body(KRun* run, float* lds) {
    int* sd = reinterpret_cast<int*>(lds); const int tid = threadIdx.x, gi = blockIdx.x;
    KRun& r = *run; LF* l3 = (LF*) lds; Ctl* ctl = r.ctl; const int s0 = r.s0, s1 = r.s1; if (tid < 4) sd[4 + tid] = tid == 3 ? gi : 0; if (tid == 4) sd[ZW] = 0;
    auto claim = [&](int s) { int j = 0; if (tid == 0) j = (int) __hip_atomic_fetch_add(&ctl[s].next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); return j; };
    auto cast = [&](int v) { if (tid == 0) sd[1] = v; lbar(); v = rfl(sd[1]); lbar(); return v; };
    // Every group here within 0.3 ms: then the two reads of a layer run by fixed crews, without claims, and nobody looks for orphans.  Groups g and g + 20 share a WGP; 8 groups (a WGP of each shader array) norm, ring and send, 32 do the rows.
    int all = 0; if (KF(LP_FH) && r.crew && ((KA*) r.tab)[s0 >> 5].loc) {
        if (tid == 0) { u32* w = &ctl[s0].pad[0]; (void) __hip_atomic_fetch_add(w, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); const unsigned long long t0 = rtc();
#pragma nounroll
            for (;;) { u32 v = __hip_atomic_load(w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); if ((v & 0xffffu) >= (u32) NG || (v >> 16)) { all = v == (u32) NG; break; }
                if (rtc() - t0 > 30000ull) (void) __hip_atomic_compare_exchange_strong(w, &v, v | 0x10000u, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
            if (gi == 0) r.err[all ? 4 : 5] += 1; }
        all = cast(all); }
#ifdef LP_PROF
    if (gi == 13) { int w = 0; if (tid == 0) w = *(volatile u32*) (r.err + 6) == 1u ? (int) __hip_atomic_exchange(r.err + 6, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0; if (cast(w)) return; }   // STRATA_TEST_GROUP: a group that walks off
#endif
    const bool crew = all != 0; const int wg = gi >= 20 ? gi - 20 : gi, hi2 = gi >= 20, rk = wg < 2 || wg == 10 || wg == 11 ? ((wg & 1) + (wg > 9 ? 2 : 0)) * 2 + hi2 : 8 + (wg < 10 ? wg - 2 : wg - 4) * 2 + hi2;
    auto qzj = [&](bool off) { return !off ? rk : rk & 1 ? (rk > 8 ? 20 + ((rk - 9) >> 1) : 36 + (rk >> 1)) : rk > 7 ? 1 + ((rk - 8) >> 1) : 16 + (rk >> 1); };   // the qkv rows by fixed roles: group 0 rings for the gate rows (ringz), jobs 1-19 are the older group of each WGP (the even ranks)
    if (s0 == 0 && ((KA*) r.tab)[0].pk) {   // the n-gram block's rows
        int j = crew ? gi : cast(claim(P_PL));
#pragma nounroll
        while (j < NG) { (void) rfl(ple_rows<T>(tid, P_PL, j, run, l3)); tell(r, P_PL, j, tid, l3); j = crew ? NG : cast(claim(P_PL)); } }
    const bool lng = r.step && sld4(r.step + (T - 1) * 4).y > SELW; int s = s0, job = crew ? rk : cast(claim(s)), held = -1, rs = -1, rj = 0, rh = -1;
#pragma nounroll
    for (;;) {
        const int p = s & 31, L = s - p, Jp = Jst<T>(p), dyn0 = L + (((KA*) r.tab)[s >> 5].qsa ? P_QA : P_QZ), after = s + (p == P_BELL || p == P_RT ? 2 : p == P_DN && s + 1 != s1 ? NP - P_DN : p == P_REC ? P_OUT - P_REC : (p == P_QP && !lng) || (p == P_U0 && ((KA*) r.tab)[s >> 5].qsa) ? 3 : 1); int c = -3;   // the group that rings waits for the answer, the others compute
        if (crew && rk > 7 && (p == P_N0 || p == P_N1)) {   // the rows' crew: the whole read in one call
            const bool end = L + P_U0 == s1 && p == P_N0, qz = p == P_N0 && !((KA*) r.tab)[s >> 5].qsa; const int nx = end || qz ? 0 : claim(p == P_N1 ? L + P_GU : dyn0);
            c = rfl(crew_d<T>(tid, s | (s == s0 ? OPEN : 0) | CREW, rk - 8, run, l3)); if (c != -1) return;
            if (end) return; job = qz ? qzj(((KA*) r.tab)[s >> 5].zh != nullptr) : cast(nx); s = p == P_N1 ? L + P_GU : dyn0; continue;
        }
        const bool mu = multi(p) && s != s1, fix = crew && ((1u << p) & (1u << P_N0 | 1u << P_D0 | 1u << P_N1 | 1u << P_D1 | 1u << P_RT | 1u << P_BELL));
        if (Jp == 255 || job < Jp) {
            const bool inj = (p == P_D0 || p == P_D1) && job > 31;   // an inject row takes its time: the group takes no up job
            int nx = held; const bool ahead = held < 0 && s != s1 && p != P_BELL && !mu && !inj && !fix && !(crew && ((after & 31) == P_N0 || (after & 31) == P_N1)); if (ahead) nx = claim(after);   // a place in the next phase, claimed before this job starts
            const int jr = p == P_DN && !crew ? (job == 0 ? 39 : job - 1) : p == P_RT && !crew ? (job < RXJ ? 33 + job : job - RXJ) : job;   // the activations first: early groups have the time for them; the group that rings is the first to claim a down job and runs it only after the peer's flag: it gets rows that wait for the flag anyway
            const int sa = s | (s == s0 || (rs >= 0 && !(p == P_DN && jr > 31)) ? OPEN : 0) | (lng ? LONG : 0) | (crew ? CREW : 0);
            enum { F_N, F_D, F_B, F_U, F_Q, F_8, F_R, F_L, F_G, F_W, F_S, F_C, F_H, F_X, F_Y, F_J, F_V, F_A, F_Z, F_T, F_E, F_K, F_M };
#define LP_5(a, b, c, d, e, f, g, h, i, j, k, l) ((unsigned long long) (a) | (unsigned long long) (b) << 5 | (unsigned long long) (c) << 10 | (unsigned long long) (d) << 15 | (unsigned long long) (e) << 20 | (unsigned long long) (f) << 25 | (unsigned long long) (g) << 30 | (unsigned long long) (h) << 35 | (unsigned long long) (i) << 40 | (unsigned long long) (j) << 45 | (unsigned long long) (k) << 50 | (unsigned long long) (l) << 55)
            constexpr unsigned long long F0 = LP_5(F_N, F_D, F_U, F_Q, F_R, F_Y, F_V, F_Z, F_T, F_E, F_K, F_M), F1 = LP_5(F_8, F_N, F_D, F_U, F_Y, F_L, F_G, F_W, F_S, F_C, 0, 0);
#undef LP_5
            int f = (int) ((p < 12 ? F0 : F1) >> (5 * (p < 12 ? p : p - 12))) & 31; if (f == F_D && job > 31) f = F_B; if (p == P_RT && jr > 32) f = F_X; if (f == F_S && jr > 31) f = F_H; if (f == F_G && job < SHJ) f = F_8; if (p == P_QA && job > 79) f = F_J; if (f == F_V && job >= 3 * T) f = F_A; asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(f) : "v"(f));   // (opaque, or the calls below melt into one; and the same for every lane wherever the compiler keeps it)
#define LP_RUN(k, fn) if (f == k) c = fn<T>(tid, sa, jr, run, l3);
            if (f < F_J) { LP_RUN(F_N, hc_norm) LP_RUN(F_D, hc_down) LP_RUN(F_B, bf_rows) LP_RUN(F_U, hc_up) LP_RUN(F_Q, gemv_qz) LP_RUN(F_R, rec) LP_RUN(F_8, gemv_8) LP_RUN(F_L, bell) LP_RUN(F_G, gu_job) LP_RUN(F_W, helpers) LP_RUN(F_S, down) LP_RUN(F_C, combine) LP_RUN(F_H, helped) LP_RUN(F_X, ringx) LP_RUN(F_Y, bf_sq) }
            else { LP_RUN(F_J, qsa_proj) LP_RUN(F_V, qsa_vec) LP_RUN(F_A, qsa_app) LP_RUN(F_Z, qsa_score) LP_RUN(F_T, qsa_topk) LP_RUN(F_E, qsa_res) LP_RUN(F_K, qsa_att) LP_RUN(F_M, qsa_mrg) }
#undef LP_RUN
            c = rfl(c);
            if (c == -1) { sbar();
#ifdef LP_PROF
                { const unsigned long long t1 = rtc(); if (tid == 0 && r.prof && jr < PRJ) { unsigned long long* q = r.prof + ((size_t) s * PRJ + jr) * 2; q[0] = *(unsigned long long*) (sd + 2); q[1] = t1; } }
#endif
                if (tid == 0) (void) __hip_atomic_fetch_add(&ctl[p == P_RT && jr > 32 ? s + P_RX - P_RT : s].done, inj ? 64u : 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
            if (ahead) held = cast(nx); if (inj && !crew && rs < 0 && c == -1 && s != s1) held = 0x7fffffff; if (mu && rs < 0 && c == -1) { held = rfl(*(volatile int*) (sd + NXT)); lbar(); }
            if (c == -2) return;
            if (c >= 0) {   // an orphan: run it, then come back
                const uint4 v = sld4(ctl + c); const int j = cast(claim(c)), J = v.z ? (int) v.z : Jst<T>(c & 31);
                if (j < J) { rs = s; rj = job; rh = held; s = c; job = j; held = 0x7fffffff; }
                continue;
            }
            if (rs >= 0) { s = rs; job = rj; held = rh; rs = -1; continue; }
            if (mu) { job = held; held = -1; if (c == -1 && job != 0x7fffffff) continue; }
        }
        if (crew && s != s1) {   // a layer by fixed roles.  The small crew: norm, inject rows; norm, bell | the shared gate | the activations, inject rows, experts from host memory
            int n = after, j = held; if (p == P_N0 && L + P_U0 == s1) return;
            if (p == P_N0 && rk > 3) { n = L + P_D0; j = 28 + rk; }
            else if (p == P_N0 || p == P_D0) { KA& b = ((KA*) r.tab)[s >> 5]; const bool off = b.zh != nullptr; n = dyn0; if (!b.qsa) j = qzj(off); if (rk == 0 && off) { c = rfl(ringz<T>(tid, n | CREW, 0, run, l3)); if (c != -1) return; if (!b.qsa) { n = L + P_REC; j = -1; } } }
            else if (p == P_N1) { n = L + (rk < 2 ? P_BELL : P_RT); j = rk < 2 ? rk : rk == 2 ? 32 : 30 + rk; }
            else if (p == P_RT && rk > 3) { n = L + P_D1; j = 28 + rk; } else if (p == P_RT || p == P_D1 || (p == P_BELL && rk == 0)) n = L + P_GU;
            else if (p == P_GU || p == P_BELL) { n = L + P_DN; j = rk < 8 ? 32 + rk : rk - 8; }   // no claims for the down rows: the small crew, the group that rang among them, waits for the other card's
            if (n == L + P_GU && rk > 3 && rk < 8) (void) rfl(fetch<T>(tid, n | CREW, rk - 4, run, l3));
            s = n; if ((n & 31) == P_N0 || (n & 31) == P_N1) j = rk; held = -1; job = j >= 0 ? j : cast(claim(s)); continue;
        }
        if (s != s1) s = p == P_U1 && c == -3 ? s + 2 : p == P_BELL && c != -1 ? s - 1 : p == P_BELL && job == 0 ? s + 1 : after;   // a group without an up job takes a bell job if there is one, then the router's
        else held = -1;
        job = held < 0 ? cast(claim(s)) : held; held = -1;
        if (s == s1 && job >= Jst<T>(s & 31)) return;
    }
}
template <int T> __global__ void __launch_bounds__(256) __attribute__((minsize)) prog_kernel(Run) {   // one kernel a width (all eight in one lose 2-4%: the compiler keeps too little of the main loop in registers).  A window launched before its tokens are known launches all of them, and those of the other widths leave at once
    __shared__ float lds[NXT + 1]; KRun* run = (KRun*) __builtin_amdgcn_kernarg_segment_ptr(); if (run->T == 0 && (int) sld4(run->any).x != T) return;
    prog_body<T>(run, lds);
}
// the log into the state, for whoever reads it next (32 x layers groups); then its count
__global__ void __launch_bounds__(256) fold_kernel(const Args* tab, const int* lgp) {
    __shared__ float lds[LC * 256]; const Args& a = tab[blockIdx.y]; const int P = *lgp, tid = threadIdx.x; if (a.qsa || a.lg == nullptr || P < 1 || P >= STALE) return; const u32 head = blockIdx.x, so = (((tid >> 7) * 64 * 32 + head) * 128 + (tid & 127)) * 4; float s[64];
#pragma unroll
    for (int r = 0; r < 64; ++r) s[r] = ld<float>(a.state, so + r * 16384);
    fold(s, a.lg, a.lgc, P, head, tid, lds);
#pragma unroll
    for (int r = 0; r < 64; ++r) st(a.state, so + r * 16384, s[r]);
}
__global__ void ple_fold(const Args* tab, const int* lgp) {   // the last 9 value rows, by their factors and weights, into the engine's history: 4 x 8 groups a row
    const Args& a = tab[1]; if (a.pcw == nullptr || lgp[0] >= STALE) return; const int c = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y, r = (lgp[1] - 9 + row) & 31;
    a.phist[(size_t) c * 9 + row] = a.pring[(size_t) r * 2048 + (c & 2047)] * a.pcg[r * 4 + (c >> 11)] * a.pgc[c]; }
__global__ void log_count(int* lgp, const int* keep) { const int P = *lgp; *lgp = keep ? (P > LN ? 0 : P) + *keep : STALE; if (keep && *keep > 0) lgp[1] = keep[2] + *keep; }   // lgp[1]: the next position.   // (after a fold from outside the state may change: the next window makes its halfs anew)
__global__ void __launch_bounds__(256) to_i8(const uint16_t* w, int8_t* q, float* s) {   // bf16 rows of 2048 as int8 codes and a scale: one group a row
    __shared__ float mx[8]; const int tid = threadIdx.x, r = blockIdx.x; const uint16_t* p = w + (size_t) r * 2048 + tid * 8; float v[8], m = 0.f;
    for (int k = 0; k < 8; ++k) { v[k] = __uint_as_float((u32) p[k] << 16); m = fmaxf(m, fabsf(v[k])); }
    m = wmax32(m); if ((tid & 31) == 0) mx[tid >> 5] = m; __syncthreads(); for (int k = 0; k < 8; ++k) m = fmaxf(m, mx[k]);
    const float d = m * (1.0f / 127.0f), id = m > 0.f ? 127.0f / m : 0.f; for (int k = 0; k < 8; ++k) q[(size_t) r * 2048 + tid * 8 + k] = (int8_t) rintf(v[k] * id); if (tid == 0) s[r] = d; }
inline void fold_all(const Args* tab, int layers, int* lgp, hipStream_t s) { fold_kernel<<<dim3(32, layers), 256, 0, s>>>(tab, lgp); ple_fold<<<dim3(32, 9), 256, 0, s>>>(tab, lgp); log_count<<<1, 1, 0, s>>>(lgp, nullptr); }
inline void log_keep(int* lgp, const int* keep, hipStream_t s) { log_count<<<1, 1, 0, s>>>(lgp, keep); }   // a window kept *keep of its tokens
__global__ void zero_ctl(u32* p, int n) { const u32 now = (u32) rtc(); for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) { reinterpret_cast<uint4*>(p)[i * 4] = make_uint4(0, i == P_STOP ? now : 0u, 0, 0); } }   // a Ctl's first 16 bytes
inline void launch(const Run& r, hipStream_t s) {
#define LP_C(t) if (r.T == t || r.T == 0) prog_kernel<t><<<NG, 256, 0, s>>>(r);
    LP_C(1) LP_C(2) LP_C(3) LP_C(4) LP_C(5) LP_C(6) LP_C(7) LP_C(8)
#undef LP_C
}
inline void reset(Ctl* ctl, int layers, hipStream_t s) { zero_ctl<<<4, 256, 0, s>>>(reinterpret_cast<u32*>(ctl), layers * NP); }
}  // namespace strata::kernels::side::lp2
