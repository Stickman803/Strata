// rdna_side_dfprog.cuh - the DFlash2 drafter's round (context update + the 5 block layers) as ONE resident program on rdna_prog.cuh's skeleton
// (Cx / pass / claim: jobs claimed one phase ahead from a counter, a group stuck at a gate takes unclaimed jobs).
//
// Why: the round reads only ~240 MB a time (151 MB of Q4_0 weights, 21 MB of ring, the 68 MB head) = ~0.66 ms of bytes on the
// 6700 XT, and costs 2.5 ms as ~94 launches of ~7-25 us each.  Here a stage is a phase (~2 us), the code exists once and the
// layer is data.
//
// STATUS: a lab harness checks every phase against the engine's kernels (84 of 84 on the 6700 XT, 2026-12-07, with the first
// attention; the attention below is the second, all 8 waves).  first / last run any phase range.
//
// Fixed shape (the launcher refuses other packs): hidden 2048, inter 6144, 16 heads / 2 K/V heads x 128, conv group 16, 5 layers,
// 5 taps, 8 block rows, Q4_0 tiled matrices (dflash2.cu q4_tile_kernel).
//
// Phases (84):   0 CQ   quantize the n context rows' taps (n x 10240)          3 + 2l KV    k_proj, v_proj of layer l (n columns)
//                1 FC   fc 2048 x 10240                                        4 + 2l RING  k norm + rope, ring write (K and V)
//                2 CR   rms(hidden_norm) + quantize                            13     R0    rms(layers.0.input_layernorm) of the 8 block rows
//   14 + 14l + : 0 AKP  1 CQ1 conv (prepare)  2 QKV  3 NR q/k norm + rope  4 ATT  5 MRG  6 O  7 CRQ1 conv (finish) + residual + rms
//                8 MKP  9 CQ2  10 GU gate + up  11 SW swiglu  12 DN down  13 CRQ2 (-> the next layer's input, or fn after the last)
// Outside (before): the meta copy, the rope tables, the anchor / mask embedding.  Outside (after): head, top-16, selector.
//
// Numerics: the small stages keep the engine kernels' expressions and wave-sum order; rms sums group 8 waves instead of 32 and
// the GEMMs sum lanes-then-slabs, so results equal the engine's to float rounding (a q code can move by 1 at a rounding tie).
//
// Include after rdna_side.cuh and rdna_prog.cuh (uses lp::Cx, pass, lbar, sbar, tsum, dx).
#pragma once

namespace strata::kernels::side::dp {
using lp::Cx; using lp::Ctl; using lp::pass; using lp::lbar; using lp::sbar; using lp::dx; using lp::tsum; using lp::NG;

constexpr int N = 2048, I = 6144, NH = 16, NKV = 2, HDM = 128, GRP = 16, NGR = N / GRP, DYN = 4 * NGR, NL = 5, TAPN = 5 * N, BR = 8;
constexpr int P_CQ = 0, P_FC = 1, P_CR = 2, P_KV0 = 3, P_R0 = 13, P_L0 = 14, PL = 14, P_COUNT = P_L0 + PL * NL;
enum { K_CQ, K_FC, K_CR, K_KV, K_RING, K_R0, K_AKP, K_CQ1, K_QKV, K_NR, K_ATT, K_MRG, K_O, K_CRQ1, K_MKP, K_CQ2, K_GU, K_SW, K_DN, K_CRQ2 };

// one layer's device pointers (a table in device memory: the layer is data, the code exists once)
struct LW {
    const uint8_t *akp, *mkp, *q, *k, *v, *o, *gate, *up, *down;   // tiled Q4_0: the nibble plane, its fp16 scales right behind
    const float *base_a, *base_m;                                  // [4][2048]: prepare taps (2 rows), finish taps (2 rows)
    const float *g_post, *g_next, *gq, *gk;                        // post_attention_layernorm, the NEXT input norm (or norm.weight), q_norm, k_norm
    float *kring, *vring;                                          // [2][ring_slots][128]
    float* xn_next;                                                // where CRQ2's normed rows go: xn, or fn after the last layer
};
struct Seg { unsigned long long base; u32 at, bytes; };   // lp2::Seg: the round's weights as one stream the waiting waves read ahead into the Infinity Cache
typedef const __attribute__((address_space(4))) Seg KSeg;
struct Args {
    const Seg* seg; const u32* pfs; u32 ahead;  // pfs: by phase where a waiting wave begins (stripes of 2 NG chunks of 4 KB), then the stream's end; ahead 0: off
    const LW* lw;                       // [5]
    // context update
    const float* taps; int n;           // [n][10240]
    int8_t* xqc; float* xdc;            // planar [8][10240] / [8][320]
    const uint8_t* fc; float* fcy;      // fc 2048 x 10240 tiled; [8][2048]
    const float* g_hidden;
    float *kc, *vc;                     // [8][256]
    const int32_t* pos_ctx; const float* rt_ctx; int64_t* tag; const int32_t* epoch; int ring_slots;
    // block
    float *h, *xn;                      // [8][2048]
    int8_t* xqp; float* xdp;            // planar [8][6144] / [8][192]
    float* dyn;                         // [8][512]
    float *q, *k, *v, *qn, *kblk, *o, *gate, *up, *mlp, *part;
    const float* rt_blk; const int32_t* anchor_pos; int window;
    const float* g_in0;                 // layers.0.input_layernorm
    Ctl* ctl; u32* err; float eps; int first, last;
    const int32_t* np;                  // null, or where the device reads n (see df_prog_kernel)
    const uint32_t* only;               // not null: run only if this is set there (the second program, rdna_side_dq.cuh, could not)
    int look;                           // 0: causal inside the block (the RadixArk checkpoint), 8: every block row sees all 8
};

// lp::pass, and two of the waves that only wait read ahead
__device__ __forceinline__ bool dpass(Cx& c, const dp::Args& a) {
    if (!c.open) {
        if (c.wave == 0) {
            int dec = -1; u32 spin = 0; Ctl* k = c.ctl + c.q;
            for (;;) {
                const unsigned long long v = lp::sld2(k);
                if ((int) (v >> 32) >= c.Jq) break;
                if (++spin > 100u && (int) (u32) v < c.Jq) {
                    int j = 0; if (c.lane == 0) j = (int) __hip_atomic_fetch_add(&k->next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    j = __builtin_amdgcn_readfirstlane(j); if (j < c.Jq) { dec = j; break; }
                }
                if (spin > 400000u) { dec = -2; break; }
            }
            if (c.tid == 0) { *c.sd = dec; *(volatile int*) (c.sd + 4) = 1; }
        } else if (a.ahead && c.wave < 3) {
            const int w = __builtin_amdgcn_readfirstlane(c.wave); const u32 at = __builtin_amdgcn_readfirstlane(a.pfs[c.q + 1]), k = blockIdx.x * 2 + w - 1; u32 pos = __builtin_amdgcn_readfirstlane(c.sd[4 + w]), end = at + a.ahead; const u32 pe = __builtin_amdgcn_readfirstlane(a.pfs[P_COUNT]); KSeg* g = (KSeg*) a.seg;
            if (pos < at) pos = at; if (end > pe) end = pe;
#pragma nounroll
            while (pos < end && !__builtin_amdgcn_readfirstlane(*(volatile int*) (c.sd + 4))) {
                const u32 ch = pos * (NG * 2) + k;
#pragma nounroll
                while (ch >= g[1].at) ++g;
                const u32 m = g->bytes - 4, o = (ch - g->at) * 4096 + c.lane * 128, v = *reinterpret_cast<const volatile u32*>(g->base + (o < m ? o : m)); asm volatile("" :: "v"(v)); ++pos; }
            if (c.lane == 0) c.sd[4 + w] = (int) pos; }
        lbar();
        c.steal = __builtin_amdgcn_readfirstlane(*c.sd);
        lbar(); if (c.tid == 0) c.sd[4] = 0;
        if (c.steal != -1) return false;
    }
    lp::inv();
    return true;
}
// a pointer every lane loaded alike, as a scalar
template <class T> __device__ __forceinline__ T* uni(T* p) {
    const unsigned long long v = (unsigned long long) p;
    const u32 lo = (u32) __builtin_amdgcn_readfirstlane((int) (u32) v), hi = (u32) __builtin_amdgcn_readfirstlane((int) (u32) (v >> 32));
    return (T*) (((unsigned long long) hi << 32) | lo);
}
// the engine's wave sum order (dflash2.cu df2_wave_sum: 16, 8, 4, 2, 1), so the small stages keep its bits
__device__ __forceinline__ float wsd(float v) { v += dx<16>(v); v += dx<8>(v); v += dx<4>(v); v += dx<2>(v); v += dx<1>(v); return v; }
__device__ __forceinline__ float wmaxd(float v) { v = fmaxf(v, dx<16>(v)); v = fmaxf(v, dx<8>(v)); v = fmaxf(v, dx<4>(v)); v = fmaxf(v, dx<2>(v)); return fmaxf(v, dx<1>(v)); }
// dflash2.cu quant_block: one 32-block of column `col` to the planar layout (a wave: lane = element)
__device__ __forceinline__ void qblk(float v, int blk, int col, int K, int8_t* xq, float* xd, int lane) {
    const float amax = wmaxd(fabsf(v)), d = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) (int) __builtin_rintf(v * inv);
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}
// the grouped dynamic 2-tap convolution's value at (row b, column c): base / dyn point at the pair of taps in use
__device__ __forceinline__ float convv(const float* x, const float* dyn, const float* base, int b, int c) {
    float acc = fmaf(base[c] + dyn[b * DYN + c / GRP], x[(size_t) b * N + c], 0.0f);
    if (b > 0) acc = fmaf(base[N + c] + dyn[b * DYN + NGR + c / GRP], x[(size_t) (b - 1) * N + c], acc);
    return acc;
}

// ---- rms norm of row `col` of h (2048) with gamma, the normed row to xn (optional), its planar quantization: a job a row
__device__ __forceinline__ bool j_rmsq(Cx& c, const float* h, const float* gamma, float* xn, int col, int8_t* xq, float* xd, float eps, float* lds) {
    const float* hr = h + (size_t) col * N;
    float ss = 0.0f;
#pragma nounroll
    for (int i = c.tid; i < N; i += 256) { const float v = hr[i]; ss += v * v; }
    ss = wsd(ss);
    if (c.lane == 0) lds[c.wave] = ss;
    lbar();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += lds[w];
    const float scale = rsqrtf(tot / (float) N + eps);
#pragma nounroll
    for (int blk = c.wave; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + c.lane;
        const float v = hr[i] * scale * gamma[i];
        if (xn) xn[(size_t) col * N + i] = v;
        qblk(v, blk, col, N, xq, xd, c.lane);
    }
    return true;
}
// ---- h += conv(x) (finish taps), rms norm with gamma -> xn, planar quantization: a job a row
__device__ __forceinline__ bool j_crq(Cx& c, const float* x, const float* dyn, const float* base, float* h, const float* gamma, float* xn, int b,
                                      int8_t* xq, float* xd, float eps, float* lds) {
    float ss = 0.0f;
#pragma nounroll
    for (int blk = c.wave; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + c.lane;
        const float v = h[(size_t) b * N + i] + convv(x, dyn, base, b, i);
        h[(size_t) b * N + i] = v;
        ss += v * v;
    }
    ss = wsd(ss);
    if (c.lane == 0) lds[c.wave] = ss;
    sbar();   // the row's stores are down before it is read back
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += lds[w];
    const float scale = rsqrtf(tot / (float) N + eps);
#pragma nounroll
    for (int blk = c.wave; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + c.lane;
        const float y = h[(size_t) b * N + i] * scale * gamma[i];
        xn[(size_t) b * N + i] = y;
        qblk(y, blk, b, N, xq, xd, c.lane);
    }
    return true;
}
// ---- conv(xn) (prepare taps) -> planar quantization: a job = (row b, half of the row's 8 block groups)
__device__ __forceinline__ bool j_convq(Cx& c, const float* x, const float* dyn, const float* base, int job, int8_t* xq, float* xd) {
    const int b = job >> 1;
#pragma nounroll
    for (int bx = (job & 1) * 4; bx < (job & 1) * 4 + 4; ++bx) { const int blk = bx * 8 + c.wave, i = blk * 32 + c.lane; qblk(convv(x, dyn, base, b, i), blk, b, N, xq, xd, c.lane); }
    return true;
}
// ---- silu(gate) * up -> planar quantization (6144 wide): a job = (row b, third of its 24 block groups)
__device__ __forceinline__ bool j_swiglu(Cx& c, const float* gate, const float* up, int job, int8_t* xq, float* xd) {
    const int b = job / 3, t = job % 3;
#pragma nounroll
    for (int bx = t * 8; bx < t * 8 + 8; ++bx) {
        const int blk = bx * 8 + c.wave; const size_t i = (size_t) b * I + blk * 32 + c.lane;
        const float g = gate[i];
        qblk(g / (1.0f + __expf(-g)) * up[i], blk, b, I, xq, xd, c.lane);
    }
    return true;
}
// ---- planar quantization of the context rows' taps (10240 wide): a job = (row, quarter of its 40 block groups)
__device__ __forceinline__ bool j_quant(Cx& c, const float* x, int job, int8_t* xq, float* xd) {
    const int r = job >> 2, t = job & 3;
#pragma nounroll
    for (int bx = t * 10; bx < t * 10 + 10; ++bx) { const int blk = bx * 8 + c.wave; qblk(x[(size_t) r * TAPN + blk * 32 + c.lane], blk, r, TAPN, xq, xd, c.lane); }
    return true;
}
// ---- per (row, head): rms norm * gamma, rope.  A group's two halves (128 threads) each take one (row, head) a pass.
// in / out: [row][heads][128]; ring (K/V write of the context update): out = kring slot, the v row is copied beside it.
struct NrIn { const float* in; const float* gamma; float* out; const float* vin; float* vout; int heads, r, h; bool on; };
template <class F> __device__ __forceinline__ void nr_pass(Cx& c, const float* table, float eps, float* lds, F&& pick) {
    const int half = c.tid >> 7, d = c.tid & 127, w4 = (c.tid >> 5) & 3;
    const NrIn e = pick(half);
    float x = 0.0f;
    if (e.on) x = e.in[((size_t) e.r * e.heads + e.h) * HDM + d];
    const float ss = wsd(x * x);
    if (c.lane == 0) lds[half * 4 + w4] = ss;
    lbar();
    const float* red = lds + half * 4;
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HDM + eps) * (e.on ? e.gamma[d] : 0.0f);
    float* y = lds + 8 + half * HDM;
    y[d] = v;
    lbar();
    if (e.on) {
        const int i = d & 63;
        const float cs = table[(e.r * 2 + 0) * 64 + i], sn = table[(e.r * 2 + 1) * 64 + i];
        e.out[d] = d < 64 ? v * cs - y[d + 64] * sn : v * cs + y[d - 64] * sn;
        if (e.vout) e.vout[d] = e.vin[((size_t) e.r * e.heads + e.h) * HDM + d];
    }
    lbar();   // y is free for the next pass
}
// q and k of the block: 8 rows x (16 q heads + 2 k heads) = 144 (row, head), 4 a job
__device__ __forceinline__ bool j_nr(Cx& c, const dp::Args& a, const LW& w, int job, float* lds) {
#pragma nounroll
    for (int it = 0; it < 2; ++it)
        nr_pass(c, a.rt_blk, a.eps, lds, [&](int half) {
            const int id = job * 4 + half * 2 + it, r = id / (NH + NKV), hh = id % (NH + NKV); const bool isq = hh < NH; const int h = isq ? hh : hh - NH, heads = isq ? NH : NKV;
            NrIn e; e.on = id < BR * (NH + NKV); e.in = isq ? a.q : a.k; e.gamma = isq ? w.gq : w.gk; e.heads = heads; e.r = r; e.h = h;
            e.out = (isq ? a.qn : a.kblk) + ((size_t) r * heads + h) * HDM; e.vin = nullptr; e.vout = nullptr; return e; });
    return true;
}
// the context update's ring write: a job a context row, a half a K/V head
__device__ __forceinline__ bool j_ring(Cx& c, const dp::Args& a, const LW& w, int r, float* lds) {
    const int slot = (int) (a.pos_ctx[r] % a.ring_slots);
    nr_pass(c, a.rt_ctx, a.eps, lds, [&](int half) {
        NrIn e; e.on = true; e.in = a.kc; e.gamma = w.gk; e.heads = NKV; e.r = r; e.h = half;
        e.out = w.kring + ((size_t) half * a.ring_slots + slot) * HDM; e.vin = a.vc; e.vout = w.vring + ((size_t) half * a.ring_slots + slot) * HDM; return e; });
    if (a.tag != nullptr && c.tid == 0) a.tag[slot] = ((int64_t) *a.epoch << 32) | (int64_t) a.pos_ctx[r];
    return true;
}

// ---- the tiled Q4_0 GEMM (rdna_side_df.cuh's lane: one 32-weight block, the columns' activations in registers), for up to 3
// matrices that share the input.  n_in = 2048 (4 teams x 2 slabs), 6144 (1 team x 6 slabs) or 10240 (1 team, 10 slabs in two
// passes of the 8 waves).  A job = G teams x R rows; R a multiple of 4.  y (matrix i) is [8][n_i]; columns >= ncols are skipped.
struct Mats { const uint8_t* w[3]; float* y[3]; int n[3]; };
__device__ __forceinline__ bool j_gemm(Cx& c, const dp::Args& ar, int job, const Mats& m, const int8_t* xq, const float* xd, int n_in, int R, int ncols, float* lds) {
    constexpr int U = 4, NC = 8;
    const int SL = n_in >> 10, SLc = SL < 8 ? SL : 8, G = 8 / SLc, nb = n_in >> 5, rows = m.n[0] + m.n[1] + m.n[2];
    const int team = c.wave / SLc, ws = c.wave % SLc, row_w = (job * G + team) * R;
    const bool on = team < G;
    auto at = [&](int row_g, int blk, const uint8_t*& p, const uint16_t*& pd) {   // the block's 16 bytes and scale in row row_g (a multiple of 4)
        const int i = row_g >= m.n[0] + m.n[1] ? 2 : row_g >= m.n[0] ? 1 : 0, lr = row_g - (i == 2 ? m.n[0] + m.n[1] : i == 1 ? m.n[0] : 0);
        const uint8_t* q = m.w[i]; const uint16_t* d = reinterpret_cast<const uint16_t*>(q + (size_t) m.n[i] * (n_in >> 1));
        const int g8 = lr >> 3, r8 = lr & 7, st = blk >> 4, bi = blk & 15;
        p = q + (size_t) g8 * 4 * n_in + (size_t) st * 2048 + r8 * 256 + bi * 16;
        pd = d + (size_t) g8 * 8 * nb + st * 128 + r8 * 16 + bi;
    };
    uint4 raw[U]; uint16_t dh[U];
    auto fetch = [&](int row_g, int blk) {
        const uint8_t* p; const uint16_t* pd; at(row_g < rows ? row_g : 0, blk, p, pd);
#pragma unroll
        for (int u = 0; u < U; ++u) { raw[u] = *reinterpret_cast<const uint4*>(p + u * 256); dh[u] = pd[u * 16]; }
    };
    if (on) fetch(row_w, ws * 32 + c.lane);   // in flight while the gate is closed
    if (!dpass(c, ar)) return false;
#pragma nounroll
    for (int ps = 0; ps * SLc < SL; ++ps) {
        const int slab = ps * SLc + ws, blk = slab * 32 + c.lane;
        const bool live = on && slab < SL;
        if (live) {
            u32 x[NC][8]; float xs[NC]; int k8[NC];
#pragma unroll
            for (int cc = 0; cc < NC; ++cc) {
                const int8_t* xp = xq + (size_t) cc * n_in + (size_t) blk * 32;
                const uint4 xa = *reinterpret_cast<const uint4*>(xp), xb = *reinterpret_cast<const uint4*>(xp + 16);
                x[cc][0] = xa.x; x[cc][1] = xa.y; x[cc][2] = xa.z; x[cc][3] = xa.w; x[cc][4] = xb.x; x[cc][5] = xb.y; x[cc][6] = xb.z; x[cc][7] = xb.w;
                xs[cc] = xd[(size_t) cc * nb + blk];
                int s = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) s = dot4(0x01010101, (int) x[cc][k], s);
                k8[cc] = 8 * s;
            }
            float* o = lds + (size_t) (team * SL + slab) * R * NC;
            if (ps) fetch(row_w, blk);
#pragma nounroll
            for (int r = 0; r < R; r += U) {
                float v[U * NC];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const u32 w[4] = {raw[u].x, raw[u].y, raw[u].z, raw[u].w};
                    int wl[4], wh[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) { wl[k] = (int) (w[k] & 0x0f0f0f0fu); wh[k] = (int) ((w[k] >> 4) & 0x0f0f0f0fu); }
                    const float dw = (float) __builtin_bit_cast(_Float16, dh[u]);
#pragma unroll
                    for (int cc = 0; cc < NC; ++cc) {
                        int s = dot4(wl[0], (int) x[cc][0], 0); s = dot4(wh[0], (int) x[cc][1], s); s = dot4(wl[1], (int) x[cc][2], s); s = dot4(wh[1], (int) x[cc][3], s);
                        s = dot4(wl[2], (int) x[cc][4], s); s = dot4(wh[2], (int) x[cc][5], s); s = dot4(wl[3], (int) x[cc][6], s); s = dot4(wh[3], (int) x[cc][7], s);
                        v[u * NC + cc] = (dw * xs[cc]) * (float) (s - k8[cc]);
                    }
                }
                if (r + U < R) fetch(row_w + r + U, blk);
                const float t = tsum<U * NC>(v, c.lane);   // lane k: the wave's sum of v[k] = (row r + k / 8, column k % 8)
                o[r * NC + c.lane] = t;
            }
        }
    }
    lbar();
    {
        const int cc = c.tid & 7, g = (c.tid >> 3) & 3;
        if (g < G && cc < ncols) {
#pragma nounroll
            for (int r = c.wave; r < R; r += 8) {
                const int row_g = (job * G + g) * R + r;
                if (row_g >= rows) break;
                float s = 0.0f;
#pragma nounroll
                for (int k = 0; k < SL; ++k) s += lds[(size_t) (g * SL + k) * R * NC + r * NC + cc];
                const int mi = row_g >= m.n[0] + m.n[1] ? 2 : row_g >= m.n[0] ? 1 : 0, lr = row_g - (mi == 2 ? m.n[0] + m.n[1] : mi == 1 ? m.n[0] : 0);
                m.y[mi][(size_t) cc * m.n[mi] + lr] = s;
            }
        }
    }
    return true;
}

// ---- attention: a job = (K/V head, chunk of 128 keys), 34 jobs; the group's 8 waves are the 8 block rows.  A wave holds its 8
// queries (the heads of that K/V head) and their 8 outputs in registers, lane = 4 of the 128 dims; the K and V tiles (32 keys)
// pass through LDS once for all 64 queries, two barriers a tile (dflash2.cu's attn_part_kernel: 4 waves of 8, each tile read by
// two blocks, five barriers, Q / S / P tiles in LDS).  A key's 8 scores come out of one tsum<8>: lane j holds query j & 7's.  The
// softmax runs in the lanes, 8 keys at a time (a shift register of scores, so the loops stay rolled).  The output registers are
// relative, O[r] = query (j & 7) ^ r, so a probability reaches them by one lane exchange.
// part: [17][4][32][130] as attn_part_kernel leaves it (m, l, 128 values a query), to float rounding.
constexpr int KCH = 128, NCH = 17, NQG = NH / 4, QPK = NH / NKV;
__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float dot4f(float4 a, float4 b) { return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x))); }
template <int B> __device__ __forceinline__ u32 dxu(u32 v) { return __builtin_bit_cast(u32, dx<B>(__builtin_bit_cast(float, v))); }
template <int R> __device__ __forceinline__ float xq(float v) { if constexpr (R == 0) return v; else return dx<R>(v); }
template <int R> __device__ __forceinline__ void o_scale(float4* O, float c) {
    const float x = xq<R>(c);
    O[R].x *= x; O[R].y *= x; O[R].z *= x; O[R].w *= x;
    if constexpr (R + 1 < QPK) o_scale<R + 1>(O, c);
}
template <int R> __device__ __forceinline__ void o_acc(float4* O, float p, float4 v) {
    const float x = xq<R>(p);
    O[R].x = fmaf(x, v.x, O[R].x); O[R].y = fmaf(x, v.y, O[R].y); O[R].z = fmaf(x, v.z, O[R].z); O[R].w = fmaf(x, v.w, O[R].w);
    if constexpr (R + 1 < QPK) o_acc<R + 1>(O, p, v);
}
__device__ __forceinline__ bool j_attn(Cx& c, const dp::Args& a, const LW& w, int job, float* lds) {
    float *Ks = lds, *Vs = lds + 32 * HDM;
    u32* kmask = reinterpret_cast<u32*>(Vs + 32 * HDM);
    const int kvh = job % NKV, chunk = job / NKV, row = c.wave, lane = c.lane, iq = lane & (QPK - 1);
    const int s = __builtin_amdgcn_readfirstlane(*a.anchor_pos), lo = s - (a.window - 1) > 0 ? s - (a.window - 1) : 0, nctx = s - lo, nkeys = nctx + BR, k_begin = chunk * KCH;
    // query i of this wave is head kvh * 8 + i of block row `row`: its cell of part
    auto cell = [&](int i) { return a.part + (((size_t) chunk * NQG + kvh * (QPK / 4) + (i >> 2)) * 32 + row * 4 + (i & 3)) * 130; };
    if (k_begin >= nkeys) {
#pragma nounroll
        for (int r = 0; r < QPK; ++r) { float* p = cell(iq ^ r) + 2 + 4 * lane; p[0] = 0.0f; p[1] = 0.0f; p[2] = 0.0f; p[3] = 0.0f; }
        if (lane < QPK) { float* p = cell(lane); p[0] = -INFINITY; p[1] = 0.0f; }
        return true;
    }
    const float scale = rsqrtf((float) HDM);
    float4 Q[QPK], O[QPK];
#pragma unroll
    for (int i = 0; i < QPK; ++i) {
        float4 v = ld4(a.qn + ((size_t) row * NH + kvh * QPK + i) * HDM + 4 * lane);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        Q[i] = v; O[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float m = -INFINITY, l = 0.0f;
    const int k_end = k_begin + KCH < nkeys ? k_begin + KCH : nkeys;
    const int64_t ep = a.tag != nullptr ? ((int64_t) *a.epoch << 32) : 0;
    const int kmin = s + row - a.window - lo + 1;   // the first context key this row sees
    // a tile is 32 keys x 128 dims of K and of V: a wave brings keys wave, wave + 8, + 16, + 24, a lane 4 dims of each, into
    // registers while the tile before is in use
    float4 kr[4], vr[4];
    auto fetch = [&](int k0, int base) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = row + 8 * u, k = k0 + t;
            int sl = base + t; if (sl >= a.ring_slots) sl -= a.ring_slots;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (k < nctx) { const size_t o = ((size_t) kvh * a.ring_slots + sl) * HDM + 4 * lane; kv = ld4(w.kring + o); vv = ld4(w.vring + o); }
            else if (k < nkeys) { const size_t o = ((size_t) (k - nctx) * NKV + kvh) * HDM + 4 * lane; kv = ld4(a.kblk + o); vv = ld4(a.v + o); }
            kr[u] = kv; vr[u] = vv;
        }
    };
    int base = (lo + k_begin) % a.ring_slots;
    fetch(k_begin, base);
#pragma nounroll
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        lbar();   // every wave is done with the tile before
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = row + 8 * u;
            *reinterpret_cast<float4*>(Ks + t * HDM + 4 * lane) = kr[u];
            *reinterpret_cast<float4*>(Vs + t * HDM + 4 * lane) = vr[u];
        }
        if (row == 0) {   // the ring's tags: one bit a key of the tile, set when the slot holds the context row it should
            const int k = k0 + lane;
            int sl = base + lane; if (sl >= a.ring_slots) sl -= a.ring_slots;
            const bool ok = (a.tag == nullptr || k >= nctx || k >= nkeys) ? true : a.tag[sl] == (ep | (int64_t) (lo + k));
            u32 b = ok ? 1u << lane : 0u;
            b |= dxu<1>(b); b |= dxu<2>(b); b |= dxu<4>(b); b |= dxu<8>(b); b |= dxu<16>(b);
            if (lane == 0) *kmask = b;
        }
        base += 32; if (base >= a.ring_slots) base -= a.ring_slots;
        if (k0 + 32 < k_end) fetch(k0 + 32, base);
        lbar();
        const u32 km = (u32) __builtin_amdgcn_readfirstlane((int) *kmask);
        const int left = k_end - k0, nb = ((left < 32 ? left : 32) + 7) >> 3;
#pragma nounroll
        for (int b = 0; b < nb; ++b) {
            const int t0 = 8 * b;
            float s0 = -INFINITY, s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
            float4 kn = ld4(Ks + t0 * HDM + 4 * lane);
#pragma nounroll
            for (int j = 0; j < 8; ++j) {   // the 8 keys' scores: after the loop s0 is key t0's, s7 key t0 + 7's
                const float4 kv = kn;
                const int t = t0 + j, k = k0 + t;
                kn = ld4(Ks + ((t + 1) & 31) * HDM + 4 * lane);
                float v[QPK];
#pragma unroll
                for (int i = 0; i < QPK; ++i) v[i] = dot4f(Q[i], kv);
                float sc = tsum<QPK>(v, lane);
                const bool ok = k < nkeys && (k >= nctx ? k - nctx <= row + a.look : (k >= kmin && ((km >> t) & 1u) != 0u));   // look 0: a block row sees the block rows up to itself (is_causal)
                if (!ok) sc = -INFINITY;
                s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = sc;
            }
            const float tmax = fmaxf(fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)), fmaxf(fmaxf(s4, s5), fmaxf(s6, s7)));
            const float mn = fmaxf(m, tmax), corr = m == -INFINITY ? 0.0f : __ocml_native_exp_f32(m - mn);
            m = mn; l *= corr;
            o_scale<0>(O, corr);
            float4 vn = ld4(Vs + t0 * HDM + 4 * lane);
#pragma nounroll
            for (int j = 0; j < 8; ++j) {
                const float4 vv = vn;
                vn = ld4(Vs + ((t0 + j + 1) & 31) * HDM + 4 * lane);
                const float pr = s0 == -INFINITY ? 0.0f : __ocml_native_exp_f32(s0 - mn);
                l += pr;
                o_acc<0>(O, pr, vv);
                s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < QPK; ++r) { float* p = cell(iq ^ r) + 2 + 4 * lane; p[0] = O[r].x; p[1] = O[r].y; p[2] = O[r].z; p[3] = O[r].w; }
    if (lane < QPK) { float* p = cell(lane); p[0] = m; p[1] = l; }
    return true;
}
// ---- the chunks' partial softmaxes merged, the 8 output rows (2048 wide) planar-quantized: 128 queries, 4 a job
__device__ __forceinline__ bool j_merge(Cx& c, const dp::Args& a, int job) {
    const int half = c.tid >> 7, d = c.tid & 127;
#pragma nounroll
    for (int it = 0; it < 2; ++it) {
        const int id = job * 4 + half * 2 + it, qb = id >> 5, qi = id & 31;
        float M = -INFINITY;
#pragma nounroll
        for (int ch = 0; ch < NCH; ++ch) M = fmaxf(M, a.part[(((size_t) ch * NQG + qb) * 32 + qi) * 130]);
        float Ls = 0.0f, o = 0.0f;
#pragma nounroll
        for (int ch = 0; ch < NCH; ++ch) {
            const float* p = a.part + (((size_t) ch * NQG + qb) * 32 + qi) * 130;
            const float mc = p[0], wt = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
            Ls += p[1] * wt;
            o = fmaf(p[2 + d], wt, o);
        }
        const int row = qi >> 2, g = qi & 3;
        qblk(Ls > 0.0f ? o / Ls : 0.0f, (qb * 4 + g) * (HDM / 32) + (d >> 5), row, NH * HDM, a.xqp, a.xdp, c.lane);
    }
    return true;
}

// ---- the phase table
struct Ph { int kind, l; };
__device__ __forceinline__ Ph phase(int p) {
    if (p < P_KV0) return Ph{p == P_CQ ? K_CQ : p == P_FC ? K_FC : K_CR, 0};
    if (p < P_R0) return Ph{((p - P_KV0) & 1) ? K_RING : K_KV, (p - P_KV0) >> 1};
    if (p == P_R0) return Ph{K_R0, 0};
    return Ph{K_AKP + (p - P_L0) % PL, (p - P_L0) / PL};
}
// rows a team marches in each GEMM, and the jobs of every phase (n = context rows)
constexpr int R_KV = 4, R_AKP = 4, R_QKV = 16, R_O = 16, R_GU = 80, R_DN = 52, R_FC = 52;
constexpr int jobs_of(int rows, int G, int R) { return (rows + G * R - 1) / (G * R); }
__device__ __forceinline__ int njobs(int kind, int n) {
    switch (kind) {
        case K_CQ: return 4 * n;
        case K_FC: return jobs_of(N, 1, R_FC);
        case K_CR: case K_RING: return n;
        case K_KV: return jobs_of(2 * NKV * HDM, 4, R_KV);
        case K_R0: case K_CRQ1: case K_CRQ2: return BR;
        case K_AKP: case K_MKP: return jobs_of(DYN, 4, R_AKP);
        case K_CQ1: case K_CQ2: return 2 * BR;
        case K_QKV: return jobs_of(N + 2 * NKV * HDM, 4, R_QKV);
        case K_NR: return BR * (NH + NKV) / 4;
        case K_ATT: return NCH * NKV;
        case K_MRG: return 32;
        case K_O: return jobs_of(N, 4, R_O);
        case K_GU: return jobs_of(2 * I, 4, R_GU);
        case K_SW: return 3 * BR;
        default: return jobs_of(N, 1, R_DN);   // K_DN
    }
}
inline bool ready() { return true; }
constexpr int kLds = 11264;             // floats: the GEMMs' slab sums; attention keeps a K and a V tile (33 KB)

__global__ void __launch_bounds__(256) df_prog_kernel(Args a) {
    if (a.only != nullptr && __builtin_amdgcn_readfirstlane((int) *a.only) == 0) return;
    __shared__ float lds[kLds];
    __shared__ int sd[8]; if (threadIdx.x < 4) sd[4 + threadIdx.x] = 0;
    Cx c; c.ctl = a.ctl; c.err = a.err; c.sd = sd; c.tid = threadIdx.x; c.lane = c.tid & 31; c.wave = c.tid >> 5; c.steal = -1;
    // the context rows: an argument, or (np) read on the device, so ONE captured graph serves every row count and can be queued before
    // the host knows it; a negative count there means no round at all
    const int n = a.np != nullptr ? __builtin_amdgcn_readfirstlane(*a.np) : a.n;
    if (n < 0) return;
    auto J = [&](int p) { return njobs(phase(p).kind, n); };
    auto claim = [&](int p) { int j = 0; if (c.tid == 0) j = (int) __hip_atomic_fetch_add(&a.ctl[p].next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); return j; };
    auto cast = [&](int v) { if (c.tid == 0) sd[1] = v; lbar(); v = __builtin_amdgcn_readfirstlane(sd[1]); lbar(); return v; };
    const int first = a.first, last = a.last;
    int p = first, job = cast(claim(first)), held = -1, rp = -1, rj = 0, rh = -1;
    for (;;) {
        if (job < J(p)) {
            int nx = held; const bool ahead = held < 0 && p < last; if (ahead) nx = claim(p + 1);
            c.open = p == first || rp >= 0; c.q = p - 1; c.Jq = p > first ? J(p - 1) : 0; c.steal = -1;
            // One call site a job body (the code exists once); a layer's pointers are fetched where they are used and made
            // uniform, so they sit in scalar registers.
            const Ph ph = phase(p); const LW* lw = a.lw + ph.l; const int kind = ph.kind;
            bool ok = true;
            if (kind == K_FC || kind == K_KV || kind == K_AKP || kind == K_MKP || kind == K_QKV || kind == K_O || kind == K_GU || kind == K_DN) {
                Mats m{}; const int8_t* xq = a.xqp; const float* xd = a.xdp; int n_in = N, R = R_AKP, nc = BR;
                switch (kind) {
                    case K_FC: m.w[0] = a.fc; m.y[0] = a.fcy; m.n[0] = N; xq = a.xqc; xd = a.xdc; n_in = TAPN; R = R_FC; nc = n; break;
                    case K_KV: m.w[0] = uni(lw->k); m.y[0] = a.kc; m.n[0] = NKV * HDM; m.w[1] = uni(lw->v); m.y[1] = a.vc; m.n[1] = NKV * HDM; xq = a.xqc; xd = a.xdc; R = R_KV; nc = n; break;
                    case K_AKP: m.w[0] = uni(lw->akp); m.y[0] = a.dyn; m.n[0] = DYN; break;
                    case K_MKP: m.w[0] = uni(lw->mkp); m.y[0] = a.dyn; m.n[0] = DYN; break;
                    case K_QKV: m.w[0] = uni(lw->q); m.y[0] = a.q; m.n[0] = N; m.w[1] = uni(lw->k); m.y[1] = a.k; m.n[1] = NKV * HDM; m.w[2] = uni(lw->v); m.y[2] = a.v; m.n[2] = NKV * HDM; R = R_QKV; break;
                    case K_O: m.w[0] = uni(lw->o); m.y[0] = a.o; m.n[0] = N; R = R_O; break;
                    case K_GU: m.w[0] = uni(lw->gate); m.y[0] = a.gate; m.n[0] = I; m.w[1] = uni(lw->up); m.y[1] = a.up; m.n[1] = I; R = R_GU; break;
                    default: m.w[0] = uni(lw->down); m.y[0] = a.mlp; m.n[0] = N; n_in = I; R = R_DN; break;   // K_DN
                }
                ok = j_gemm(c, a, job, m, xq, xd, n_in, R, nc, lds);
            } else if (!dpass(c, a)) {   // the one gate of every job that fetches nothing ahead (pass() is inlined: one copy, not ten)
                ok = false;
            } else if (kind == K_CR || kind == K_R0) {
                const bool blk = kind == K_R0;
                ok = j_rmsq(c, blk ? a.h : a.fcy, blk ? a.g_in0 : a.g_hidden, blk ? a.xn : nullptr, job, blk ? a.xqp : a.xqc, blk ? a.xdp : a.xdc, a.eps, lds);
            } else if (kind == K_CRQ1 || kind == K_CRQ2) {
                const bool at = kind == K_CRQ1;
                ok = j_crq(c, at ? a.o : a.mlp, a.dyn + DYN / 2, uni(at ? lw->base_a : lw->base_m) + 2 * N, a.h, uni(at ? lw->g_post : lw->g_next), at ? a.xn : uni(lw->xn_next), job,
                           a.xqp, a.xdp, a.eps, lds);
            } else if (kind == K_CQ1 || kind == K_CQ2) {
                ok = j_convq(c, a.xn, a.dyn, uni(kind == K_CQ1 ? lw->base_a : lw->base_m), job, a.xqp, a.xdp);
            } else if (kind == K_NR || kind == K_RING || kind == K_ATT) {
                LW w{}; w.gq = uni(lw->gq); w.gk = uni(lw->gk); w.kring = uni(lw->kring); w.vring = uni(lw->vring);
                if (kind == K_NR) ok = j_nr(c, a, w, job, lds);
                else if (kind == K_RING) ok = j_ring(c, a, w, job, lds);
                else ok = j_attn(c, a, w, job, lds);
            } else if (kind == K_MRG) ok = j_merge(c, a, job);
            else if (kind == K_SW) ok = j_swiglu(c, a.gate, a.up, job, a.xqp, a.xdp);
            else ok = j_quant(c, a.taps, job, a.xqc, a.xdc);   // K_CQ
            if (ok) { sbar(); if (c.tid == 0) (void) __hip_atomic_fetch_add(&a.ctl[p].done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
            if (ahead) held = cast(nx);
            if (!ok) {
                if (c.steal == -2) { if (c.tid == 0 && a.err) *a.err = 0x100u + p; return; }
                rp = p; rj = job; rh = held; p = p - 1; job = c.steal; held = 0x7fffffff; continue;   // run the orphan, then come back
            }
            if (rp >= 0) { p = rp; job = rj; held = rh; rp = -1; continue; }
        }
        // No per-wave look at the counter here: s_load is a wave's own read, so as `next` crosses J the group's waves can disagree, wave 0
        // leaves, and the rest read a stale job from sd and run it again without wave 0 (the lab's L2 / L3 attention).  The claim is the test.
        if (p == last) { job = cast(claim(last)); held = -1; if (job >= J(last)) return; continue; }
        if (held < 0) held = cast(claim(p + 1));
        ++p; job = held; held = -1;
    }
}
// the counters of phases first..last back to zero: before every launch (a launch of its own, so a captured graph can hold it)
__global__ void __launch_bounds__(256) df_prog_reset_kernel(Ctl* ctl, int first, int last) {
    const int p = first + (int) threadIdx.x;
    if (p <= last) { ctl[p].next = 0u; ctl[p].done = 0u; }
}
inline void reset(Ctl* ctl, int first, int last, hipStream_t s) { df_prog_reset_kernel<<<1, 256, 0, s>>>(ctl, first, last); }
// ctl: P_COUNT Ctl, reset() before every launch; first / last: the phase range (0, P_COUNT - 1 for a round)
inline void launch(const Args& a, hipStream_t s) { df_prog_kernel<<<NG, 256, 0, s>>>(a); }

}  // namespace strata::kernels::side::dp
