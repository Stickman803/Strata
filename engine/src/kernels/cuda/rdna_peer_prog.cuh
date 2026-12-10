// rdna_peer_prog.cuh - the helper card (RX 6600) as ONE resident program for a whole window.
// One launch a window.  For each layer: wait for the doorbell in host memory (already polling when it rings), take the activations,
// pick this card's entries from the published ids, gate / up, down, write one weighted row a token to host memory, raise the flag.
//
//   step = layer * 8 + phase:  ZB (1 job)  ZX (9 T / 4 jobs)  ZG (28 jobs)  BELL (1 job)  XQ (9 T / 4 jobs)  GU (8 jobs an expert)  DN (26 jobs)
//   Every phase but GU has at most a job a group, so a group takes one and claims its place in the next phase before it starts; GU jobs are claimed one ahead after the gate (claimed before it, the
//   first groups to arrive took two each and half the card stood by).  A group that waits long takes jobs of the step before that nobody has claimed.
//   ZB, ZX, ZG: the mixer's gate rows (GDN z, QSA gate), which the other card only needs at the mixer's end (STRATA_PEER_GATE); without them a layer starts at BELL.
//   A bell first raises the flag of what ran before it (when its jobs are all done), so an answer leaves the moment the last
//   row is out, and the same group is then already polling for the next ring.  Step s1 is a bell that only raises the last flag.
//   With 28 groups (more don't fit: a wave takes a quarter of a SIMD's registers) ZG is one job a group, and the bell after it is claimed ahead.
//
// The answer has the format of STRATA_PEER_SUM: the first entry of a token that this card holds is its leader, the leader's row
// carries sum(w_j / w_leader * row_j), every other entry of this card gets PEER_SKIP in its first word.  (The top 8 are sorted,
// so the first entry is the heaviest: the same leader as peer_sum_rows_and_signal picks.)  Run.f16: the leader row is 2048 halfs.
//
// Rules kept from rdna_prog2.cuh: phases are real functions (noinline, minsize); only what tid 0 read steers a group, through LDS;
// a claim is the end test; nothing is allocated here.
// Include after rdna_prog2.cuh, in the same namespace.  The table holds layers + 1 entries (the last is never read, but may be addressed).
#pragma once
namespace strata::kernels::side::pp {
using namespace lp2;
enum { Q_ZB, Q_ZX, Q_ZG, Q_BELL, Q_XQ, Q_GU, Q_DN };
constexpr int HOTL = 8 + 2560, ZJ = 28, DJ = 26, NXT = HOTL + 10, TW = HOTL + 11;   // (NXT: the LDS word where a GU job leaves the group's next one; TW: the window's width)
 constexpr int XJ(int T) { return (9 * T + 3) / 4; }      // LDS words: 0-7 the group's own, then a phase's, then the layer's likely experts
struct Args {                       // one a layer, in device memory
    const int32_t* res;             // expert -> this card's slot, or -1
    const uint8_t* base; const unsigned long long* slot_off; long long blob, up_off, down_off;   // slot -> blob (slot_off may be null)
    const float* hx; const Q81* hxq; const int32_t* hids; const float* hw; const u32* seq;        // mapped: the doorbell (hxq: the q8_1 image, or null)
    float* ymiss; u32* flag; u32* herr;                                                             // mapped: the answer, its flag, the give-up word
    const uint8_t* wz; const Q81* hzx; _Float16* hz; const u32* zseq; u32* zflag;                   // the mixer's gate rows: 4096 x 2048 (Q5_K, or Q8_0 when zq8) in device memory; mapped: the read, the answer (4096 halfs a token), doorbell, flag
    u32 ring, zq8, zbytes, pad; const u32* hot;  // hot: mapped (or null): a count, then the ids of the experts of this layer the window will likely ask for (a byte each, 32 at most)
    const uint8_t* map;                          // or this card makes that list itself (STRATA_PEER_MAP): layer l's router logits from layer l - 1's activations, int8 [256][2048], 256 scales, 256 offsets
};
struct Run {
    const Args* tab; Ctl* ctl; u32* err;                           // err[0] != 0: the window is given up, every group leaves
    Q81 *xq, *hq; uint4* rec; float* w; int32_t* lead;             // scratch: 2 x 8 x 64 blocks (even and odd layers), 64 x 16 blocks, 65, 64, 8
    float* pl; u32* hotd; u32 tag; int hotn;                       // STRATA_PEER_MAP: the predicted logits [8][256]; two lists of 16 words: (tag + layer) << 8 | count, then the ids; a new tag a window; how many to name
    unsigned long long timeout;                                    // s_memrealtime ticks a doorbell may take
    int s0, s1, T, f16, groups;                                    // T: the window's width, or 0: the program is launched before the host knows it and *any (mapped) will say (255: called off)
    const u32* any; u32 hn[2];                                     // hn: how many experts to name, a byte a width
    u32* dbg;                                                      // PP_DBG: [T][8]: experts this card was asked for, of them named ahead, ticks (10 ns) it waited for the doorbell, ticks from the ring to the flag, 4 KB chunks read ahead, layers
};
#ifdef PP_DBG
__device__ __forceinline__ u32 mtc() { unsigned long long v; asm volatile("s_memtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) :: "memory"); return (u32) v; }
#define PP_ADD(k, v) (void) __hip_atomic_fetch_add(run.dbg + 144 + T * 8 + (k), (u32) (v), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
#endif
typedef const __attribute__((address_space(4))) Args PA;
typedef const __attribute__((address_space(4))) Run PRun;
__device__ __forceinline__ u32 sld1(const void* p) { u32 v; asm volatile("s_load_dword %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)" : "=s"(v) : "s"(p) : "memory"); return v; }
#define PP_SIG int tid, int s_, int job_, PRun* run_, LF* lds_
#define PP_ARG tid, s_, job_, run_, lds_
#define PP_FN static __device__ __attribute__((noinline, minsize, not_tail_called))
#define PP_PRO const int step = rfl(s_), job0 = rfl(job_), lane = tid & 31, wave = rfl(tid >> 5); PRun& run = *(PRun*) rflp(run_); PA& a = ((PA*) run.tab)[step >> 3]; const int T = rfl(((int*) lds_)[TW]); float* lds = (float*) lds_ + 8; (void) job0; (void) lane; (void) wave; (void) a; (void) T; (void) lds;
#define PP_XQ (run.xq + ((step >> 3) & 1) * 512)
#define PP_GATE { const int g_ = rfl(gate(PP_ARG)); if (g_ != -1) return g_; }

// what step s needs is complete: -1 (and for GU its job count in sd[2]); -2: the window is given up.  Only wave 0 looks.
PP_FN int gate(PP_SIG) {
    const int s = rfl(s_); int* sd = (int*) lds_;
    if (tid < 32) {
        PRun& r = *(PRun*) rflp(run_); Ctl* ctl = r.ctl; const int p = s & 7, back = p == Q_ZB ? 2 : p == Q_BELL && (r.s0 & 7) ? 5 : 1; const u32 need = (u32) XJ(rfl(sd[TW])); int dec = -1, J = 0; u32 spin = 0, since = 0;
#pragma nounroll
        for (;;) {
            const uint4 v = sld4(ctl + s - back); bool ok; const int bp = (s - back) & 7;
            if (p == Q_XQ || p == Q_ZX) ok = v.w != 0u;                                // the doorbell was seen
            else if (p == Q_ZG) ok = v.y >= need;                                      // the activations are in
            else if (p == Q_GU) ok = v.y >= need && sld4(ctl + s - 2).y != 0u;         // the activations are in and the plan is written
            else if (p == Q_DN) ok = v.y >= v.z;                                       // every hidden row
            else ok = v.y >= (back == 1 ? (u32) ZJ : (u32) DJ);                                                      // a bell: the rows of what ran before are out
            if (ok) break;
            if (spin > (p == Q_BELL || p == Q_ZB ? 8u : 300u) && v.x < (bp == Q_DN ? (u32) DJ : bp == Q_ZG ? (u32) ZJ : bp == Q_GU ? v.z : bp == Q_XQ || bp == Q_ZX ? need : 1u)) { dec = s - back; break; }
            if (tid == 0 && spin == 0u) *(volatile int*) (sd + 4) = 2;                 // not there yet: the next wave may read ahead
            if ((++spin & 255u) == 0u) { const u32 t = (u32) rtc(); if (spin == 256u) since = t; if (sld1(r.err) != 0u || t - since > 130000000u) { dec = -2; break; } }   // (1.3 s: Windows resets a card after 2)
        }
        if (p == Q_GU) J = (int) sld4(ctl + s).z;
        if (tid == 0) { sd[0] = dec; sd[2] = J; *(volatile int*) (sd + 4) = 1; }
    } else if (tid < 64 && (s & 7) != Q_DN && (s & 7) != Q_BELL && (s & 7) != Q_ZB) {   // this card idles much of a layer: one wave a group reads ahead into the Infinity Cache (32 MB here) until the work is there: layer l's likely experts, then the gate rows of layer l + 1
        PRun& r = *(PRun*) rflp(run_); const int p = s & 7, l = (s >> 3) - (p < Q_BELL), lane = tid & 31, G = r.groups; PA &a = ((PA*) r.tab)[l < 0 ? 0 : l], &b = ((PA*) r.tab)[l + 1]; const bool own = a.map != nullptr; const u32* hp = p > Q_BELL ? (own ? r.hotd + (l & 1) * 16 : a.hot) : nullptr; const uint8_t* wz = b.wz;
        int f = 0;
        if (hp != nullptr || wz != nullptr)
#pragma nounroll
            do f = rfl(*(volatile int*) (sd + 4)); while (f == 0);
        if (f == 2) { u32* hl = reinterpret_cast<u32*>(sd) + HOTL; int i = rfl(sd[5]), j = rfl(sd[3]), k = -1; const uint8_t* w = nullptr; const int g = rfl(sd[7]);
            int seen = l;
            if (rfl(sd[6]) != l) { i = j = 0; u32 x = 0; if (hp && own) { const u32 want = r.tag + (u32) l; u32 c = 0;   // made on this card while it waits: not there yet
#pragma nounroll
                    do { c = (u32) rfl((int) *(const volatile u32*) hp); if (c >> 8 == want) break; } while (rfl(*(volatile int*) (sd + 4)) == 2);
                    if (c >> 8 != want) { seen = -3; hp = nullptr; } else { inv(); x = ld<u32>(hp, (lane < 9 ? lane : 0) * 4); if (lane == 0) x &= 255u; } }
                else if (hp) x = ld<u32>(hp, (lane < 9 ? lane : 0) * 4);
                if (lane < 9) hl[lane] = x; }   // over the bus once a layer
            if (hp) { const u32 h = *reinterpret_cast<volatile u32*>(hl + (lane < 9 ? lane : 0)); const int n = (int) __builtin_amdgcn_readlane(h, 0) * 16, C = (int) (a.blob >> 12);
#pragma nounroll
                for (; i < n && rfl(*(volatile int*) (sd + 4)) == 2; ++i) {
                    if (i >> 4 != k) { k = i >> 4; const u32 e = (__builtin_amdgcn_readlane(h, 1 + (k >> 2)) >> (8 * (k & 3))) & 255u; const int slot = rfl(ld<int>(a.res, e * 4)); w = slot < 0 ? nullptr : a.base + (a.slot_off ? ((const __attribute__((address_space(4))) unsigned long long*) a.slot_off)[slot] : (unsigned long long) slot * a.blob); }
                    const int c = g + (i & 15) * G; if (w == nullptr || c >= C) continue;
                    const u32 v = *reinterpret_cast<const volatile u32*>((const char*) (GM*) w + (size_t) (u32) (c * 4096 + lane * 128)); asm volatile("" :: "v"(v)); } }
            if (wz) { const int C = (int) (b.zbytes >> 12);
#pragma nounroll
                for (; g + j * G < C && rfl(*(volatile int*) (sd + 4)) == 2; ++j) { const u32 v = *reinterpret_cast<const volatile u32*>((const char*) (GM*) wz + (size_t) (u32) ((g + j * G) * 4096 + lane * 128)); asm volatile("" :: "v"(v)); } }
            
#ifdef PP_DBG
            if (lane == 0 && hp) (void) __hip_atomic_fetch_add(r.dbg + sd[TW] * 8 + 4, (u32) (i - (rfl(sd[6]) == l ? sd[5] : 0)), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
            if (lane == 0) { sd[5] = i; sd[3] = j; sd[6] = seen; } } }
    lbar(); const int d = rfl(sd[0]); lbar(); if (tid == 0) sd[4] = 0;
    inv();
    return d;
}
// ---- the flag of the layer before, the doorbell, the plan of the experts this card holds: one job
PP_FN int bell(PP_SIG) {
    PP_PRO int* sd = (int*) lds_; const int i = tid, n = 8 * T; Ctl* ctl = run.ctl + step; const bool zb = (step & 7) == Q_ZB;
    if (step != run.s0) {
        PP_GATE
#ifdef PP_DBG
        if (i == 0 && !zb) { (void) __hip_atomic_fetch_add(run.dbg + T * 8 + 3, (u32) rtc() - *(volatile u32*) &run.ctl[step - 8].pad[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); for (int k = 0; k < 4; ++k) (void) __hip_atomic_fetch_add(run.dbg + 72 + T * 8 + k, *(volatile u32*) &run.ctl[step - 8 + k].pad[2], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
#endif
        if (i == 0) { const int z = !zb && (run.s0 & 7) == Q_ZB; PA& b = ((PA*) run.tab)[(step >> 3) - 1 + z]; *(volatile u32*) (z ? b.zflag : b.flag) = b.ring; vsc(); }
    }
    if (step == run.s1) return -1;
    if (wave == 0) {
        const unsigned long long t0 = rtc(), lim = run.timeout; const u32 want = a.ring, *sq = zb ? a.zseq : a.seq; int dec = -1;
#pragma nounroll
        for (;;) { inv(); const u32 q = (u32) rfl((int) *(const volatile u32*) sq); if (q == 0xffffffffu) { dec = -2; break; } if (q >= want) break; if (rtc() - t0 > lim) { dec = -2; break; } }
#ifdef PP_DBG
        if (i == 0) { const u32 t1 = (u32) rtc(); *(volatile u32*) &ctl->pad[1] = t1; if (step != run.s0) (void) __hip_atomic_fetch_add(run.dbg + T * 8 + 2, t1 - (u32) t0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); (void) __hip_atomic_fetch_add(run.dbg + T * 8 + 5, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
#endif
        if (i == 0) { sd[0] = dec; if (dec == -1) ctl->pad[0] = 1u; else { *(volatile u32*) run.err = 0x2000u + (u32) step; *(volatile u32*) a.herr = 1u; } }
    }
    lbar(); const int d = rfl(sd[0]); lbar();
    if (d != -1 || zb) return d;
    inv();
    float* sw = lds + 64; u32 *occ = reinterpret_cast<u32*>(lds) + 128, *led = reinterpret_cast<u32*>(lds) + 640;
    u32 e = 0; float w = 0.f; int slot = -1;
    if (i < n) { e = ld<u32>(a.hids, i * 4); w = ld<float>(a.hw, i * 4); if (e < 256u) slot = ld<int>(a.res, e * 4); else e = 0; sw[i] = w; occ[e * 2] = 0; occ[e * 2 + 1] = 0; }
    if (i < 4) led[i] = 0;
    lbar();
    if (slot >= 0) (void) __hip_atomic_fetch_or(occ + e * 2 + (i >> 5), 1u << (i & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    lbar();
    unsigned long long m = 0; bool first = false;
    if (slot >= 0) { m = occ[e * 2] | (unsigned long long) occ[e * 2 + 1] << 32; first = __builtin_ctzll(m) == i;
        (void) __hip_atomic_fetch_or(led + 2 + (i >> 5), 1u << (i & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        if (first) { (void) __hip_atomic_fetch_or(led + (i >> 5), 1u << (i & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        } }
    lbar();
#ifdef PP_DBG
    { const int l = step >> 3; const u32* hp = a.map ? run.hotd + (l & 1) * 16 : a.hot; u32* q = reinterpret_cast<u32*>(lds) + 700; if (hp && i < 9) q[i] = *(const volatile u32*) (hp + i); lbar();
      if (hp && first) { u32 n = q[0]; if (a.map) n = n >> 8 == run.tag + (u32) l ? n & 255u : 0u; u32 hit = 0;
#pragma nounroll
          for (u32 k = 0; k < n; ++k) if (((q[1 + (k >> 2)] >> (8 * (k & 3))) & 255u) == e) hit = 1;
          (void) __hip_atomic_fetch_add(run.dbg + T * 8, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); (void) __hip_atomic_fetch_add(run.dbg + T * 8 + 1, hit, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); } lbar(); }
#endif
    const unsigned long long L = led[0] | (unsigned long long) led[1] << 32, P = led[2] | (unsigned long long) led[3] << 32;
    if (first) { const unsigned long long q = (unsigned long long) a.base + (a.slot_off ? a.slot_off[slot] : (unsigned long long) slot * a.blob); run.rec[__builtin_popcountll(L & ((1ull << i) - 1))] = make_uint4((u32) q, (u32) (q >> 32), (u32) m, (u32) (m >> 32)); }
    if (slot >= 0) { const int ld0 = (i & ~7) + __builtin_ctz((u32) (P >> (i & ~7)) & 0xffu); run.w[i] = w / sw[ld0]; if (run.f16 & 2) {} else if (i != ld0) st<u32>(a.ymiss, (u32) i * 8192u, PEER_SKIP); else if (run.f16) st<u32>(a.ymiss, (u32) i * 8192u + 4096u, PEER_HALF); }
    if (i < 8) { const u32 tm = i < T ? (u32) (P >> (i * 8)) & 0xffu : 0u; run.lead[i] = tm ? i * 8 + __builtin_ctz(tm) : -1; }
    if (i == 0) { const u32 E = __builtin_popcountll(L); run.rec[64] = make_uint4(E, 0, (u32) P, (u32) (P >> 32)); ctl[2].J = 8 * E; }
    return -1;
}
// ---- which experts layer l will ask for, from layer l - 1's activations (still in their buffer): 32 rows of the map a job.  The last of the eight jobs makes the list the waiting waves read ahead
PP_FN void pred(PP_SIG) {
    PP_PRO int* sd = (int*) lds_; const int l = step >> 3, r0 = job0 * 32 + wave * 4; const uint8_t* m = a.map; const Q81* x = run.xq + (~l & 1) * 512; float* P = run.pl;
    { uint4 w[4][4]; const float4 sc = ld<float4>(m, 256 * 2048 + r0 * 4), of = ld<float4>(m, 256 * 2048 + 1024 + r0 * 4);
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i >> 2][i & 3] = ld<uint4>(m, (u32) (r0 + (i >> 2)) * 2048 + lane * 64, (i & 3) * 16);
#pragma nounroll
        for (int t = 0; t < T; ++t) { const u32 o = (u32) (t * 64 + lane * 2) * 36; const uint4 a0 = ld<uint4>(x, o, 4), a1 = ld<uint4>(x, o, 20), b0 = ld<uint4>(x, o, 40), b1 = ld<uint4>(x, o, 56); const float da = (float) ld<_Float16>(x, o), db = (float) ld<_Float16>(x, o, 36); float v[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) v[r] = ws32((float) dot32(w[r][0], w[r][1], a0, a1) * da + (float) dot32(w[r][2], w[r][3], b0, b1) * db);
            if (lane == 0) st<float4>(P, (u32) (t * 256 + r0) * 4, make_float4(v[0] * sc.x + of.x, v[1] * sc.y + of.y, v[2] * sc.z + of.z, v[3] * sc.w + of.w)); } }
    sbar();
    if (tid == 0) sd[0] = __hip_atomic_fetch_add(&run.ctl[step].pad[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 7u;
    lbar(); const int last = rfl(sd[0]); lbar(); if (!last) return;
    inv(); u32* hd = run.hotd + (l & 1) * 16;
    // a threshold between hi and lo with at most k of a wave's 256 values above it
    auto cut = [&](const float (&v)[8], float lo, float hi, int k) {
#pragma nounroll
        for (int it = 0; it < 12; ++it) { const float c = .5f * (lo + hi); int n = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) n += __builtin_popcount(__builtin_amdgcn_ballot_w32(v[i] > c));
            if (n > k) lo = c; else hi = c; }
        return hi; };
    if (wave < T) { float v[8], M = -1e30f;   // how far each expert is above the token's eighth
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = ld<float>(P, (u32) (wave * 256 + lane * 8) * 4, i * 4); M = fmaxf(M, v[i]); }
        M = wmax32(M); const float th = cut(v, M - 40.f, M, 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) lds[wave * 256 + lane * 8 + i] = v[i] - th; }
    lbar(); float s = -1e30f;
    if (ld<int>(a.res, tid * 4) >= 0)
#pragma nounroll
        for (int t = 0; t < T; ++t) s = fmaxf(s, lds[t * 256 + tid]);
    lbar(); lds[tid] = s; if (tid < 8) lds[256 + tid] = 0.f; lbar();
    if (wave == 0) { const int hn = (int) (run.hn[(T - 1) >> 2] >> (8 * ((T - 1) & 3))) & 255; float v[8], M = -1e30f, up = 1e30f; int n = 0; uint8_t* id = reinterpret_cast<uint8_t*>(lds + 256);   // the likeliest third first
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = lds[lane * 8 + i]; M = fmaxf(M, v[i]); }
        M = wmax32(M);
#pragma nounroll
        for (int k = 1; k <= 3; ++k) { const float th = cut(v, M - 40.f, M + .001f, hn * k / 3);
#pragma unroll
            for (int i = 0; i < 8; ++i) { const u32 q = __builtin_amdgcn_ballot_w32(v[i] > th && v[i] <= up); const int at = n + __builtin_amdgcn_mbcnt_lo(q, 0u); if ((q >> lane) & 1u && at < 32) id[at] = (uint8_t) (lane * 8 + i); n += __builtin_popcount(q); }
            up = th; }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); if (lane < 8) st<u32>(hd, 4 + lane * 4, __float_as_uint(*reinterpret_cast<volatile float*>(lds + 256 + lane))); vsc();
        if (lane == 0) *(volatile u32*) hd = (run.tag + (u32) l) << 8 | (u32) (n < 32 ? n : 32); }
    lbar();
}
// ---- 1 KB of the activations' q8_1 image into device memory, a dword a lane: every read in flight at once, and one round of jobs at any width
PP_FN int xq_job(PP_SIG) {
    PP_PRO PP_GATE
    const u32 i = (u32) job0 * 256 + tid; Q81* xq = PP_XQ; const Q81* h = (step & 7) == Q_ZX ? a.hzx : a.hxq; if (i < 576u * T) st<u32>(xq, i * 4, ld<u32>(h, i * 4));
    return -1;
}
// ---- a 28th of the mixer's 4096 gate rows: four teams of two slabs (2048 steps of two rows over 112 teams: 18.3 each), then whole 64-byte lines of halfs straight to host memory
__device__ __forceinline__ u32 zq0(u32 team) { return (team * 128u * 74899u) >> 19; }   // team * 128 / 7
template <int FMT, int T> PP_FN int zg(PP_SIG) {
    const int step = rfl(s_), job = rfl(job_), lane = tid & 31, wave = rfl(tid >> 5); PRun& run = *(PRun*) rflp(run_); PA& a = ((PA*) run.tab)[step >> 3]; float* lds = (float*) lds_ + 8;
    constexpr int U = 2, RR = 40; constexpr u32 SB = FMT == 13 ? 176 : 272, rb = 8 * SB;
    const int slab = wave & 1, grp = wave >> 1, q0 = rfl((int) zq0(job * 4 + grp)), q1_ = rfl((int) zq0(job * 4 + grp + 1)), sub = lane & 7, sb = slab * 4 + (lane >> 3); const uint8_t* w = a.wz;
    auto rows = [&](int q, Raw* raw) { const u32 o = (u32) (q * U) * rb + sb * SB; raw[0] = get<FMT>(w, o, sub); if constexpr (FMT == 13) raw[1] = get<FMT>(w, o, sub, rb); else raw[1] = get<FMT>(w, o + rb, sub); };
    Raw raw[U]; rows(q0, raw);
    PP_GATE
    XR<T> x; loadx<FMT>(x, PP_XQ, sub, [&](int t) { return (u32) (t * 64 + sb * 8) * 36; });
    walk<FMT, T, U>(raw, x, sub, lane, q0, q1_, rows, lds + wave * RR * T);
    lbar();
    const u32 R0 = rfl((int) zq0(job * 4)) * 2, R1 = rfl((int) zq0(job * 4 + 4)) * 2; _Float16* zh = a.hz;
#pragma nounroll
    for (u32 k = wave; k < 6u * T; k += 8) { const u32 t = (k * 43) >> 8, row = ((R0 >> 5) + k - 6 * t) * 32 + lane; if (row < R0 || row >= R1) continue;
        const u32 tm = (7 * (row >> 1) + 6) >> 7; const float* l = lds + (tm - job * 4) * 2 * RR * T + (row - 2 * zq0(tm)) * T + t; st<_Float16>(zh, (t * 4096 + row) * 2, (_Float16) fin(l[0] + l[RR * T])); }
    return -1;
}
// ---- 64 hidden rows of one expert: gate and up (IQ4_XS), SwiGLU, q8_1; its tokens two at a time (gu_job of rdna_prog2.cuh)
PP_FN int gu_job(PP_SIG) {
    PP_PRO PP_GATE if (job0 >= rfl(((int*) lds_)[2])) return -3;
#ifdef PP_DBG
    const u32 c0_ = mtc(), t0_ = (u32) rtc(); u32 t1_ = 0, t2_ = 0;
#endif
    const u32 job = job0; int nj = 0; if (tid == 0) nj = (int) __hip_atomic_fetch_add(&run.ctl[step].next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    constexpr int U = 4, rb = 8 * 136; const int b = job & 7, grp = wave >> 2, sub = lane & 7, sb = (wave & 1) * 4 + (lane >> 3);
    const uint4 e4 = rfl4(ld<uint4>(run.rec, (job >> 3) * 16)); const uint8_t* w = (const uint8_t*) (e4.x | (unsigned long long) (e4.y & 0xffffu) << 32); const u32 w0 = ((wave & 2) ? (u32) a.up_off : 0u) + (b * 64 + grp * 32) * rb + sb * 136;
    auto rows = [&](int q, Raw* raw) { const u32 o = w0 + (u32) (q * U) * rb, o2 = opq(o + 2 * rb); raw[0] = get<23>(w, o, sub); raw[1] = get<23>(w, o, sub, rb); raw[2] = get<23>(w, o2, sub); raw[3] = get<23>(w, o2, sub, rb); };
    const Q81* xq = PP_XQ; Q81* hq = run.hq; unsigned long long m = e4.z | (unsigned long long) e4.w << 32;
#pragma nounroll
    do {
        int e[2]; e[0] = __builtin_ctzll(m); m &= m - 1; e[1] = m ? __builtin_ctzll(m) : e[0]; if (m) m &= m - 1;
        Raw ra[U], rc[U]; rows(0, ra); rows(1, rc);
        XR<2> x; loadx<23>(x, xq, sub, [&](int k) { return (u32) ((e[k] >> 3) * 64 + sb * 8) * 36; });
#ifdef PP_DBG
        if (!t1_) t1_ = (u32) rtc();
#endif
        walk2<23, 2, U>(x, sub, lane, 32 / U, rows, ra, rc, lds + wave * 64);
#ifdef PP_DBG
        if (!t2_) t2_ = (u32) rtc();
#endif
        lbar();
        if (wave < 4) { const int k = wave >> 1, g = wave & 1; const float* l = lds + g * 256 + lane * 2 + k; q81(hq, (k ? e[1] : e[0]) * 16 + b * 2 + g, nsilu(l[0] + l[64]) * (l[128] + l[192]), lane); }
        lbar();
    } while (m);
    if (tid == 0) ((int*) lds_)[NXT] = nj;
#ifdef PP_DBG
    { const u32 t3 = (u32) rtc(), c3 = mtc(); if (tid == 0) { PP_ADD(0, 1); PP_ADD(1, t3 - t0_); PP_ADD(2, t1_ - t0_); PP_ADD(3, t2_ - t1_); PP_ADD(4, c3 - c0_); } }
#endif
    return -1;
}
// ---- 80 output dims of every expert (Q4_K), weighted and summed by token, straight to host memory: 24 jobs of 80 and two of 66 (two dims twice), so that 28 groups need one round
PP_FN int down(PP_SIG) {
    PP_PRO const int job = job0;
    constexpr int U = 5, LS = 96; const bool big = job < 24; const int jb = big ? job * 80 : 1918 + (job - 24) * 64, n = big ? 80 : 66, wb = big ? wave * 10 : wave * 8;
    const int sub = lane & 7, sb = (lane >> 3) & 1, hi = lane >> 4, l15 = lane & 15, row = jb + wb + hi, dim = wb + 2 * l15 + hi; const bool wr = l15 < U; F8 ac = 0.f;
    float* lw = lds + LS * 8; int* ll = reinterpret_cast<int*>(lds) + LS * 8 + 64; uint2* lr = reinterpret_cast<uint2*>(lds + LS * 8 + 72); const uint4* rec = run.rec;
    // the plan is final (this group came through GU's gate): the first expert's rows fly while the last hidden rows are written
    const uint4 h4 = ld<uint4>(rec, 64 * 16), q0 = ld<uint4>(rec, 0), q64 = ld<uint4>(rec, (tid & 63) * 16); const int E = rfl((int) h4.x); const u32 off = (u32) a.down_off + row * 288 + sb * 144; uint4 r4 = rfl4(q0); r4.y &= 0xffffu; Raw w[U];
    auto rows = [&](const uint4& q, Raw* o) { const uint8_t* p = (const uint8_t*) (q.x | (unsigned long long) q.y << 32);
#pragma unroll
        for (int u = 0; u < U; ++u) o[u] = get<12>(p, off, sub, u * 576); };
    if (E) rows(r4, w);
    if (tid < 64) { lr[tid * 2] = make_uint2(q64.x, q64.y & 0xffffu); lr[tid * 2 + 1] = make_uint2(q64.z, q64.w); }
    if (tid < 8 * T) lw[tid] = ld<float>(run.w, tid * 4);
    if (tid < 8) ll[tid] = ld<int>(run.lead, tid * 4);
    PP_GATE
#ifdef PP_DBG
    const u32 t0_ = (u32) rtc();
#endif
    if (E) dn_walk<U>(ac, E, r4, w, [&](int g) { const uint2 x = lr[g * 2], y = lr[g * 2 + 1]; return rfl4(make_uint4(x.x, x.y, y.x, y.y)); }, run.hq, off, lane, [&](int i) { return lw[i]; });
#pragma nounroll
    for (int t = 0; t < T; ++t) { const float y = ac[t]; if (wr) lds[t * LS + dim] = y; }
    lbar();
    float* ym = a.ymiss; const bool half = run.f16 != 0;
#ifdef PP_DBG
    { const u32 t3 = (u32) rtc(); if (tid == 0) { PP_ADD(5, t3 - t0_); PP_ADD(7, 1); } }
#endif
#pragma nounroll
    for (u32 c = wave; c < 4u * T; c += 8) { const u32 t = c >> 2, d = ((jb >> 5) + (c & 3)) * 32 + lane; const int ld0 = ll[t]; if (ld0 < 0 || d < (u32) jb || d >= (u32) (jb + n)) continue; const float y = lds[t * LS + d - jb];   // whole 64-byte lines where a job has them
        if (half) st<_Float16>(ym, (u32) ld0 * 8192u + d * 2, (_Float16) fin(y)); else st<float>(ym, (u32) ld0 * 8192u + d * 4, y); }
    return -1;
}

__global__ void __launch_bounds__(256) __attribute__((minsize)) peer_kernel(Run) {
    __shared__ float lds[HOTL + 12]; int* sd = reinterpret_cast<int*>(lds); const int tid = threadIdx.x;
    PRun* run = (PRun*) __builtin_amdgcn_kernarg_segment_ptr(); PRun& r = *run; LF* l3 = (LF*) lds; Ctl* ctl = r.ctl; const int s0 = r.s0, s1 = r.s1, first = s0 & 7;
    auto claim = [&](int s) { int j = 0; if (tid == 0) j = (int) __hip_atomic_fetch_add(&ctl[s].next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); return j; };
    auto cast = [&](int v) { if (tid == 0) sd[1] = v; lbar(); v = rfl(sd[1]); lbar(); return v; };
    if (tid < 5) sd[3 + tid] = tid == 3 ? -2 : tid == 4 ? (int) blockIdx.x : 0;
    if (tid == 0) { sd[TW] = r.T; sd[0] = 0; } lbar();
    if (r.T == 0) {   // launched ahead: the first group asks the host for the width, the others ask the first, and a wave of each reads the first layer's gate rows meanwhile
        if (tid == 0) { u32 *w = &ctl[(s1 & ~7) + 7].next, v = 0; const unsigned long long t0 = rtc();
            if (blockIdx.x == 0) {
#pragma nounroll
                do { inv(); v = *(const volatile u32*) r.any; } while (v == 0u && rtc() - t0 < r.timeout); if (v == 0u) v = 255u; *(volatile u32*) w = v; }
            else
#pragma nounroll
                do { __builtin_amdgcn_s_sleep(1); v = __hip_atomic_load(w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); } while (v == 0u);
            sd[TW] = (int) v; *(volatile int*) sd = 1; }
        else if (tid >= 32 && tid < 64) { PA& a = ((PA*) r.tab)[0]; const uint8_t* wz = a.wz; const int C = wz ? (int) (a.zbytes >> 12) : 0, G = r.groups, lane = tid & 31;
#pragma nounroll
            for (int c = blockIdx.x; c < C && rfl(*(volatile int*) sd) == 0; c += G) { const u32 v = *reinterpret_cast<const volatile u32*>((const char*) (GM*) wz + (size_t) (u32) (c * 4096 + lane * 128)); asm volatile("" :: "v"(v)); } }
        lbar(); }
    const int T = rfl(sd[TW]); lbar(); if (T > 8) return;
    int s = s0, job = cast(claim(s)), held = -1, rs = -1, rj = 0, rh = -1; auto jobs = [T](int p) { return p == Q_BELL || p == Q_ZB ? 1 : p == Q_XQ || p == Q_ZX ? XJ(T) : p == Q_ZG ? ZJ : DJ; };
#pragma nounroll
    for (;;) {
        const int p = s & 7, after = s + (p == Q_DN ? 2 + first : 1); const bool mu = p == Q_GU;
        if (mu || job < jobs(p)) {
            int nx = held, c = -3; const int f = (int) opqs((u32) p); const bool ahead = held < 0 && !mu && p != Q_BELL && p != Q_ZB; if (ahead) nx = claim(after);   // a place in the next phase, before this job starts (not the group that polls the doorbell: XQ would wait for its plan)
            if (f == Q_BELL || f == Q_ZB) c = bell(tid, s, job, run, l3);
            if (f == Q_XQ || f == Q_ZX) c = xq_job(tid, s, job, run, l3);
            if (f == Q_ZG) switch (T) {
#if LP_FP == 8
#define PP_Z(t) case t: if (((PA*) r.tab)[s >> 3].zq8) c = zg<8, t>(tid, s, job, run, l3); else c = zg<13, t>(tid, s, job, run, l3); break;
#else
#define PP_Z(t) case t: c = zg<13, t>(tid, s, job, run, l3); break;
#endif
                PP_Z(1) PP_Z(2) PP_Z(3) PP_Z(4) PP_Z(5) PP_Z(6) PP_Z(7) PP_Z(8) default: break;
#undef PP_Z
            }
            if (f == Q_GU) c = gu_job(tid, s, job, run, l3);
            if (f == Q_DN) c = down(tid, s, job, run, l3);
            c = rfl(c);
            if (c == -1) { sbar();
#ifdef PP_DBG
                { const u32 t = (u32) rtc(); if (tid == 0) (void) __hip_atomic_fetch_max(&ctl[s].pad[2], t - *(volatile u32*) &ctl[(s & ~7) + Q_BELL].pad[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
#endif
                if (tid == 0) (void) __hip_atomic_fetch_add(&ctl[s].done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
            if (ahead) held = cast(nx);
            if (c == -2) { if (tid == 0) (void) __hip_atomic_fetch_or(r.err, 0x10000u + (u32) s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); return; }
            if (c >= 0) {   // step c has jobs nobody took: run one, then come back
                const int j = cast(claim(c)); if (j < ((c & 7) == Q_GU ? 0x7fffffff : jobs(c & 7))) { rs = s; rj = job; rh = held; s = c; job = j; held = 0x7fffffff; }
                continue; }
            if (mu && c == -1) { job = rfl(*(volatile int*) (sd + NXT)); lbar(); continue; }
            if (rs >= 0) { s = rs; job = rj; held = rh; rs = -1; continue; }
        }
        if (s == s1) return;
        s = after;
        if ((s & 7) == Q_XQ && ((PA*) r.tab)[s >> 3].map != nullptr) {   // between two layers: the first eight groups that come by name the next layer's experts
            int j = 0; if (tid == 0) j = (int) __hip_atomic_fetch_add(&ctl[s].J, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); j = cast(j); if (j < 8) pred(tid, s, j, run, l3); }
        job = held < 0 ? cast(claim(s)) : held; held = -1;
    }
}
template <int D> __global__ void peer_zero(u32* p, int n, u32* err) { for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) { reinterpret_cast<uint4*>(p)[i * 4] = make_uint4(0, 0, 0, 0);
#ifdef PP_DBG
        p[i * 16 + 5] = 0;
#endif
    } if (blockIdx.x == 0 && threadIdx.x == 0) *err = 0; }
// a window of `layers` layers; ctl holds layers * 8 + 8 words
inline void reset(Ctl* ctl, u32* err, int layers, hipStream_t s) { peer_zero<0><<<4, 256, 0, s>>>(reinterpret_cast<u32*>(ctl), layers * 8 + 8, err); }
inline void launch(const Run& r, int groups, hipStream_t s) { peer_kernel<<<groups, 256, 0, s>>>(r); }
}  // namespace strata::kernels::side::pp
