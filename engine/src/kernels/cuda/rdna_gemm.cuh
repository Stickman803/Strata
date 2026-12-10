// int8 matrix products for prompts on RDNA2 (no matrix cores): 64 weight rows sit in vector registers as int8 (a lane a row, 256 columns a wave), the tokens' int8 activations are broadcast
// through scalar registers into v_dot4c.  19 T products a second on an RX 6700 XT (26.4 is the chip's peak); rocBLAS' FP16 products reach 9, the int8 expert kernels 5.6.
#pragma once
#include <cstdint>
typedef uint32_t u32; typedef int s16i __attribute__((ext_vector_type(16))); typedef int s8i __attribute__((ext_vector_type(8))); typedef unsigned short us2 __attribute__((ext_vector_type(2)));
#define RG_FI __device__ __forceinline__
#define RG_CST __attribute__((address_space(4)))
RG_FI u32 rg_la(float* p) { return (u32) (uintptr_t) (__attribute__((address_space(3))) float*) p; }
RG_FI int rg_rfl(int v) { return __builtin_amdgcn_readfirstlane(v); }
RG_FI u32 rg_perm(u32 hi, u32 lo, u32 sel) { return __builtin_amdgcn_perm(hi, lo, sel); }
RG_FI u32 rg_pkmad(u32 a, u32 b, u32 c) { return __builtin_bit_cast(u32, (us2) (__builtin_bit_cast(us2, a) * __builtin_bit_cast(us2, b) + __builtin_bit_cast(us2, c))); }
RG_FI float rg_hf(u32 h) { return (float) __builtin_bit_cast(_Float16, (unsigned short) h); }
#include "rdna_gemm_asm.cuh"
// four unsigned codes u become int8 round(u * a / 256 + b): a and b as pairs of 16 bits
RG_FI int rg_affine(u32 u, u32 a, u32 b) { const u32 e = rg_pkmad(u & 0x00ff00ffu, a, b), o = rg_pkmad((u >> 8) & 0x00ff00ffu, a, b); return (int) (rg_perm(o, e, 0x07030501u) ^ 0x80808080u); }
RG_FI u32 rg_pair(int v) { return ((u32) v & 0xffffu) * 0x10001u; }
// a lane's row, 256 columns: the GGUF block at p as int8 with one scale
template <int TY> RG_FI void rg_dec(const uint8_t* p, const float* s, s16i (&w)[4], float& z);
template <> RG_FI void rg_dec<8>(const uint8_t* p, const float*, s16i (&w)[4], float& z) {   // Q8_0: 8 blocks of 34 bytes
    const uint4* q = reinterpret_cast<const uint4*>(p); u32 r[68];
#pragma unroll
    for (int i = 0; i < 17; ++i) { const uint4 v = q[i]; r[i * 4] = v.x; r[i * 4 + 1] = v.y; r[i * 4 + 2] = v.z; r[i * 4 + 3] = v.w; }
    float d[8], D = 0.f;
#pragma unroll
    for (int b = 0; b < 8; ++b) { d[b] = fabsf(rg_hf(b & 1 ? r[(b >> 1) * 17 + 8] >> 16 : r[(b >> 1) * 17] & 0xffffu)); D = fmaxf(D, d[b]); }
    const float iv = D > 0.f ? 256.f / D : 0.f; z = D;
#pragma unroll
    for (int b = 0; b < 8; ++b) { const int a = (int) (d[b] * iv + .5f); const u32 A = rg_pair(a), B = rg_pair(128 * (256 - a) + 128); const int o = (b >> 1) * 17;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const u32 c = b & 1 ? r[o + 9 + i] : __builtin_amdgcn_alignbyte(r[o + i + 1], r[o + i], 2); w[b >> 1][(b & 1) * 8 + i] = rg_affine(c ^ 0x80808080u, A, B); } }
}
template <int TY> RG_FI void rg_deck(const uint8_t* p, s16i (&w)[4], float& z) {   // Q4_K (12), Q5_K (13)
    constexpr int NR = TY == 13 ? 11 : 9, QS = TY == 13 ? 12 : 4; constexpr float QM = TY == 13 ? 31.f : 15.f; const uint4* q = reinterpret_cast<const uint4*>(p); u32 r[NR * 4];
#pragma unroll
    for (int i = 0; i < NR; ++i) { const uint4 v = q[i]; r[i * 4] = v.x; r[i * 4 + 1] = v.y; r[i * 4 + 2] = v.z; r[i * 4 + 3] = v.w; }
    const float d = rg_hf(r[0] & 0xffffu), dm = rg_hf(r[0] >> 16); const u32 l0 = r[1] & 0x3f3f3f3fu, l1 = (r[3] & 0x0f0f0f0fu) | (((r[1] >> 6) & 0x03030303u) << 4), m0 = r[2] & 0x3f3f3f3fu, m1 = ((r[3] >> 4) & 0x0f0f0f0fu) | (((r[2] >> 6) & 0x03030303u) << 4);
    float a[8], b[8], M = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { a[j] = d * (float) (((j < 4 ? l0 : l1) >> ((j & 3) * 8)) & 255u); b[j] = dm * (float) (((j < 4 ? m0 : m1) >> ((j & 3) * 8)) & 255u); M = fmaxf(M, fmaxf(fabsf(b[j]), fabsf(QM * a[j] - b[j]))); }
    const float iv = M > 0.f ? 127.f * 256.f / M : 0.f; z = M * (1.f / 127.f);
#pragma unroll
    for (int j = 0; j < 8; ++j) { const u32 A = rg_pair((int) floorf(a[j] * iv + .5f)), B = rg_pair(128 * 256 + 128 - (int) floorf(b[j] * iv + .5f)); const int k = j >> 1;
#pragma unroll
        for (int i = 0; i < 8; ++i) { u32 u = (r[QS + k * 8 + i] >> ((j & 1) * 4)) & 0x0f0f0f0fu; if (TY == 13) u |= ((r[4 + i] >> j) & 0x01010101u) << 4; w[k][(j & 1) * 8 + i] = rg_affine(u, A, B); } }
}
template <> RG_FI void rg_dec<12>(const uint8_t* p, const float*, s16i (&w)[4], float& z) { rg_deck<12>(p, w, z); }
template <> RG_FI void rg_dec<13>(const uint8_t* p, const float*, s16i (&w)[4], float& z) { rg_deck<13>(p, w, z); }
template <> RG_FI void rg_dec<23>(const uint8_t* p, const float*, s16i (&w)[4], float& z) {   // IQ4_XS: the 16 values scaled first, then looked up
    const uint4* q = reinterpret_cast<const uint4*>(p); u32 r[36];
#pragma unroll
    for (int i = 0; i < 8; ++i) { const uint4 v = q[i]; r[i * 4] = v.x; r[i * 4 + 1] = v.y; r[i * 4 + 2] = v.z; r[i * 4 + 3] = v.w; }
    { const uint2 v = *reinterpret_cast<const uint2*>(p + 128); r[32] = v.x; r[33] = v.y; }
    int ls[8], m = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) { ls[j] = (int) (((r[1] >> (j * 4)) & 15u) | (((r[0] >> (16 + 2 * j)) & 3u) << 4)) - 32; const int n = ls[j] < 0 ? -ls[j] : ls[j]; m = m > n ? m : n; }
    z = rg_hf(r[0] & 0xffffu) * (float) m; const float iv = m > 0 ? 256.f / (float) m : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { const int a = (int) floorf((float) ls[j] * iv + .5f); const u32 A = rg_pair(a), B = rg_pair(128 * (256 - a) + 128); u32 t[4];
        static constexpr unsigned char U[16] = {1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241};
#pragma unroll
        for (int i = 0; i < 4; ++i) { const u32 e = rg_pkmad(U[i * 4] | (u32) U[i * 4 + 2] << 16, A, B), o = rg_pkmad(U[i * 4 + 1] | (u32) U[i * 4 + 3] << 16, A, B); t[i] = rg_perm(o, e, 0x07030501u) ^ 0x80808080u; }
        auto lut = [&](u32 n) { const u32 s = n & 0x07070707u, lo = rg_perm(t[1], t[0], s), hi = rg_perm(t[3], t[2], s), k = rg_perm(0u, 0xff00u, (n >> 3) & 0x01010101u); return (lo & ~k) | (hi & k); };
#pragma unroll
        for (int i = 0; i < 4; ++i) { const u32 c = r[2 + j * 4 + i]; const int o = (j & 1) * 8 + i; w[j >> 1][o] = (int) lut(c & 0x0f0f0f0fu); w[j >> 1][o + 4] = (int) lut((c >> 4) & 0x0f0f0f0fu); } }   // the low nibbles are columns 0-15 of the 32, the high ones 16-31
}
template <> RG_FI void rg_dec<100>(const uint8_t* p, const float* s, s16i (&w)[4], float& z) {   // int8 codes with a scale every 32 columns (STRATA_HC_REQ8)
    const uint4* q = reinterpret_cast<const uint4*>(p); const float4 s0 = *reinterpret_cast<const float4*>(s), s1 = *reinterpret_cast<const float4*>(s + 4); const float d[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w}; u32 r[64]; float D = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) { const uint4 v = q[i]; r[i * 4] = v.x; r[i * 4 + 1] = v.y; r[i * 4 + 2] = v.z; r[i * 4 + 3] = v.w; }
#pragma unroll
    for (int b = 0; b < 8; ++b) D = fmaxf(D, d[b]);
    const float iv = D > 0.f ? 256.f / D : 0.f; z = D;
#pragma unroll
    for (int b = 0; b < 8; ++b) { const int a = (int) (d[b] * iv + .5f); const u32 A = rg_pair(a), B = rg_pair(128 * (256 - a) + 128);
#pragma unroll
        for (int i = 0; i < 8; ++i) w[b >> 1][(b & 1) * 8 + i] = rg_affine(r[b * 8 + i] ^ 0x80808080u, A, B); }
}
RG_FI float rg_dpp(float v, int) { return v; }
#define RG_DX(v, m) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + (m), 0xf, 0xf, false))
#define RG_X16(v) __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false))
// ---- activations as int8: rows of n codes, then a scale every SB columns, n * 9 / 8 bytes a row.  A wave takes 256 columns
template <class XT, int SB> __global__ void __launch_bounds__(256) rg_quant(const XT* __restrict__ x, long long ldx, int n, int T, uint8_t* __restrict__ out, int stride) {
    const int lane = threadIdx.x & 31, per = n >> 8, u = blockIdx.x * 8 + (threadIdx.x >> 5), t = u / per, cb = u - t * per; if (t >= T) return;
    const XT* p = x + t * ldx + cb * 256 + lane * 8; float v[8], m = 0.f;
    if constexpr (sizeof(XT) == 2) { const uint4 h = *reinterpret_cast<const uint4*>(p); const u32 a[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = rg_hf(i & 1 ? a[i >> 1] >> 16 : a[i >> 1] & 0xffffu); }
    else { const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4); v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w; }
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
    m = fmaxf(m, RG_DX(m, 1)); m = fmaxf(m, RG_DX(m, 2)); if (SB == 64) m = fmaxf(m, RG_DX(m, 4));
    const float iv = m > 0.f ? 127.f / m : 0.f; u32 q[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i >> 2] |= ((u32) (int) __builtin_rintf(v[i] * iv) & 255u) << ((i & 3) * 8);
    uint8_t* row = out + (size_t) t * stride; *reinterpret_cast<uint2*>(row + cb * 256 + lane * 8) = make_uint2(q[0], q[1]);
    if ((lane & (SB / 8 - 1)) == 0) reinterpret_cast<float*>(row + n)[cb * (256 / SB) + lane / (SB / 8)] = m * (1.f / 127.f);
}
// ---- dense: y[t][r] = sum over c of w[r][c] x[t][c].  A group: 8 waves = 8 / NB row sets of 64 rows by NB column blocks of 256; block y: a run of TT tokens; block z: the next 2048 columns into the next part of Y
template <int TY, int NB> __global__ void __launch_bounds__(256) rg_dense(const uint8_t* __restrict__ W, const float* __restrict__ ws, long long wrow, int wblk, const uint8_t* __restrict__ X, int stride, int n, int cbf, float* __restrict__ Y, long long ldy, long long part, int T, int TT, int rows, int add) {
    __shared__ float lds[2][8][8][64];
    const int lane = threadIdx.x & 31, wave = rg_rfl(threadIdx.x >> 5), set = blockIdx.x * (8 / NB) + wave / NB, cb = wave % NB, cb0 = cbf + blockIdx.z * 8, r0 = set * 64 + lane, t0 = blockIdx.y * TT, t1 = min(T, t0 + TT); s16i w[2][4]; float z[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) { const int r = min(r0 + s * 32, rows - 1); rg_dec<TY>(W + r * wrow + (size_t) (cb0 + cb) * wblk, ws ? ws + (size_t) r * (n >> 5) + (cb0 + cb) * 8 : nullptr, w[s], z[s]); }
    asm volatile("s_dcache_inv" ::: "memory"); const uint8_t *xb = X + (cb0 + cb) * 256, *xs = X + n + (cb0 + cb) * 16; Y += blockIdx.z * part;
#pragma nounroll
    for (int t = t0, b = 0; t < t1; t += 8, b ^= 1) { const int k = min(8, t1 - t); s8i ix;
#pragma unroll
        for (int i = 0; i < 8; ++i) ix[i] = t + (i < k ? i : 0);
        rg_tok16(ix, xb, xs, k, stride, rg_la(&lds[b][0][wave][lane]), z[0], z[1], w); __syncthreads(); const float(*L)[8][64] = lds[b];
#pragma unroll
        for (int j = 0; j < 8 / NB; ++j) { const int tk = cb * (8 / NB) + j; if (tk >= k) continue; float* y = Y + (size_t) (t + tk) * ldy + r0;
#pragma unroll
            for (int s = 0; s < 2; ++s) { float a = 0.f;
#pragma unroll
                for (int c = 0; c < NB; ++c) a += L[tk][(wave / NB) * NB + c][s * 32 + lane];
                if (r0 + s * 32 < rows) y[s * 32] = add ? y[s * 32] + a : a; } } }
}
// ---- the hyper-connection's normed streams as int8 (a scale every 64), and their products with the 4 inject rows (BF16), 256 columns at a time: J[t][column block][4]
__global__ void __launch_bounds__(256) rg_hc_quant(const uint16_t* __restrict__ x, long long ldx, int n, int T, uint8_t* __restrict__ out, int stride, const uint16_t* __restrict__ wi, float* __restrict__ J) {
    const int lane = threadIdx.x & 31, per = n >> 8, u = blockIdx.x * 8 + (threadIdx.x >> 5), t = u / per, cb = u - t * per; if (t >= T) return; const int c0 = cb * 256 + lane * 8; uint4 w[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) w[r] = *reinterpret_cast<const uint4*>(wi + (size_t) r * n + c0);
    const uint4 h = *reinterpret_cast<const uint4*>(x + t * ldx + c0); const u32 a[4] = {h.x, h.y, h.z, h.w}; float v[8], m = 0.f, s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = rg_hf(i & 1 ? a[i >> 1] >> 16 : a[i >> 1] & 0xffffu); m = fmaxf(m, fabsf(v[i])); }
#pragma unroll
    for (int r = 0; r < 4; ++r) { const u32 b[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
#pragma unroll
        for (int i = 0; i < 8; ++i) s[r] = fmaf(__uint_as_float(i & 1 ? b[i >> 1] & 0xffff0000u : b[i >> 1] << 16), v[i], s[r]);
        s[r] += RG_DX(s[r], 1); s[r] += RG_DX(s[r], 2); s[r] += RG_DX(s[r], 4); s[r] += RG_DX(s[r], 8); s[r] += RG_X16(s[r]); }
    if (lane == 0) *reinterpret_cast<float4*>(J + (size_t) u * 4) = make_float4(s[0], s[1], s[2], s[3]);
    m = fmaxf(m, RG_DX(m, 1)); m = fmaxf(m, RG_DX(m, 2)); m = fmaxf(m, RG_DX(m, 4)); const float iv = m > 0.f ? 127.f / m : 0.f; u32 q[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i >> 2] |= ((u32) (int) __builtin_rintf(v[i] * iv) & 255u) << ((i & 3) * 8);
    uint8_t* row = out + (size_t) t * stride; *reinterpret_cast<uint2*>(row + c0) = make_uint2(q[0], q[1]); if ((lane & 7) == 0) reinterpret_cast<float*>(row + n)[cb * 4 + (lane >> 3)] = m * (1.f / 127.f);
}
// ---- the low-rank row: the four parts of the down product, the mean's SiLU, int8 with a scale every 64; the inject sums.  A wave a token (256 values, 32 column blocks)
__global__ void __launch_bounds__(256) rg_hc_mid(const float* __restrict__ P, long long part, int parts, int T, uint8_t* __restrict__ out, int stride, const float* __restrict__ J, float* __restrict__ inj) {
    const int lane = threadIdx.x & 31, t = blockIdx.x * 8 + (threadIdx.x >> 5); if (t >= T) return; float v[8], m = 0.f; const float4 j = *reinterpret_cast<const float4*>(J + ((size_t) t * 32 + lane) * 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.f;
#pragma nounroll
    for (int p = 0; p < parts; ++p) { const float4* q = reinterpret_cast<const float4*>(P + p * part + (size_t) t * 256 + lane * 8); const float4 a = q[0], b = q[1]; v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w; v[4] += b.x; v[5] += b.y; v[6] += b.z; v[7] += b.w; }
    float s[4] = {j.x, j.y, j.z, j.w};
#pragma unroll
    for (int r = 0; r < 4; ++r) { s[r] += RG_DX(s[r], 1); s[r] += RG_DX(s[r], 2); s[r] += RG_DX(s[r], 4); s[r] += RG_DX(s[r], 8); s[r] += RG_X16(s[r]); }
    if (lane == 0) *reinterpret_cast<float4*>(inj + (size_t) t * 4) = make_float4(s[0], s[1], s[2], s[3]);
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] *= .25f; v[i] = v[i] / (1.f + __expf(-v[i])); m = fmaxf(m, fabsf(v[i])); }
    m = fmaxf(m, RG_DX(m, 1)); m = fmaxf(m, RG_DX(m, 2)); m = fmaxf(m, RG_DX(m, 4)); const float iv = m > 0.f ? 127.f / m : 0.f; u32 q[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i >> 2] |= ((u32) (int) __builtin_rintf(v[i] * iv) & 255u) << ((i & 3) * 8);
    uint8_t* row = out + (size_t) t * stride; *reinterpret_cast<uint2*>(row + lane * 8) = make_uint2(q[0], q[1]); if ((lane & 7) == 0) reinterpret_cast<float*>(row + 256)[lane >> 3] = m * (1.f / 127.f);
}
// ---- routed experts.  An expert's entries are cut into runs of SL; which run this block is
RG_FI bool rg_run(const int32_t* gs, const int32_t* ng, int sl, int SL, int& e, int& r0, int& r1) {
    const int n = rg_rfl(*ng); int lo = rg_rfl(gs[0]);
#pragma nounroll
    for (e = 0; e < n; ++e) { const int hi = rg_rfl(gs[e + 1]), c = (hi - lo + SL - 1) / SL; if (sl < c) { r0 = lo + sl * SL; r1 = min(hi, r0 + SL); return true; } sl -= c; lo = hi; }
    return false;
}
// gate and up of 32 hidden units, SwiGLU, int8 with a scale every 32: H rows of 576 bytes (512 codes, 16 scales).  Block x: 16 sets of units by the runs
template <int TY> __global__ void __launch_bounds__(256) rg_gu(const unsigned long long* __restrict__ gp, const int32_t* __restrict__ gs, const int32_t* __restrict__ ng, long long up, int wrow, int wblk, const uint8_t* __restrict__ X, const int32_t* __restrict__ tok, uint8_t* __restrict__ H, int SL) {
    __shared__ float lds[2][8][8][64];
    const int lane = threadIdx.x & 31, wave = rg_rfl(threadIdx.x >> 5), hs = blockIdx.x & 15; int e, r0, r1; if (!rg_run(gs, ng, blockIdx.x >> 4, SL, e, r0, r1)) return;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(gp[e]) + (size_t) (hs * 32 + lane) * wrow + wave * wblk; s16i w[2][4]; float z[2]; int nx = tok[r0 + min(lane & 7, r1 - r0 - 1)];
    rg_dec<TY>(W, nullptr, w[0], z[0]); rg_dec<TY>(W + up, nullptr, w[1], z[1]); asm volatile("s_dcache_inv" ::: "memory");
#pragma nounroll
    for (int r = r0, b = 0; r < r1; r += 8, b ^= 1) { const int k = min(8, r1 - r); s8i ix;
#pragma unroll
        for (int i = 0; i < 8; ++i) ix[i] = __builtin_amdgcn_readlane(nx, i);
        if (r + 8 < r1) nx = tok[min(r + 8 + (lane & 7), r1 - 1)];
        rg_tok16(ix, X + wave * 256, X + 2048 + wave * 16, k, 2304, rg_la(&lds[b][0][wave][lane]), z[0], z[1], w); __syncthreads();
        if (wave < k) { const float(*L)[64] = lds[b][wave]; float g = 0.f, u = 0.f;
#pragma unroll
            for (int c = 0; c < 8; ++c) { g += L[c][lane]; u += L[c][32 + lane]; }
            const float h = g * u / (1.f + __expf(-g)); float m = fabsf(h); m = fmaxf(m, RG_DX(m, 1)); m = fmaxf(m, RG_DX(m, 2)); m = fmaxf(m, RG_DX(m, 4)); m = fmaxf(m, RG_DX(m, 8)); m = fmaxf(m, RG_X16(m));
            uint8_t* row = H + (size_t) (r + wave) * 576; row[hs * 32 + lane] = (uint8_t) (int) __builtin_rintf(m > 0.f ? h * (127.f / m) : 0.f); if (lane == 0) reinterpret_cast<float*>(row + 512)[hs] = m * (1.f / 127.f); } }
}
// down: 256 output rows a group (4 sets of 64 by 2 column blocks).  Block x: 8 parts of the rows by the runs
template <int TY> __global__ void __launch_bounds__(256) rg_dn(const unsigned long long* __restrict__ gp, const int32_t* __restrict__ gs, const int32_t* __restrict__ ng, long long down, int wrow, int wblk, const uint8_t* __restrict__ H, float* __restrict__ D, int SL) {
    __shared__ float lds[2][8][8][64];
    const int lane = threadIdx.x & 31, wave = rg_rfl(threadIdx.x >> 5), cb = wave & 1, row = ((blockIdx.x & 7) * 4 + (wave >> 1)) * 64 + lane; int e, r0, r1; if (!rg_run(gs, ng, blockIdx.x >> 3, SL, e, r0, r1)) return;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(gp[e]) + down + (size_t) row * wrow + cb * wblk; s16i w[2][4]; float z[2]; rg_dec<TY>(W, nullptr, w[0], z[0]); rg_dec<TY>(W + (size_t) 32 * wrow, nullptr, w[1], z[1]); asm volatile("s_dcache_inv" ::: "memory");
#pragma nounroll
    for (int r = r0, b = 0; r < r1; r += 8, b ^= 1) { const int k = min(8, r1 - r); s8i ix;
#pragma unroll
        for (int i = 0; i < 8; ++i) ix[i] = r + (i < k ? i : 0);
        rg_tok8(ix, H + cb * 256, H + 512 + cb * 32, k, 576, rg_la(&lds[b][0][wave][lane]), z[0], z[1], w); __syncthreads(); const float(*L)[8][64] = lds[b];
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int tk = cb * 4 + j; if (tk >= k) continue; float* y = D + (size_t) (r + tk) * 2048 + row; y[0] = L[tk][wave & 6][lane] + L[tk][wave | 1][lane]; y[32] = L[tk][wave & 6][32 + lane] + L[tk][wave | 1][32 + lane]; } }
}
