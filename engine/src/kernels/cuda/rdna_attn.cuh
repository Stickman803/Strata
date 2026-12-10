// the prompt's attention over the selected cells (int8 K and V) on RDNA2: a wave takes one query's 8 heads of one K/V head and walks its cells 64 at a time with an online softmax
#pragma once
typedef float f16v __attribute__((ext_vector_type(16))); typedef float f4v __attribute__((ext_vector_type(4))); typedef _Float16 ra_h2 __attribute__((ext_vector_type(2)));
#include "rdna_attn_asm.cuh"
RG_FI u32 ra_o(u32 v) { asm("" : "+v"(v)); return v; }
template <int N> RG_FI u32 ra_sh(u32 v) { return ra_o(__builtin_amdgcn_mov_dpp8(v, N * 0x249249)); }   // lane N of each 8
template <int N> RG_FI float ra_shf(float v) { return __uint_as_float(ra_sh<N>(__float_as_uint(v))); }
RG_FI float ra_fd2(u32 a, u32 b, float s) { return __builtin_amdgcn_fdot2(__builtin_bit_cast(ra_h2, a), __builtin_bit_cast(ra_h2, b), s, false); }
#define RA_ALL(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7)
// v[h] over the wave's lanes: lane l gets head l & 7
template <class O> RG_FI float ra_red(float (&v)[8], int lane, O op) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) { const bool o = lane & 1; const float a = v[i], b = v[i + 1], g = o ? a : b; v[i] = op(o ? b : a, RG_DX(g, 1)); }
#pragma unroll
    for (int i = 0; i < 8; i += 4) { const bool o = lane & 2; const float a = v[i], b = v[i + 2], g = o ? a : b; v[i] = op(o ? b : a, RG_DX(g, 2)); }
    const bool o = lane & 4; const float a = v[0], b = v[4], g = o ? a : b; float r = op(o ? b : a, RG_DX(g, 4)); r = op(r, RG_DX(r, 8)); return op(r, RG_X16(r));
}
// in place: a query head's 256 floats (1024 bytes) become per 64 dims 64 high and 64 low bytes; the scale at byte 512
__global__ void __launch_bounds__(256) ra_quant(float* q, int rows, float scale) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= rows) return; float* p = q + (size_t) r * 256 + lane * 8; const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4); const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}; float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
    m = fmaxf(m, RG_DX(m, 1)); m = fmaxf(m, RG_DX(m, 2)); m = fmaxf(m, RG_DX(m, 4)); m = fmaxf(m, RG_DX(m, 8)); m = fmaxf(m, RG_X16(m)); const float iv = m > 0.f ? 32600.f / m : 0.f; u32 hi[2] = {0, 0}, lo[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) { const int z = (int) __builtin_rintf(v[i] * iv); hi[i >> 2] |= ((u32) ((z + 128) >> 8) & 255u) << ((i & 3) * 8); lo[i >> 2] |= ((u32) z & 255u) << ((i & 3) * 8); }
    uint8_t* o = reinterpret_cast<uint8_t*>(q + (size_t) r * 256) + (lane >> 3) * 128 + (lane & 7) * 8; *reinterpret_cast<uint2*>(o) = make_uint2(hi[0], hi[1]); *reinterpret_cast<uint2*>(o + 64) = make_uint2(lo[0], lo[1]); if (lane == 0) q[(size_t) r * 256 + 128] = m * scale * (1.f / 32600.f);
}
struct RaArgs { const uint8_t* q; const int8_t *kq, *vq; const uint16_t *ks, *vs; const int32_t *table, *ids, *steps; float* out; int cap, n_q, kv; };   // kv: K/V heads
__global__ void __launch_bounds__(256) ra_attn(const RaArgs a) {
    __shared__ uint16_t lp[8][8][4][64];   // the weights, by wave, head, 64 dims and cell
    const int lane = threadIdx.x & 31, wave = rg_rfl(threadIdx.x >> 5), t = blockIdx.x * 8 + wave, g = blockIdx.y, l8 = lane & 7, g4 = lane >> 3; if (t >= a.n_q) return;
    const int n = rg_rfl(a.steps[t * 4 + 3]); const uint8_t* Q = a.q + ((size_t) t * a.kv + g) * 8192; const int32_t* ids = a.ids + (size_t) t * a.cap; asm volatile("s_dcache_inv" ::: "memory");
    float y[8][8], M = -3.4e38f, S = 0.f, bs = 0.f; const float qs = *reinterpret_cast<const float*>(Q + l8 * 1024 + 512); uint16_t(*P)[4][64] = lp[wave]; const u32 X = 0x80808080u; u32 B = 0x64006400u; asm("" : "+s"(B));
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int d = 0; d < 8; ++d) y[h][d] = 0.f;
#pragma nounroll
    for (int c0 = 0; c0 < n; c0 += 64) { int r[2]; f16v x;
        { s16i k[2][4]; f4v ks[2]; float vs[2][4];
#pragma unroll
        for (int s = 0; s < 2; ++s) { const int i = c0 + s * 32 + lane, c = ids[min(i, n - 1)], pg = a.table[c >> 2]; r[s] = i < n && pg >= 0 ? (pg * a.kv + g) * 4 + (c & 3) : -1; }
#pragma unroll
        for (int s = 0; s < 2; ++s) { const int z = max(r[s], 0); const uint4* kp = reinterpret_cast<const uint4*>(a.kq + (size_t) z * 256); const uint2 e = *reinterpret_cast<const uint2*>(a.ks + (size_t) z * 4), f = *reinterpret_cast<const uint2*>(a.vs + (size_t) z * 4);
            ks[s] = f4v{rg_hf(e.x & 0xffffu), rg_hf(e.x >> 16), rg_hf(e.y & 0xffffu), rg_hf(e.y >> 16)}; vs[s][0] = rg_hf(f.x & 0xffffu); vs[s][1] = rg_hf(f.x >> 16); vs[s][2] = rg_hf(f.y & 0xffffu); vs[s][3] = rg_hf(f.y >> 16);
#pragma unroll
            for (int j = 0; j < 16; ++j) { const uint4 v = kp[j]; k[s][j >> 2][(j & 3) * 4] = v.x; k[s][j >> 2][(j & 3) * 4 + 1] = v.y; k[s][j >> 2][(j & 3) * 4 + 2] = v.z; k[s][j >> 2][(j & 3) * 4 + 3] = v.w; } }
        ra_score(Q, k, ks, x); float w[8];
#define RA_F(h) { const float z = ra_shf<h>(qs); x[h * 2] = r[0] < 0 ? -INFINITY : x[h * 2] * z; x[h * 2 + 1] = r[1] < 0 ? -INFINITY : x[h * 2 + 1] * z; w[h] = fmaxf(x[h * 2], x[h * 2 + 1]); }
        RA_ALL(RA_F)
#undef RA_F
        const float nm = fmaxf(M, ra_red(w, lane, [](float p, float q) __device__ { return fmaxf(p, q); })), f = __ocml_native_exp_f32(M - nm); M = nm;
#define RA_F(h) { const float z = ra_shf<h>(nm); x[h * 2] = __ocml_native_exp_f32(x[h * 2] - z); x[h * 2 + 1] = __ocml_native_exp_f32(x[h * 2 + 1] - z); w[h] = x[h * 2] + x[h * 2 + 1]; }
        RA_ALL(RA_F)
#undef RA_F
        S = S * f + ra_red(w, lane, [](float p, float q) __device__ { return p + q; });
        if (__builtin_amdgcn_ballot_w32(f != 1.f)) { bs *= f;
#define RA_F(h) { const float z = ra_shf<h>(f); for (int d = 0; d < 8; ++d) y[h][d] *= z; }
            RA_ALL(RA_F)
#undef RA_F
        }
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) P[h][j][s * 32 + lane] = __builtin_bit_cast(uint16_t, (_Float16) (x[h * 2 + s] * 32768.f * vs[s][j])); }
#pragma unroll
        for (int s = 0; s < 2; ++s) { uint2 v[32]; uint4 pk[4]; const int8_t* vb = a.vq + lane * 8;
#pragma unroll
            for (int c = 0; c < 32; ++c) { const int z = __builtin_amdgcn_readlane(r[s], c); v[c] = *reinterpret_cast<const uint2*>(a.vq + (size_t) (z < 0 ? 0 : z) * 256 + lane * 8); } (void) vb;
#pragma unroll
            for (int j = 0; j < 4; ++j) pk[j] = reinterpret_cast<const uint4*>(&P[l8][g4][s * 32])[j];
#pragma unroll
            for (int i = 0; i < 16; ++i) { const u32 a0 = v[i * 2].x ^ X, a1 = v[i * 2].y ^ X, b0 = v[i * 2 + 1].x ^ X, b1 = v[i * 2 + 1].y ^ X, p = (&pk[i >> 2].x)[i & 3]; u32 ph[8];
#define RA_F(h) ph[h] = ra_sh<h>(p);
                RA_ALL(RA_F)
#undef RA_F
#pragma unroll
                for (u32 d = 0; d < 4; ++d) { const u32 sel = 0x0c040c00u + d * 0x10001u, z0 = rg_perm(b0, a0, sel) | B, z1 = rg_perm(b1, a1, sel) | B;
#pragma unroll
                    for (int h = 0; h < 8; ++h) { y[h][d] = ra_fd2(ph[h], z0, y[h][d]); y[h][4 + d] = ra_fd2(ph[h], z1, y[h][4 + d]); } }
                bs = ra_fd2(p, 0x64806480u, bs); } }
    }
    const float iv = S > 0.f ? 1.f / (S * 32768.f) : 0.f; float* o = a.out + ((size_t) t * a.kv + g) * 2048 + lane * 8;
#define RA_F(h) { const float z = ra_shf<h>(iv), q = ra_shf<h>(bs); *reinterpret_cast<float4*>(o + h * 256) = make_float4((y[h][0] - q) * z, (y[h][1] - q) * z, (y[h][2] - q) * z, (y[h][3] - q) * z); *reinterpret_cast<float4*>(o + h * 256 + 4) = make_float4((y[h][4] - q) * z, (y[h][5] - q) * z, (y[h][6] - q) * z, (y[h][7] - q) * z); }
    RA_ALL(RA_F)
#undef RA_F
}
