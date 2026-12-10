// Sideways multi-column GEMV for RDNA2: activations live in registers, each lane takes 32 weights through 16-byte loads,
// a wave covers 1024 input columns (4 superblocks) and marches down R rows.  GGUF layout, no repack.
// STRATA_SIDE=1 (gfx103x).  Included by rdna_mmvq.cu.
#pragma once
namespace strata::kernels::side {
typedef uint32_t u32;
struct Q81 { _Float16 d, s; int8_t qs[32]; };
static_assert(sizeof(Q81) == 36);
#define STRATA_SIDE_DPP(val, c) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, val), c, 0xf, 0xf, false))
__device__ __forceinline__ float wsum32(float v) {
    v += STRATA_SIDE_DPP(v, 0x161); v += STRATA_SIDE_DPP(v, 0x162); v += STRATA_SIDE_DPP(v, 0x164); v += STRATA_SIDE_DPP(v, 0x168);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false));
    return v;
}
__device__ __forceinline__ int dot4(int w, int a, int acc) { return __builtin_amdgcn_sdot4(w, a, acc, false); }
struct V4 { u32 v[4]; };
#ifndef NT_LOADS
#define NT_LOADS 0
#endif
__device__ __forceinline__ uint4 ld16(const uint8_t* p) {
#if NT_LOADS
    return __builtin_nontemporal_load(reinterpret_cast<const uint4*>(p));
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}
template <int FMT> struct Fm;
template <> struct Fm<14> { static constexpr int B = 210; };
template <> struct Fm<13> { static constexpr int B = 176; };
template <> struct Fm<12> { static constexpr int B = 144; };
template <> struct Fm<23> { static constexpr int B = 136; };
template <> struct Fm<8>  { static constexpr int B = 272; };

__device__ __forceinline__ u32 iq4_lut(u32 idx) {
    const u32 t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const u32 sel = idx & 0x07070707u;
    const u32 lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const u32 m = (idx >> 3) & 0x01010101u; const u32 msk = (m << 8) - m;
    return (lo & ~msk) | (hi & msk);
}
struct Raw { uint4 a, b; uint4 h; };          // up to 48 bytes a lane and row
struct Dec { int wa[4], wb[4]; float fa, fb, ga; };

template <int FMT> __device__ __forceinline__ Raw fetch(const uint8_t* b, int sub) {
    Raw r;
    if constexpr (FMT == 14) {
        const int h = sub >> 2, i = (sub >> 1) & 1, l = sub & 1;
        r.a = ld16(b + 64 * h + 32 * i + 16 * l);
        r.b = ld16(b + 128 + 32 * h + 16 * l);
        const uint2 s = *reinterpret_cast<const uint2*>(b + 192 + 8 * h);
        r.h.x = s.x; r.h.y = s.y;
        r.h.z = *reinterpret_cast<const uint16_t*>(b + 208);
    } else if constexpr (FMT == 13) {
        const int g = sub >> 1, l = sub & 1;
        r.a = ld16(b + 48 + 32 * g + 16 * l);
        r.b = ld16(b + 16 + 16 * l);
        r.h = ld16(b);
    } else if constexpr (FMT == 12) {
        const int g = sub >> 1, l = sub & 1;
        r.a = ld16(b + 16 + 32 * g + 16 * l);
        r.h = ld16(b);
    } else if constexpr (FMT == 23) {
        r.a = ld16(b + 8 + 16 * sub);
        const uint2 s = *reinterpret_cast<const uint2*>(b);
        r.h.x = s.x; r.h.y = s.y;
    } else {
        const uint8_t* q = b + 34 * sub;
        r.a = ld16(q + 2); r.b = ld16(q + 18);
        r.h.x = *reinterpret_cast<const uint16_t*>(q);
    }
    return r;
}
__device__ __forceinline__ float hf(u32 x) { return (float) __builtin_bit_cast(_Float16, (uint16_t) x); }

template <int FMT> __device__ __forceinline__ Dec decode(const Raw& r, int sub) {
    Dec o;
    const u32 a[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    if constexpr (FMT == 14) {
        const int i = (sub >> 1) & 1, l = sub & 1;
        const u32 q[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
        const u32 LUT = 0x1000F0E0u;
        for (int k = 0; k < 4; ++k) {
            o.wa[k] = (int) ((a[k] & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, LUT, (q[k] >> (2 * i)) & 0x03030303u));
            o.wb[k] = (int) (((a[k] >> 4) & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, LUT, (q[k] >> (2 * i + 4)) & 0x03030303u));
        }
        const int sh = 8 * (2 * i + l);
        const float d = hf(r.h.z);
        o.fa = d * (float) (int) (int8_t) (r.h.x >> sh);
        o.fb = d * (float) (int) (int8_t) (r.h.y >> sh);
        o.ga = 0.f;
    } else if constexpr (FMT == 13 || FMT == 12) {
        const int g = sub >> 1;
        for (int k = 0; k < 4; ++k) {
            u32 va = a[k] & 0x0f0f0f0fu, vb = (a[k] >> 4) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                const u32 q[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
                const u32 t = q[k] >> (2 * g);
                va |= (t & 0x01010101u) << 4;
                vb |= (t & 0x02020202u) << 3;
            }
            o.wa[k] = (int) va; o.wb[k] = (int) vb;
        }
        const u32 s0 = r.h.y, s1 = r.h.z, s2 = r.h.w;
        const u32 sc = g < 2 ? (s0 & 0x3f3f3f3fu) : ((s2 & 0x0f0f0f0fu) | ((s0 >> 2) & 0x30303030u));
        const u32 mn = g < 2 ? (s1 & 0x3f3f3f3fu) : (((s2 >> 4) & 0x0f0f0f0fu) | ((s1 >> 2) & 0x30303030u));
        const int sh = 16 * (g & 1);
        const float d = hf(r.h.x), dm = hf(r.h.x >> 16);
        o.fa = d * (float) ((sc >> sh) & 0xffu);
        o.fb = d * (float) ((sc >> (sh + 8)) & 0xffu);
        o.ga = dm * (float) ((mn >> (sh + 8 * (sub & 1))) & 0xffu);   // this lane carries the min term of block 2g + l, whole
    } else if constexpr (FMT == 23) {
        for (int k = 0; k < 4; ++k) { o.wa[k] = (int) iq4_lut(a[k] & 0x0f0f0f0fu); o.wb[k] = (int) iq4_lut((a[k] >> 4) & 0x0f0f0f0fu); }
        const int ls = ((r.h.y >> (4 * sub)) & 0xf) | (((r.h.x >> (16 + 2 * sub)) & 3) << 4);
        o.fa = o.fb = hf(r.h.x) * (float) (ls - 32); o.ga = 0.f;
    } else {
        const u32 q[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
        for (int k = 0; k < 4; ++k) { o.wa[k] = (int) a[k]; o.wb[k] = (int) q[k]; }
        o.fa = o.fb = hf(r.h.x); o.ga = 0.f;
    }
    return o;
}
// which 16 activations belong to the lane's two groups: (32-block within the superblock, half)
template <int FMT> __device__ __forceinline__ void where(int sub, int& ba, int& la, int& bb, int& lb) {
    if constexpr (FMT == 14) { const int h = sub >> 2, i = (sub >> 1) & 1; ba = 4 * h + i; bb = ba + 2; la = lb = sub & 1; }
    else if constexpr (FMT == 13 || FMT == 12) { ba = 2 * (sub >> 1); bb = ba + 1; la = lb = sub & 1; }
    else { ba = bb = sub; la = 0; lb = 1; }
}
template <int FMT, int T, int R, int U = 4>
__global__ void __launch_bounds__(256) side_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
                                                   int n_in, int n_out) {
    constexpr bool KQ = FMT == 13 || FMT == 12;
    constexpr bool ONE = FMT == 23 || FMT == 8;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int S = n_in >> 10, G = 8 / S;              // slabs a row, row groups a workgroup
    const int slab = wave % S, grp = wave / S;
    const int row0 = (blockIdx.x * G + grp) * R;
    const int sub = lane & 7, sb = slab * 4 + (lane >> 3);
    const size_t rb = (size_t) (n_in >> 8) * Fm<FMT>::B;
    __shared__ float part[8][R][T];
    int ba, la, bb, lb; where<FMT>(sub, ba, la, bb, lb);
    uint4 xa[T], xb[T]; float da[T], db[T], ms[T];
#pragma unroll
    for (int c = 0; c < T; ++c) {
        const Q81* xc = x + (size_t) c * (n_in >> 5) + sb * 8;
        xa[c] = *reinterpret_cast<const uint4*>(xc[ba].qs + 16 * la);
        xb[c] = *reinterpret_cast<const uint4*>(xc[bb].qs + 16 * lb);
        da[c] = (float) xc[ba].d;
        db[c] = ONE ? da[c] : (float) xc[bb].d;
    }
    if constexpr (KQ) {
#pragma unroll
        for (int c = 0; c < T; ++c) {   // sum of block 2g + l (both halves), times its scale
            const Q81& q = (x + (size_t) c * (n_in >> 5) + sb * 8)[ba + (sub & 1)];
            const uint4 u = *reinterpret_cast<const uint4*>(q.qs), v = *reinterpret_cast<const uint4*>(q.qs + 16);
            const int one = 0x01010101;
            int s = dot4(one, u.x, 0); s = dot4(one, u.y, s); s = dot4(one, u.z, s); s = dot4(one, u.w, s);
            s = dot4(one, v.x, s); s = dot4(one, v.y, s); s = dot4(one, v.z, s); s = dot4(one, v.w, s);
            ms[c] = (float) s * (float) q.d;
        }
    }
    const uint8_t* p = w + (size_t) row0 * rb + (size_t) sb * Fm<FMT>::B;
    for (int r = 0; r < R; r += U) {
        Raw raw[U];
#pragma unroll
        for (int u = 0; u < U; ++u) raw[u] = fetch<FMT>(p + (size_t) u * rb, sub);
        p += (size_t) U * rb;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const Dec d = decode<FMT>(raw[u], sub);
            float v[T];
#pragma unroll
            for (int c = 0; c < T; ++c) {
                int sa = dot4(d.wa[0], xa[c].x, 0); sa = dot4(d.wa[1], xa[c].y, sa); sa = dot4(d.wa[2], xa[c].z, sa); sa = dot4(d.wa[3], xa[c].w, sa);
                int s2 = dot4(d.wb[0], xb[c].x, ONE ? sa : 0); s2 = dot4(d.wb[1], xb[c].y, s2); s2 = dot4(d.wb[2], xb[c].z, s2); s2 = dot4(d.wb[3], xb[c].w, s2);
                float t;
                if constexpr (ONE) t = (float) s2 * (d.fa * da[c]);
                else t = fmaf((float) s2, d.fb * db[c], (float) sa * (d.fa * da[c]));
                if constexpr (KQ) t = fmaf(-d.ga, ms[c], t);
                v[c] = wsum32(t);
            }
            if (lane == 0) {
#pragma unroll
                for (int c = 0; c < T; ++c) part[wave][r + u][c] = v[c];
            }
        }
    }
    __syncthreads();
    // G groups x R rows x T columns
    for (int i = threadIdx.x; i < G * R * T; i += 256) {
        const int c = i % T, rr = i / T, g = rr / R, r = rr % R;
        float s = 0.f;
        for (int k = 0; k < S; ++k) s += part[g * S + k][r][c];
        const int row = (blockIdx.x * G + g) * R + r;
        if (row < n_out) y[(size_t) c * n_out + row] = s;
    }
}

// n_in = 512: 16 lanes cover a row, so a wave takes two rows at once (its halves); one workgroup = 8 waves x R steps x 2 rows
__device__ __forceinline__ float wsum16(float v) {
    v += STRATA_SIDE_DPP(v, 0x161); v += STRATA_SIDE_DPP(v, 0x162); v += STRATA_SIDE_DPP(v, 0x164); v += STRATA_SIDE_DPP(v, 0x168);
    return v;
}
template <int FMT, int T, int R>
__global__ void __launch_bounds__(256) side512_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_out) {
    constexpr bool KQ = FMT == 13 || FMT == 12;
    constexpr bool ONE = FMT == 23 || FMT == 8;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int sub = lane & 7, sb = (lane >> 3) & 1, hi = lane >> 4;
    const int row0 = (blockIdx.x * 8 + wave) * 2 * R + hi * R;
    const size_t rb = 2 * (size_t) Fm<FMT>::B;
    int ba, la, bb, lb; where<FMT>(sub, ba, la, bb, lb);
    uint4 xa[T], xb[T]; float da[T], db[T], ms[T];
#pragma unroll
    for (int c = 0; c < T; ++c) {
        const Q81* xc = x + (size_t) c * 16 + sb * 8;
        xa[c] = *reinterpret_cast<const uint4*>(xc[ba].qs + 16 * la);
        xb[c] = *reinterpret_cast<const uint4*>(xc[bb].qs + 16 * lb);
        da[c] = (float) xc[ba].d; db[c] = ONE ? da[c] : (float) xc[bb].d;
        if constexpr (KQ) {
            const Q81& q = xc[ba + (sub & 1)];
            const uint4 u = *reinterpret_cast<const uint4*>(q.qs), v = *reinterpret_cast<const uint4*>(q.qs + 16);
            const int one = 0x01010101;
            int s = dot4(one, u.x, 0); s = dot4(one, u.y, s); s = dot4(one, u.z, s); s = dot4(one, u.w, s);
            s = dot4(one, v.x, s); s = dot4(one, v.y, s); s = dot4(one, v.z, s); s = dot4(one, v.w, s);
            ms[c] = (float) s * (float) q.d;
        }
    }
    const uint8_t* p = w + (size_t) row0 * rb + (size_t) sb * Fm<FMT>::B;
    for (int r = 0; r < R; r += 4) {
        Raw raw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) raw[u] = fetch<FMT>(p + (size_t) u * rb, sub);
        p += 4 * rb;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const Dec d = decode<FMT>(raw[u], sub);
            float v[T];
#pragma unroll
            for (int c = 0; c < T; ++c) {
                int sa = dot4(d.wa[0], xa[c].x, 0); sa = dot4(d.wa[1], xa[c].y, sa); sa = dot4(d.wa[2], xa[c].z, sa); sa = dot4(d.wa[3], xa[c].w, sa);
                int s2 = dot4(d.wb[0], xb[c].x, ONE ? sa : 0); s2 = dot4(d.wb[1], xb[c].y, s2); s2 = dot4(d.wb[2], xb[c].z, s2); s2 = dot4(d.wb[3], xb[c].w, s2);
                float t;
                if constexpr (ONE) t = (float) s2 * (d.fa * da[c]);
                else t = fmaf((float) s2, d.fb * db[c], (float) sa * (d.fa * da[c]));
                if constexpr (KQ) t = fmaf(-d.ga, ms[c], t);
                v[c] = wsum16(t);
            }
            const int row = row0 + r + u;
            if ((lane & 15) == 0 && row < n_out) {
#pragma unroll
                for (int c = 0; c < T; ++c) y[(size_t) c * n_out + row] = v[c];
            }
        }
    }
}
inline int bits() { static const int env = [] { const char* v = std::getenv("STRATA_SIDE"); return v ? std::atoi(v) : 0; }(); return env; }
inline bool on(int bit = 1) {   // STRATA_SIDE bits: 1 dense, 2 experts, 4 HC in three kernels, 8 HC in one persistent kernel
    if ((bits() & bit) == 0) return false;
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) { cudaDeviceProp p{}; ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx103", 6) == 0) ? 2 : 1; }
    return ok[dev] == 2;
}
template <int FMT, int T> void go(const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (n_in == 512) {
        if (n_out <= 1024) side512_kernel<FMT, T, 4><<<(n_out + 63) / 64, 256, 0, s>>>(w, x, y, n_out);
        else side512_kernel<FMT, T, 8><<<(n_out + 127) / 128, 256, 0, s>>>(w, x, y, n_out);
        return;
    }
    const int G = 8 / (n_in >> 10);
    if (n_out <= 1024) side_kernel<FMT, T, 8, 4><<<(n_out + G * 8 - 1) / (G * 8), 256, 0, s>>>(w, x, y, n_in, n_out);
    else side_kernel<FMT, T, 16, 4><<<(n_out + G * 16 - 1) / (G * 16), 256, 0, s>>>(w, x, y, n_in, n_out);
}
template <int FMT> void run(const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, int nc, cudaStream_t s) {
    switch (nc) {
        case 1: go<FMT, 1>(w, x, y, n_in, n_out, s); break;
        case 2: go<FMT, 2>(w, x, y, n_in, n_out, s); break;
        case 3: go<FMT, 3>(w, x, y, n_in, n_out, s); break;
        case 4: go<FMT, 4>(w, x, y, n_in, n_out, s); break;
        case 5: go<FMT, 5>(w, x, y, n_in, n_out, s); break;
        case 6: go<FMT, 6>(w, x, y, n_in, n_out, s); break;
        case 7: go<FMT, 7>(w, x, y, n_in, n_out, s); break;
        default: go<FMT, 8>(w, x, y, n_in, n_out, s); break;
    }
}
inline bool mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!on() || ncols < 1 || ncols > 16 || !(n_in == 512 || n_in == 1024 || n_in == 2048 || n_in == 4096 || n_in == 8192)) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    cudaStream_t s = (cudaStream_t) stream;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
        const Q81* x = static_cast<const Q81*>(xq) + (size_t) c0 * (n_in / 32);
        float* yc = y + (size_t) c0 * n_out;
        switch (type) {
            case 14: run<14>(wb, x, yc, n_in, n_out, nc, s); break;
            case 13: run<13>(wb, x, yc, n_in, n_out, nc, s); break;
            case 12: run<12>(wb, x, yc, n_in, n_out, nc, s); break;
            case 23: run<23>(wb, x, yc, n_in, n_out, nc, s); break;
            case 8: run<8>(wb, x, yc, n_in, n_out, nc, s); break;
            default: return false;
        }
    }
    return true;
}
}  // namespace strata::kernels::side
