// rdna_side_df.cuh - sideways GEMM for the DFlash2 drafter's tiled Q4_0 matrices (gfx1031 / gfx1032), rdna_side.cuh's idea:
// activations in registers, one wide weight load a lane, march down the rows.
//
// The engine's gemm4 kernels march ACROSS a row group's 512-value steps: per step a lane takes 8 weight words (8 bytes
// each), 8 fp16 scales one at a time, and reloads 8 activation scales and 8 activation words: 32 loads for 128 weights.
// Here a lane is ONE 32-value block of the reduction axis for the whole march:
//   - its 32 activations of every column (8 words), the column's block scale and 8 * sum(x) sit in registers, loaded once;
//   - per row it takes one 16-byte load (the block's 32 nibbles: both halves are adjacent in the tiled plane) and its fp16
//     scale: 2 loads for 32 weights;
//   - a wave covers 1024 inputs (2 steps); a row's slabs are different waves of the same block, their sums meet in LDS.
// n_in need not be a multiple of 1024 (the drafter's hidden is 2560 = 2.5 slabs): the lanes past the row's last block
// carry zero activations and a clamped address.
//
// Layout (dflash2.cu, q4_tile_kernel), unchanged: a group of 8 rows is a unit; per step (16 blocks) the group stores row
// r's 256 bytes at step * 2048 + r * 256; block bi's 16 bytes at + bi * 16: half h (values 16 h ..) is 8 bytes = two words,
// word w holding values 8 w + 0..3 in its low nibbles and 8 w + 4..7 in its high nibbles.  value = (q - 8) * d.  The fp16
// scales follow the nibble plane: d[group * 8 * nb + step * 128 + r * 16 + bi].  Activations are planar: xq int8
// [col][n_in], xd float [col][n_in / 32].  y (matrix i) is [ncols][n_out].
//
// Results: the same products, summed in a different order than gemm4 (lanes, then slabs): equal to float rounding.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

namespace dfs {

typedef uint32_t u32;

struct Seg { const uint8_t* q; const uint16_t* d; float* y; int n_out; int row0; };   // row0: the matrix's first row among the launch's rows
struct Segs { Seg s[3]; int n; };

#define DFS_DPP(val, c) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, val), c, 0xf, 0xf, false))
__device__ __forceinline__ float wsum32(float v) {
    v += DFS_DPP(v, 0x161); v += DFS_DPP(v, 0x162); v += DFS_DPP(v, 0x164); v += DFS_DPP(v, 0x168);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false));
    return v;
}
__device__ __forceinline__ int dot4(int w, int a, int acc) { return __builtin_amdgcn_sdot4(w, a, acc, false); }
__device__ __forceinline__ float hf(uint16_t x) { return (float) __builtin_bit_cast(_Float16, x); }

// constant indices only (a loop over segs.s[i] sends the by-value struct to local memory)
__device__ __forceinline__ Seg pick(const Segs& segs, int row_g) {
    Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

constexpr int kMaxWaves = 16;   // waves a block: slabs a row x row chunks a block

// NC columns (1, 2, 4, 8: the smallest that holds ncols; the planar buffers always hold 8), R rows a wave, U rows a fetch.
// SL = slabs a row = ceil(n_in / 1024), G = row chunks a block; block = 32 * SL * G threads; grid = ceil(rows / (G * R)).
template <int NC, int R, int U = 4>
__global__ void __launch_bounds__(kMaxWaves * 32) gemm4_side(Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                             int n_in, int ncols, int rows, int SL, int G) {
    __shared__ float part[kMaxWaves][R][NC];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int slab = wave % SL, grp = wave / SL;
    const int nb = n_in >> 5;
    const int blk_raw = slab * 32 + lane;
    const bool live = blk_raw < nb;
    const int blk = live ? blk_raw : nb - 1;
    const int st = blk >> 4, bi = blk & 15;

    u32 x[NC][8];
    float xs[NC];
    int k8[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int8_t* xp = xq + (size_t) c * n_in + (size_t) blk * 32;
        const uint4 a = *reinterpret_cast<const uint4*>(xp), b = *reinterpret_cast<const uint4*>(xp + 16);
        const u32 m = live ? 0xffffffffu : 0u;
        x[c][0] = a.x & m; x[c][1] = a.y & m; x[c][2] = a.z & m; x[c][3] = a.w & m;
        x[c][4] = b.x & m; x[c][5] = b.y & m; x[c][6] = b.z & m; x[c][7] = b.w & m;
        xs[c] = live ? xd[(size_t) c * nb + blk] : 0.0f;
        const int one = 0x01010101;
        int s = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) s = dot4(one, (int) x[c][k], s);
        k8[c] = 8 * s;
    }

    const int row_w = (blockIdx.x * G + grp) * R;   // the wave's first row, over all the launch's matrices
    for (int r = 0; r < R; r += U) {
        const int row_g = row_w + r;
        if (row_g >= rows) break;                   // the same for the whole block's wave; rows is a multiple of 8
        const Seg sg = pick(segs, row_g);
        const int lr = row_g - sg.row0;
        const int g8 = lr >> 3, r8 = lr & 7;        // U divides 8: a fetch stays inside one row group
        const uint8_t* p = sg.q + (size_t) g8 * 4 * (size_t) n_in + (size_t) st * 2048 + (size_t) r8 * 256 + (size_t) bi * 16;
        const uint16_t* pd = sg.d + (size_t) g8 * 8 * (size_t) nb + (size_t) st * 128 + (size_t) r8 * 16 + bi;
        uint4 raw[U];
        uint16_t dh[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            raw[u] = *reinterpret_cast<const uint4*>(p + (size_t) u * 256);
            dh[u] = pd[u * 16];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const u32 w[4] = {raw[u].x, raw[u].y, raw[u].z, raw[u].w};
            int wl[4], wh[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) { wl[k] = (int) (w[k] & 0x0f0f0f0fu); wh[k] = (int) ((w[k] >> 4) & 0x0f0f0f0fu); }
            const float dw = hf(dh[u]);
            float t[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int s = dot4(wl[0], (int) x[c][0], 0);
                s = dot4(wh[0], (int) x[c][1], s);
                s = dot4(wl[1], (int) x[c][2], s);
                s = dot4(wh[1], (int) x[c][3], s);
                s = dot4(wl[2], (int) x[c][4], s);
                s = dot4(wh[2], (int) x[c][5], s);
                s = dot4(wl[3], (int) x[c][6], s);
                s = dot4(wh[3], (int) x[c][7], s);
                t[c] = wsum32((dw * xs[c]) * (float) (s - k8[c]));
            }
            if (lane == 0) {
#pragma unroll
                for (int c = 0; c < NC; ++c) part[wave][r + u][c] = t[c];
            }
        }
    }
    __syncthreads();
    const int nt = G * R * NC;
    for (int i = threadIdx.x; i < nt; i += blockDim.x) {
        const int c = i % NC, rr = i / NC, g = rr / R, r = rr % R;
        const int row_g = (blockIdx.x * G + g) * R + r;
        if (row_g >= rows || c >= ncols) continue;
        float s = 0.0f;
        for (int k = 0; k < SL; ++k) s += part[g * SL + k][r][c];
        const Seg sg = pick(segs, row_g);
        sg.y[(size_t) c * sg.n_out + (row_g - sg.row0)] = s;
    }
}

struct Shape { int SL, G, R; unsigned blocks, threads; };
// r_force: 8, 16 or 32 rows a wave (0: by size).  false: a shape this kernel does not take (the caller keeps its own).
inline bool shape(int n_in, int rows, int r_force, Shape& sh) {
    if (n_in < 512 || n_in % 512 != 0 || rows < 8 || rows % 8 != 0) return false;
    const int nb = n_in / 32;
    sh.SL = (nb + 31) / 32;
    if (sh.SL > kMaxWaves) return false;                 // n_in > 16384
    sh.G = sh.SL >= 8 ? 1 : 8 / sh.SL;                   // 2560 wide: 3 slabs x 2 chunks = 6 waves a block
    if (sh.G > 4) sh.G = 4;                              // narrow matrices: at most 4 chunks a block, so small ones still spread over the card
    sh.R = r_force == 8 || r_force == 16 || r_force == 32 ? r_force : 8;
    if (r_force == 0) {                                  // the largest march that still leaves 64 blocks or more
        if (rows / (sh.G * 32) >= 64) sh.R = 32;
        else if (rows / (sh.G * 16) >= 64) sh.R = 16;
    }
    sh.blocks = (unsigned) ((rows + sh.G * sh.R - 1) / (sh.G * sh.R));
    sh.threads = (unsigned) (32 * sh.SL * sh.G);
    return true;
}

template <int NC>
inline void launch_nc(const Segs& segs, const int8_t* x, const float* xd, int n_in, int ncols, int rows, const Shape& sh, hipStream_t s) {
    if (sh.R == 32) gemm4_side<NC, 32><<<sh.blocks, sh.threads, 0, s>>>(segs, x, xd, n_in, ncols, rows, sh.SL, sh.G);
    else if (sh.R == 16) gemm4_side<NC, 16><<<sh.blocks, sh.threads, 0, s>>>(segs, x, xd, n_in, ncols, rows, sh.SL, sh.G);
    else gemm4_side<NC, 8><<<sh.blocks, sh.threads, 0, s>>>(segs, x, xd, n_in, ncols, rows, sh.SL, sh.G);
}

// One launch for up to 3 matrices that share the input (segs.s[i].row0 = the rows before matrix i; rows = all of them).
inline bool launch_gemm4(const Segs& segs, const void* xq, const float* xd, int n_in, int ncols, int rows, hipStream_t s, int r_force = 0) {
    Shape sh;
    if (ncols < 1 || ncols > 8 || segs.n < 1 || segs.n > 3 || !shape(n_in, rows, r_force, sh)) return false;
    const int8_t* x = static_cast<const int8_t*>(xq);
    const int nc = ncols <= 1 ? 1 : ncols <= 2 ? 2 : ncols <= 4 ? 4 : 8;
    switch (nc) {
        case 1: launch_nc<1>(segs, x, xd, n_in, ncols, rows, sh, s); break;
        case 2: launch_nc<2>(segs, x, xd, n_in, ncols, rows, sh, s); break;
        case 4: launch_nc<4>(segs, x, xd, n_in, ncols, rows, sh, s); break;
        default: launch_nc<8>(segs, x, xd, n_in, ncols, rows, sh, s); break;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ host reference (lab)
// y[c][row] for one matrix in the tiled layout (q: n_out * n_in / 2 bytes, d: n_out * n_in / 32 fp16 in tile order).
inline void ref_gemm4(const uint8_t* q, const uint16_t* d, int n_out, int n_in, const int8_t* xq, const float* xd, int ncols, float* y) {
    const int nb = n_in / 32;
    for (int c = 0; c < ncols; ++c)
        for (int row = 0; row < n_out; ++row) {
            const int g = row / 8, r = row % 8;
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const int st = b / 16, bi = b % 16;
                const uint8_t* p = q + (size_t) g * 4 * n_in + (size_t) st * 2048 + r * 256 + bi * 16;
                uint16_t dhv;
                memcpy(&dhv, d + (size_t) g * 8 * nb + st * 128 + r * 16 + bi, 2);
                _Float16 dh;
                memcpy(&dh, &dhv, 2);
                const int8_t* x = xq + (size_t) c * n_in + b * 32;
                int s = 0;
                for (int v = 0; v < 32; ++v) {   // value v: half v / 16, word (v % 16) / 8, byte v % 4, high nibble when (v % 8) >= 4
                    const uint8_t byte = p[(v / 16) * 8 + ((v % 16) / 8) * 4 + (v % 4)];
                    const int qv = (v % 8) >= 4 ? (byte >> 4) : (byte & 15);
                    s += (qv - 8) * (int) x[v];
                }
                acc += (double) (float) dh * (double) xd[(size_t) c * nb + b] * (double) s;
            }
            y[(size_t) c * n_out + row] = (float) acc;
        }
}

}  // namespace dfs
