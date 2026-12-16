// rdna_gemm.cu - see rdna_gemm.hpp
#include "strata/kernels/rdna_gemm.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/device.hpp"   // primary_device() (STRATA_PRIMARY_DEVICE): the card STRATA_RG_CHECK follows
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace strata::kernels {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {
#include "rdna_gemm.cuh"
#include "rdna_attn.cuh"
struct Scratch { uint8_t* p = nullptr; size_t n = 0; const void* x = nullptr; int64_t T = 0, k = 0; } g_sc[8];   // x, T, k: the activations whose image it holds
int dev_now() { int d = 0; cudaGetDevice(&d); return d < 8 ? d : 7; }
uint8_t* scratch(size_t n) {   // one growing buffer a card; the prompt path runs one product after the other on one stream
    Scratch& s = g_sc[dev_now()]; if (s.n >= n) return s.p;   // (the caller sets x)
    n = (n + ((size_t) 4 << 20)) & ~(((size_t) 1 << 20) - 1); cudaDeviceSynchronize(); if (s.p) cudaFree(s.p); s = {};
    if (cudaMalloc((void**) &s.p, n) != cudaSuccess) { (void) cudaGetLastError(); s = {}; std::fprintf(stderr, "strata rg: no %zu MiB for the int8 activations: the old products run\n", n >> 20); return nullptr; }
    s.n = n; return s.p;
}
int run_len(int64_t T, int64_t groups, int lo = 64) { return (int) std::max<int64_t>(lo, std::min<int64_t>(1024, (T * groups / 360 + 7) / 8 * 8)); }   // tokens a group: about 360 groups a launch, 60 run at once
int block_bytes(int ty) { return ty == 8 ? 272 : ty == 12 ? 144 : ty == 13 ? 176 : ty == 23 ? 136 : 0; }
bool fine(const char* w) { const cudaError_t e = cudaGetLastError(); if (e == cudaSuccess) return true; std::fprintf(stderr, "strata rg: %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
// Q8_0 weights stay on the old products unless STRATA_RG_Q8=1: rg_dec<8> gives a row's eight Q8_0 blocks one scale (the largest block scale), so a block whose
// scale is much smaller keeps only a few levels (the shared expert's products measured 7.6-34 % off, growing with depth; Skyrion9, Strata#9239, 2026-12-16)
bool rg_q8() { static const bool on = [] { const char* e = std::getenv("STRATA_RG_Q8"); return e && std::atoi(e) != 0; }(); return on; }
// An expert layer the int8 broadcast kernels do not cover runs on the old int8 kernels.  Its activations were already written as this file's image (codes, then a
// float scale every 64 columns, n * 9 / 8 bytes a row), so each entry's row is rewritten as the old kernels' blocks (36 bytes a 32 columns: the scale as FP32 where
// q8_1 keeps its half2, then 32 codes; i8_quantize_kernel's image): the same codes and scales, nothing re-rounded.  Entry e gets row e, so the old kernels read
// them through an identity token map.
__global__ void __launch_bounds__(256) rg_to_q81(const uint8_t* __restrict__ X, int stride, int n, const int32_t* __restrict__ tok, int ce, uint8_t* __restrict__ out) {
    const int per = n >> 5; const long long u = (long long) blockIdx.x * 256 + threadIdx.x; if (u >= (long long) ce * per) return; const int e = (int) (u / per), b = (int) (u - (long long) e * per);
    const uint8_t* row = X + (size_t) tok[e] * stride; const u32* c = reinterpret_cast<const u32*>(row + b * 32); const float d = reinterpret_cast<const float*>(row + n)[b >> 1];
    u32* o = reinterpret_cast<u32*>(out + (size_t) u * 36);
#pragma unroll
    for (int i = 0; i < 8; ++i) o[1 + i] = c[i];
    o[0] = __float_as_uint(d);   // FP32, as i8_put_scale writes it (12-16: a half2 (d, d * sum) here sent KL from 0.054 to 0.33)
}
struct OldImage { uint8_t* p = nullptr; size_t n = 0; int32_t* id = nullptr; size_t in = 0; } g_old[8];
}  // namespace
static bool g_old_experts = false;   // the check runs the old kernels
int rdna_gemm_bits() {
    if (g_old_experts) return 0; static const int want = [] { const char* e = std::getenv("STRATA_RG"); return e ? std::atoi(e) : 0; }(); static int ok[8] = {};
    if (want == 0) return 0; const int d = dev_now();
    if (ok[d] == 0) { hipDeviceProp_t p{}; ok[d] = hipGetDeviceProperties(&p, d) == hipSuccess && gfx_arch_is_gfx103x_i8(p.gcnArchName) ? 1 : -1; if (ok[d] > 0) std::fprintf(stderr, "strata rg: GPU %d: prompts on the broadcast int8 products (STRATA_RG=%d)\n", d, want); }
    return ok[d] > 0 ? want : 0;
}
bool rdna_gemm_native(const uint16_t* x, int64_t ldx, int type, const void* W, float* y, int64_t ldy, int64_t T, int64_t n_out, int64_t n_in, void* stream, bool same_x) {
    const int bb = block_bytes(type), nb = n_in >= 2048 ? 8 : (int) (n_in / 256); Scratch& h = g_sc[dev_now()];
    // a product this path declines leaves no image behind: the next call's same_x would otherwise find the image of an earlier x held at the same pointer
    // (attn_gate after a declined attn_qkv, ffn_up_shexp after ffn_gate_shexp; Skyrion9, Strata#9239)
    if (!(rdna_gemm_bits() & 1) || bb == 0 || (type == 8 && !rg_q8()) || T < 32 || n_out < 64 || (n_in % 2048 != 0 && n_in != 512 && n_in != 256)) { h.x = nullptr; return false; }
    const int stride = (int) (n_in + n_in / 8); uint8_t* X = scratch((size_t) T * stride); if (!X) { h.x = nullptr; return false; } cudaStream_t s = (cudaStream_t) stream;
    const bool have = same_x && h.x == x && h.T == T && h.k == n_in; h.x = x; h.T = T; h.k = n_in;
    if (!have) rg_quant<uint16_t, 64><<<(unsigned) ((T * (n_in / 256) + 7) / 8), 256, 0, s>>>(x, ldx > 0 ? ldx : n_in, (int) n_in, (int) T, X, stride);
    const int sets = (int) ((n_out + 64 * (8 / nb) - 1) / (64 * (8 / nb))), TT = run_len(T, sets); const dim3 g(sets, (unsigned) ((T + TT - 1) / TT)); const long long wrow = (n_in / 256) * bb; if (ldy <= 0) ldy = n_out;
    for (int c = 0; c < n_in / 256; c += 8) {
#define RG_GO(TY) (nb == 8 ? rg_dense<TY, 8><<<g, 256, 0, s>>>((const uint8_t*) W, nullptr, wrow, bb, X, stride, (int) n_in, c, y, ldy, 0, (int) T, TT, (int) n_out, c > 0) : nb == 2 ? rg_dense<TY, 2><<<g, 256, 0, s>>>((const uint8_t*) W, nullptr, wrow, bb, X, stride, (int) n_in, c, y, ldy, 0, (int) T, TT, (int) n_out, 0) \
                              : rg_dense<TY, 1><<<g, 256, 0, s>>>((const uint8_t*) W, nullptr, wrow, bb, X, stride, (int) n_in, c, y, ldy, 0, (int) T, TT, (int) n_out, 0))
        if (type == 8) RG_GO(8); else if (type == 12) RG_GO(12); else if (type == 13) RG_GO(13); else RG_GO(23); }
    return fine("dense");
}
bool rdna_hc_read(const uint16_t* x, int64_t ldx, int kq, const void* down, const float* sdown, const void* up, const float* sup, const uint16_t* inject, float* gated, float* inj, int64_t T, int64_t D, int64_t R, void* stream) {
    if (!(rdna_gemm_bits() & 2) || (kq == 0 && (!sdown || !sup || T < 16)) || (kq != 0 && kq != 12 && kq != 13) || !inject || R != 256 || D != 8192) return false;
    constexpr int ls = 320; const int parts = (int) (D / 2048), stride = (int) (D + D / 8); if (ldx <= 0) ldx = D;
    if (T > 2048 + 1024) { for (int64_t t = 0, n; t < T; t += n) { n = T - t > 3072 ? 2048 : T - t; if (!rdna_hc_read(x + t * ldx, ldx, kq, down, sdown, up, sup, inject, gated + t * D, inj + t * 4, n, D, R, stream)) return false; } return true; }   // 43 MB of scratch at most
    const size_t xb = ((size_t) T * stride + 255) & ~(size_t) 255, lb = ((size_t) T * ls + 255) & ~(size_t) 255, jb = (size_t) T * 512; uint8_t* X = scratch(xb + lb + jb + (size_t) parts * T * R * 4); if (!X) return false; cudaStream_t s = (cudaStream_t) stream; uint8_t* L = X + xb; float *J = (float*) (L + lb), *P = J + jb / 4; g_sc[dev_now()].x = nullptr;
    rg_hc_quant<<<(unsigned) ((T * (D / 256) + 7) / 8), 256, 0, s>>>(x, ldx, (int) D, (int) T, X, stride, inject, J);
    int TT = run_len(T, 4 * parts); const dim3 gd(4, (unsigned) ((T + TT - 1) / TT), parts); const int bb = block_bytes(kq);
    if (kq == 13) rg_dense<13, 8><<<gd, 256, 0, s>>>((const uint8_t*) down, nullptr, D / 256 * bb, bb, X, stride, (int) D, 0, P, R, T * R, (int) T, TT, (int) R, 0);
    else if (kq == 12) rg_dense<12, 8><<<gd, 256, 0, s>>>((const uint8_t*) down, nullptr, D / 256 * bb, bb, X, stride, (int) D, 0, P, R, T * R, (int) T, TT, (int) R, 0);
    else rg_dense<100, 8><<<gd, 256, 0, s>>>((const uint8_t*) down, sdown, D, 256, X, stride, (int) D, 0, P, R, T * R, (int) T, TT, (int) R, 0);
    rg_hc_mid<<<(unsigned) ((T + 7) / 8), 256, 0, s>>>(P, T * R, parts, (int) T, L, ls, J, inj);
    TT = run_len(T, D / 512); const dim3 gu((unsigned) (D / 512), (unsigned) ((T + TT - 1) / TT)); if (kq == 13) rg_dense<13, 1><<<gu, 256, 0, s>>>((const uint8_t*) up, nullptr, bb, bb, L, ls, (int) R, 0, gated, D, 0, (int) T, TT, (int) D, 0);
    else if (kq == 12) rg_dense<12, 1><<<gu, 256, 0, s>>>((const uint8_t*) up, nullptr, bb, bb, L, ls, (int) R, 0, gated, D, 0, (int) T, TT, (int) D, 0);
    else rg_dense<100, 1><<<gu, 256, 0, s>>>((const uint8_t*) up, sup, R, 256, L, ls, (int) R, 0, gated, D, 0, (int) T, TT, (int) D, 0);
    return fine("hc");
}
// STRATA_RG_CHECK=1: every expert launch runs on the old grouped kernels too, and the rows are compared on the host.  One ExpCheck, so one card: the engine's
// main card (STRATA_PRIMARY_DEVICE; 0 on a single card).  A helper card's launches are not checked.
struct ExpCheck { bool on = std::getenv("STRATA_RG_CHECK") != nullptr; void* xq = nullptr; size_t xn = 0; void* scr = nullptr; size_t sn = 0; float* out = nullptr; size_t on_ = 0; int32_t* id = nullptr; size_t in = 0; const void* img = nullptr; int64_t T = 0; int calls = 0, bad = 0; } g_ec;
template <class P> bool ec_fit(P*& p, size_t& have, size_t need) { if (have >= need) return true; cudaDeviceSynchronize(); if (p) cudaFree(p); p = nullptr; have = 0; if (cudaMalloc((void**) &p, need) != cudaSuccess) { (void) cudaGetLastError(); p = nullptr; return false; } have = need; return true; }
void rdna_expert_quantize(const float* x, int64_t T, int64_t n, void* out, void* stream) { if (g_ec.on && dev_now() == strata::core::primary_device()) { if (ec_fit(g_ec.xq, g_ec.xn, (size_t) T * (size_t) (n / 32) * 36)) { g_old_experts = true; native_expert_i8_quantize(x, T, n, g_ec.xq, stream); g_old_experts = false; g_ec.img = out; g_ec.T = T; } else g_ec.img = nullptr; }
    rg_quant<float, 64><<<(unsigned) ((T * (n / 256) + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, n, (int) n, (int) T, (uint8_t*) out, (int) (n + n / 8)); fine("quantize"); }
const void* g_ech = nullptr;
void ec_compare(const NativeExpertLayout& L, const unsigned long long* gp, const int32_t* gs, const int32_t* ng, const int32_t* tok, int64_t cg, int64_t ce, const void* x, const float* mine, void* stream) {
    ExpCheck& c = g_ec; if (!c.on || c.img != x || dev_now() != strata::core::primary_device()) return; const int call = c.calls++;
    if (!ec_fit(c.scr, c.sn, native_expert_i8_scratch_bytes(ce, cg, L.n_ff) + 4096) || !ec_fit(c.out, c.on_, (size_t) ce * L.n_embd * 4) || !ec_fit(c.id, c.in, (size_t) ce * 4)) { std::fprintf(stderr, "rg check: no memory for %lld rows\n", (long long) ce); return; }
    std::vector<int32_t> id((size_t) ce); for (size_t i = 0; i < id.size(); ++i) id[i] = (int32_t) i; cudaMemcpy(c.id, id.data(), id.size() * 4, cudaMemcpyHostToDevice);
    g_old_experts = true; native_expert_i8(L, gp, gs, ng, c.id, tok, cg, ce, c.xq, c.scr, c.out, stream); g_old_experts = false; cudaStreamSynchronize((cudaStream_t) stream);
    std::vector<float> a((size_t) ce * L.n_embd), b(a.size()); std::vector<int32_t> st((size_t) cg + 1), tk((size_t) ce); std::vector<unsigned long long> p((size_t) cg); cudaMemcpy(a.data(), mine, a.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), c.out, b.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(st.data(), gs, st.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(tk.data(), tok, tk.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(p.data(), gp, p.size() * 8, cudaMemcpyDeviceToHost);
    double E = 0, R = 0; int wr = -1, nb = 0; double wv = 0; for (int64_t r = 0; r < ce; ++r) { double e = 0, n = 0; for (int64_t i = 0; i < L.n_embd; ++i) { const double v = b[(size_t) (r * L.n_embd + i)], d = a[(size_t) (r * L.n_embd + i)] - v; e += d * d; n += v * v; } E += e; R += n; const double q = std::sqrt(e / std::max(n, 1e-30)); nb += q > .1; if (q > wv) { wv = q; wr = (int) r; } }
    const double all = std::sqrt(E / std::max(R, 1e-30)); if (call < 12 || (all > .05 && c.bad < 400)) { c.bad += all > .05; int g = 0; while (g + 1 < cg && st[(size_t) g + 1] <= wr) ++g; double n = 0; for (int64_t i = 0; i < L.n_embd; ++i) n += (double) b[(size_t) (wr * L.n_embd + i)] * b[(size_t) (wr * L.n_embd + i)];
        std::fprintf(stderr, "rg check: expert launch %d, types %d/%d, T %lld, %lld experts, %lld rows: error %.2f%%, %d rows over 10%%, worst %.1f%% at row %d (token %d, expert %d of %d rows at %llx, norm %.3g)\n", call, L.gu_type, L.d_type, (long long) c.T, (long long) cg, (long long) ce, 100 * all, nb, 100 * wv, wr, tk[(size_t) wr], g, st[(size_t) g + 1] - st[(size_t) g], p[(size_t) g], std::sqrt(n)); }
}
bool rdna_experts(const NativeExpertLayout& L, const unsigned long long* gp, const int32_t* gs, const int32_t* ng, const int32_t* tok, int64_t cg, int64_t ce, const void* x, void* sc, float* out, void* stream) {
    const int gb = block_bytes(L.gu_type), db = block_bytes(L.d_type); if (!(rdna_gemm_bits() & 4)) return false;
    static const bool force_old = [] { const char* e = std::getenv("STRATA_RG_EXPERTS_OLD"); return e && std::atoi(e) != 0; }();   // test: every layer takes the fallback
    if (force_old || gb == 0 || db == 0 || L.n_embd != 2048 || L.n_ff != 512) {   // the old int8 kernels take this layer (rdna_experts_old_image rewrites its activations for them)
        static unsigned long long said = 0; const unsigned long long k = 1ull << ((L.gu_type * 37 + L.d_type) & 63); if (!(said & k)) { said |= k; std::fprintf(stderr, "strata rg: experts of types %d / %d at %lld x %lld are not covered: the old int8 kernels run them\n", L.gu_type, L.d_type, (long long) L.n_embd, (long long) L.n_ff); }
        return false;
    }
    static const int SL = [] { const char* e = std::getenv("STRATA_RG_RUN"); return e ? std::max(8, std::atoi(e)) : 192; }(); cudaStream_t s = (cudaStream_t) stream; const unsigned runs = (unsigned) (cg + ce / SL); uint8_t* H = (uint8_t*) (((uintptr_t) sc + 63) & ~(uintptr_t) 63);
#define RG_GU(TY) rg_gu<TY><<<16 * runs, 256, 0, s>>>(gp, gs, ng, (long long) L.up_off, 8 * gb, gb, (const uint8_t*) x, tok, H, SL)
#define RG_DN(TY) rg_dn<TY><<<8 * runs, 256, 0, s>>>(gp, gs, ng, (long long) L.down_off, 2 * db, db, H, out, SL)
    if (L.gu_type == 8) RG_GU(8); else if (L.gu_type == 12) RG_GU(12); else if (L.gu_type == 13) RG_GU(13); else RG_GU(23);
    if (L.d_type == 8) RG_DN(8); else if (L.d_type == 12) RG_DN(12); else if (L.d_type == 13) RG_DN(13); else RG_DN(23);
    g_ech = H; if (g_ec.on) ec_compare(L, gp, gs, ng, tok, cg, ce, x, out, stream);
    return fine("experts");
}
bool rdna_experts_old_image(const NativeExpertLayout& L, const int32_t* tok, int64_t ce, const void* x, void* stream, const void** x_old, const int32_t** tok_old) {
    if (!(rdna_gemm_bits() & 4) || ce <= 0) return false;   // without bit 4 the activations were written as q8_1 in the first place
    const int n = (int) L.n_embd; if (n % 256 != 0) { std::fprintf(stderr, "strata rg: an expert layer of width %d has no q8_1 image to fall back on\n", n); std::exit(1); }
    OldImage& o = g_old[dev_now()]; const size_t need = (size_t) ce * (size_t) (n / 32) * 36, idn = (size_t) ce * 4;
    if (o.n < need) { cudaDeviceSynchronize(); if (o.p) cudaFree(o.p); o.p = nullptr; o.n = 0; if (cudaMalloc((void**) &o.p, need) != cudaSuccess) { std::fprintf(stderr, "strata rg: no %zu MiB for the old expert kernels' activations\n", need >> 20); std::exit(1); } o.n = need; }
    if (o.in < idn) { cudaDeviceSynchronize(); if (o.id) cudaFree(o.id); o.id = nullptr; o.in = 0; std::vector<int32_t> id((size_t) ce); for (size_t i = 0; i < id.size(); ++i) id[i] = (int32_t) i;
        if (cudaMalloc((void**) &o.id, idn) != cudaSuccess || cudaMemcpy(o.id, id.data(), idn, cudaMemcpyHostToDevice) != cudaSuccess) { std::fprintf(stderr, "strata rg: no room for the old expert kernels' token map\n"); std::exit(1); } o.in = idn; }
    const long long jobs = (long long) ce * (n / 32);
    rg_to_q81<<<(unsigned) ((jobs + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const uint8_t*) x, n + n / 8, n, tok, (int) ce, o.p); fine("old image");
    *x_old = o.p; *tok_old = o.id; return true;
}
bool rdna_prompt_attn(const float* q, const QsaAttnPools& p, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (!(rdna_gemm_bits() & 8) || qsa_pools_fp8(p) || !p.k_q || !p.v_q || !p.k_scale || !p.v_scale || p.k_q4 || p.v_q4 || !p.page_table || s.head_dim != 256 || s.n_head != 8 * s.n_head_kv || s.page_size != 4 || cap <= 0 || n_q <= 0) return false;
    static_assert(kStepCount == 4 && kStepWidth == 3); cudaStream_t st = (cudaStream_t) stream; const int rows = (int) (n_q * s.n_head);
    ra_quant<<<(unsigned) ((rows + 7) / 8), 256, 0, st>>>(const_cast<float*>(q), rows, 1.f / 16.f);
    ra_attn<<<dim3((unsigned) ((n_q + 7) / 8), (unsigned) s.n_head_kv), 256, 0, st>>>(RaArgs{(const uint8_t*) q, p.k_q, p.v_q, p.k_scale, p.v_scale, p.page_table, ids, steps, attn, (int) cap, (int) n_q, (int) s.n_head_kv});
    return fine("attention");
}
#else
bool rdna_prompt_attn(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, int64_t, void*) { return false; }
int rdna_gemm_bits() { return 0; }
bool rdna_gemm_native(const uint16_t*, int64_t, int, const void*, float*, int64_t, int64_t, int64_t, int64_t, void*, bool) { return false; }
bool rdna_hc_read(const uint16_t*, int64_t, const void*, const float*, const void*, const float*, const uint16_t*, float*, float*, int64_t, int64_t, int64_t, void*) { return false; }
void rdna_expert_quantize(const float*, int64_t, int64_t, void*, void*) {}
bool rdna_experts(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t, const void*, void*, float*, void*) { return false; }
bool rdna_experts_old_image(const NativeExpertLayout&, const int32_t*, int64_t, const void*, void*, const void**, const int32_t**) { return false; }
#endif
}  // namespace strata::kernels
