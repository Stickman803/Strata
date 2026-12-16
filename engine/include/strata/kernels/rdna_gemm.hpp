// rdna_gemm.hpp - the prompt path's matrix products on RDNA2 (no matrix cores): int8 dot products with the weights in vector registers and the
// tokens' int8 activations broadcast through scalar registers.  STRATA_RG is a set of bits: 1 the dense GGUF projections, 2 the hyper-connection
// read (STRATA_HC_REQ8 weights), 4 the routed experts.  Every call answers false when it does not apply; the caller keeps its old path.
#pragma once
#include <cstddef>
#include <cstdint>
namespace strata::kernels {
struct NativeExpertLayout;
struct QsaAttnPools;
struct QsaShapes;
/// The bits that are on for the current card (0 on anything but gfx1030 / 1031 / 1032).
int rdna_gemm_bits();
/// y[t][r] = sum over c of W[r][c] x[t][c]: x FP16 (row stride ldx, 0: n_in), W GGUF blocks (Q8_0, Q4_K, Q5_K, IQ4_XS), y floats (row stride ldy, 0: n_out).
/// same_x: x is what the last call on this stream was given (its int8 image is still there).
bool rdna_gemm_native(const uint16_t* x, int64_t ldx, int type, const void* W, float* y, int64_t ldy, int64_t T, int64_t n_out, int64_t n_in, void* stream, bool same_x = false);
/// The hyper-connection read: gated = up(silu(down(x))), x FP16 [T][D]; codes int8 with a scale every 32 columns, down [R][D], up [D][R]; inj = x times the 4 BF16 inject rows.
/// kq: 0 = int8 rows with their scales, 12 / 13 = Q4_K / Q5_K blocks (STRATA_KD), at any token count
bool rdna_hc_read(const uint16_t* x, int64_t ldx, int kq, const void* down, const float* sdown, const void* up, const float* sup, const uint16_t* inject, float* gated, float* inj, int64_t T, int64_t D, int64_t R, void* stream);
/// The activation image of the expert kernels (n * 9 / 8 bytes a row), and native_expert_i8 on it.
void rdna_expert_quantize(const float* x, int64_t T, int64_t n, void* out, void* stream);
bool rdna_experts(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                  int64_t cap_groups, int64_t cap_entries, const void* x, void* scratch, float* out, void* stream);
/// After rdna_experts declined a layer while bit 4 is on (types it does not cover): rewrites the entries' rows of that image as the old kernels' q8_1 rows,
/// entry e at row e, and points x_old / tok_old at them (an identity token map).  false: nothing to do (bit 4 off, the image is q8_1 already).
bool rdna_experts_old_image(const NativeExpertLayout& L, const int32_t* tok, int64_t cap_entries, const void* x, void* stream, const void** x_old, const int32_t** tok_old);
/// qsa_prompt_attn_batch for int8 K / V (bit 8): q is used up, its rows are rewritten as the kernel's 16-bit image.
bool rdna_prompt_attn(const float* q, const QsaAttnPools& p, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream);
}  // namespace strata::kernels
