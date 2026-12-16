// q4_rdna_absent.cpp - strata-q4-lite does not carry the leap engine's RDNA2 kernels (rdna_mmvq.cu, rdna_gemm.cu: they lean on the main engine's
// iq_kernels and prefill).  dflash2.cu and qsa_prompt_attn.cu, which this program shares with the main engine, ask them first; here the answer is
// always "not here", so those files keep their own paths.  Without this file the program did not link on HIP (rdna_side_on_bit and rdna_prompt_attn
// undefined; Skyrion9, Strata#9239, 2026-12-16).
#include "strata/kernels/rdna_gemm.hpp"

namespace strata::kernels {
bool rdna_side_on_bit(int) { return false; }
bool rdna_prompt_attn(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, int64_t, void*) { return false; }
}  // namespace strata::kernels
