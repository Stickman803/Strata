// rdna_head.hpp - the LM head as a search (STRATA_H2=1; RDNA2, a Q6_K head of 2048 columns, windows of up to 8 rows).
// A 2-bit copy of the head is scanned for every vocabulary row, the rows over a sampled threshold (about 700 a token) are scored
// exactly from the GGUF's weights, and the request's own chain (top-k, top-p, min-p, temperature, draw) picks from those, all inside
// the window's graph: no second launch for a sampled request.
#pragma once
#include <cstddef>
#include <cstdint>
namespace strata::kernels {
constexpr int kH2MaxT = 8, kH2Top = 20, kH2MaxHist = 64;
constexpr uint32_t kH2Pending = 0xfffffffeu;   // H2Shared::state before the card has written it
struct H2Params {                      // mapped memory, staged before each window
    uint64_t seed, counter;            // row t draws with counter + t
    float temperature, top_p, min_p;
    float penalty_repeat, penalty_freq, penalty_present;
    int32_t greedy, gumbel, top_k, min_keep;
    int32_t hist_len;                  // 0..kH2MaxHist (0: no penalties)
    int32_t want;                      // entries of the list the host wants in H2Shared::top (0: none)
};
struct H2Shared {                      // host <-> card
    H2Params p;
    int32_t hist[kH2MaxT][kH2MaxHist]; // penalty history per row (most recent last, -1 unused)
    uint32_t state[kH2MaxT];           // candidates scored, ~0u: none or too many (the host takes the full head then)
    int32_t top[kH2MaxT][kH2Top][2];   // id, logit bits
    int32_t chk[64];                   // STRATA_H2_CHECK
};
struct H2Head;
bool h2_enabled();
H2Head* h2_create(int type, const void* weights, int n_in, int n_out, size_t* bytes);
void h2_destroy(H2Head* h);
/// mixed [T][n_in], xq their q8_1 image; out[t] the pick, nf: nfb words a row (1: not finite)
/// any: the width on the card, for a window launched before the host knew it (then T is ignored)
void h2_run(H2Head* h, const float* mixed, const void* xq, int T, H2Shared* m, int32_t* out, uint32_t* nf, int nfb, void* stream, const int32_t* any = nullptr);
/// The drafter's head as the same search: the 16 best rows of each of `rows` states (at most 8), best first; ids: row -> token (or null)
void h2_top16(H2Head* h, const float* x, const void* xq, int rows, const int32_t* ids, float* val, int32_t* tok, void* stream);
/// The queue behind a window (STRATA_DF2_AHEAD=2).  behind_take: n words from mapped memory, the first one echoed into *ack; behind_spin keeps the
/// card's queue awake until *go reaches the ticket (3 ms at most), so that what is launched meanwhile starts at once.
void behind_take(int32_t* dst, const int32_t* src, int n, int32_t* ack, void* stream, bool consume = false);
void behind_spin(const uint32_t* go, uint32_t ticket, void* stream);
}  // namespace strata::kernels
