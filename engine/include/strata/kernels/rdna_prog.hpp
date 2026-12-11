// A GDN layer's dense half as one resident program on RDNA2 (src/kernels/cuda/rdna_prog.cuh).  STRATA_SIDE & 32.
#pragma once
#include <cstdint>
#include <string>
namespace strata::kernels {
struct LayerProg {
    struct Hc { const float* norm; const int8_t* down; const float* sd; const int8_t* up; const float* su; const uint16_t* inj; } hc[2];
    float *R, *bo, *inj0, *inj1, *mixed; void *xq_mixer, *xq_ffn;   // T rows each; bo / inj1 also carry the pending FFN write in
    const void *wqkv, *wz, *wout; float *qkv, *z, *hist; const float* wconv; float* h; const uint16_t *wa, *wb; const float *dt, *ssa; float *gate, *beta, *state; const float* gamma;
    float* tap; int tap_stride;                                     // DFlash2's block-input tap: row t of the first read goes to tap + t * tap_stride (or null)
    float eps; bool apply0, commit; int layer, part;                // part 0: the whole GDN layer; 1: the first read alone; 2: the second read alone
};
bool rdna_prog_ready();             // STRATA_SIDE & 32 and this card's workspace exists
void rdna_prog_init();              // once a card, outside any stream capture
void rdna_prog_reset(void* stream); // a window's first node
void rdna_prog_launch(const LayerProg& p, int T, void* stream);
unsigned rdna_prog_error();         // nonzero: a program gave up at a gate (reads the card; diagnostics only)
// STRATA_SIDE & 128 (with 32): whole layers - reads, mixer, router, doorbell, experts, the helpers' rows - as resident programs, one launch for every
// stretch of layers between two kernels of the engine (rdna_prog2.cuh).  A step is layer * kProg2Step + phase.
struct LayerFfn {
    const uint16_t *router, *sh_gate; const void *shg, *shu, *shd;                                  // bf16 rows; the shared expert, Q8_0
    const int32_t* res; const void* base; const unsigned long long* slot_off; long long blob, up_off, down_off;
    float* hx; void* hxq; int32_t* hids; float* hw; uint32_t* seq; const uint32_t *fpeer, *fcpu; uint32_t* herr; const float* ymiss; uint32_t ring; int apply0; const uint8_t* ram; long long ram_stride; const uint32_t* loc; int32_t* hlog; const uint32_t* fsl; uint32_t* rtl;   // fsl, rtl: STRATA_RT (lp2::Args)
};
// STRATA_PEER_PROG: the helper card's window as one resident program (rdna_peer_prog.cuh); one entry a layer, every pointer the helper card's
struct PeerProgLayer {
    const int32_t* res; const void* base; const unsigned long long* slot_off; long long blob, up_off, down_off;
    const float* hx; const void* hxq; const int32_t* hids; const float* hw; const uint32_t* seq; float* ymiss; uint32_t *flag, *herr; uint32_t ring; const uint32_t* hot;   // hot: the likely experts (PeerExperts::hot_list), or null
};
void* peer_prog_alloc(const PeerProgLayer* layers, int n, bool half_rows);   // on the current device; null: it could not
void peer_prog_launch(void* state, int T, void* stream);
struct LayerQsa {   // a sparse-attention layer's mixer (the fields of lp2::Qsa the engine owns)
    const void *wq, *wk, *wv; const uint16_t *wik, *wiq; const float *gq, *gk, *giq, *gik; float *qfull, *kcur, *vcur, *iraw, *qidx, *qcur, *tail, *dead, *pooled, *snap; int32_t* bpos;
    int8_t *kq, *vq; uint16_t *ks, *vs; int32_t* table; int8_t *hkq, *hvq; uint16_t *hks, *hvs; int32_t *sblock, *sstamp, *sref, *mctl, *mblock, *mslot; const int32_t* mtab; int n_slots, max_blocks, max_cells;
};
constexpr int kProg2N0 = 0, kProg2U0 = 2, kProg2CB = 21, kProg2Step = 32, kProg2MaxBlocks = 65538;   // 262,144 cells
bool rdna_prog2_on();
int rdna_prog2_begin(void* stream);                                          // a capture's layer table (-1: none left); zeroes the program's counters on the stream
void rdna_prog2_layer(int tab, const LayerProg& p, const LayerFfn& f, const LayerQsa* q);   // recorded on the host; q: null for a GDN layer
void rdna_prog2_run(int tab, int T, int s0, int s1, bool commit, const int32_t* step, void* stream);   // step: T x {position, cells, blocks, width}, device
void rdna_prog2_keep(const int32_t* keep, void* stream);                     // after a window: *keep of its tokens stay in the GDN layers' logs
void rdna_tail_commit(const float* raw, long long stride, const int32_t* keep, const float* const* snap, float* const* tail, int n, void* stream);   // the same for the QSA indexers' tails
void rdna_prog2_fold(void* stream);
void rdna_prog2_words(long long* o);
void rdna_prog2_dump(const char* path);
long long rdna_prog2_lognan();
void rdna_prog2_statenan(long long* o);   // DIAG: non-finite GDN state values and summed log gates, the log's count and next position (synchronizes)
std::string rdna_prog2_nanreport();   // DIAG: " L<layer>:s<state>/h<halfs>/g<log>" non-finite counts by GDN layer (synchronizes)   // DIAG: how many non-finite values the GDN logs hold, every slot (synchronizes; -1: no program)   // DIAG: the GDN states, half copies, logs and the n-gram ring the next window reads, raw (synchronizes)   // DIAG (gibberish 2026-12-10): o[0..1] the GDN log's count and next position, o[2..4] the waiting window's words (width, commits run, last wait), o[5] the host's ticket (synchronizes)                                          // the logs into the states, before anything else reads them
void rdna_prog2_prof(int T);                                                 // a profiling build (LP_PROF, STRATA_P2_PROF=1): takes a finished window's job times
unsigned rdna_prog2_error();                                                 // nonzero: a program gave up at a gate (reads the card)
void rdna_prog2_test();                                                      // the next window loses a group (STRATA_TEST_GROUP=N: every N-th; builds with LP_PROF)
bool gstamp_on();                                                            // STRATA_GSTAMP=1: the card's clock at named points (gstamp), medians a request (gstamp_report)
void gstamp(int id, void* stream);
void gstamp_report();
void hstamp(int id);                                                         // the same on the host's clock (one thread)
void rdna_gate_words(uint32_t v);                                            // STRATA_PEER_GATE: the gate rows' doorbell and flag (0 before a window, a value past every ring to let everyone go)
void rdna_prog2_tail(const void* p, size_t n);                               // STRATA_PF: what is read right after the last layer (the head's 2-bit copy)
bool rdna_prog2_final(int tab, int last, const float* norm, float* mixed, void* xq);   // the final mixer as one more layer that ends at its first read (kProg2U0): STRATA_KD's output_hc_down / up blocks; false: there are none
bool rdna_prog2_ple_on();                                                    // STRATA_KD holds the n-gram block's key and value (blk.1.ple_key / ple_value): the program runs the block itself (STRATA_PLE_PROG=0: not)
void* rdna_prog2_ple(int tab, float* hist, const float* gk, const float* gq, const float* gc, const uint16_t* cw);   // ... for this table: where the window's n-gram embeddings go as q8_1 (or null); its history lives in the program, and rdna_prog2_fold writes `hist` back
bool rdna_prog2_ahead(const uint32_t* go, uint32_t ticket, void* stream);    // behind_spin that first reads the next window's first weights (STRATA_PF0); false: off
bool any_init();                                                             // STRATA_ANY: a window launched before its tokens are known (rdna_mmvq.cu).  On the current device, outside any capture
const int32_t* any_width();                                                  // its width, on the card (null: not set up)
void any_wait(void* stream);                                                 // its graph's first kernels: the program's counters, then the wait
void any_done(void* stream);                                                 // a commit graph's last kernel: one more commit has run
void any_arm(uint32_t commits);                                              // before its launch: the commits that must have run before it starts
bool any_go(int T, bool wait);                                               // its width (0: called off); wait: until the card has taken it (false: it had given up)
void rdna_prog2_formats(int* f);                                              // the dense matrices the decode program reads, as ggml types: [0] qkv and z, [1] the outputs and the shared gate and up, [2] QSA's q k v, [3] the shared down, [4] the hyper-connections (0: int8 rows)
void rdna_prog2_sync();                                                      // after a capture: the tables it recorded go to the card
}  // namespace strata::kernels
