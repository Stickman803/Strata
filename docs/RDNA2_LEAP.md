# RDNA2 leap: Qwen4-35B-A3B on two RDNA2 cards

This branch is a fork of [Strata](https://github.com/Niko1221/Strata) (MIT) at upstream main `7db50583b` (2026-12-09, after v0.2.29); the numbers below were measured on the same work at `f73230dbd` (v0.2.27) and re-checked on this base (decode and prompt reading within noise), and that earlier version is kept as branch `rdna2-leap-v0.2.27`. It adds hand-written kernels for AMD RDNA2 (gfx1030-1032) that run Qwen4-35B-A3B decode as a handful of resident GPU programs per speculative window, and new int8 prompt-reading kernels. Everything is opt-in: with none of the switches below, the engine runs the stock paths.

It is a research branch, built for one pair of cards and one model. It is not a release, and it is not a pull request to Strata. The small fixes that are useful to everyone are offered upstream separately. What we learned on the way is in [RDNA2_LESSONS.md](RDNA2_LESSONS.md).

## Results

Measured on: RX 6700 XT 12 GB (gfx1031, PCIe 4.0 x16) as the main card, RX 6600 8 GB (gfx1032, chipset PCIe 3.0 x4) as the helper, Intel i7-14700K, 64 GB DDR4-3200, Windows 11, HIP from AMD's ROCm SDK for Windows. Model: Qwen4-35B-A3B UD-IQ4_XS GGUF, DFlash2 drafter, int8 KV.

| | Stock engine, best two-card setup we found | This branch |
|---|---|---|
| Six-job agent benchmark (median decode, tok/s) | 94 | 328 |
| Whole speculative round, window width 1 / 4 / 8 | 12.27 / 15.48 / 21.31 ms | 6.37 / 8.8 / 12.2 ms |
| Prompt reading (24.9K-token agent prompt) | ~1,250 tok/s | 2,163 tok/s |
| Distance to the BF16 model (KL mean, same top token) | 0.0871, 91.4% | 0.0816, 91.8% |

The quality row includes GPTQ-rounded dense weights (see *Optional files*). Speed depends on the text: code and tool calls run faster than free prose, and single runs vary by about 10%. A soak test (200 small requests, a 72K-token chat, a 93K-token prompt, killed and restarted mid-answer, ten requests at once) passed with no wrong answers.

## What is in it

All new device code is in `engine/src/kernels/cuda/rdna_*`. Hooks are in `verify.cpp`, `generate.cpp`, `dflash2.cpp`, `peer_experts.cpp` and `prefill.cpp`.

| Switch | What it does |
|---|---|
| `STRATA_SIDE` (bits) | 1 dense, 2 experts, 4 hyper-connections, 16 drafter GEMMs: GEMVs that hold activations in registers and read GGUF blocks with 16-byte loads; cost is flat from 1 to 8 tokens. 32: a GDN layer's dense half as one resident program; 64: the DFlash2 drafter round as one program; 128: whole layers as one program (needs 32). Never set bit 8. We run `247`. |
| `STRATA_ANY=1`, `STRATA_DQ=1` | Launch the next window ahead while the draft runs; the faster second drafter program. |
| `STRATA_H2=1` | Searched output head: a 2-bit plane screens the 248,320 rows, an exact Q6_K pass rescores, the sampler runs on the GPU. `STRATA_H2_CHECK=1` compares with the full head. |
| `STRATA_PF=24`, `STRATA_PF_WAVES=2` | Waves waiting at a gate read the next weights into Infinity Cache. |
| `STRATA_RR=2`, `STRATA_RT=1` | The GPU reads off-card experts straight from the pinned RAM arena; a fetched expert stays on the card (LRU). `STRATA_RT` needs `--adapt-swaps 0`. |
| `STRATA_PEER_AUTONOMOUS_HYBRID=1` | Two cards plus CPU: the helper card runs one submission per window; the CPU computes experts on neither card. Needs the peer switches below. |
| `STRATA_PEER_PROG=7`, `STRATA_PEER_SUM=1`, `STRATA_PEER_PF=12`, `STRATA_PEER_GATE=1` | The helper card as one resident program; it sums its experts per token before the slow link; it predicts its next-layer experts (`STRATA_PEER_MAP`, optional file); it computes the GDN z projections. |
| `STRATA_RG=15` | Prompt reading: bits 1 dense, 2 hyper-connections, 4 experts, 8 attention, as scalar-broadcast int8 GEMMs in assembly (17-19.6 T int8 MAC/s on the 6700 XT; peak 26.4). `STRATA_RG_CHECK=1` compares with the old kernels. |
| `STRATA_PF_PEER_TAPER` | On by default in this branch: past 4K-token prompt chunks the main card takes back part of the helper's experts (`=0` turns it off). |
| `STRATA_KD=<dir>` | Load GPTQ-rounded Q5_K/Q4_K dense weights from a folder (optional). |
| `STRATA_PRIO` | On by default in this branch: above-normal priority and Windows 11 EcoQoS throttling off (`=0` turns it off). |

The kernels assume Qwen4-35B-A3B's shapes (hidden 2048, 256 experts top-8, expert width 512, 40 layers with hyper-connections) and gfx103x wave32. Other shapes fall back to the stock paths or refuse with a message.

## Build (Windows)

Same as a stock Strata HIP build ([AMD_HIP.md](AMD_HIP.md)), with the ROCm SDK for Windows, Visual Studio 2022 Build Tools and Ninja:

```bat
cmake -S engine -B build-hip-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_GEOMETRY=q4_lite ^
      -DSTRATA_SPLIT_CARDS=2 "-DCMAKE_HIP_ARCHITECTURES=gfx1031;gfx1032" -DCMAKE_CXX_COMPILER=<rocm>/lib/llvm/bin/clang++.exe
ninja -C build-hip-win strata
```

Copy the SDK's `bin` DLLs next to `strata.exe`. On this base, upstream turns its q4 HIP paths on by itself only for some cards; set `STRATA_Q4_OPT=1` to use them on any HIP card (the RX 6600 needs it). Linux should build the same way but was not tested.

## Run

Through Strata's server (`terminal/serve`), with a config whose `env` holds:

```text
STRATA_PRIMARY_DEVICE=1 STRATA_PEER_NO_P2P=1 STRATA_PEER_DIRECT=1 STRATA_PEER_DIRECT_SIGNAL=1
STRATA_PEER_AUTONOMOUS=1 STRATA_PEER_AUTONOMOUS_FORCE=1 STRATA_PEER_AUTONOMOUS_HYBRID=1
STRATA_VERIFY_COHERENT=1 STRATA_DOORBELL_STORE=1 STRATA_PEER_HOT=0.46 STRATA_PEER_HOT_AT=5000
STRATA_HC_REQ8=1 STRATA_GR_RDNA=1 STRATA_Q4_OPT=1
STRATA_SIDE=247 STRATA_ANY=1 STRATA_DQ=1 STRATA_H2=1 STRATA_RR=2 STRATA_RT=1
STRATA_DF2_AHEAD=2 STRATA_DF2_SPIN=1 STRATA_PF=24 STRATA_PF_WAVES=2 STRATA_PF_DEEP=0
STRATA_PEER_SUM=1 STRATA_PEER_PROG=7 STRATA_PEER_PF=12 STRATA_PEER_PFT=7,8,10,12 STRATA_PEER_GATE=1
STRATA_RG=15 STRATA_ADAPT_OVERLAP=0 STRATA_ADAPT_FETCH=0 STRATA_ADAPT_LAG=2
```

and the arguments Strata's own setup writes for this model (`--pack`, `--ple-gguf`, `--expert-profile`, `--max-context`, ...) plus `--native <model.gguf> --native-dense-gguf <model.gguf> --expert-cache auto --kv int8 --prefill 8192 --vram-reserve-mib 640 --peer-device 0 --peer-reserve-mib 1060 --peer-prefill-rows -1 --spec 8 --draft-conf 0.33 --adapt-swaps 0 --peer-adapt-swaps 0 --short-read 96`, with `"drafting": "dflash2"` and the drafter pack. Device 1 is the 6700 XT and device 0 the 6600 on our PC: set `STRATA_PRIMARY_DEVICE` and `--peer-device` to your own order. With one card, leave out the `PEER` switches and `--peer-*` arguments. The log line `runs its layers as resident programs` says the programs are on.

### Optional files

- `STRATA_KD`: dense weights GPTQ-rounded to Q5_K, one file per tensor (`blk.L.NAME.weight.k5`). They cut fixed bytes per window from 1,765 to 1,392 MB (-0.8 ms a window) at no measurable quality cost. Without the switch the GGUF's own dense weights are used.
- `STRATA_PEER_MAP`: a ridge-regression map from layer l-1's expert input to layer l's router, so the helper card names its next experts (70 to 94% named ahead at width 1). Without it the helper waits for the router.
- We also fine-tuned the DFlash2 drafter on local traffic (+16% on the agent benchmark). The public drafter works; the numbers above used the fine-tune.

These files are not published yet. Open an issue on this fork if you want them.

## Limits

- Tested only on the gfx1031 + gfx1032 pair above under Windows 11 WDDM, with this one model.
- The searched head is an approximate search with an exact pick in practice (0 of 6,435 picks differed), not provably exact; requests with logit bias fall back to the full head.
- A window whose GPU groups do not all start within 1.3 s is abandoned and rerun (Windows may run only part of a launch); the answer pauses 1.3-1.9 s instead of hanging.