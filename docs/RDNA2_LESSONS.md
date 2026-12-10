# RDNA2 lessons from a fast MoE decode on consumer cards

These notes come from the `rdna2-leap` branch of github.com/Stickman803/Strata, a fork of the MIT-licensed Strata engine (github.com/Niko1221/Strata). See `docs/RDNA2_LEAP.md` on that branch for how to build and run it. This file holds the lessons, not the instructions.

## What was built

The target was Qwen4-35B-A3B (a mixture-of-experts model, about 3B active parameters per token) decoding on two consumer cards under Windows:

- Main card: RX 6700 XT, 12 GB, gfx1031, 40 CUs, 96 MB Infinity Cache, PCIe 4.0 x16 straight to the CPU.
- Helper card: RX 6600, 8 GB, gfx1032, 28 CUs, 32 MB Infinity Cache, in a chipset PCIe 3.0 x4 slot (about 3.2 to 3.5 GB/s of useful link in our tests).
- CPU and memory: Intel i7-14700K, DDR4-3200.
- OS and stack: Windows 11, HIP through ROCm for Windows, drivers in WDDM mode.

Decode on this pair went from about 94 to about 328 tok/s. That is an agent-style workload with speculative decoding, so read it as a range, not a constant. The same notes show the speed depends on the text (code and tool calls run faster than free prose).

The jump did not come from one trick. It came from removing, in order: launch overhead, load-instruction limits in the GEMV kernels, per-token width cost, and the CPU in the decode loop. Each fix made the next one visible.

**Convention.** "6700 XT" and "6600" below always mean the two cards above. A number without a card name was measured on the 6700 XT. Numbers marked **[estimate]** were not measured. Everything else was measured on this rig. We did not search for prior art, so we make no claim to be first at anything. We only say what we did.

## 1. Measure honestly

Most of the early time went into fooling ourselves. These habits fixed that.

- **One run is noise.** The same configuration gave 38 and 78 tok/s within 15 minutes. Fresh engine starts varied up to 2x. Alternate A/B/A/B, run at least three times, keep a control in the same sitting, and use the median.
- **With speculative decoding, compare milliseconds per window at equal window width,** not tok/s. Each arm drafts different text, so tok/s mixes the model with the kernels. A switch can help wide windows and hurt narrow ones, so look at stage time as a function of width, never one average.
- **The machine is never idle.** Media transcodes, screen capture, other jobs, a desktop redrawing at 144 Hz, even a chat app's redraws all take GPU time. We saw a chat app's redraws use 31% of the 6700 XT 3D engine. Read the per-engine GPU counters before each timing run.
- **Verify a switch actually engaged** before quoting its number. We hit: defaults gated by architecture that returned an empty table for gfx1031; a flag the server silently replaced; a feature compiled out on HIP; a table limit (640 entries against 740 tensors) that disabled a feature without a message; and a binary copy that failed because the old exe was still running. Check a log line, a VRAM counter, or `strings` on the exe.
- **A device flag can be wrong without any error.** In one case the check `if (peer_device >= 1)` meant the second card never opened when the main card was HIP device 1. Every "two-card" number from before the fix was really one card. Check that the data is on the card you meant, with memory counters.
- **Estimates ran 2 to 5x too high** (a link cost guessed at 700 ms measured 140 ms; a read-ahead guessed at 0.9 ms measured 0.5 ms). Fly the crude version and measure.
- **Profile again after every win.** The round shrank from 20.6 ms (window only, early) to about 8 ms (window, draft and gap). Costs nobody had looked at, such as the drafter and the gap between rounds, became the biggest. One millisecond was 5% at the start and 12% at the end.
- **Test in the real loop.** A coding agent with a 32K context and a 17K system prompt compacted 31 times in 30 turns while a one-line "reply OK" test passed.
- **Compare quality against the original model, not the version in use.** Better rounding looks like drift from the old rounding.
- **Quality meter.** We measured KL divergence of forced-token logprobs against a reference. Mean KL is a tail statistic (the top 1% of tokens carried 26% of it). Report median, trimmed mean and mean. In a MoE, rounding one early layer flips router choices later, so free KL falls only about 1.25x per halving of weight error. If you force the router to the reference's choices ("held picks"), KL becomes linear (4x per halving) and tells you what bits cost. Use held-picks KL to decide where to spend bits.

## 2. RDNA2 facts that mattered

### Memory floors

- Plain reads: 346 to 364 GB/s on the 6700 XT (spec 384), 207 to 214 GB/s on the 6600 (spec 224).
- Compute re-reads served by Infinity Cache: 880 to 955 GB/s for 8 to 80 MB working sets on the 6700 XT (727 at 96 MB, about 340 past 128 MB). About 620 to 720 GB/s up to 32 MB on the 6600.
- At 1 byte per weight, 1 MB per layer takes about 2.9 us on the 6700 XT.
- Compute the floor (bytes divided by bandwidth) before you write a kernel. When a kernel runs far above it, find out why before doing anything else.

### The GEMV was load-instruction bound, not bandwidth bound

The engine's stock quantized GEMV kernels (`rdna_mmvq.cu`) ran at about 5% of dot-product peak and cost about 0.5 ms per extra window token on the output head. A CU takes about 4 lane addresses per clock whatever the load width. The stock kernels reloaded each column's activations in every sub-block, and the CUDA interleave they rely on is compiled out on HIP.

What worked ("sideways" kernels, `STRATA_SIDE`):

- Hold the activations in registers (about 10 per token). Do not reload them.
- Each lane takes 32 four-bit weights with 16-byte loads straight from the GGUF layout. No repacking.
- One wave covers 1,024 input columns and walks down 16 to 32 rows. Partial sums meet in LDS.
- Scale rows per workgroup with matrix size. Small matrices starve CUs otherwise.
- Q6_K blocks are 210 bytes, which is 2 mod 4, so loads are not 4-byte aligned. Load aligned-down and use `__builtin_amdgcn_alignbyte`. The -32 offset folds into a `v_perm_b32` lookup. `v_perm_b32` also does 16-entry byte lookups, which gave a mask-free IQ4_XS decoder.

Lab results on the 6700 XT, milliseconds at 1 / 4 / 8 tokens per pass, old kernel to new (byte floor in brackets):

| Matrix | Old | New | Floor |
|---|---|---|---|
| Output head, Q6_K | 1.80 / 2.11 / 2.50 | 1.18 / 1.21 / 1.25 | 1.15 |
| Attention qkv, Q5_K, 30 layers | 1.40 / 2.18 / 3.32 | 1.13 / 1.17 / 1.20 | 0.95 |
| IQ4_XS | 1.36 / 2.22 / 2.25 | 0.98 / 0.97 / 1.07 | 0.73 |
| Q4_K | 1.26 / 1.88 / 2.90 | 0.98 / 0.98 / 1.09 | 0.78 |
| Q8_0 | 0.90 / 0.89 / 1.59 | 0.84 / 0.87 / 0.91 | 0.73 |

The point is the shape: **cost became flat in window width.** That is what makes wide speculative windows pay. Before these kernels, verification cost about 11 ms plus 3.4 ms per token (so a perfect drafter capped near 195 tok/s). Make the per-token verify cost flat first, then widen windows. Engine peak went from 148 to 177 to 197 tok/s from this change alone. The expert kernels were already at the byte floor, so rewriting them changed nothing in the engine.

### Instruction cache is a budget

The instruction cache is 32 KB per WGP. Cold straight-line code costs about 0.125 us per KB when hot, 0.29 from L2, 0.5 from Infinity Cache, 0.86 from VRAM (4 KB cold took 14.2 us on a busy bus). Unrolling hurt: a 74 to 128 KB unrolled body with spills became rolled loops with tournament sums in 28 KB, and a layer went from 162 to 133 us. Tactics that helped:

- Phases as real functions (`noinline`, `minsize`, `not_tail_called`, `static`) keep register allocations apart.
- 32-bit offsets on uniform bases instead of 64-bit address math.
- Put counts in a control word, not in an inlined switch.
- Rehearse cold code: run a rarely used phase once on stale data before it matters.

### Registers and the compiler

- VGPRs allocate in steps of 16 (wave32). Up to 160 fits 6 waves per SIMD, 192 fits 5, 256 fits 4. A kernel at 228 to 256 VGPRs fits one 8-wave group per CU, so work that needs more groups than that deadlocks. Read `--save-temps` listings.
- Always set `__launch_bounds__`. Without it the compiler caps at 128 VGPRs and spills. A large scratch spill inside a captured graph hung for 2 s and then reset the driver.
- `-Rpass` prints nothing for HIP device code here. Read `.amdhsa_next_free_vgpr` and `.amdhsa_private_segment_fixed_size` from the `--offload-device-only -S` listing.
- **Inline-asm loads are untracked.** The compiler can reuse the target register while the load is still in flight, even with a `"+v"` operand. A late load overwrote half of an address and hung the 6700 XT. Put the whole loop in one asm block that begins and ends with `s_waitcnt vmcnt(0)`, then check the listing for hazards with a script.
- A volatile LDS read through a generic pointer becomes a flat load, which waits for all earlier vector loads. Poll LDS with `ds_read_b32` in asm.
- A load inside an `if` creates register copies at the merge. Load unconditionally from a dummy offset instead.
- A `noinline` call waits for all outstanding loads. Vector loads return in order, so requesting everything up front stalls all arithmetic.
- `fmaxf` adds canonicalizing instructions (use `v_max3_f32`). Use `v_add_nc_u32`, not `v_add_u32`. The global-load immediate offset is 12 bits signed. For "illegal VGPR to SGPR copy", use asm `v_readfirstlane_b32`.
- `ds_add_f32` (LDS float atomic) runs one lane at a time, about 65 clocks per wave instruction even without conflicts. Use integer sums, separate LDS slots, or a small tree. Global float add is also unavailable.
- bf16 projections with more than 5 rows ran 4x slower per byte. Split them.
- `hipMemset` on device memory is asynchronous.
- Two groups on one WGP: the first launched gets the ALUs first. Give the older group more work. A full-card launch of exactly one group per CU pair landed identically every run in our tests (group g and g+20 shared a WGP), so roles can be fixed without claim counters. Fall back to claims if the groups do not all arrive.

### Scalar loads as a cache tool

A scalar load (`s_load_dword` into an SGPR the compiler never uses) pulls a 128-byte line into Infinity Cache nearly free from compute-bound waves. Scalar streams stall on every miss, so a vector read-ahead (one `global_load_dword` per lane per 128-byte line of the next tile, into a dead VGPR) lets the scalar loads hit. For one int8 GEMM this took a phase from 145 to 95 ms.

## 3. Resident programs under WDDM

Decode through hundreds of small dependent kernels is launch-bound. Fusing a whole 40-layer window into one resident program took the window graph from about 1,561 to 1,933 kernels down to about 12 launches. The 6700 XT window went from 20.6 to 15.3 ms.

### Why launches are the first wall

Measured on both cards:

- Kernels inside one submission start about 1.4 us apart.
- Separate submissions on one stream start 60 to 165 us apart (225 us at the start of a window).
- Launch to first store: 26 to 36 us if the queue was recently busy, 142 us after 200 us idle.
- Last store to `hipStreamSynchronize` returning: 18 to 19.5 us.
- A kernel spinning on a host flag starts 1.7 to 1.8 us after the flag opens.
- A device-to-host `hipMemcpyAsync` node in a graph costs about 0.2 ms. Copying with a kernel into mapped host memory cost 4 us instead of 212 us.
- Two streams do run concurrently, and a queued second submission on another stream starts in 12.5 to 34 us versus 108 to 164 us on the same stream. Traps: HIP deals streams out to compute engines in turn, so two streams may share one (create streams until a probe shows overlap); the null stream shares an engine too, so a plain `hipMemcpy` can sit behind a waiting kernel (we saw 50 ms hiccups).
- The first launch of a captured graph takes about 60 ms; later ones about 0.1 ms. Run it once, empty, during start-up, or any deadline in the first answer expires.

### Windows may run only part of your launch

WDDM can make only some of a launch's workgroups resident (display preemption at workgroup boundaries). A persistent kernel whose groups wait on groups that never started hangs until the driver resets (TDR, which triggers on any dispatch over about 2 s). Fixed-role persistent kernels stalled at 5 tok/s and hit TDR. Do not change TdrDelay or TdrLevel: TdrLevel=0 turns a recoverable reset into a freeze.

Rules that made it survive:

1. **Work-claiming.** Split each phase into jobs taken from an atomic counter, claimed one phase ahead. A group stuck at a gate takes unclaimed jobs, so a half-resident launch still finishes. The claim itself must be the end test (`job = claim(); if (job >= J) return;`). Never "look first". Nothing a wave reads by itself (scalar loads, clocks) may steer group control flow; only thread 0's value through LDS.
2. **Start the next phase's weight loads before waiting at the gate.**
3. **Poll gates through the scalar path** (`s_load_dwordx2 glc dlc`, then `buffer_gl1_inv` / `gl0_inv`) so polls do not queue behind vector loads. An LDS-only barrier is `s_waitcnt lgkmcnt(0)` plus `s_barrier`. End a job with `s_waitcnt_vscnt null,0`, a barrier, then the atomic.
4. **Give every window a deadline by the clock, not by a count of looks.** A count of 4,000,000 looks became a 27 s hang. One place watches the clock (the gate, every 1,024th look, 1.3 s). It sets a stop word and tells the host. Every other wait checks that word every 256th look and leaves. Each wait must look for itself: setting all counters to "done" instead hung the card twice for 28 s. The host then reruns the window (nothing was committed). Now an answer pauses 1.3 to 1.9 s instead of hanging about 27 s, at a cost of 0.05 ms per window at widths 1 and 2. To test it, make one group vanish every Nth window: 3 of 3 runs recovered.
5. **Allocate before graph capture.** Anything a captured graph takes by value (pointers, sizes, environment settings) is frozen at capture. Zero the control block with one memset node at graph start.
6. **One kernel per shape** (a template argument). One kernel switching over eight inlined widths was 0.1 to 0.3 ms per window slower. If the width is unknown at launch, launch all of them and let the wrong ones return at once (about 2 us each).
7. **Keep code under 32 KB per hot path** (section 2).
8. **Do not poll a flag in host memory, or on the other card, as fast as you can.** Such a load holds up the other loads on its compute units (about 0.06 ms per window here). Read the clock between two polls.
9. A spinning wait with no escape and no error word can hold a hardware queue and deadlock.

Profile with in-kernel clock stamps per job, not host timers.

### A scheduling bug worth knowing

Claiming before waiting made early groups hoard jobs, and the 6600 sat idle for half a layer. Separately, the group that rang the doorbell claimed the down-projection's job 0 and then waited for the peer every layer (about 13 us per layer). Remapping the job order fixed it. Width 1 / 4 / 8 round times went 8.1 / 11.44 / 16.51 ms to 7.9 / 10.73 / 15.61 ms on the 6700 XT. Fixed crews then took widths 1 to 8 from 7.78 to 14.89 ms down to 7.52 to 14.58 ms.

## 4. The Infinity Cache is a tool you can drive

- Waves that wait at a gate can read the next phase's weights ahead, in 4 KB chunks (one volatile dword per 128-byte line), into L2 and Infinity Cache. This only adds loads and cannot change results. It gave about 0.5 ms per window on the 6700 XT with 24 MB of read-ahead (6 MB and 60 MB were worse). A first figure of 0.9 ms was wrong because the control run was busy. Re-measure your control.
- **Do not put too much in flight.** Read-ahead must not queue in front of the working loads. Widths 1 to 4 p10 window time was 6.52 / 7.20 / 8.09 / 8.81 ms with two loads in flight, and 6.30 / 7.01 / 7.84 / 8.53 ms with one. Four in flight was worse again. An accidental flat LDS poll had held the old loop at one in flight, so deeper had never really been tested.
- After about 50 us without memory traffic, the first access costs 6.6 to 7.5 us.
- A pre-submitted kernel that streams 40 MB of next-window weights into Infinity Cache while it waits for a go word also helps (section 8).
- Cache read-ahead only helps while the bus has room. The 6700 XT bus was 73 to 81% busy in this workload. Loading likely experts early did nothing at any width (see dead ends).

## 5. Int8 GEMM without matrix cores

RDNA2 has no matrix units. Prompt reading used `v_dot4c_i32_i8`. Peak figures from our probes: about 2.57 G vector ops per second per SIMD on the 6700 XT (2.49 on the 6600); int8 peak 26.4 T MAC/s on the 6700 XT and 17.8 T on the 6600.

The best shape we found:

- Weight rows resident in VGPRs as int8 (one lane per row).
- Activations loaded with `s_load_dwordx16` and broadcast through SGPRs.
- Two LDS buffers.
- Hand-written assembly reached 17 to 19.6 T MAC/s on the 6700 XT. The same design in HIP C++ reached 12 to 13.4, because the compiler stalled on each scalar load. For comparison, rocBLAS reached about 9 and the old expert path 5.6.
- Scalar loads return out of order. Only `s_waitcnt lgkmcnt(0)` is safe. Invalidate with `s_dcache_inv` at group start.
- Prompt attention written for RDNA2 was about 6x the old path (the stock path was CUDA-only).
- Prompt reading end to end went from about 1,250 to 2,163 tok/s on our agent test prompts on the 6700 XT with the 6600 helping.
- With one row per lane, the scalar path supplies 4 bytes per dot instruction. Two rows per lane (each streamed dword feeds two dot instructions) reached 72 to 75% of int8 peak for the qkv and up projections. The down projection with one row per lane reached 49%. A two-row down prototype with 17 waves and 52 KB of LDS dropped to one workgroup per WGP and only tied the baseline (88.4 vs 88.2 ms). Keep workgroups at 12 waves or fewer and LDS at 32 KB or less so two co-reside.
- For one-sided activations (after GELU, values are at least -0.17), code them as u8 with an exact zero point, feed code minus 128 to the signed dot, and add (128 minus zero point) times the weight row sum, computed once per row. No error added, and all 256 levels are used.
- A fixed softmax reference instead of a running max saves a rescale per tile but needs an overflow guard. Without one, exp2 overflowed and rows came out NaN, but only on small pictures with few tiles.

## 6. Two GPUs on Windows

### Flush your queues

HIP on Windows batches work. A wait on a flag that the other card should set can spin forever, because the other card's work never left the host. Call `(void)hipStreamQuery(stream)` (or `cudaStreamQuery`) right after queueing anything another device or the host will wait on. The PAL layer also leaves the last 256 or fewer graph commands unflushed until a query (reported upstream in ROCm's rocm-systems repo as issue 17666).

The symptom is progress in exact multiples of a timeout (1.2 s in Strata), 0.1 tok/s, and coherent output. In Strata the missing flush was in the peer path (`PeerExperts::finish()`, `launch()`, `launch_window()`). One line fixed it, and warm-up went from 52 s to 0.5 s. This went upstream as Niko1221/Strata PR 8688 (the flush) and PR 8694 (primary-device handling for the peer card).

### No card-to-card path between a 6700 XT and a 6600

We tested peer writes directly. `hipDeviceCanAccessPeer` returned 0. Vulkan maps either card's whole VRAM for the CPU (write-combined: writes 2.8 GB/s on the 6600, 9.5 GB/s on the 6700 XT; reads about 0.2 MB/s and 3 MB/s). The other card accepts that pointer (`hipHostRegister` with Mapped, Vulkan host import), but the first launch that uses it never starts, because Windows cannot make those pages resident. No reset, no crash; killing the process clears it. The IoMemory flag is refused, the driver reports foreign mapped memory as not importable, OpenCL's persistent-memory map is a RAM staging copy, D3D12 cross-adapter heaps are system memory, and OpenCL reports no P2P devices. We did not test whether two identical cards with AMD's multi-GPU switch behave differently.

So all traffic goes through pinned host memory. A flag ping-pong costs about 2.8 us round trip once flushed. Rules for host memory traffic:

- Write in lines of 64 bytes or more. Scattered 2-byte stores cost one packet each.
- Issue PCIe reads all at once. A 4 KB write took 0.6 us on both cards. A 4 KB read took 2.7 us from the 6600 and 1.2 us from the 6700 XT.

### Send the helper work, not data

The 6600 sits behind a x4 chipset link. Anything that moves weights across that link loses:

- Spilling experts to the 6600 from the main card's side was about 6x slower.
- Helper-cache modes and layer splits lost. llama.cpp with tensor split on the two cards ran 23 to 24 tok/s against 27.5 on one (35B-class model).
- A layer split across the mixed gfx1031/gfx1032 pair gave non-finite logits.
- Stock per-layer peer launches ran 54 to 83 tok/s, below one card, because they make 40 WDDM round trips per step.

What worked ("hybrid autonomous peer"):

- The 6600 keeps its own share of the experts resident.
- The host queues **one submission per verify window** on the 6600. Its first kernel waits on a doorbell word in mapped host memory that the 6700 XT rings once it knows the router's choices.
- The 6600 plans from its own residency table, runs its experts, and scatters rows into mapped host memory, then raises a flag.
- The CPU computes only experts that sit on neither card (2 to 3% of picks) and raises its own flag. The 6700 XT joins both.
- The result is exact (no expert is skipped). One card went from 107-112 to 129 tok/s median on short code tasks, and agent jobs went from 85 to 94. A width-6 verify window went from 51 to 28 ms, and width 8 from 88 to 37 ms.
- **Reduce before crossing the link.** The 6600 weights and sums its experts per token and sends one 8 KB row per token, not one per routed expert (`STRATA_PEER_SUM`).
- **Keep the helper busy.** At first it idled about 150 of 230 us per layer. A resident program on the 6600 (`STRATA_PEER_PROG`) reached 207.7 tok/s in that mode with 0.7 to 1.4 ms per window.
- **Let it guess ahead.** The 6600 predicts its own next-layer experts using an int8 ridge map from layer l-1's expert input to layer l's router logits. Named-ahead fraction went from 70 to 94% at width 1 and from 50 to 65% at width 8 (0.3 to 0.4 ms).
- A shared expert, or part of qkv, on the 6600 saved only about 0.13 ms or 3 us per layer. Not worth the handoff.
- Keep a failure path. If the helper misses a deadline, drain it and rerun the window. In testing, 16 of 16 answers with dropped helper windows finished about 1 s late instead of failing. That recovery is not in the upstream-facing branch.

### Other multi-GPU facts

- **Device numbering moves.** HIP order flipped after a reboot, HIP order is reversed against Vulkan, and Vulkan indices changed within one boot (one run landed on the Intel iGPU at 6 tok/s). Windows ROCm ignores `HIP_VISIBLE_DEVICES` reordering (it only filters). Pick by name every launch and confirm with memory counters.
- Know where the display lives. Put side monitors and background apps on the integrated GPU (a per-app GPU preference in the registry does this) so they do not take VRAM from the compute cards.
- Hung card, no reboot needed: `pnputil /restart-device` on that card's instance ID brought a hung 6700 XT back in about 8 minutes (after "unspecified launch failure" at every process start).

## 7. Windows VRAM and memory traps

- **VRAM spill is silent.** Past the budget WDDM pages to system RAM with no error, and speed halves or worse. Spilled memory stays in RAM after the card frees up. The 6700 XT's usable budget was about 11,474 of 12,272 MiB. `hipMemGetInfo` only subtracts your own process's allocations. Check the "GPU Adapter Memory" and "GPU Engine" performance counters by adapter LUID. `AdapterRAM` saturates at 4 GB.
- **Leave headroom for whatever starts later.** In soak testing, a second program pushed 470 MB of the engine out of the 6600. Windows never brought it back, and every round stayed 40 to 60% slower until reload. Keeping 570 MB more free cost 0.2%. Strata wants at least 1 GiB free.
- **Desktop VRAM** (`dwm.exe`) holds 0.9 to 1.4 GB and grew to 4.2 GB after a model overfilled the card. Restarting it freed little useful memory (mostly already paged out), so it gave no speed.
- Engines died silently (exit 0xC0000409) when the Windows commit limit (RAM plus pagefile) ran out. Model arenas that are pinned (tens of GB) must fit beside everything else.
- Pinning can fail partway and silently fall back to staged copies. Make the engine refuse to start if the arena is not whole.
- Large pages succeeded only on the first load after sign-in.
- Children of a scheduled task start at below-normal priority and land on E-cores. Beside a heavy CPU job one engine did 6 tok/s at below-normal against 50 at above-normal; on a quiet machine there was no difference.
- Windows Defender scanning a memory-mapped model halved speed. Exclude the model folder.
- Memory-mapped weights from a SATA disk added 33 s to time-to-first-token. Load into RAM or use NVMe.

## 8. MoE experts and pinned RAM

- **Fitting is the cliff.** A MoE with experts in DDR4 beat a dense model that almost fits (35B-A3B 12 to 13 tok/s against a 27B dense model at 4, llama.cpp, one card). With experts in RAM expect about 20 tok/s at 3B active **[estimate]**. A smaller quant buys nothing while the experts still stream from RAM.
- **Measure the spill point.** On the 6700 XT the expert step went from 2.73 to 4.17 ms past about 3,700 expert slots on this model.
- **The GPU can read pinned host RAM directly.** Pin the whole expert arena once, at fixed addresses (here 17.45 GB), and have the resident program read a missing expert straight over PCIe. A 1.7 MB expert at about 25 GB/s from a shader on the x16 card takes about 68 us, hidden behind the gate/up and down phases. This removed the CPU from the decode loop: 150 to 182 tok/s on a busy PC, exactly (an earlier mode that masked off-card experts was lossy, KL 0.0436).
- **Add a read-through cache** (`STRATA_RT`): an expert fetched from RAM stays on the card, evicted by LRU. We simulated policies on 1,518 recorded windows of router picks first. Result: RAM experts per width-4 window 9.6 down to 2.8. On the real engine, wide windows ran 4 to 8% faster and off-card picks fell from 0.79 to 0.38%, with identical KL. The cause it attacks: one RAM-fetched expert's gate/up jobs take 70 to 125 us and stall that WGP's other vector loads.
- **Simulate on recorded picks before building.** Eviction rules, loading experts early, looser accept rules and skipping small experts were all rejected this way, in minutes.
- **Adaptation matters.** On a different model, freezing the hot set dropped speed from 38 to 12 tok/s. Cold-cache numbers (34% hit) are not the setting's speed (83 to 90% warm).
- **Next window launched ahead** (`STRATA_ANY`). While the draft runs, the host launches the next round's window, draft and commit on a second queue without knowing the width. Its first kernel waits for the last commit, streams 40 MB of weights into Infinity Cache, and ends when the host writes the width and tokens into a mapped box. Draft end to next window's first kernel went from 400-424 to 83-151 us on the 6700 XT, about 0.2 to 0.3 ms per round. It falls back after 60 ms. Ordering matters: **launch the waiting kernel while a program already fills the registers, not before**, or it takes the card first and keeps the program's groups out (27.4 vs 16.9 ms).
- **Lazy recurrent state.** For a gated delta-net layer, a window reads the old state once and appends keys and deltas to a log. Keeping a token moves a count. Lab error 1.7e-4; commit became free and the draft step went from 2.32 to 1.54 ms.
- **Fewer bytes still win.** Per window on the 6700 XT, GPTQ-rounded dense weights in Q5_K cut fixed bytes from 1,765 to 1,392 MB (-0.8 ms at widths 1 to 4, room for 333 more experts). On one gfx1031 path, hyper-connection weights silently ran in BF16 (about 640 MiB per window) because an auto-enable skipped the arch; int8 took that stage from 4.3 to 3.3 ms. Each bit less per weight is about 4x squared error, and GPTQ was worth only about 0.2 to 0.4 bit. Do GPTQ in the engine's own GGUF formats so no new kernels are needed. GGUF may reorder tensors against the Hugging Face model (we saw row and column reorders in the recurrent layers), so reorder Hessians the same way and read every block back through a dequantizer.

## 9. Speculative decoding notes

- It pays when accepted tokens per round exceed the round's cost in single-token units. A miss is not double work. Make the verifier's per-token cost flat first, then widen.
- The model's own drafter beat generic ones. Here the drafter reads taps from inside the target and fills a block at once. It beat the built-in multi-token head (71 to 77 tok/s at 2 tokens, one card). N-gram speculation lost on another model (103 to 112 against 195). Use the head that belongs to the exact model variant.
- **Check the drafter's inputs match training.** The prompt path in the engine captured a different tap than decode did, which cost 11% of accepted tokens at prompt time. Aligning them took agent-shaped 2 to 4K prompts from 2.47 to 2.78 tokens per window and 150 to 164 tok/s.
- Check the log shows the pack you meant to load. A server layer silently replaced our window and confidence flags, and ignored one drafter argument, so a day of threshold sweeps ran the stock drafter.
- Train and test on traffic sampled the way real use is (here thinking mode, temperature 1.0, top-p 0.95, top-k 20). Templated held-out sets oversell. Measure the ceiling first by replaying a perfect drafter over recorded logits.
- Fine-tuning on local traffic helped (gate 163.2 to 189.2 tok/s). Tool-call text is learned from tens of thousands of tokens; free reasoning text barely moved.
- **Searched output head.** The vocabulary head here has 248,320 rows. A 2-bit plane (121 MiB, built at load in 0.6 s) screens rows, an exact Q6_K pass rescoring the candidates, and the whole sampler chain runs inside the window graph. Lab 0.35 to 0.40 ms against 1.15 ms for the full head plus 0.08 for argmax plus a second submission; 1.0 to 1.6 ms off each sampled window, 131 to 150 tok/s. On 6,435 real rows, no pick differed and 10 top-20 lists missed one token (3.7e-6 mass). So it is an approximate search with an exact pick in practice, not provably exact. We later found it lost a top-20 word in 1.1% of rows on multilingual text. Always scoring the 2,048 rows with the greatest length exactly brought that to 0.16%, with no time cost. **Test any change to the word search on many languages, not English alone.** Penalties and logit bias fall back to the full head.
- Do not judge by tok/s or tokens per window alone. Lossy accept rules inflated thinking length. Score tokens to a correct answer.

## 10. Dead ends

Numbers are on the 6700 XT and 6600 pair unless stated.

| Idea | Result | Why |
|---|---|---|
| Layer split across the two cards | Prefill 1,304 to 509-650 tok/s, non-finite logits | WDDM round trips, serial stages |
| Stock per-layer peer mode | 54 to 83 tok/s, below one card | 40 round trips per step |
| Persistent kernel with fixed roles | Stalls, 5 tok/s, TDR | Partial residency; cured by work-claiming |
| Pre-submitted draft kernel launched before the program | 27.4 vs 16.9 ms | It took the card first and kept program groups out |
| One kernel switching over all widths | 0.1 to 0.3 ms per window slower | Each phase lost a little; use one kernel per width |
| Bundle of CUDA-tuned micro-fusion switches | Prefill -35% | Tuned for CUDA, hurts RDNA2 |
| rocBLAS tuning, packed Q8/Q6 | Nothing measurable | Eats VRAM |
| Draft trees (7 to 16 nodes) | +11 to 26% accepted offline, no speed | Each verify row costs 1.0 to 1.2 ms and a branch needs recurrent state |
| Second refinement pass over the draft | 3.33 to 3.27 of 7 | Reads stale tokens |
| Bigger drafter | Not worth it **[estimate]** | Needs +12% tokens per +1.2 ms |
| More drafter data for thinking text | Equal to stock | A 5-layer drafter was at capacity |
| Lower temperature / lossy accept | 3 to 6% / answers up to 1.54x longer | Not the lever |
| 3-bit and 3.25-bit experts, learned 3-bit levels | 3.4x squared error (bar was 1.3x) | Each bit is 4x error |
| Symmetric 4-bit dense, plain Q4_K dense | 9.1 to 8.1 ms but KL 0.133 | Grid too poor; use GPTQ on the ggml grids |
| Skipping experts (`ROUTE_TAIL_SKIP`) | +7 to 12 tok/s, KL 0.0126 at 7 | Lossy |
| 6700 XT loading its likely experts early (3 ways) | Nothing, or 0.1 ms worse | Last window's picks repeat 74% (width 4), 85% (width 8), 47% (width 1) and idle waves load in time, but the bus is 73 to 81% busy |
| Hot-expert promotion to the main card | Flat | Split already balanced |
| Shared expert or QKV share on the 6600 | 0.13 ms / 3 us per layer | Not worth the handoff |
| Reading experts in place from pinned RAM during prompt reads | Gate/up 3 to 4x slower (34K tokens: 2.3 to 8.4 s) | A GEMM rereads each weight tile over PCIe; stage them |
| Requesting all rows at once, interleaved rows, double-buffered dense rows | Worse or zero | Already bandwidth-bound |
| Head search by clusters or fewer dimensions | 1 to 2% / 0.04 to 1% mass lost | The 2-bit plane loses 0 from 1,000 candidates |
| Head codes fitted to English traffic | Good on English, lose the best word in 0.1 to 1% of rows in other languages | Fitted to the sample |
| 6600 minimum-clock pin; restarting the desktop manager | Clock 2,170 to 2,520 MHz, ~300 more experts; no speed | Memory already paged out |
| Tuning a window-width threshold on a fitted rule | 340.9 vs 341.4 tok/s for a plain threshold | The drafter's confidence is uniformly too high, which a plain threshold already absorbs |
| Several async-launch and flush-interval switches | Flat or worse | |

Known issues we hit in upstream Strata and did not fix: a hard-coded K=10 in the remote-expert optimizer (this model routes 8), so do not use it; `--layer-split` refused with a non-zero primary device; `STRATA_FUSE_WAIT` and the PCIe-balance waits have no escape (a peer stall becomes a driver reset), so keep them off; and an autotuned arch-default table that is empty for gfx1031, so most optimizations must be turned on by hand and measured.

## 11. Build notes

- HIP on Windows: AMD's ROCm SDK for Windows plus Visual Studio 2022 and Ninja. Build for `gfx1031;gfx1032` (quote it in batch files). Prebuilt Windows ROCm zips often lack gfx1031. hipBLASLt has no gfx103x kernels, so apps that call it crash. Copy the SDK's bin DLLs (including `rocm_kpack.dll`) beside the exe or it exits silently. `HSA_OVERRIDE_GFX_VERSION` is not supported on Windows.
- Many CUDA-only or gfx11-only speed paths compile for RDNA2 and are only gated off. Read the source for the gates, force them on, then measure.
- In batch files the shell splits an argument at `=`. Pass compiler flags through an environment variable.
- Lab first: one standalone executable per kernel, with real shapes, random weights, a reference check, a sweep of batch width, and milliseconds printed against the byte floor. That gave 20-second iterations instead of 90 seconds through the engine. A float reference in Python, with each shortcut faked one at a time to price it in error, caught problems before kernels existed.
- A reference can share the bug. Our IQ4_XS nibble order was wrong in the decoder, the CPU reference and the numpy check alike, so all of them agreed (KL 0.405 until fixed, 0.0236 after). Validate new kernels against the engine's old kernels on real data.
- Write a dead end down with its number the moment it dies. Ideas come back.
