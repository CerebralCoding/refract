# Mote Engineering Reference (`E1`)

> **Scope & Clean-Room Boundary:** This document is an architectural and engineering blueprint derived strictly from inspecting `ddalcu/mote` (`E1`) as an external reference. Zero code, shaders, scripts, tables, or fixtures from Mote are copied, ported, or imported into Refract. All Refract code is authored independently from scratch per [MANDATE.md](file:///Users/sebastian/Developer/refract/docs/MANDATE.md) Sections 2, 4, and 5.

## 1. Provenance & Pinned Revision

| Field | Value |
|---|---|
| Source ID | `E1` |
| Repository URL | `https://github.com/ddalcu/mote` |
| Inspection Method | Read-only SSH shallow clone (`git@github.com:ddalcu/mote.git`) into isolated scratch directory outside `/Users/sebastian/Developer/refract` |
| Access Date | `2026-12-08` |
| Pinned Commit SHA | `2495ed5729c65e553203e9fd2a26523a4d11a739` |
| Branch / Ref | `main` (`HEAD`) |
| Commit Author / Date | `ddalcu`, `2026-12-07 23:33:35 -0500` |
| Commit Subject | `Faster decode: shared-KV attn_decode with split-K combine, 3-pass radix qsa_select, coalesced qsa_score and logit_stats, MTP head hoist, copy-draft hybrid, adaptive slots and wide attention by GPU core count` |
| Codebase Size (Pinned SHA) | 120 tracked files; 8,046 lines across 19 `src/*.zig` files; 3,013 lines across 39 `kernels/*.metal` and 6 top-level `kernels/*.h` files (plus 12 `kernels/blocks/*.h` and 8 `kernels/tables/*.h` files) |

---

## 2. `LICENSE` and `NOTICE` Audit

### 2.1 Primary License (`LICENSE`)

- **SHA-256 (`LICENSE`):** `c82be9c0c612502d6f1b887d8f11d70fe86bd168a8416e6bf16ceb381a8c45f6`
- **Terms:** Standard MIT License, `Copyright (c) 2026 David Dalcu`.
- **Addendum (lines 25–30):** Explicitly states that the MIT terms cover only Mote's own code and that the distribution includes third-party software under Apache License 2.0 and further MIT licenses whose terms continue to apply. Points readers to `NOTICE` and `LICENSE-APACHE-2.0`.

### 2.2 Third-Party Component Audit (`NOTICE` + Source Headers)

- **SHA-256 (`NOTICE`):** `5f5518bb3f398f96584440ba345fc0f9bcfc365df4689edd229c2f9db469215a`

| Upstream Project | License | Copyright / Origin | Affected Mote Files |
|---|---|---|---|
| `mlx-serve` (`github.com/ddalcu/mlx-serve`) | MIT | `Copyright (c) 2026 David Dalcu` | `src/gguf.zig`, `src/quants.zig`, `kernels/blocks/*.h`, `kernels/matvec.h`, `kernels/moe_gather.metal` (adapted from `gather_nax`), `build.sh` Zig fetch logic |
| `llama.cpp` (`github.com/ggml-org/llama.cpp`) | MIT | `Copyright (c) 2023-2026 The ggml authors` | `src/iq_tables.zig`, `kernels/tables/*.h`, `src/quants.zig` (port of `ggml-quants.c`), `tests/fixtures/*.bin`, `kernels/simd_mm.h` (after `mul_mm`) |
| `oMLX` (`github.com/jundot/omlx`) + Apple MLX `steel/attn/nax.h` | Apache-2.0 (oMLX) + MIT (`Copyright (c) 2025 Apple Inc.`) | `Copyright oMLX contributors`; `qsa_nax.py @ d6b2b92` | `kernels/attn_tile.metal` (explicit `SPDX-License-Identifier: Apache-2.0` header) |
| `pi` (`github.com/badlogic/pi-mono`) | MIT | `pi-mono` | `src/agent.zig` (tool descriptions, parameter schemas, replies, and adapted system prompt text) |
| `ds4.c` (`github.com/antirez/ds4`) + `mrab-regex` (`github.com/mrabarnett/mrab-regex`) | MIT (`ds4.c`) + Apache-2.0 (`regex` 2026.9.3) | Upstream authors | `src/unicode_tables.zig` (generated from `ds4_qwen4_unicode.inc`) |

### 2.3 Upstream Licensing Defect Found

`LICENSE` (line 29), `NOTICE` (line 7), and `README.md` (line 154) all state that the Apache License 2.0 text ships with the repository as `LICENSE-APACHE-2.0`. **At commit `2495ed5729c65e553203e9fd2a26523a4d11a739`, `LICENSE-APACHE-2.0` does not exist anywhere in the repository**, and `.github/workflows/release.yml` (line 26) and `Formula/mote.rb` (line 17) also omit it.

### 2.4 Why Refract Defaults to Independently Authored Code

Per Mandate Section 4:
1. **Mixed-license & missing-notice hazard:** Mote is not a single-license MIT tree; it mixes MIT and Apache-2.0 third-party code (`attn_tile.metal`, `unicode_tables.zig`), with a broken `LICENSE-APACHE-2.0` reference upstream.
2. **Patent non-assumption:** Neither MIT nor Mote's `NOTICE` establishes patent clearance for third-party kernels or algorithms.
3. **Architectural mismatch:** Large portions of Mote's code are tightly coupled to GGUF IQ/K-quant formats and Qwen4-35B-A3B's specific model graph, whereas Refract starts from a clean FP32/FP16/BF16 PHOTON hierarchical architecture with its own versioned checkpoint schema.
4. **Clean-room discipline:** Treating Mote strictly as a high-level engineering blueprint keeps Refract's git history, ownership, and copyright provenance unambiguous. Any future proposal for literal code reuse would require an explicit ADR, license review, and attribution notice.

---

## 3. Verified File Tree at Pinned SHA (`2495ed5729c65e553203e9fd2a26523a4d11a739`)

Total tracked files: **120** (`git ls-files`).

### Top-level & Release (8 files)
- `.github/workflows/release.yml`
- `.gitignore`
- `Formula/mote.rb`
- `LICENSE`
- `NOTICE`
- `README.md`
- `build.sh`
- `docs/mote-tui.jpg`

### Zig Sources — `src/` (19 files, 8,046 lines)
- `src/main.zig` (340 lines) — CLI dispatch (`serve`, `models`, `dump`, `selftest`, `weights`, `logits`, `drafts`, `tower`)
- `src/metal.zig` (354 lines) — Direct `objc_msgSend` Metal/IOKit wrapper, `MTLResidencySet` keep-alive thread, concurrent command encoder
- `src/kernels.zig` (382 lines) — Runtime `#include` inliner, macro-specialized pipeline cache, dispatch grid/macro planners
- `src/os.zig` (108 lines) — Thin libc wrappers (`clock_gettime`, `pread`, `_NSGetExecutablePath` + `realpath`, `pthread_mutex_t`)
- `src/gguf.zig` (370 lines) — Zero-copy `mmap` GGUF v2/v3 parser, multi-shard + PLE shard loader
- `src/quants.zig` (419 lines) — `GgmlType` metadata and CPU reference dequantization for 19 quant + 3 float types
- `src/iq_tables.zig` (850 lines) — Generated IQ lookup tables for CPU reference dequant
- `src/model.zig` (1,645 lines) — Qwen4 trunk, `Hparams`, `State`, `Scratch`, static `Program`/`Step` builder, hazard tracker (`markWaits`, `hoist`), `MOTE_PROFILE`, `stageNgrams`/`stageEmbd`, `top`
- `src/state.zig` (255 lines) — 4-slot prefix cache, periodic + tail recurrent checkpoints (`Mark`), MTP + copy-draft adaptive speculative decoding
- `src/sample.zig` (36 lines) — CPU sampler (temperature, top-k, top-p, seeded PRNG) over top-64 candidates
- `src/tokenizer.zig` (283 lines) — Qwen4 tiktoken BPE encoder (`bpe` array path + `bpeLong` priority-queue path) & pre-tokenizer
- `src/unicode_tables.zig` (213 lines) — Generated Unicode category tables for pre-tokenizer
- `src/chat.zig` (557 lines) — Qwen4 chat template renderer and streaming reasoning/tool-call parser
- `src/api.zig` (430 lines) — OpenAI-compatible HTTP endpoints (`/v1/chat/completions`, `/v1/models`, `/health`) + serialized `Server.lock`
- `src/http.zig` (177 lines) — Blocking libc HTTP/1.1 + SSE server, thread-per-connection
- `src/vision.zig` (419 lines) — Qwen3VL vision tower loader/executor via ImageIO + CoreGraphics + Metal
- `src/agent.zig` (510 lines) — Embedded terminal coding agent (`read`, `write`, `edit`, `bash`) + auto-compaction
- `src/tui.zig` (375 lines) — Raw-mode terminal scroll-region UI + loading spinner
- `src/models.zig` (323 lines) — Hardcoded Qwen4-35B-A3B pack catalog & Hugging Face downloader

### Metal Kernels — `kernels/` (65 files)
- **Shared headers (6 files, 656 lines):** `model.h`, `quant.h`, `matvec.h`, `matvec_k.h`, `simd_mm.h`, `vision.h`
- **Block decoders (`kernels/blocks/`, 12 files):** `common.h`, `float.h`, `q4_legacy.h`, `q8_0.h`, `k_quants.h`, `iq1.h`, `iq2_xxs.h`, `iq2_xs.h`, `iq2_s.h`, `iq3_xxs.h`, `iq3_s.h`, `iq4.h`
- **IQ codebook tables (`kernels/tables/`, 8 files):** `iq1s_grid_gpu.h`, `iq2s_grid.h`, `iq2xs_grid.h`, `iq2xxs_grid.h`, `iq3s_grid.h`, `iq3xxs_grid.h`, `kmask_iq2xs.h`, `kvalues_iq4nl.h`
- **General / Linear / Quant kernels (7 files):** `dequant.metal`, `matvec.metal`, `gemm.metal`, `gemm_reduce.metal`, `qgemm.metal`, `rows.metal`, `to_half.metal`
- **Attention & Logits kernels (7 files):** `attn_prep.metal`, `attn_decode.metal`, `attn_combine.metal`, `attn_tile.metal`, `attn_walk.metal`, `last_row.metal`, `logit_stats.metal`
- **Qwen4-specific kernels (25 files):**
  - QSA sparse indexer (3): `qsa_prep.metal`, `qsa_score.metal`, `qsa_select.metal`
  - GatedDeltaNet SSM (6): `gdn_conv.metal`, `gdn_gate.metal`, `gdn_keep.metal`, `gdn_prep.metal`, `gdn_scan.metal`, `gdn_step.metal`
  - Hyper-Connections (3): `hc.metal`, `hc_mix.metal`, `hc_tile.metal`
  - MoE routing & gather (5): `moe_route.metal`, `moe_sort.metal`, `moe_rows.metal`, `moe_gather.metal`, `moe_sum.metal`
  - MTP speculative head (2): `mtp_in.metal`, `mtp_keep.metal`
  - PLE n-gram conv (3): `ple_gate.metal`, `ple_conv.metal`, `ple_keep.metal`
  - Vision tower (3): `vis_attn.metal`, `vis_norm.metal`, `vis_rope.metal`

### Tests & Fixtures — `tests/` (28 files)
- **Test drivers & scripts (8 files):** `tests/quants.zig`, `tests/api.sh`, `tests/api.py`, `tests/model.sh`, `tests/model.py`, `tests/bench.sh`, `tests/vision.py`, `tests/gen_oracle.py`
- **Embedded fixtures (`tests/fixtures/`, 20 files):** 19 ggml reference dequant binaries (`iq1_m.bin`, `iq1_s.bin`, `iq2_s.bin`, `iq2_xs.bin`, `iq2_xxs.bin`, `iq3_s.bin`, `iq3_xxs.bin`, `iq4_nl.bin`, `iq4_xs.bin`, `q2_k.bin`, `q3_k.bin`, `q4_0.bin`, `q4_1.bin`, `q4_k.bin`, `q5_0.bin`, `q5_1.bin`, `q5_k.bin`, `q6_k.bin`, `q8_0.bin`) + `oracle.json`

---

## 4. Subsystem-by-Subsystem Analysis (Mandate Section 5 Mapping)

### 4.1 `build.sh` and Build Configuration

**How Mote does it:**
- **No `build.zig`:** Uses a 31-line POSIX shell script (`build.sh`) that invokes `zig build-exe` and `zig test` directly.
- **Pinned toolchain bootstrap:** Downloads `zig-aarch64-macos-0.17.1.tar.xz` from `ziglang.org` into `.zig-toolchain/`, verifies its exact SHA-256 (`75f1bc7a1e9852f17ec9a0c1895f767c4ec56d46bc8a834920eece1d0359dd8d`), rejects non-`Darwin arm64` hosts, and wipes `.zig-cache` on toolchain update.
- **Optimization modes:** `Debug` for default dev loop (fast compile; GPU does the heavy work), `ReleaseFast` for `release` and `test`.
- **Framework linking:** `-lc -lobjc -framework Metal -framework IOKit -framework Foundation -framework CoreGraphics -framework ImageIO`. Zero external C/C++/Rust/Python libraries.
- **Metal shader compilation:** **Runtime-only**, not ahead-of-time. `build.sh` never invokes `xcrun metal` or `xcrun metallib`. Shaders ship as plain `.metal`/`.h` source files beside the binary (`kernels/`) and are compiled on demand via `MTLDevice.newLibraryWithSource:options:error:` with `MTLLanguageVersion4_0` (`4 << 16`) and `MTLMathModeSafe` (`0`). This allows CI runners without a GPU or Xcode Metal CLI toolchain to build the binary (`release.yml`), and enables runtime macro specialization for arbitrary shapes/types.
- **Packaging:** `.github/workflows/release.yml` archives `mote`, `kernels/`, `LICENSE`, `NOTICE`, `README.md` into `mote-macos-arm64.tar.gz`. `Formula/mote.rb` installs `mote` + `kernels/` into `libexec/` and symlinks `bin/mote -> libexec/mote`; `src/os.zig:exeDir` resolves `_NSGetExecutablePath` + `realpath` so `kernels/` is always located next to the real binary.

**Refract design recommendations:**
1. **Use `build.zig` and `build.zig.zon`** (per Mandate Section 8 & repo main-language rule — do not introduce a shell build driver). Pin Zig `0.17.1` (matching owner decision #8) and document local verification.
2. **Keep frameworks minimal:** Link only `-lc -lobjc -framework Metal -framework Foundation` (plus `-framework IOKit` only if querying `AGXAccelerator` `gpu-core-count`). Skip `CoreGraphics` and `ImageIO` (vision-only in Mote).
3. **Hybrid shader compilation strategy:**
   - For early phases (`G0`–`G4`), compiling `.metal` sources at build time via `xcrun metal`/`xcrun metallib` (for syntax/type checks during `zig build`) OR embedding/loading `.metal` sources for runtime macro specialization (`newLibraryWithSource:options:error:`) are both viable.
   - Mote's key insight: **runtime source compilation with integer preprocessor macros** (`K`, `N`, `HD`, `CHUNK_LEN`, etc.) unlocks constant loop bounds and eliminates runtime parameter branching without combinatorial AOT `.metallib` bloat. If Refract adopts runtime compilation for specialized kernels in `G4`/`G6`, validate shaders in `zig build test` on Apple Silicon and embed or bundle shader sources cleanly alongside the binary.
   - Always set `MTLMathModeSafe` (`0`) during correctness bring-up (`G4`) so compiler fast-math reassociation never obscures numerical parity bugs against the CPU oracle.

---

### 4.2 `src/` — Engine Architecture, Lifecycle, Ownership, Loading, Tokenizer, Sampling

**How Mote does it:**
- **Zero-Objective-C-source Metal bridge (`src/metal.zig`):** Calls `objc_getClass`, `sel_registerName`, `objc_msgSend`, `objc_autoreleasePoolPush`/`Pop`, `MTLCreateSystemDefaultDevice`, and IOKit directly from Zig via `extern`. A comptime generic `msg(R, target, sel, args)` caches each selector in a per-selector static struct (looked up once across thousands of dispatches). Transient Objective-C objects are bounded by explicit `metal.Pool.open()`/`defer pool.close()`.
- **Ownership model:**
  - Process-scoped arena (`init.arena.allocator()`) for model metadata, pipeline map, and static `Step` graphs (never freed piecemeal in server mode).
  - Explicit `.deinit()` on `metal.Buffer` (removes from `MTLResidencySet`, then calls ObjC `release`), `gguf.File` (`munmap` shards + arena deinit), and `model.State` (releases per-conversation GPU buffers).
  - Per-request HTTP arena in `api.zig` (`ArenaAllocator.init(c_allocator)`), freed when connection closes.
- **Model loading & tensor descriptors (`src/gguf.zig`, `src/model.zig`):**
  - `gguf.File.open` `mmap`s every shard `MAP_PRIVATE | PROT_READ` and closes the fd immediately (mapping outlives fd).
  - Tensor descriptors (`gguf.Tensor`) carry `dims[4]`, `n_dims`, `ty`, `data` slice, `shard`, `offset`. Bounds and `dims[0] % blockElems() == 0` are checked at parse time; unsupported types remain listed so the loader names the failing tensor explicitly.
  - 1-D norms/biases/conv weights are eagerly dequantized into one contiguous shared f32 `params` Metal buffer (`param_at` offset map). 2-D/3-D weight matrices stay in raw mapped shards wrapped as zero-copy Metal `Window`s and bound by `(buf, byte_offset)`.
- **Static dispatch graph (`Model.program`, `Builder`, `Step`, `Bind`):**
  - Instead of dynamically recording kernel selection logic on every forward pass, Mote compiles a flat `[]const Step` dispatch list per `Program` variant (cached on first use or warmed at startup via `md.warm()`).
  - Each `Bind` references either a `.fixed` buffer (weights, scratch, `Ctl`) or a `.slot` enum (per-conversation `State` buffers resolved at `run()` time).
  - **Automatic hazard & barrier analysis (`markWaits`):** When creating a `Pipeline`, Mote requests `MTLPipelineOptionBindingInfo` reflection (`options = 1`) and builds a `writes: u32` bitmask of all non-read-only (`access != MTLBindingAccessReadOnly`) buffer bindings. `markWaits()` walks the `Step` list and marks `step.wait = true` whenever a step has a RAW, WAR, or WAW conflict on any buffer key since the last barrier.
  - **Independent-work hoisting (`hoist`):** Moves trailing steps (e.g., MTP head preparation) upward past non-conflicting dispatches (e.g., output readout matvec) so both execute concurrently inside the same barrier epoch.
- **Tokenizer (`src/tokenizer.zig`):** Tiktoken BPE using token ID = merge rank, with two merge algorithms: stack-allocated array scan for short pieces (`< 128` bytes) and a `PriorityQueue` + doubly-linked byte index list (`bpeLong`) for long pieces to prevent $O(n^2)$ blowup on repeated characters. Special/control tokens are gated by an explicit `allow_special` flag to prevent prompt injection.
- **Sampling (`src/sample.zig`, `model.zig:top`):** GPU computes per-chunk `(max, sum_exp)` in `logit_stats.metal` (512-logit chunks); CPU scans only chunks whose max can beat the current top-64 threshold, computes exact `logsumexp` in `f64`, then runs greedy / temperature / top-k / top-p sampling with `std.Random.DefaultPrng`.

**Refract design recommendations:**
1. **Metal ABI bridge:** Either direct `objc_msgSend` in Zig (Mote's pattern, zero `.m` files, tiny footprint) or a minimal C/ObjC shim (`bridge.m`/`bridge.h`) is clean. If using direct `objc_msgSend`, note that `MTLPipelineOptionBindingInfo` reflection for write-bitmask extraction is a high-leverage pattern worth adopting in `G4`/`G6`.
2. **Strict ownership & zero process-leakage:** Unlike Mote's process-wide arena, Refract's library/test code and multi-session scheduler must support clean teardown (`deinit()` with leak detection under `std.testing.allocator`) so unit tests, model reloads, and session cancellations reclaim 100% of host and GPU memory.
3. **Compiled step graphs with reflection-driven barriers:** Mote's `Program`/`Step`/`Bind` + `markWaits` pattern is a strong blueprint for Refract's hierarchical execution graphs (separate compiled programs for bottom-up encoder chunking, coarse step, converter, and bounded local decoder steps) — especially when decoupling `.fixed` model weights from per-session `.slot` state bindings.
4. **GPU-assisted logit reduction + CPU top-K sampling:** Keeping vocabulary softmax statistics (`logit_stats`) on GPU and reading back only compact chunk stats + winning logits avoids full-vocab CPU scans and scales cleanly to 32k+ vocabularies.
5. **Model IO:** Do NOT start with GGUF. Per Mandate Section 8, build Refract's own versioned checkpoint manifest first (explicit hierarchy depth $L$, chunk lengths $C_l$, dtypes, strict tensor shape/overflow/checksum validation), keeping Mote's zero-copy `mmap` + page-aligned `newBufferWithBytesNoCopy` windowing technique as the backing I/O mechanism.

---

### 4.3 `kernels/` — Metal Dispatch, Pipeline Caching, Shaders, Reductions, Matmul/Matvec, Attention

**How Mote does it:**
- **Shader organization & `#include` preprocessor (`src/kernels.zig`):**
  - One entry-point kernel function per `.metal` file whose function name matches the file stem (`matvec.metal` -> `kernel void matvec`).
  - `Kernels.source()` resolves local `#include "..."` recursively with `#pragma once`-like deduplication (`seen` map) and caches the expanded string.
  - `Kernels.get(file, macros)` builds a cache key `"file|K=2048|N=..."` protected by a mutex, compiles outside the lock, and caches `metal.Pipeline` permanently.
- **Command submission & concurrency (`src/metal.zig`, `src/model.zig:run`):**
  - Opens a `MTLDispatchTypeConcurrent` compute command encoder (`computeCommandEncoderWithDispatchType:1`).
  - Inserts `memoryBarrierWithScope:MTLBarrierScopeBuffers` only on steps where `step.wait` is set (preserving barriers even if an earlier conditional step was skipped).
  - **Split-commit pipelining (`early_steps = 32`):** Commits the first 32 steps in one command buffer and immediately encodes the rest in a second command buffer so the GPU begins executing while the CPU finishes encoding (reported ~0.25 ms decode savings on M5 Ultra).
  - **Single control buffer (`Ctl`):** Passes per-step dynamic scalars (`pos`, `n`, `keep`, `cur`, token IDs, precomputed RoPE `cos`/`sin`) via one shared `Ctl` buffer instead of rebuilding pipelines for varying prompt positions.
- **Reductions (`kernels/model.h`, `logit_stats.metal`, `hc.metal`, `qsa_select.metal`):**
  - Fast intra-simdgroup reductions via `simd_sum`, `simd_max`, `simd_prefix_exclusive_sum`, `simd_prefix_inclusive_sum`.
  - Cross-simdgroup reductions (`group_sum`) write per-simdgroup partials to `threadgroup float part[32]` followed by `threadgroup_barrier(mem_flags::mem_threadgroup)`.
- **Matvec (`matvec.metal`, `matvec.h`, `matvec_k.h`):**
  - Used for small batch sizes (`m <= 8`, decode / speculative verify). Decodes each weight block once across all `m` activation rows.
  - Four dispatch strategies selected by macro specialization:
    1. *Striped default:* `RPT` weight rows per simdgroup striped across 32 lanes.
    2. *Column-major (`COLS=1` or `2`):* Loads `float4` activation vectors into registers once and reuses across `RPT` weight rows.
    3. *Split-K (`KSG=2..8`):* On wide GPUs (M5 NAX), splits K across `KSG` simdgroups in a threadgroup with threadgroup partial sum when `N < 1024` would otherwise starve cores.
    4. *Coalesced M1/M2 K-quant (`COAL_K=1`, `matvec_k.h`):* 16 lanes per 256-weight block with coalesced `uint2`/`ushort` loads to avoid L1 thrashing and register spills on non-Dynamic-Caching GPUs.
  - Epilogue fusion via `ACT` macro (SwiGLU pair fusion `PAIR=1`, gating, conv fusion).
- **Matmul / GEMM (`gemm.metal`, `gemm_reduce.metal`, `qgemm.metal`, `simd_mm.h`):**
  - *M5+ (NAX matrix units):* Dequantizes weight to `half` scratch (`wh`) via coalesced `dequant.metal`, then calls Metal 4 `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d` + cooperative tensors, 64×64 tiles across 4 simdgroups, f32 accumulation). Short chunks with small `N` use split-K (`SK=4` or `8`) into scratch followed by `gemm_reduce.metal`.
  - *M1–M4 (no NAX):* For short chunks (`<= 256` rows), `qgemm.metal` + `simd_mm.h` skips the full weight dequant pass by decoding weight tiles on the fly into threadgroup `half` memory (`sa`) and multiplying via `simdgroup_half8x8` -> `simdgroup_float8x8` (`simdgroup_multiply_accumulate`).
- **Attention (`attn_decode.metal`, `attn_combine.metal`, `attn_tile.metal`, `attn_walk.metal`):**
  - *Decode (`m <= 8`):* Split-K FlashDecoding (`attn_decode`) where one threadgroup processes one `(KV head, row, split)` with one simdgroup per query head sharing KV loads via double-buffered threadgroup tiles (`tile[2][2][SHARE][...]`), online softmax using `exp2` with pre-scaled queries (`rsqrt(HD) * log2(e)`), followed by `attn_combine` to merge `SPLITS` partial `(m_i, l_i, acc)` results.
  - *Prefill (`m > 8`):* `attn_tile.metal` (MPP `matmul2d` cooperative tensors on M5+, Apache-2.0) vs `attn_walk.metal` (register-blocked online softmax using `fast::exp2` on M1–M4).
- **Quantized block ops (`quant.h`, `blocks/*.h`, `tables/*.h`):**
  - Macro `TY` selects block decoder at compile time; `GG_STAGE` stages small IQ codebooks into threadgroup memory (`half4` unpacked) to avoid serialized `constant`-memory bank stalls on data-dependent lookups (except IQ1's 8 KB grid, which stays in `constant` memory to preserve occupancy).

**Refract design recommendations:**
1. **Start with FP32/FP16/BF16 kernels (`G4`) before any quantization (`G6`):** PHOTON's core memory savings come from hierarchical sequence compression ($M_l = T / \prod C_i$), not 1–4 bit GGUF quants. Keep `G4` clean and exact against the FP32 CPU oracle.
2. **Adopt concurrent encoders + reflection-based barriers + split-commit pipelining:** These give substantial launch-latency savings with minimal complexity and map directly to Mandate Section 11 ("Avoid CPU/GPU synchronization per primitive; batch commands and reuse pipeline state").
3. **Build clean, portable `simdgroup_matrix` (`simdgroup_float8x8` / `simdgroup_half8x8`) GEMM and FlashDecoding attention as the universal baseline** (works on M1 through M5+), then evaluate Metal 4 MPP (`matmul2d`) as a measured optional specialization on M5+ only after correctness passes.
4. **PHOTON-specific kernel opportunities not in Mote:** Bounded local chunk attention (fixed window size $C_l$ + converter prefix length $P_l$, enabling static tile shapes with zero sparse-index indirection), chunker concatenation/projection gathers, and converter prefix expansion.

---

### 4.4 Memory Strategy

**How Mote does it:**
- **Unified-memory budgeting (`working_set_share = 0.8`):**
  - Queries `MTLDevice.recommendedMaxWorkingSetSize()` and targets staying under 80% of it (`free = 0.8 * workingSet - currentAllocatedSize - fit.extra`) to prevent macOS swap thrashing.
  - Accounts explicitly for multi-conversation cache slots (`fit.conversations`, 1 for agent, 4 for server) and extra components (`fit.extra`, vision tower file size).
- **Zero-copy weight mapping (`wrapShards`):**
  - Maps shards with `mmap(..., PROT_READ, MAP_PRIVATE)` and wraps only GPU-needed tensors into page-aligned `newBufferWithBytesNoCopy` `Window`s bounded by `MTLDevice.maxBufferLength()`.
  - Windows always end between tensors so no tensor is ever split across two buffers.
  - Excludes CPU-staged tensors (`per_layer_token_embd.weight`, and `token_embd.weight` when untied) and disabled modules (`blk.<L>.*` when `--no-mtp`) from Metal buffers so the GPU holds strictly what it reads.
  - Touches one byte per page synchronously at load for mapped weights, and spawns a detached background thread (`warmTable`) to fault in the huge n-gram/embedding mappings without blocking startup.
- **Storage modes & residency (`src/metal.zig`):**
  - Uses `MTLStorageModeShared` (`options = 0`) for all buffers, exploiting Apple Silicon unified memory for zero-copy CPU/GPU access to `Ctl`, `Scratch.logits`, `Scratch.stats`, and `embd_rows`/`ngrams` staging buffers.
  - Creates a process-wide `MTLResidencySet` (macOS 15+), attaches it to the command queue, registers every allocated buffer, and runs a 1-second background thread (`stayResident`) calling `requestResidency` because macOS otherwise evicts buffers after 1–2 seconds of GPU idle (causing ~330 ms cold stall on next forward).
  - Performs buffer copies/zeros on the GPU via `MTLBlitCommandEncoder` (`copyFromBuffer`, `fillBuffer`) rather than CPU `memcpy`.
- **Context capacity & prefill chunking (`fitCtx`, `fitChunkRows`):**
  - Computes exact per-1024-token `State` growth (`per_k`) and fixed recurrent overhead (`fixed`), then clamps default `ctx` to `[4096, 131072]` in 1024-token steps while reserving room for `fit_chunk_rows = 1024` scratch rows (`scratch_row_bytes = 560 KiB`).
  - Then fits `chunk_rows` into remaining budget, clamped to `[512, 8192]` in steps of `256`. Lower-memory Macs automatically trade prefill chunk width for context length.
- **Transient buffers (`Scratch`) & disk streaming:**
  - Allocates one static `Scratch` set sized to `chunk_rows` (plus `max_rows` for logits/stats and `widest` for `wh` half weight staging).
  - Disk-streamed tables (`per_layer_token_embd.weight`, ~11.5–41 GB) stay outside GPU buffers; per step, `stageNgrams` and `stageEmbd` gather only the active tokens' rows from `mmap` into shared staging buffers using `libdispatch` (`dispatch_apply_f`) for batches `> 4`.

**Refract design recommendations:**
1. **Adopt `MTLResidencySet` (gated on runtime class check `objc_getClass("MTLResidencySetDescriptor")`)** and explicitly track **logical bytes** (per-level PHOTON state math), **allocated bytes** (Refract's own allocator ledger), and **device resident/allocated bytes** (`currentAllocatedSize` / `recommendedMaxWorkingSetSize`) separately per Mandate Section 11.
2. **Consider `MTLStorageModePrivate` for purely GPU-internal tensors** (e.g., KV/latent caches, intermediate activations) alongside `MTLStorageModeShared` for CPU-visible control/staging/logit buffers; measure whether private storage improves bandwidth/compression on Apple GPUs compared to Mote's all-shared simplicity.
3. **Derive PHOTON context and concurrency budgets from exact per-level formulas:** Unlike Mote's single empirical constant (`scratch_row_bytes = 560 KiB`), derive exact byte budgets from hierarchy depth $L$, chunk sizes $C_l$, converter prefix lengths, layer counts, head dimensions, dtype, and active batch size.
4. **Make RecGen encoder-buffer release real and observable:** Keep encoder weight `Window`/buffers distinct from decoder weight `Window`/buffers so RecGen mode can genuinely release encoder `MTLBuffer` allocations (and remove them from `MTLResidencySet`) after prefill, rather than packing all weights into one monolithic shard window.
5. **Skip disk-streamed n-gram staging** unless a future large-vocabulary experiment explicitly requires out-of-core embeddings.

---

### 4.5 Hardware Specialization

**How Mote detects capabilities (`src/metal.zig`):**
- `MTLDevice.name` — human-readable device string.
- `MTLDevice.architecture.name` — parses `applegpu_g<N>` to extract Apple GPU generation (`13` = M1, `14` = M2, `15` = M3, `16` = M4, `17` = M5).
- IOKit `AGXAccelerator` property `"gpu-core-count"` — physical GPU core count.
- `MTLDevice.recommendedMaxWorkingSetSize` and `MTLDevice.maxBufferLength`.

**How Mote branches across Apple Silicon generations:**

| Capability / Probe | M1 / M2 (`gen < 15`) | M3 / M4 (`15 <= gen < 17`) | M5+ (`gen >= 17`) |
|---|---|---|---|
| Dynamic Caching (`gpuGen >= 15`) | `false` (tighter static threadgroup/register budgets) | `true` | `true` |
| Matrix Units / NAX (`gpuGen >= 17`) | `false` | `false` | `true` (`MetalPerformancePrimitives`) |
| Matvec K-quants | `COAL_K=1` (`matvec_k.h`), `SPLIT_M` across `grid.z`, `UNIT32` | Standard `matvec.h` | Standard `matvec.h`, `RPT=1`, `KSG=2..8` split-K for small `N` |
| Chunk GEMM | `qgemm` (`<=256` rows) / `dequant`+`gemm` (`RUN=2`) | `qgemm` (`<=256` rows) / `dequant`+`gemm` (`RUN=2`) | `dequant`+MPP `gemm` (`RUN=4`), `gemmSplitK` (`<=768` rows, small `N`) |
| Chunk Attention | `attn_walk` (2 simdgroups, register-blocked) | `attn_walk` | `attn_tile` (MPP `matmul2d` cooperative tensors) |
| GDN Conv | Separate `gdn_conv` dispatch (because `SPLIT_M` splits rows) | Fused into `matvec` (`ACT=8`) | Fused into `matvec` (`ACT=8`) |
| Decode Attention Splits | `clamp(floorPow2(cores / kv), 2, 64)` | `clamp(floorPow2(cores / kv), 2, 64)` | `clamp(floorPow2(cores / kv), 2, 64)` |
| Speculative Slots | `4` if working set `< 20 GiB`, else `6` | `4` if `< 20 GiB`, else `6` | `4` if `< 20 GiB`, else `6` |

**Refract design recommendations:**
1. **Prefer explicit feature/family checks over fragile string assumptions where Metal provides APIs** (`supportsFamily:MTLGPUFamilyApple7/8/9/10`, `maxThreadsPerThreadgroup`, `maxThreadgroupMemoryLength`, `recommendedMaxWorkingSetSize`), using `architecture.name` generation parsing and IOKit `gpu-core-count` as supplemental tuning hints with safe fallbacks (`0` cores -> conservative default splits).
2. **Enforce a single verified baseline path first (`G4`):** Every Refract Metal kernel must have a clean baseline path that runs identically (within dtype tolerance) on all Apple Silicon generations (M1–M5+).
3. **Gate specializations behind measured evidence (`G6`):** Never add M1/M2 or M5/NAX specialized shader paths without (a) verifying numerical parity against the CPU oracle and baseline Metal path, and (b) recording before/after benchmark numbers on actual hardware. Do not fabricate cross-device claims.

---

### 4.6 `tests/` — Verification Pyramid & Benchmark Discipline

**How Mote structures testing:**
1. **`./build.sh test` (`tests/quants.zig`):**
   - Level 1a: CPU reference dequantizer vs embedded binary fixtures (`tests/fixtures/*.bin`) generated from `ggml` (`1e-5` relative tolerance).
   - Level 1b: GPU `dequant`, `matvec` (rows `1..8`, ragged shapes `512x4100`, `2048x37`, `1280x600`, fused SwiGLU pairs), `qgemm` (all activations, ragged tiles), and `moeGather` (all three tile sizes, empty/partial/multi-tile expert runs) vs `f64`-accumulated CPU dot products, with explicit magnitude-scaled tolerances (`1e-5 * sum(|a*b|)` for f32 matvec; `1e-3 * scale` for f16-path `qgemm`).
   - Level 1c: Optional `MOTE_TEST_GGUF=<path>` samples real weight rows through `bufferNoCopy` to test non-zero byte offsets and real distributions.
2. **`tests/api.sh` + `tests/api.py` + `mote selftest`:**
   - Replays `tests/fixtures/oracle.json` for exact tokenizer & chat-template token-ID parity.
   - Launches two servers (with MTP and `--no-mtp`) to verify greedy output invariance, streaming vs non-streaming identity, prefix cache hits, stop sequences, deterministic seed reproducibility, logprobs, and end-to-end tool-use.
3. **`tests/model.sh` + `tests/model.py` + `mote logits`/`drafts`:**
   - Teacher-forces prompts through `mote logits` at multiple batch widths (`1`, `8`, `4096` rows) and checks both external oracle parity (`mlx-serve`) and **self-consistency across batch widths** (`max |Δlogprob| < 0.001` between 1 and 8 rows; `mean < 0.1` for fp16 chunk path).
   - Explicitly justifies tolerances by quantifying the half-precision noise floor vs real bug magnitudes.
4. **`tests/bench.sh`:**
   - Builds `ReleaseFast`, runs each engine sequentially on the same port with clean startup/teardown, invokes `llmprobe` with fixed rungs/flags, and saves nothing externally.

**Refract design recommendations:**
1. **Zero external runtime dependency:** Unlike `tests/model.sh` (which requires `mlx-serve` and Python), Refract's `zig build test` must be 100% self-contained in Zig, comparing Metal kernels and end-to-end PHOTON forward/HierGen/RecGen passes against Refract's own independent FP32 Zig CPU oracle (`src/reference/`).
2. **Adopt Mote's best testing habits:**
   - Ragged shapes (non-multiples of tile/simdgroup/chunk widths) — maps directly to Mandate Section 12 hierarchical boundary tests (`0`, `1`, `C_l - 1`, `C_l`, `C_l + 1`).
   - **Scale-aware numerical tolerances** (`tol * sum(|a*b|) + eps`) accumulated in `f64` on CPU, with explicit documentation of f32 vs f16/bf16 error floors. Never loosen tolerances to mask bugs.
   - **Batch-width and cache-mode invariance tests:** Verify that 1-row, multi-row, and chunked prefill paths produce matching logits within stated dtype tolerances, and that cached vs uncached HierGen/RecGen traces agree.
   - Dedicated CLI diagnostic subcommands (analogous to `mote logits`/`dump`) for inspecting tensor manifests, hardware capabilities (`refract probe`), and teacher-forced logit dumps.

---

### 4.7 `MOTE_PROFILE=1` Observability -> Equivalent Refract Profiling Design

**How Mote implements `MOTE_PROFILE=1` (`src/model.zig:549,590,1248-1270,1500-1507`):**
- Checks `std.c.getenv("MOTE_PROFILE") != null` at `Model.load`.
- When enabled:
  1. Disables `early_steps` split-commit pipelining.
  2. After **every single `Step` dispatch** in `Model.run`, calls `cmds.commit()`, `try cmds.wait()`, reads `cmds.gpuSeconds()` (`GPUEndTime - GPUStartTime`), and accumulates `{seconds, calls}` into a per-`Program` map keyed by `step.name` (weight leaf name or kernel file stem).
  3. On `Model.report()` (called at the end of each request or `mote logits`), sorts entries descending by total GPU time and prints average calls/forward, ms/forward, and `%` of total GPU time per kernel.

**Strengths & limitations:**
- *Strengths:* Zero external dependencies, works on all macOS versions/Apple GPUs, gives exact per-kernel GPU time attribution using `MTLCommandBuffer.GPUStartTime`/`GPUEndTime`, and cleanly separates decode vs prefill programs.
- *Limitations:*
  1. Submitting one command buffer per kernel serializes concurrent dispatches (destroying barrier-group overlap) and inflates wall-clock time due to per-dispatch synchronization overhead.
  2. Reports GPU execution time only — omits **CPU encoding / command-submission latency**, **memory residency / bytes transferred**, and **algorithmic counters**.
  3. Prints unstructured text to `stderr` rather than machine-readable records (Mandate Section 13 requires raw machine-readable output).

**Recommended Refract profiling interface (`REFRACT_PROFILE` / CLI `--profile`):**
1. **Two distinct modes (never conflated):**
   - `summary` (batched, production-faithful): Measures full command-buffer GPU time (`GPUEndTime - GPUStartTime`), CPU encode/submit latency, and wait time *without* breaking concurrent dispatch overlap.
   - `per-kernel` (attribution mode, like `MOTE_PROFILE=1`): Isolates each dispatch in its own command buffer to rank exact per-op GPU execution time. Explicitly tagged in output as serialized attribution (never reported as end-to-end throughput).
2. **PHOTON-specific instrumentation counters (Mandate Sections 6 & 12):**
   - `encoder_invocations` per hierarchy level (critical for verifying encoder-free RecGen after prefill).
   - `cache_updates` and live logical/allocated bytes per hierarchy level ($l = 1 \dots L$).
   - `local_decode_steps`, `converter_calls`, `coarse_steps`, `token_emissions`.
   - Encoder buffer residency status (`resident` vs `released` in RecGen).
3. **Structured output:** Emit human-readable table on `stderr` plus optional JSON/JSONL output (`--profile-out <path>`) including hardware metadata (SoC, GPU cores, OS, git SHA, model hash, seed) per Mandate Section 13.

---

### 4.8 API / Agent / Release Flow (What to Skip)

**What Mote includes:**
- `src/http.zig` + `src/api.zig`: Blocking HTTP/1.1 + SSE OpenAI `/v1/chat/completions` server.
- `src/chat.zig`: Qwen4-specific chat template renderer, `<think>` reasoning splitter, and XML/JSON tool-call parser.
- `src/agent.zig` + `src/tui.zig`: Built-in terminal coding agent (`read`, `write`, `edit`, `bash`, `/compact` auto-summarization, raw-mode scroll-region TUI).
- `src/models.zig`: Hardcoded Qwen4-35B-A3B unsloth/ISTA-DASLab Hugging Face downloader and model auto-discovery.
- `.github/workflows/release.yml` + `Formula/mote.rb`: GitHub Actions tag release + self-updating Homebrew tap.

**What Refract MUST skip (per Mandate Sections 5, 10, 16):**
- **Skip completely:** Embedded coding agent (`agent.zig`), terminal TUI box (`tui.zig`), Hugging Face auto-downloader (`models.zig`), Qwen chat template / tool-call parser (`chat.zig`), and vision/ImageIO subsystem (`vision.zig`).
- **Defer until post-core (`G7` optional):** OpenAI-compatible HTTP server (`http.zig`/`api.zig`). Refract is **CLI and native-library first** (`refract probe`, `refract run`, benchmark/parity drivers). When/if an optional native API is added after G6/G7, do NOT copy Mote's serialized `Server.lock` design (see Section 6 below).
- **Release packaging (`G7`):** Standalone arm64 macOS binary (`zig build -Doptimize=ReleaseFast`) with complete `LICENSE`/notices, documented checkpoint format, and verified test/benchmark artifacts — no GitHub release automation or Homebrew tap needed for core milestones.

---

## 5. General Zig/Metal Infrastructure vs Qwen4-35B-A3B-Specific Machinery

To prevent architectural contamination (Mandate Section 5), every subsystem in Mote is classified below into **reusable architectural patterns** versus **Qwen4-specific machinery that Refract must NOT inherit**.

| Category | Mote Subsystem / Files | Classification | Refract Action |
|---|---|---|---|
| Direct Zig -> Metal/IOKit ABI | `src/metal.zig`, `src/os.zig` | **General Apple Silicon Infra** | Adopt pattern (independently authored): autorelease pools, selector caching, `MTLResidencySet`, capability queries, blit copies. |
| Macro-specialized pipeline cache & `#include` loader | `src/kernels.zig` (`get`, `source`) | **General Apple Silicon Infra** | Adopt pattern for specialized kernels after `G4` baseline; combine with build-time validation. |
| Reflection-driven concurrent barrier scheduler | `src/model.zig` (`Step`, `Bind`, `markWaits`, `hoist`, `early_steps`) | **General Apple Silicon Infra** | Adopt pattern for PHOTON compiled execution graphs. |
| Zero-copy `mmap` -> `maxBufferLength`-windowed Metal buffers | `src/gguf.zig` (`mapFile`), `src/model.zig` (`wrapShards`) | **General Apple Silicon Infra** | Adopt pattern for Refract's own versioned checkpoint loader (separate encoder/decoder windows for RecGen release). |
| Working-set memory budgeting & adaptive prefill chunking | `src/model.zig` (`working_set_share`, `fitCtx`, `fitChunkRows`) | **General Apple Silicon Infra** | Adopt pattern, replacing single empirical `scratch_row_bytes` with exact per-level PHOTON cache/scratch formulas. |
| Hardware generation/core probing & baseline+specialized kernels | `src/metal.zig` (`gpuGen`, `cores`), `gemm`/`simd_mm`/`attn_decode` | **General Apple Silicon Infra** | Adopt pattern: verified portable `simdgroup` baseline first, measured NAX/generation specializations later. |
| GPU chunked logit stats + CPU top-k/top-p sampling | `kernels/logit_stats.metal`, `src/sample.zig`, `model.zig:top` | **General Apple Silicon Infra** | Adopt pattern (independently authored). |
| Per-kernel GPU timing & scale-aware CPU/GPU parity tests | `MOTE_PROFILE`, `tests/quants.zig` | **General Apple Silicon Infra** | Adopt and extend with batched timing, PHOTON counters, and machine-readable output. |
| MTP speculative decoding + copy-draft hybrid | `src/state.zig` (`next`, `plan`, `copied`), `kernels/mtp_*.metal`, `model.zig:head/draft` | **Qwen4-Specific** | **Do NOT inherit.** Speculative decoding is unrelated to baseline PHOTON HierGen/RecGen correctness. |
| GatedDeltaNet (GDN) linear-RNN / SSM layers & multi-slot state snapshots | `kernels/gdn_*.metal`, `State.gdn`, `State.cur`, `Mark` | **Qwen4-Specific** | **Do NOT inherit.** PHOTON uses hierarchical causal Transformer encoder/decoder stacks with bounded local caches, not GDN SSMs. |
| QSA block-sparse attention indexer & 3-pass radix top-k | `kernels/qsa_*.metal`, `State.idx_k`/`idx_b`, `model.h:Visible` | **Qwen4-Specific** | **Do NOT inherit.** PHOTON achieves context compression structurally via hierarchy ($M_l = T / \prod C_i$), not QSA dynamic block selection. |
| Hyper-Connections (HC) multi-stream residual mixing | `kernels/hc*.metal`, `model.zig:hcRead/streams` | **Qwen4-Specific** | **Do NOT inherit.** PHOTON uses standard residual streams + explicit chunker/converter operators. |
| Mixture-of-Experts (256-expert router/sort/gather) | `kernels/moe_*.metal`, `model.zig:moe/gather` | **Qwen4-Specific** | **Do NOT inherit for baseline.** Published PHOTON 600M/900M/1.2B models are dense; MoE is a separate later research topic. |
| PLE disk-streamed n-gram embedding table & dilated conv | `kernels/ple_*.metal`, `model.zig:stageNgrams`, `gguf.zig:openWithPle` | **Qwen4-Specific** | **Do NOT inherit.** |
| Qwen3VL vision tower & ImageIO/CoreGraphics image pipeline | `src/vision.zig`, `kernels/vis_*.metal`, 3-axis M-RoPE `Pos = [3]u32` | **Qwen4-Specific** | **Do NOT inherit.** PHOTON baseline is text-only with standard 1-D positional indexing. |
| 19 GGUF IQ/K-quant formats & lookup tables | `src/quants.zig`, `src/iq_tables.zig`, `kernels/blocks/*`, `kernels/tables/*` | **Qwen4 / GGUF-Specific** | **Do NOT inherit in G0–G5.** Start with FP32/FP16/BF16 in Refract's own versioned schema; evaluate quantization only in G6 after numerical error analysis. |
| Qwen4 tiktoken pre-tokenizer, chat template, agent, TUI, HF downloader | `src/tokenizer.zig`, `src/unicode_tables.zig`, `src/chat.zig`, `src/agent.zig`, `src/tui.zig`, `src/models.zig` | **Qwen4 / Product-Specific** | **Do NOT inherit.** PHOTON paper uses LLaMA tokenizer (32,000 vocab) for 600M–1.2B baselines; tiny synthetic models use simple token IDs. |

---

## 6. Concurrency Analysis & Lessons for Refract's Multi-Session Scheduler

### 6.1 Why Mote Serializes Generation

Although `src/http.zig` spawns one OS thread per incoming TCP connection and `src/state.zig` maintains `slots: [4]?Slot`, Mote executes **strictly one request at a time** end-to-end. Four coupled design choices enforce this serialization:

1. **Coarse-grained global engine mutex (`src/api.zig:32,97-98`):** `Server.chatCompletions` acquires `self.lock.lock()` immediately after prompt tokenization and holds it across vision encoding, slot acquisition, full prefill, the entire token-by-token decode loop, and SSE streaming until the reply finishes or the client disconnects.
2. **Model-owned singleton `Scratch` and `Ctl` buffers (`src/model.zig:529-532`):** All intermediate activations (`scratch`), control inputs (`ctl`, `head_ctl`), staging buffers (`embd_rows`, `ngrams`), and logit buffers (`logits`, `stats`) live directly on `Model`, not per-session or per-batch. Concurrent forwards would immediately clobber each other's GPU scratch memory.
3. **Prefix-cache slots, not concurrent batch slots (`src/state.zig:209-254`):** The 4 `Slot`s exist solely to preserve multi-turn conversation prefixes across sequential requests (LRU / longest-prefix eviction). Only one `Slot` is bound to `.slot` buffer indices during `Model.run`.
4. **Scalar single-sequence kernel ABI (`kernels/model.h:12-27`):** `Ctl` carries a single `uint pos`, `uint n`, and `uint cur`, and every attention/state kernel assumes all `n` rows belong to one contiguous sequence starting at `pos` inside one `State`'s KV buffers. It cannot represent a ragged batch of $B$ independent sessions at different sequence positions $(pos_0, \dots, pos_{B-1})$ with independent KV tables.

### 6.2 Architectural Lessons for Refract's Multi-Session PHOTON Scheduler

PHOTON's primary reported advantage over conventional Transformers is **high-concurrency long-context throughput per unit of memory** (because coarse upper-level states compress KV history by $\prod C_l$ while lower-level local caches stay bounded to chunk windows). To avoid locking Refract into Mote's single-stream ceiling, Refract should establish four structural boundaries early (starting in `G0`/`G4` interfaces and exercised in `G6`):

1. **Three-tier resource separation:**
   - **Immutable `Model` weights** (read-only shared across all sessions; encoder weights cleanly separable from decoder weights for RecGen release).
   - **Per-session `SessionState`** (isolated coarse KV/latent caches, bounded local decoder caches, chunk rollover buffers, RNG state, cancellation flag — zero cross-session sharing so interleaving/cancellation/reset cannot contaminate another session per Mandate Section 12).
   - **Per-step `ExecutionBatch` / `ScratchArena`** (dynamically sized or pooled workspace for the active scheduled batch of sessions, decoupled from `Model`).
2. **Batch-descriptor kernel ABI (instead of scalar `Ctl.pos`):**
   - Pass a compact per-item descriptor array (`BatchItem{ session_id, seq_pos, chunk_offset, coarse_len, local_len, cache_table_offset }`) in shared memory alongside flat/paged per-level cache buffers.
   - This allows a single Metal command buffer to step multiple concurrent sessions (homogeneous decode steps, or mixed local-decode + coarse-update waves) without per-session GPU serialization.
3. **Iteration-level scheduling with backpressure and fairness (Mandate Section 11):**
   - Never hold a global mutex across a whole generation request. Instead, admit requests into a bounded scheduler queue based on explicit per-level memory accounting (`working_set_share` headroom minus active sessions' coarse + local + scratch bytes).
   - Step admitted sessions at chunk/token boundaries so interactive single-stream latency (TTFT / ITL) and cancellation responsiveness remain measurable and bounded even under concurrency 2/4/8+.
4. **Separate command-buffer submission from synchronous wait (when concurrent):**
   - Mote waits synchronously at the end of every `Model.run` before sampling the next token. Refract can preserve simple synchronous execution during `G4` parity verification, then overlap CPU scheduling/sampling/tokenization for batch $t$ with GPU execution of batch $t+1$ via double-buffered control/logit arenas in `G6` — measuring single-stream latency vs aggregate throughput tradeoffs honestly (Mandate Section 2 & 13).
