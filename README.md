# Refract

[![macOS 26.0+ Apple Silicon](https://img.shields.io/badge/macOS_26.0%2B-Apple_Silicon-1d1d1f?style=flat-square&logo=apple&logoColor=white)](#requirements)
[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-f7a41d?style=flat-square&logo=zig&logoColor=white)](https://ziglang.org)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-0969da?style=flat-square)](LICENSE)
[![Support on Ko-fi](https://img.shields.io/badge/Ko--fi-Support-FF5E5B?style=flat-square&logo=kofi&logoColor=white)](https://ko-fi.com/cerebralcoding/goal?g=1)

Hardware-native **Zig + Metal 4** inference and hierarchical autoregressive engine for **Apple Silicon** (`macOS 26.0+ arm64`), supporting:

- **Canonical Pure 8-Bit `HINT8-PC` + Apple M5 NAX W8A8:** 256-point signed Walsh–Hadamard rotated per-channel `int8` weights with native `int8 × int8 → int32`, Dual-FP16 (`hi+lo`) exact small-M (`M = 1..8`), and FP16-in `half × int8` Apple M5 (`MTLGPUFamilyApple10`) Neural Accelerator (NAX) execution, native Metal 4 command queues, two-tier `MTLResidencySet` (1 s keepalive), native `MTL4Compiler` + persistent `MTL4Archive` PSO disk cache, zero-copy `mmap` `RFRT v1` loading, and `INT8` KV caches.
- **`Inkling-2-Mini` (`inkling2-loop`, native non-BF16 hybrid paradigm):** 24-layer looped MoE (`core 6..18 × 3 = 48` visits, 128 experts top-8, 20 local SWA-1024 + 4 global layers, 1M context) preserving official **native `NVFP4` (`E2M1` + `FP8_E4M3`) and `MXFP8` (`FP8_E4M3` + `UE8M0`)** MoE expert bytes untouched while quantizing dense projections, `lm_head`, 23-layer Vision Tower, and drafters to `HINT8-PC` and `embed_tokens` to Affine-U8-G64 (`17.28 GiB` single-file `RFRT v1`, `1.61 s` eager startup, native 40px vision tiling with image-boundary prefix caching, embedded `DFlash-2` + native `DSpark` with automatic DSpark skip, continuous batching `B = 1..8`, plus `/v1/responses` and `/v1/messages` serving endpoints).
- **`Muse-Glimmer-1.5-30B` (`muse-glimmer`):** 52-layer dense `[Local SWA-2048 × 3, Global NoPE]` transformer (`16:1` GQA, sigmoid output gate, 1M context with selectable `--kv-quant q4|i8|f32`), `BM=64×BN=64` NAX prefill FlashAttention, `M = 2..16` `BK64-SG8` stacked4 + SWA-2048 Split-K64×64 verify, embedded 50-layer ViT-G/14 Vision tower (`hd=96` NAX FlashAttention), embedded INT8 `DFlash-2` block-16 (FP16/16-split fast `lm_head` screening) + SuffixDecoding cascade with `<atem:function_calls>` tool-call drafting, `1 ms` channel-header prefix cache, `K<=128` Bitonic GPU Split-V Top-K / `sum_exp` / penalty verification, zero-SRAM `64×64` NAX, and continuous batched decode (`B = 2..8`).
- **`Qwen4-35B-A3B` MoE (`qwen4-moe`, native architecture — non-PHOTON):** 40-layer hybrid Gated DeltaNet + Qwen Sparse Attention + 256-expert top-8 MoE + 4-stream Hyper-Connections + 1M context, `295.8 ms` warm zero-copy `mmap` load, `20.27 GiB` zero-copy GPU / `0 B` VRAM CPU-mmap Engram N-gram tables plus composable KGDAG `NGRAM-HINT4` (`76 B/row`, `11.33 GiB`) support, upstream `davidtai/turbonax` composable Metal 4.0 INT8 NAX KGDAG & kernel-group integration (`turbonax_nax_int8`, `turbonax_dense_int8`, `turbonax_hc`, `turbonax_gdn`, `turbonax_qsa`, `turbonax_quant`, and `refract_ple`) for **HINT2**, **HINT3–HINT6**, and **HINT8** weights, embedded 27-layer Vision tower, `M = 1..8` Dual-FP16 NAX Hyper-Connections / MoE shared & multi-slot / `lm_head` (with opt-in 2-bit coarse-2 `lm_head` argmax screening), dual embedded drafters (default INT8 `DFlash-2` + SuffixDecoding cascade and opt-in continuous-batched Q4-G64 native `MTP-N`), and continuous batched MoE decode (`B = 2..8`).
- **`Qwen3.8-27B` / `Qwen3.5` (`qwen38-hybrid-photon`, native GDN+Attention default with optional coarse PHOTON):** 48 Gated DeltaNet + 16 full-attention layers running lossless dense NAX attention up to 256K by default (`--recall exact`) with optional `--recall coarse` Hybrid PHOTON KV compression, embedded Vision tower (3D M-RoPE), zero-copy `mmap` load, `<1 ms` header prefix cache, fused 1-barrier/tok GDN + in-register pending replay, Dual-FP16 (`hi+lo`) exact `M = 3..8` NAX verify + `BLOCK_K=64` tuning & FP16-in `half × int8` verify, parallelized `B = 2..8` Split-K SDPA, `K<=128` Bitonic GPU Top-K, and lossless speculative drafting (zero-drift target-hidden Q4-G64 `MTP-N` + SAM Tier-1 + V2 rate/nucleus GPU early-exit, FP16/16-split Q2-rescore `DFlash-2` `lm_head`, and hybrid `SAM → DFlash-2 ↔ MTP` `cascade`).
- **PHOTON Hierarchical Architecture (`photon-hierarchical`):** Clean-room implementation of the ACL 2026 **PHOTON** hierarchical architecture with Split-Region SWA (`W=128`), JEPA/EMA + scheduled `RecGen` (`0` lower-encoder decode dispatches), `INT8 KV^(2)`, trainable Lightning-Indexer sparse recall (`H=16` halo), optional SigLIP Vision tower, and pure-Zig + Metal training/distillation (`zig build train`, `zig build convert`).

> [!WARNING]
> **Experimental / Pre-Release Software (`0.6.1-experimental`)**
>
> Refract is an **experimental research inference engine** under active development and is **not production-ready**. CLI flags, HTTP/SSE serving endpoints, internal Zig/Metal APIs, and the `RFRT v1` binary checkpoint format may change without notice prior to `1.0`.
>
> - **Independent research implementation:** Refract has no official affiliation with, endorsement by, or compatibility certification from Fujitsu Limited, Qwen / Alibaba Cloud, Meta Superintelligence Labs, Thinking Machines Lab, or Apple, and makes no claim of patent clearance or compatibility with unpublished proprietary weights or conversion pipelines.
> - **No bundled weights in git:** Model checkpoints (`.rfrt`) are never committed to this repository and live locally in gitignored `zig-out/models/` (pre-converted checkpoints are published on Hugging Face: [CerebralCoding/Inkling-2-Mini-Refract-HINT8](https://huggingface.co/CerebralCoding/Inkling-2-Mini-Refract-HINT8), [CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8](https://huggingface.co/CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8), [CerebralCoding/Qwen4-35B-A3B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8), and [CerebralCoding/Qwen3.8-27B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen3.8-27B-Refract-HINT8)).

## Requirements

- **Hardware / OS:** macOS `26.0+` on Apple Silicon (`aarch64-macos.26.0`, Mach-O `minos 26.0`; verified live on Apple M5 Max, 128 GiB UMA, macOS `27.3.1`)
- **Compiler:** Zig `0.17.1`
- **Metal Toolchain:** Xcode `27.3` Metal Toolchain (`-std=metal4.0` / AIR 2.8 default for `macOS 26.0+`; `-std=metal4.1` / AIR 2.9 automatic on `-Dtarget=aarch64-macos.27.0` or explicit `-Dmetal-std=metal4.1`)
- **Runtime Dependencies:** Native Apple frameworks only (`Metal`, `Foundation`, `ImageIO`, `CoreGraphics`, `CoreFoundation`, `libobjc`, `libSystem`) — zero Python, JavaScript, MLX, PyTorch, or llama.cpp dependencies

## Architecture Highlights

- **Unified `RFRT v1` Binary Format ([docs/CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md)):** Single `FORMAT_VERSION = 1` container with 64/256-byte aligned payloads, zero-copy `mmap` loading, SHA-256 integrity checks, native non-BF16 dtypes (`fp4_e2m1_packed`, `fp8_e4m3`, `fp8_ue8m0`), and header-dispatched `arch_tag` (`"photon-hierarchical"`, `"qwen38-hybrid-photon"`, `"qwen4-moe"`, `"muse-glimmer"`, `"inkling2-loop"`).
- **Upstream TurboNAX Composable Metal 4.0 INT8 NAX KGDAG & Kernel-Group Support:** Consumes pinned upstream [davidtai/turbonax](https://github.com/davidtai/turbonax) (`3.0.0`) via Quickpack (`qpk`) as a real Zig dependency, compiling served KGDAG kernel groups (`turbonax_nax_int8`, `turbonax_dense_int8`, `turbonax_hc`, `turbonax_gdn`, `turbonax_qsa`, `turbonax_quant`, and Refract's `refract_ple` NGRAM-HINT4 gather group) AOT into `turbonax_fused.metallib` (`rt_jit == 0`) and dispatching whole kernel groups through Quicksilver's fail-closed `op_contract` / `PipelineCache` / `ReplayGraph` runtime bridged zero-copy into Refract's Metal 4 `ComputeEncoder` for **HINT2**, **HINT3–HINT6**, **HINT8**, and **NGRAM-HINT4** (`76 B/row`) PLE tables.
- **Pure 8-Bit `HINT8-PC` & Metal 4 NAX:** Deterministic 256-point signed Fast Walsh–Hadamard Transform (`H_256 · D(seed)`) + per-channel FP32-scaled `int8` weights (inspired by David Tai's [HINT8 / TurboNAX](https://github.com/davidtai/turbonax)), native M5 NAX `W8A8` (`int8 × int8 → int32`), Dual-FP16 (`hi+lo`) exact `M = 1..8`, and FP16-in (`half × int8`) verify/prefill/MoE kernels, two-tier `MTLResidencySet` keepalive + persistent `MTL4Archive` PSO disk caching, fused FWHT-256 decode GEMV, `K<=128` Bitonic GPU Top-K, and continuous batched decode.
- **Pure-Zig OpenAI Serving & Chat (`refract serve` + `refract chat`):** Native HTTP/1.1 + SSE server (`127.0.0.1:8080` default) auto-detecting `RFRT v1` `arch_tag` with `GET /v1/models/<id>`, streaming zero-DOM 6-thread parallel BPE tokenizer (pre-decoded slab + zero-alloc decode), pure-Zig Hugging Face Jinja2 chat-template engine (`src/serve/jinja.zig`) with O(N) unnamed tool-call backfill, reusable loop frames, and special-token provenance, streaming `<think>` reasoning separation (`reasoning.effort` / `thinking.type` aliases), `ignore_eos` / `min_tokens` / `stop_token_ids`, multi-family tool-call parsing & `JsonMask` constrained decoding (unconstrained speculative fast-path + DFA bitset cache), multimodal `image_url` decoding via single-pass unrolled Base64 LUT + Apple `ImageIO` + 128 MiB LRU `VisionEmbedCache`, LRU prefix caching, `--api-key` auth, and Prometheus `/metrics`.

## Pre-Converted Pure 8-Bit Checkpoints (Hugging Face)

| Model | Hugging Face Repo | Size | Architecture & Bundled Components | Recommended Mac |
|---|---|---:|---|---|
| **Inkling-2-Mini** | [CerebralCoding/Inkling-2-Mini-Refract-HINT8](https://huggingface.co/CerebralCoding/Inkling-2-Mini-Refract-HINT8) | `17.28 GiB` (`17.76 GiB` idle GPU) | `inkling2-loop` (native `NVFP4`/`MXFP8` MoE + `HINT8-PC` dense/vision/drafters + `A8G64` embed), 1M ctx, 23L Vision, embedded `DFlash-2` + `DSpark` | `>= 32 GiB` UMA |
| **Muse-Glimmer-1.5-30B** | [CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8](https://huggingface.co/CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8) | `30.42 GiB` (`30.32 GiB` GPU) | `muse-glimmer` (`HINT8-PC`), 1M ctx (`q4\|i8\|f32` KV), 50L ViT-G/14 Vision, embedded `DFlash-2` | `>= 48 GiB` UMA |
| **Qwen4-35B-A3B** | [CerebralCoding/Qwen4-35B-A3B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8) | `55.08 GiB` (`33.93 GiB` GPU) | `qwen4-moe` (`HINT8-PC`), 1M ctx, 20.27 GiB zero-copy GPU / CPU-mmap Engram, 27L Vision, embedded `DFlash-2` + native `MTP` | `>= 64 GiB` UMA |
| **Qwen3.8-27B** | [CerebralCoding/Qwen3.8-27B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen3.8-27B-Refract-HINT8) | `32.57 GiB` (`29.27 GiB` GPU) | `qwen38-hybrid-photon` (`HINT8-PC`), 256K ctx, 27L Vision, native `MTP`, embedded `DFlash-2` | `>= 48 GiB` UMA |

## Verified Apple M5 Max Benchmarks

### 1. `Qwen4-35B-A3B` Pure 8-Bit Showdown (`llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Head-to-head `llmprobe` benchmark (forced 192-token decode via `ignore_eos` + `min_tokens`, `prefill_chunk = 8,192`, `kv_quant = i8`, `--max-concurrency 8`) comparing **Refract `0.5.14-experimental` ([CerebralCoding/Qwen4-35B-A3B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8): official BF16-derived `HINT8-PC`, zero-copy GPU PLE Engram on 128 GiB UMA / `0 B` VRAM CPU-mmap fallback on 64 GiB Macs, 8-slot self-contained prefix cache, `307.9 ms` warm zero-copy `mmap` load) in default `--draft-mode cascade` (`incoai/Qwen4-35B-A3B-DFlash2` + SuffixDecoding, `33.93 GiB` GPU weights) and opt-in `--draft-mode mtp` (continuous batched Q4-G64 native MTP-N + KV-only MTP prefill, `34.49 GiB` GPU weights)** against **`mlx-serve 26.12.6` ([ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit](https://huggingface.co/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit): MLX `0.33.0`, 8-bit Affine-G64 + MTP exact + PLD, `kv8`, `--max-concurrent 8`)**:

| Metric | Refract `cascade` (`0.5.14`, Greedy `t=0`) | Refract `cascade` (`0.5.14`, Creative `t=1.0, top_p=0.95`) | Refract `mtp` (`0.5.14`, Greedy `t=0`) | Refract `mtp` (`0.5.14`, Creative `t=1.0, top_p=0.95`) | `mlx-serve 26.12.6` (Greedy) | `mlx-serve 26.12.6` (Creative) | Best Greedy Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short-prompt decode (median) | **`185.5 tok/s`** (`194.3` max, `192.9` sust) | **`169.7 tok/s`** (`171.9` max, `176.3` sust) | `183.0 tok/s` (`184.4` max, `189.9` sust) | `163.7 tok/s` (`198.4` max, `187.3` sust) | `169.2 tok/s` (`170.9` sust) | `157.4 tok/s` (`151.7` sust) | **`+9.6%`** (`cascade`) / **`+7.8%`** creative (`cascade`) |
| Short-prompt TTFT (median) | **`65 ms`** | **`65 ms`** | `68 ms` | `70 ms` | `91 ms` | `93 ms` | **`1.40×` faster** (`cascade`) |
| Prefill (`10.4K` prompt, median) | **`6,984.6 tok/s`** | **`6,991.9 tok/s`** | `6,859.8 tok/s` | `6,827.7 tok/s` | `5,744.8 tok/s` | `5,772.9 tok/s` | **`+21.6%`** (`cascade`) / **`+19.4%`** (`mtp`) |
| Unseen prefill (`6.9K` prompt, median) | **`7,275.4 tok/s`** | **`7,252.1 tok/s`** | `7,148.6 tok/s` | `7,004.1 tok/s` | `5,937.7 tok/s` | `5,927.3 tok/s` | **`+22.5%`** (`cascade`) / **`+20.4%`** (`mtp`) |
| Speculative decode (predictable / novel) | **`427.2`** / **`147.3 tok/s`** (`2.90×`) | **`437.9`** / **`140.1 tok/s`** (`3.13×`) | `273.0` / `138.7 tok/s` (`1.97×`) | `276.5` / `139.9 tok/s` (`1.98×`) | `313.7` / `142.5 tok/s` (`2.20×`) | `333.4` / `138.1 tok/s` (`2.41×`) | **`+36.2%`** / **`+3.4%`** (`cascade`) |
| Prefix cache warm TTFT (`10.6K` exact / next-turn) | **`1 ms`** (`1,532×`) / **`77 ms`** (`20.2×`) | `2 ms` (`768×`) / `82 ms` (`19.0×`) | **`1 ms`** (`1,565×`) / `82 ms` (`19.4×`) | `3 ms` (`539×`) / **`80 ms`** (`20.4×`) | `56 ms` (`32.7×`) / `142 ms` (`13.1×`) | `57 ms` (`32.2×`) / `141 ms` (`13.2×`) | **`56×`** (`cascade`/`mtp`) / **`1.84×`** (`cascade`) |
| Concurrent batching (`2` / `4` / `6` / `8` streams agg.) | **`315.3`** / `326.0` / **`520.3`** / **`635.8 tok/s`** (`519.0–1,028.0` dec sum) | `268.2` / **`369.2`** / **`526.5`** / **`482.4 tok/s`** (`399.4–933.6` dec sum) | `252.0` / **`377.6`** / `471.4` / `515.8 tok/s` (`319.7–719.0` dec sum) | `196.7` / `335.4` / `454.6` / `446.3 tok/s` (`238.0–647.5` dec sum) | `168.0` / `194.7` / `231.3` / `245.2 tok/s` | `134.2` / `214.3` / `225.0` / `260.2 tok/s` | **`1.88×–2.59×`** (`cascade`/`mtp`) |
| Context scaling `16K` (decode / prefill) | `159.5` / **`6,929 tok/s`** | `175.5` / **`6,862 tok/s`** | **`175.2`** / `6,808 tok/s` | **`185.7`** / `6,799 tok/s` | `137.8` / `5,836 tok/s` | `152.3` / `5,815 tok/s` | **`+27.1%`** (`mtp`) / **`+18.7%`** (`cascade`) |

### 2. `Qwen3.8-27B` Pure 8-Bit Showdown (`llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Head-to-head `llmprobe` v2 benchmark (forced 192-token decode via `ignore_eos` + `min_tokens`, `kv_quant = i8`, `--max-concurrency 8`, default exact dense NAX attention) comparing **Refract `0.5.14-experimental` ([CerebralCoding/Qwen3.8-27B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen3.8-27B-Refract-HINT8): official [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) in `HINT8-PC` + embedded Vision, zero-copy `mmap` load, `<1 ms` header prefix cache, fused 1-barrier/tok GDN + in-register pending replay, Dual-FP16 (`hi+lo`) exact small-M & Apple10 NAX `half × int8` verify, parallelized `B = 2..8` Split-K SDPA, `K<=128` Bitonic GPU Top-K, `JsonMask` unconstrained fast-path + 6-thread BPE) in both `--draft-mode cascade` (`z-lab/Qwen3.8-27B-DFlash2` block-16 with Q2-rescore `lm_head` + hybrid `SAM → DFlash-2 ↔ MTP` cascade, `29.27 GiB` GPU weights / `30.92 GiB` total GPU) and `--draft-mode mtp` (zero-drift target-hidden Q4-G64 native MTP-N + SAM Tier-1 + V2 rate/nucleus GPU early-exit, `27.60 GiB` GPU weights / `28.80 GiB` total GPU)** against **`mlx-serve 26.12.6` (MLX `0.33.0`, local 64-layer `Qwen3.8-27B-Uncensored-MLX-8bit`: 8-bit Affine-G64 + MTP exact + DFlash-2 + PLD, `kv8`, `--max-concurrent 8`)**:

| Metric | Refract `cascade` (Greedy `t=0`) | Refract `cascade` (Creative `t=1.0, top_p=0.95`) | Refract `mtp` (Greedy `t=0`) | Refract `mtp` (Creative `t=1.0, top_p=0.95`) | `mlx-serve 26.12.6` (Greedy) | Best Greedy Delta |
|---|---:|---:|---:|---:|---:|---:|
| Short-prompt decode (median) | **`219.2 tok/s`** (`95.4–219.9`, `98.6` sust) | **`79.5 tok/s`** (`52.2–84.0`, `83.5` sust) | `218.4 tok/s` (`111.1–218.9`, `68.9` sust) | `63.3 tok/s` (`58.0–63.5`, `62.5` sust) | `84.2 tok/s` (`84.3` sust) | **`2.60×` faster** (`cascade`) / **`2.59×`** (`mtp`) |
| Short-prompt TTFT (median) | **`104 ms`** (`104–105 ms`) | `106 ms` | `106 ms` (`105–106 ms`) | `105 ms` (`105–106 ms`) | `195 ms` | **`1.88×` faster** |
| Prefill (`10.4K` prompt, median) | `1,522.8 tok/s` | `1,522.5 tok/s` | **`1,528.9 tok/s`** | **`1,528.9 tok/s`** | `1,193.6 tok/s` | **`+28.1%`** (`mtp`) |
| Unseen prefill (`6.8–6.9K` prompt, median) | `1,617.6 tok/s` | `1,613.1 tok/s` | **`1,621.7 tok/s`** | **`1,624.6 tok/s`** | `1,196.8 tok/s` | **`+35.5%`** (`mtp`) |
| Speculative decode (predictable / novel) | **`217.5`** / **`220.7 tok/s`** (`0.99×`) | **`120.1`** / `38.5 tok/s` (`3.12×`) | `215.5` / `51.1 tok/s` (`4.22×`) | `84.0` / **`39.2 tok/s`** (`2.14×`) | `187.4` / `60.9 tok/s` (`3.08×`) | **`+16.1%`** spec / **`3.62×`** novel (`cascade`) |
| Prefix cache warm TTFT (`10.6K` exact / sibling / next-turn) | **`1 ms`** (`6,969×`) / `121 ms` (`57.6×`) / **`152 ms`** (`46.3×`) | `1 ms` (`6,976×`) / `121 ms` (`57.7×`) / `188 ms` (`37.5×`) | **`1 ms`** (`6,937×`) / `121 ms` (`57.4×`) / `184 ms` (`38.1×`) | `1 ms` (`6,937×`) / **`120 ms`** (`57.8×`) / `187 ms` (`37.5×`) | `101 ms` (`88.0×`) / `170 ms` (`52.3×`) / `303 ms` (`29.6×`) | **`101×`** / **`1.40×`** / **`1.99×`** (`cascade`) |
| Concurrent batching (`2` / `4` / `6` / `8` streams agg.) | **`137.9`** / **`203.5`** / **`245.3`** / **`268.8 tok/s`** (`187.3–403.2` dec sum) | **`146.6`** / **`215.0`** / **`233.6`** / **`253.4 tok/s`** (`194.4–454.8` dec sum) | `124.8` / `184.0` / `217.7` / `236.6 tok/s` (`158.8–350.7` dec sum) | `123.0` / `189.3` / `216.4` / `230.8 tok/s` (`167.8–364.5` dec sum) | `55.5` / `85.9` / `72.9` / `87.0 tok/s` (`69.5–111.0` dec sum) | **`2.37×–3.36×`** (`cascade`) / **`2.14×–2.99×`** (`mtp`) |
| Context scaling prefill (`512` / `4.2K` / `8.2K` / `16.3K`) | `1,629` / `1,662` / `1,594` / `1,366 tok/s` | `1,618` / `1,646` / `1,594` / `1,367 tok/s` | **`1,962`** / `1,665` / `1,603` / `1,370 tok/s` | `1,637` / **`1,683`** / **`1,605`** / **`1,373 tok/s`** | `1,051` / `1,261` / `1,179` / `1,139 tok/s` | **`1.20×–1.87×`** |
| Context scaling decode (`512` / `4.2K` / `8.2K` / `16.3K`) | `52.2` / `55.6` / `57.5` / `63.1 tok/s` | `50.4` / `57.1` / `63.3` / `54.7 tok/s` | `51.9` / `60.2` / `59.4` / `55.5 tok/s` | **`66.3`** / **`64.5`** / `56.6` / `57.1 tok/s` | **`96.5`** / **`83.3`** / **`84.5`** / **`76.2 tok/s`** | `-27.7%` (`4.2K`) / `-17.2%` (`16.3K`, `cascade`) |

### 3. `Muse-Glimmer-30B` Pure 8-Bit Showdown (`llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Head-to-head `llmprobe` benchmark (forced 192-token decode via `ignore_eos` + `min_tokens`, `kv_quant = i8`, `--max-context 32768`, `--max-concurrency 8`, identical 52-layer `d=6656` / `32:2` GQA / SWA-2048+NoPE architecture + 5-layer `block_size=16` DFlash drafter) comparing **Refract `0.5.14-experimental` ([CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8](https://huggingface.co/CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8): `HINT8-PC`, `draft_mode=cascade`, `30.32 GiB` GPU weights / `32.24 GiB` total GPU, `0.84 s` warm load, 1–2 ms greedy+stochastic channel-header prefix cache, batch prefix-cache preservation + fair prefill/decode interleaving, `64×128` NAX prefill + `BK64-SG8` verify + zero-barrier `lm_head_argmax`, Bitonic GPU Top-K+`sum_exp`)** against **`mlx-serve 26.12.6` ([ddalcu/Muse-Glimmer-30B-MLX-Serve-8bit](https://huggingface.co/ddalcu/Muse-Glimmer-30B-MLX-Serve-8bit): MLX `0.33.0`, 8-bit Affine-G64 + 8-bit DFlash `block_size=16` wide NAX verify lane + PLD, `kv8`, `--ctx-size 32768 --max-concurrent 8`)**; `llmprobe --quick` smoke suite verified `100%` Core Surface (`6/6`) and `100%` Engine Conformance (`models 4/4`, `chat 29/29`) on `0.5.14-experimental` (full conformance/capability/fidelity suite previously verified on `0.5.1-experimental`: `100%` Surface Core `9/9`, `97.4%` Conformance `76/78`, `100%` Model Capability `36/36` strong, `100%` Engine Fidelity `36/36` Cloze / `3/3` byte-exact greedy / `36/36` logprob consistency):

| Metric | Refract `cascade` (Greedy `t=0`) | Refract `cascade` (Creative `t=1.0, top_p=0.95`) | `mlx-serve 26.12.6` (Greedy) | `mlx-serve 26.12.6` (Creative) | Greedy / Creative Delta |
|---|---:|---:|---:|---:|---:|
| Forced 192-tok decode (median) | **`71.8 tok/s`** (`54.4–78.5`, `60.5` sust) | **`62.4 tok/s`** (`55.0–72.5`, `50.0` sust) | `61.2 tok/s` (`54.6–76.8`, `59.2` sust) | `50.4 tok/s` (`49.2–55.9`, `52.8` sust) | **`+17.3%`** / **`+23.8%`** |
| Short-prompt TTFT (median) | **`139 ms`** | **`140 ms`** | `225 ms` | `229 ms` | **`1.62×`** / **`1.64×` faster** |
| Prefill (`8.9K` prompt / unseen `7.1K`) | **`1,701.8`** / **`1,733.8 tok/s`** | **`1,699.5`** / **`1,723.9 tok/s`** | `890.1` / `879.7 tok/s` | `885.2` / `872.8 tok/s` | **`1.91×`** / **`1.97×` faster** |
| Context scaling decode (`558` / `4.2K` / `8.2K` / `16.3K`) | **`89.3`** / **`69.4`** / **`66.2`** / **`56.7 tok/s`** | **`76.6`** / **`68.6`** / **`50.5`** / **`47.5 tok/s`** | `54.4` / `41.4` / `40.9` / `40.1 tok/s` | `44.3` / `36.6` / `39.9` / `30.9 tok/s` | **`1.41×–1.68×`** / **`1.54×`** at `16K` creative |
| Context scaling prefill (`558` / `4.2K` / `8.2K` / `16.3K`) | **`1,613`** / **`1,699`** / **`1,695`** / **`1,596 tok/s`** | **`1,613`** / **`1,685`** / **`1,695`** / **`1,598 tok/s`** | `893` / `931` / `886` / `873 tok/s` | `857` / `946` / `878` / `871 tok/s` | **`1.81×–1.91×`** |
| Prefix cache (`9.3K` exact / sibling / next-turn TTFT) | **`2 ms`** (`2,767×`) / **`131 ms`** / **`204 ms`** | **`1 ms`** (`5,532×`) / **`130 ms`** / **`207 ms`** | `358 ms` (`28.8×`) / `345 ms` / `401 ms` | `366 ms` (`28.2×`) / `358 ms` / `308 ms` | **`179×`** / **`2.63×`** / **`1.97×`** |
| Continuous batching (`×2` / `×4` / `×6` / `×8` agg.) | **`122.1`** / **`189.7`** / **`228.1`** / **`208.8 tok/s`** (`182.2–524.2` dec sum) | **`151.4`** / **`157.8`** / **`177.1`** / **`193.9 tok/s`** (`272.7–453.7` dec sum) | `114.9` / `54.6` / `66.2` / `74.1 tok/s` (`88.1–223.2` dec sum) | `61.8` / `53.7` / `65.6` / `73.0 tok/s` (`86.1–187.1` dec sum) | **`1.06×–3.47×`** (`2.82×` at `×8`) / **`2.45×–2.94×`** |

## Install, Build & Standalone CLI

```sh
# Install pre-built Apple Silicon binary via Homebrew (macOS 26.0+ / Metal 4)
brew install CerebralCoding/tap/refract

# Or build standalone release binary from source (macOS 26.0+ arm64, embedded MSL 4.0 / AIR 2.8 metallibs)
# First checkout: install Quickpack (`qpk`) if missing and sync/verify upstream `davidtai/turbonax` kernels
./scripts/ensure-qpk.sh   # or: zig build qpk
zig build -Doptimize=ReleaseFast

# Subsequent offline builds (skip re-running qpk sync)
zig build -Doptimize=ReleaseFast -Dskip-qpk=true

# Optional: select Metal Shading Language target explicitly
zig build -Dmetal-std=metal4.0
zig build -Dmetal-std=metal4.1

# Run full Apple Silicon verification matrix
zig build test --summary all

# Hardware & Metal 4 capability probe + GPU self-test
./zig-out/bin/refract probe
./zig-out/bin/refract --version
```

### Standalone `refract` CLI Examples

```sh
# Pack official BF16 (or 8-bit MLX) Qwen4-35B-A3B into native qwen4-moe RFRT v1 (+ optional DFlash-2 & shared NGRAM-HINT4 PLE table)
./zig-out/bin/refract convert-qwen4 \
  --source /path/to/Qwen4-35B-A3B \
  --dflash2-dir /path/to/Qwen4-35B-A3B-DFlash2 \
  --ple-dir /path/to/Qwen4-35B-A3B-NGRAM-HINT4 \
  --output zig-out/models/qwen4-35b-a3b-hint8.rfrt

# Serve any RFRT v1 checkpoint (auto-detects muse-glimmer, qwen4-moe, qwen38-hybrid-photon, or photon-hierarchical)
./zig-out/bin/refract serve \
  --model zig-out/models/qwen4-35b-a3b-hint8.rfrt \
  --tokenizer /path/to/tokenizer.json \
  --chat-template /path/to/chat_template.jinja \
  --host 127.0.0.1 --port 8080

# Standalone Qwen4-35B-A3B generation (text or vision + DFlash-2 cascade)
./zig-out/bin/refract generate-qwen4 \
  --model zig-out/models/qwen4-35b-a3b-hint8.rfrt \
  --tokenizer /path/to/tokenizer.json \
  --chat --prompt "Explain Hadamard-rotated INT8 quantization concisely." \
  --max-tokens 256

# Pack Qwen3.8-27B into native HINT8-PC RFRT v1 (+ Vision + DFlash-2; runs exact dense attention by default) & generate
./zig-out/bin/refract convert-qwen38 \
  --teacher-dir /path/to/Qwen3.8-27B \
  --draft-dir /path/to/Qwen3.8-27B-DFlash2 \
  --out zig-out/models/qwen38-27b-hint8.rfrt
./zig-out/bin/refract generate-qwen38 \
  --model zig-out/models/qwen38-27b-hint8.rfrt \
  --tokenizer /path/to/tokenizer.json \
  --prompt "Write a Zig ring buffer:" --draft-mode cascade --stats

# Pack Muse-Glimmer-1.5-30B into native muse-glimmer HINT8-PC RFRT v1 (+ 50L Vision + DFlash-2) & generate
./zig-out/bin/refract convert-muse \
  --source /path/to/Muse-Glimmer-1.5-30B \
  --dflash2-dir /path/to/Muse-Glimmer-1.5-30B-assistant \
  --output zig-out/models/muse-glimmer-1.5-30b-hint8.rfrt
./zig-out/bin/refract generate-muse \
  --model zig-out/models/muse-glimmer-1.5-30b-hint8.rfrt \
  --tokenizer /path/to/tokenizer.json \
  --chat-template /path/to/chat_template.jinja \
  --chat --prompt "Explain sliding-window attention and NoPE global layers concisely." \
  --max-tokens 256 --stats

# Pack Inkling-2-Mini into native hybrid RFRT v1 (preserves NVFP4/MXFP8 MoE + HINT8-PC dense/vision/drafters + A8G64 embed) & generate
./zig-out/bin/refract convert-inkling2 \
  --source /path/to/Inkling-2-Mini \
  --dflash2-dir /path/to/Inkling-2-Mini-DFlash2 \
  --output zig-out/models/inkling2-mini-hint8.rfrt
./zig-out/bin/refract generate-inkling2 \
  --model zig-out/models/inkling2-mini-hint8.rfrt \
  --tokenizer /path/to/tokenizer.json \
  --prompt "Explain looped transformer depth concisely." \
  --max-tokens 256 --stats

# Inspect any RFRT v1 checkpoint (header metadata, tensor count, SHA-256 validation)
./zig-out/bin/refract inspect --model zig-out/models/qwen4-35b-a3b-hint8.rfrt
./zig-out/bin/refract inspect --model zig-out/models/qwen38-27b-hint8.rfrt
```

## Repository Layout

- `src/core/` — Core Tensor ABI (`dtype`, `shape`, `tensor`, `quant` including `HINT8-PC`, `errors`)
- `src/metal/` — Objective-C/C Metal 4 ABI bridge (`bridge.h`, `bridge.m` with native `MTL4CommandQueue`, two-tier `MTLResidencySet` + 1 s keepalive, native `MTL4Compiler` + persistent `MTL4Archive` PSO disk cache, and chunked `>4 GiB` blits) and kernel/runtime wrappers
- `src/photon/` — Normative FP32 PHOTON config, parameter accounting, `f64`-accumulated reference ops, and forward/loss passes
- `src/inkling2/` — `Inkling-2-Mini` (`inkling2-loop`) native `NVFP4`/`MXFP8` MoE + `HINT8-PC` + `A8G64` converter, `RFRT v1` I/O, fused Apple10 NAX Vision Turbo (native 40px tiling), `DFlash-2` + `DSpark` drafters (with automatic DSpark skip), image-boundary multi-slot prefix caching, and continuous batched Metal 4 runtime
- `src/muse/` — `Muse-Glimmer-1.5-30B` (`muse-glimmer`) CPU oracle, `HINT8-PC` GPU converter, `RFRT v1` I/O, 8-thread parallel weight loading, 50-layer ViT-G/14 Vision tower, `DFlash-2` cascade, GPU Top-K/penalty verify, `Q4-G32`/`I8`/`F32` KV cache, and continuous batched Metal 4 runtime
- `src/qwen4/` — `Qwen4-35B-A3B` MoE (`qwen4-moe`) CPU oracle, `HINT8-PC` GPU converter, `RFRT v1` I/O + zero-copy GPU / CPU-mmap Engram tables, Vision, `DFlash-2` cascade + continuous-batched Q4-G64 native `MTP-N`, and continuous batched Metal 4 runtime
- `src/qwen38/` — `Qwen3.8-27B` / `Qwen3.5` Gated DeltaNet + Hybrid PHOTON (`qwen38-hybrid-photon`) converter, Vision (3D M-RoPE), batched `DFlash-2` / continuous-batched Q4-G64 `MTP-N` (hardware indirect early-exit) / `SuffixDecoding` drafters, packed multi-slot prefill, and continuous batched Metal 4 runtime
- `src/model/` — Unified `RFRT v1` schema, validator, zero-copy reader/writer, `SafetensorsFile`, and `ByteTokenizer`/`BpeTokenizer`
- `src/generation/`, `src/vision/`, `src/scheduler/` — CPU/Metal `HierGen`/`RecGen`, SigLIP ViT + Apple `ImageIO`, memory budgets, and `ConcurrentScheduler`
- `src/training/`, `src/conversion/` — Pure-Zig autograd, Metal GPU trainer (`mmap` token shards, gradient accumulation, atomic `RFTS v1` crash-resume, `HINT8` export), Streaming WSP compiler, Offline-Teacher LoRA, and BF16-NAX distillation
- `src/serve/` — OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) HTTP/1.1 + SSE server (`SO_NOSIGPIPE`, SIMD JSON escaping, continuous batching for `Inkling-2`, `Muse`, `Qwen4`, and `Qwen3.8`), pure-Zig HF Jinja2 template engine (`jinja.zig`), streaming `<think>`/tool-call parser, JSON Schema logit masking, LRU prefix cache, and `refract chat`
- `src/cli.zig`, `src/main.zig` — Standalone `refract` CLI
- `kernels/` — Independently authored Metal 4 (`metal4.0` / `metal4.1`) compute kernels (`probe.metal`, `photon_ops.metal`, `photon_int8.metal`, `photon_train.metal`, `vision_ops.metal`, `qwen38_gdn.metal`, `qwen38_dflash2.metal`, `qwen4_moe.metal`, `muse_glimmer.metal`, `inkling2.metal`, `inkling2_hint8.metal`, `inkling2_dflash2.metal`)
- `tests/` — Verification suites covering core ABI, PHOTON parity/long-context/vision/serving/scale-training, Jinja2/JSON Schema, NAX W8A8, `Qwen3.8-27B` Hybrid PHOTON + batched `DFlash-2`, `Qwen4-35B-A3B` MoE `HINT8-PC`, and `Muse-Glimmer-1.5-30B` `HINT8-PC`
- `benchmarks/` — Serialized benchmark driver (`bench.zig`) and flat Vanilla comparison baseline (`vanilla_metal.zig`)
- `docs/` — [PHOTON_SPEC.md](docs/PHOTON_SPEC.md), [TENSOR_ABI.md](docs/TENSOR_ABI.md), [CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md), [PROVENANCE.md](docs/PROVENANCE.md), and ADRs (`docs/adr/`)
- `research/` — [sources.lock.md](research/sources.lock.md), [EXPOSURE_LOG.md](research/EXPOSURE_LOG.md), and [PAPER_DISCREPANCIES.md](research/PAPER_DISCREPANCIES.md)

## Sponsor & Support

Refract is an independent open-source project built from scratch in Zig and Metal 4. If you find Refract useful or want to help accelerate its development, consider supporting the project via [Ko-fi](https://ko-fi.com/cerebralcoding/goal?g=1) or [GitHub Sponsors](https://github.com/sponsors/CerebralCoding). Contributions directly support continued independent engineering, additional compute and training hardware for larger open checkpoints, and upcoming Linux/CUDA backend support.

## License

Refract is licensed under the **Apache License, Version 2.0** (`Copyright 2026 Sebastian Christiansen`). See [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [docs/PROVENANCE.md](docs/PROVENANCE.md) for license terms, acknowledgements, attribution, and clean-room provenance details.
