# Refract

[![macOS 26.0+ Apple Silicon](https://img.shields.io/badge/macOS_26.0%2B-Apple_Silicon-1d1d1f?style=flat-square&logo=apple&logoColor=white)](#requirements)
[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-f7a41d?style=flat-square&logo=zig&logoColor=white)](https://ziglang.org)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-0969da?style=flat-square)](LICENSE)
[![Support on Ko-fi](https://img.shields.io/badge/Ko--fi-Support-FF5E5B?style=flat-square&logo=kofi&logoColor=white)](https://ko-fi.com/cerebralcoding/goal?g=1)

Hardware-native **Zig + Metal 4** inference and hierarchical autoregressive engine for **Apple Silicon** (`macOS 26.0+ arm64`), supporting:

- **Canonical Pure 8-Bit `HINT8-PC` + Apple M5 NAX W8A8:** 256-point signed Walsh–Hadamard rotated per-channel `int8` weights with native `int8 × int8 → int32` Apple M5 (`MTLGPUFamilyApple10`) Neural Accelerator (NAX) execution, native Metal 4 command queues & residency sets, and `INT8` KV caches.
- **`Muse-Glimmer-1.5-30B` (`muse-glimmer`):** 52-layer dense `[Local SWA-2048 × 3, Global NoPE]` transformer (`16:1` GQA, sigmoid output gate, 1M context with selectable `--kv-quant q4|i8|f32`), `BM=64×BN=64` NAX prefill FlashAttention, embedded 50-layer ViT-G/14 Vision tower (`hd=96` NAX FlashAttention), embedded INT8 `DFlash-2` block-16 + SuffixDecoding cascade with `<atem:function_calls>` tool-call drafting, `1 ms` channel-header prefix cache, Bitonic GPU Split-V Top-K / `sum_exp` / penalty verification, zero-SRAM `64×64` NAX, and continuous batched decode (`B = 2..8`).
- **`Qwen4-35B-A3B` MoE (`qwen4-moe`, native architecture — non-PHOTON):** 40-layer hybrid Gated DeltaNet + Qwen Sparse Attention + 256-expert top-8 MoE + 4-stream Hyper-Connections + 1M context, `20.27 GiB` zero-copy GPU / `0 B` VRAM CPU-mmap Engram N-gram tables, embedded 27-layer Vision tower, dual embedded drafters (default INT8 `DFlash-2` + SuffixDecoding cascade and opt-in continuous-batched Q4-G64 native `MTP-N`), and continuous batched MoE decode (`B = 2..8`).
- **`Qwen3.8-27B` / `Qwen3.5` (`qwen38-hybrid-photon`, native GDN+Attention default with optional coarse PHOTON):** 48 Gated DeltaNet + 16 full-attention layers running lossless dense NAX attention up to 256K by default (`--recall exact`) with optional `--recall coarse` Hybrid PHOTON KV compression, embedded Vision tower (3D M-RoPE), `0.91 s` warm parallel load, `<1 ms` header prefix cache, fused 1-barrier/tok GDN + in-register pending replay, parallelized `B = 2..8` Split-K SDPA, `float4` Bitonic GPU Top-K, and lossless speculative drafting (zero-drift target-hidden Q4-G64 `MTP-N` + SAM Tier-1 + V2 rate/nucleus GPU early-exit, Q2-rescore `DFlash-2` `lm_head`, and hybrid `SAM → DFlash-2 ↔ MTP` `cascade`).
- **PHOTON Hierarchical Architecture (`photon-hierarchical`):** Clean-room implementation of the ACL 2026 **PHOTON** hierarchical architecture with Split-Region SWA (`W=128`), JEPA/EMA + scheduled `RecGen` (`0` lower-encoder decode dispatches), `INT8 KV^(2)`, trainable Lightning-Indexer sparse recall (`H=16` halo), optional SigLIP Vision tower, and pure-Zig + Metal training/distillation (`zig build train`, `zig build convert`).

> [!WARNING]
> **Experimental / Pre-Release Software (`0.5.11-experimental`)**
>
> Refract is an **experimental research inference engine** under active development and is **not production-ready**. CLI flags, HTTP/SSE serving endpoints, internal Zig/Metal APIs, and the `RFRT v1` binary checkpoint format may change without notice prior to `1.0`.
>
> - **Independent research implementation:** Refract has no official affiliation with, endorsement by, or compatibility certification from Fujitsu Limited, Qwen / Alibaba Cloud, Meta Superintelligence Labs, or Apple, and makes no claim of patent clearance or compatibility with unpublished proprietary weights or conversion pipelines.
> - **No bundled weights in git:** Model checkpoints (`.rfrt`) are never committed to this repository and live locally in gitignored `zig-out/models/` (pre-converted checkpoints are published on Hugging Face: [CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8](https://huggingface.co/CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8), [CerebralCoding/Qwen4-35B-A3B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8), and [CerebralCoding/Qwen3.8-27B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen3.8-27B-Refract-HINT8)).

## Requirements

- **Hardware / OS:** macOS `26.0+` on Apple Silicon (`aarch64-macos.26.0`, Mach-O `minos 26.0`; verified live on Apple M5 Max, 128 GiB UMA, macOS `27.3.1`)
- **Compiler:** Zig `0.17.1`
- **Metal Toolchain:** Xcode `27.3` Metal Toolchain (`-std=metal4.0` / AIR 2.8 default for `macOS 26.0+`; `-std=metal4.1` / AIR 2.9 automatic on `-Dtarget=aarch64-macos.27.0` or explicit `-Dmetal-std=metal4.1`)
- **Runtime Dependencies:** Native Apple frameworks only (`Metal`, `Foundation`, `ImageIO`, `CoreGraphics`, `CoreFoundation`, `libobjc`, `libSystem`) — zero Python, JavaScript, MLX, PyTorch, or llama.cpp dependencies

## Architecture Highlights

- **Unified `RFRT v1` Binary Format ([docs/CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md)):** Single `FORMAT_VERSION = 1` container with 64-byte aligned payloads, SHA-256 integrity checks, and header-dispatched `arch_tag` (`"photon-hierarchical"`, `"qwen38-hybrid-photon"`, `"qwen4-moe"`, `"muse-glimmer"`).
- **Pure 8-Bit `HINT8-PC` & Metal 4 NAX:** Deterministic 256-point signed Fast Walsh–Hadamard Transform (`H_256 · D(seed)`) + per-channel FP32-scaled `int8` weights (inspired by David Tai's [HINT8 / TurboNAX](https://github.com/davidtai/turbonax)), native M5 NAX `W8A8` (`int8 × int8 → int32`) prefill and grouped MoE kernels, fused FWHT-256 decode GEMV, and continuous batched decode.
- **Pure-Zig OpenAI Serving & Chat (`refract serve` + `refract chat`):** Native HTTP/1.1 + SSE server (`127.0.0.1:8080` default) auto-detecting `RFRT v1` `arch_tag`, pure-Zig Hugging Face Jinja2 chat-template engine (`src/serve/jinja.zig`) with special-token provenance, streaming `<think>` reasoning separation, multi-family tool-call parsing & JSON Schema constrained decoding, multimodal `image_url` decoding via Apple `ImageIO`, LRU prefix caching, `--api-key` auth, and Prometheus `/metrics`.

## Pre-Converted Pure 8-Bit Checkpoints (Hugging Face)

| Model | Hugging Face Repo | Size | Architecture & Bundled Components | Recommended Mac |
|---|---|---:|---|---|
| **Muse-Glimmer-1.5-30B** | [CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8](https://huggingface.co/CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8) | `30.42 GiB` (`30.32 GiB` GPU) | `muse-glimmer` (`HINT8-PC`), 1M ctx (`q4\|i8\|f32` KV), 50L ViT-G/14 Vision, embedded `DFlash-2` | `>= 48 GiB` UMA |
| **Qwen4-35B-A3B** | [CerebralCoding/Qwen4-35B-A3B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8) | `55.08 GiB` (`33.93 GiB` GPU) | `qwen4-moe` (`HINT8-PC`), 1M ctx, 20.27 GiB zero-copy GPU / CPU-mmap Engram, 27L Vision, embedded `DFlash-2` + native `MTP` | `>= 64 GiB` UMA |
| **Qwen3.8-27B** | [CerebralCoding/Qwen3.8-27B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen3.8-27B-Refract-HINT8) | `32.57 GiB` (`29.27 GiB` GPU) | `qwen38-hybrid-photon` (`HINT8-PC`), 256K ctx, 27L Vision, native `MTP`, embedded `DFlash-2` | `>= 48 GiB` UMA |

## Verified Apple M5 Max Benchmarks

### 1. `Qwen4-35B-A3B` Pure 8-Bit Showdown (`llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Head-to-head `llmprobe` benchmark (192-token forced decode, `prefill_chunk = 8,192`, `kv_quant = i8`, `--max-concurrency 8`) comparing **Refract `0.5.10-experimental` ([CerebralCoding/Qwen4-35B-A3B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8): official BF16-derived `HINT8-PC`, zero-copy GPU PLE Engram on 128 GiB UMA / `0 B` VRAM CPU-mmap fallback on 64 GiB Macs, 8-slot self-contained prefix cache) in both default `--draft-mode cascade` (`incoai/Qwen4-35B-A3B-DFlash2` + SuffixDecoding, `33.93 GiB` GPU weights, `59.48 GiB` wired) and opt-in `--draft-mode mtp` (continuous batched Q4-G64 native MTP-N + KV-only MTP prefill, `34.49 GiB` GPU weights, `60.85 GiB` wired, `643 ms` warm zero-copy mmap load)** against **`mlx-serve 26.12.6` ([ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit](https://huggingface.co/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit): MLX `0.33.0`, 8-bit Affine-G64 + MTP exact + PLD, `kv8`, `--max-concurrent 8`)**:

| Metric | Refract `cascade` (Greedy `t=0`) | Refract `cascade` (Creative `t=1.0, top_p=0.95`) | Refract `mtp` (Greedy `t=0`) | Refract `mtp` (Creative `t=1.0, top_p=0.95`) | `mlx-serve 26.12.6` (Greedy) | `mlx-serve 26.12.6` (Creative) | Best Greedy Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short-prompt decode (median) | `172.9 tok/s` (`183.8` max, `184.0` sust) | **`176.5 tok/s`** (`188.7` max, `163.5` sust) | **`182.2 tok/s`** (`182.3` max, `178.0` sust) | `166.5 tok/s` (`174.9` max, `163.5` sust) | `169.2 tok/s` (`170.9` sust) | `157.4 tok/s` (`151.7` sust) | **`+7.7%`** (`mtp`) / **`+12.1%`** creative |
| Short-prompt TTFT (median) | `66 ms` | **`67 ms`** | **`65 ms`** | `71 ms` | `91 ms` | `93 ms` | **`1.40×` faster** (`mtp`) |
| Prefill (`10.4K` prompt, median) | **`6,987.9 tok/s`** | **`6,961.3 tok/s`** | `6,872.7 tok/s` | `6,854.6 tok/s` | `5,744.8 tok/s` | `5,772.9 tok/s` | **`+21.6%`** (`cascade`) |
| Unseen prefill (`6.9K` prompt, median) | **`7,239.8 tok/s`** | **`7,224.6 tok/s`** | `7,137.4 tok/s` | `7,140.5 tok/s` | `5,937.7 tok/s` | `5,927.3 tok/s` | **`+21.9%`** (`cascade`) |
| Speculative decode (predictable / novel) | **`365.2`** / **`142.9 tok/s`** (`2.56×`) | **`456.7`** / `137.6 tok/s` (`3.32×`) | `272.2` / `137.8 tok/s` (`1.98×`) | `233.9` / `135.2 tok/s` (`1.73×`) | `313.7` / `142.5 tok/s` (`2.20×`) | `333.4` / **`138.1 tok/s`** (`2.41×`) | **`+16.4%`** / **`+0.3%`** (`cascade`) |
| Prefix cache warm TTFT (`10.6K` exact / next-turn) | `2 ms` (`769×`) / **`77 ms`** (`20.2×`) | **`2 ms`** (`770×`) / `85 ms` (`18.4×`) | **`1 ms`** (`1,561×`) / `78 ms` (`20.3×`) | **`2 ms`** (`781×`) / **`83 ms`** (`19.1×`) | `56 ms` (`32.7×`) / `142 ms` (`13.1×`) | `57 ms` (`32.2×`) / `141 ms` (`13.2×`) | **`56.0×`** (`mtp`) / **`1.84×`** (`cascade`) |
| Concurrent batching (`2` / `4` / `6` / `8` streams agg.) | **`309.2`** / **`441.9`** / **`587.8`** / **`596.3 tok/s`** (`449.8–956.7` dec sum) | **`318.4`** / **`372.1`** / **`490.6`** / **`496.8 tok/s`** (`530.0–895.8` dec sum) | `273.9` / `375.0` / `462.7` / `486.1 tok/s` (`344.0–670.1` dec sum) | `241.2` / `358.2` / `418.3` / `466.6 tok/s` (`286.6–629.5` dec sum) | `168.0` / `194.7` / `231.3` / `245.2 tok/s` | `134.2` / `214.3` / `225.0` / `260.2 tok/s` | **`1.84×–2.54×`** (`cascade`) |
| Context scaling `16K` (decode / prefill) | `151.4` / **`6,918 tok/s`** | `136.0` / **`6,904 tok/s`** | **`162.7`** / `6,810 tok/s` | **`168.1`** / `6,817 tok/s` | `137.8` / `5,836 tok/s` | `152.3` / `5,815 tok/s` | **`+18.1%`** (`mtp`) / **`+18.5%`** (`cascade`) |

### 2. `Qwen3.8-27B` Pure 8-Bit Showdown (`llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Head-to-head `llmprobe` v2 benchmark (192-token forced decode, `kv_quant = i8`, `--max-concurrency 8`, default exact dense NAX attention) comparing **Refract `0.5.11-experimental` ([CerebralCoding/Qwen3.8-27B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen3.8-27B-Refract-HINT8): official [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) in `HINT8-PC` + embedded Vision, `0.91 s` warm parallel load, `<1 ms` header prefix cache, fused 1-barrier/tok GDN + in-register pending replay, parallelized `B = 2..8` Split-K SDPA, `float4` Bitonic GPU Top-K) in both `--draft-mode cascade` (`z-lab/Qwen3.8-27B-DFlash2` block-16 with Q2-rescore `lm_head` + hybrid `SAM → DFlash-2 ↔ MTP` cascade, `29.27 GiB` GPU weights / `31.03 GiB` total GPU) and `--draft-mode mtp` (zero-drift target-hidden Q4-G64 native MTP-N + SAM Tier-1 + V2 rate/nucleus GPU early-exit, `27.60 GiB` GPU weights / `29.06 GiB` total GPU)** against **`mlx-serve 26.12.6` (MLX `0.33.0`, local 64-layer `Qwen3.8-27B-Uncensored-MLX-8bit`: 8-bit Affine-G64 + MTP exact + DFlash-2 + PLD, `kv8`, `--max-concurrent 8`)**:

| Metric | Refract `cascade` (Greedy `t=0`) | Refract `cascade` (Creative `t=1.0, top_p=0.95`) | Refract `mtp` (Greedy `t=0`) | Refract `mtp` (Creative `t=1.0, top_p=0.95`) | `mlx-serve 26.12.6` (Greedy) | Best Greedy Delta |
|---|---:|---:|---:|---:|---:|---:|
| Short-prompt decode (median) | **`231.6 tok/s`** (`213.8–231.9`) | **`76.5 tok/s`** (`72.5` sust) | `181.1 tok/s` (`209.8` sust) | `52.5 tok/s` (`48.3` sust) | `84.2 tok/s` (`84.3` sust) | **`2.75×` faster** (`cascade`) / **`2.15×`** (`mtp`) |
| Short-prompt TTFT (median) | **`104 ms`** (`104–105 ms`) | `105 ms` | `105 ms` (`104–105 ms`) | `105 ms` (`104–106 ms`) | `195 ms` | **`1.88×` faster** (`cascade`) |
| Prefill (`10.4K` prompt, median) | `1,527.5 tok/s` | `1,527.6 tok/s` | **`1,530.1 tok/s`** | **`1,530.0 tok/s`** | `1,193.6 tok/s` | **`+28.2%`** (`mtp`) |
| Unseen prefill (`6.9K` prompt, median) | `1,616.5 tok/s` | `1,617.1 tok/s` | **`1,626.8 tok/s`** | **`1,621.3 tok/s`** | `1,196.8 tok/s` | **`+35.9%`** (`mtp`) |
| Speculative decode (predictable / novel) | **`229.2`** / `49.7 tok/s` (`4.61×`) | **`115.5`** / **`37.8 tok/s`** (`3.06×`) | `224.9` / `48.3 tok/s` (`4.65×`) | `74.7` / `35.6 tok/s` (`2.10×`) | `187.4` / **`60.9 tok/s`** (`3.08×`) | **`+22.3%`** spec (`cascade`) / `-18.4%` novel |
| Prefix cache warm TTFT (`10.6K` exact / sibling / next-turn) | **`<1 ms`** / **`121 ms`** (`57.5×`) / `188 ms` (`37.4×`) | **`<1 ms`** / **`121 ms`** (`57.5×`) / **`188 ms`** (`37.4×`) | **`<1 ms`** / **`121 ms`** (`57.4×`) / **`183 ms`** (`38.3×`) | **`<1 ms`** / **`121 ms`** (`57.4×`) / **`188 ms`** (`37.4×`) | `101 ms` (`88.0×`) / `170 ms` (`52.3×`) / `303 ms` (`29.6×`) | **`>101×`** / **`1.40×`** / **`1.66×`** (`mtp`) |
| Concurrent batching (`2` / `4` / `6` / `8` streams agg.) | **`137.3`** / **`201.8`** / **`235.6`** / **`263.8 tok/s`** (`180.3–409.9` dec sum) | **`168.1`** / **`195.8`** / **`229.5`** / **`267.5 tok/s`** (`257.1–458.8` dec sum) | `120.1` / `176.5` / `219.4` / `242.4 tok/s` (`151.4–338.4` dec sum) | `133.5` / `172.4` / `210.8` / `236.3 tok/s` (`176.6–376.8` dec sum) | `55.5` / `85.9` / `72.9` / `87.0 tok/s` (`69.5–111.0` dec sum) | **`2.35×–3.23×`** (`cascade`) / **`2.05×–3.01×`** (`mtp`) |
| Context scaling prefill (`512` / `4.2K` / `8.2K` / `16.3K`) | **`1,621`** / `1,673` / **`1,601`** / **`1,377 tok/s`** | `1,623` / `1,671` / `1,600` / `1,370 tok/s` | `1,604` / **`1,679`** / `1,576` / `1,375 tok/s` | **`1,634`** / **`1,677`** / **`1,604`** / **`1,372 tok/s`** | `1,051` / `1,261` / `1,179` / `1,139 tok/s` | **`1.21×–1.54×`** |
| Context scaling decode (`512` / `4.2K` / `8.2K` / `16.3K`) | `51.4` / `63.7` / `73.4` / `61.8 tok/s` | **`59.0`** / `54.1` / `52.7` / **`60.1 tok/s`** | `46.1` / `54.6` / `53.7` / `59.7 tok/s` | `54.9` / **`59.6`** / **`54.3`** / `52.7 tok/s` | **`96.5`** / **`83.3`** / **`84.5`** / **`76.2 tok/s`** | `-13.1%` (`8.2K`) / `-18.9%` (`16.3K`) |

### 3. `Muse-Glimmer-30B` Pure 8-Bit Showdown (`llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Head-to-head `llmprobe` benchmark (192-token forced decode, `kv_quant = i8`, `--max-context 32768`, `--max-concurrency 8`, identical 52-layer `d=6656` / `32:2` GQA / SWA-2048+NoPE architecture + 5-layer `block_size=16` DFlash drafter) comparing **Refract `0.5.10-experimental` ([CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8](https://huggingface.co/CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8): `HINT8-PC`, `draft_mode=cascade`, `30.32 GiB` GPU weights / `31.82 GiB` total GPU, `0.65 s` warm / `2.45 s` cold parallel load, 1 ms channel-header prefix cache, batch prefix-cache preservation + fair prefill/decode interleaving, single-read `M=17..64` NAX + zero-barrier `lm_head_argmax`, Bitonic GPU Top-K+`sum_exp`)** against **`mlx-serve 26.12.6` ([ddalcu/Muse-Glimmer-30B-MLX-Serve-8bit](https://huggingface.co/ddalcu/Muse-Glimmer-30B-MLX-Serve-8bit): MLX `0.33.0`, 8-bit Affine-G64 + 8-bit DFlash `block_size=16` wide NAX verify lane + PLD, `kv8`, `--ctx-size 32768 --max-concurrent 8`)**; full `llmprobe` conformance/capability/fidelity suite previously verified on `0.5.1-experimental` (`100%` Surface Core `9/9`, `97.4%` Conformance `76/78`, `100%` Model Capability `36/36` strong, `100%` Engine Fidelity `36/36` Cloze / `3/3` byte-exact greedy / `36/36` logprob consistency):

| Metric | Refract `cascade` (Greedy `t=0`) | Refract `cascade` (Creative `t=1.0, top_p=0.95`) | `mlx-serve 26.12.6` (Greedy) | `mlx-serve 26.12.6` (Creative) | Greedy / Creative Delta |
|---|---:|---:|---:|---:|---:|
| Forced 192-tok decode (median) | **`74.0 tok/s`** (`64.2–77.2`, `69.6` sust) | **`62.3 tok/s`** (`60.7–70.9`, `67.0` sust) | `61.2 tok/s` (`54.6–76.8`, `59.2` sust) | `50.4 tok/s` (`49.2–55.9`, `52.8` sust) | **`+20.9%`** / **`+23.6%`** |
| Short-prompt TTFT (median) | **`143 ms`** | **`143 ms`** | `225 ms` | `229 ms` | **`1.57×`** / **`1.60×` faster** |
| Prefill (`8.8–8.9K` prompt / unseen) | **`1,663.4`** / **`1,683.8 tok/s`** | **`1,662.9`** / **`1,685.7 tok/s`** | `890.1` / `879.7 tok/s` | `885.2` / `872.8 tok/s` | **`1.87×`** / **`1.91×` faster** |
| Context scaling decode (`525–557` / `4.1K` / `8.2K` / `16.3K`) | **`70.8`** / **`72.4`** / **`72.1`** / **`59.6 tok/s`** | **`66.3`** / **`64.3`** / **`59.6`** / **`56.4 tok/s`** | `54.4` / `41.4` / `40.9` / `40.1 tok/s` | `44.3` / `36.6` / `39.9` / `30.9 tok/s` | **`1.30×–1.76×`** / **`1.83×`** at `16K` creative |
| Context scaling prefill (`525–557` / `4.1K` / `8.2K` / `16.3K`) | **`1,601`** / **`1,665`** / **`1,684`** / **`1,557 tok/s`** | **`1,593`** / **`1,686`** / **`1,683`** / **`1,552 tok/s`** | `893` / `931` / `886` / `873 tok/s` | `857` / `946` / `878` / `871 tok/s` | **`1.78×–1.90×`** |
| Prefix cache (`9.2–9.3K` exact / sibling / next-turn TTFT) | **`1 ms`** (`5,658×`) / **`128 ms`** / **`188 ms`** | **`1 ms`** (`5,647×`) / **`129 ms`** / **`191 ms`** | `358 ms` (`28.8×`) / `345 ms` / `401 ms` | `366 ms` (`28.2×`) / `358 ms` / `308 ms` | **`358×`** / **`2.70×`** / **`2.13×`** |
| Continuous batching (`×2` / `×4` / `×6` / `×8` agg.) | **`149.8`** / **`150.8`** / **`210.2`** / **`234.2 tok/s`** (`274.1–549.0` dec sum) | **`80.0`** / **`127.4`** / **`171.3`** / **`182.6 tok/s`** (`154.6–443.6` dec sum) | `114.9` / `54.6` / `66.2` / `74.1 tok/s` (`88.1–223.2` dec sum) | `61.8` / `53.7` / `65.6` / `73.0 tok/s` (`86.1–187.1` dec sum) | **`1.30×–3.18×`** (`3.16×` at `×8`) / **`1.29×–2.61×`** |

## Install, Build & Standalone CLI

```sh
# Install pre-built Apple Silicon binary via Homebrew (macOS 26.0+ / Metal 4)
brew install CerebralCoding/tap/refract

# Or build standalone release binary from source (macOS 26.0+ arm64, embedded MSL 4.0 / AIR 2.8 metallibs)
zig build -Doptimize=ReleaseFast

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
# Pack official BF16 (or 8-bit MLX) Qwen4-35B-A3B into native qwen4-moe HINT8-PC RFRT v1 (+ optional DFlash-2; preserves Qwen4 architecture)
./zig-out/bin/refract convert-qwen4 \
  --source /path/to/Qwen4-35B-A3B \
  --dflash2-dir /path/to/Qwen4-35B-A3B-DFlash2 \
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

# Inspect any RFRT v1 checkpoint (header metadata, tensor count, SHA-256 validation)
./zig-out/bin/refract inspect --model zig-out/models/qwen4-35b-a3b-hint8.rfrt
./zig-out/bin/refract inspect --model zig-out/models/qwen38-27b-hint8.rfrt
```

## Repository Layout

- `src/core/` — Core Tensor ABI (`dtype`, `shape`, `tensor`, `quant` including `HINT8-PC`, `errors`)
- `src/metal/` — Objective-C/C Metal 4 ABI bridge (`bridge.h`, `bridge.m` with native Metal 4 command queues, residency sets, and chunked `>4 GiB` blits) and kernel/runtime wrappers
- `src/photon/` — Normative FP32 PHOTON config, parameter accounting, `f64`-accumulated reference ops, and forward/loss passes
- `src/muse/` — `Muse-Glimmer-1.5-30B` (`muse-glimmer`) CPU oracle, `HINT8-PC` GPU converter, `RFRT v1` I/O, 8-thread parallel weight loading, 50-layer ViT-G/14 Vision tower, `DFlash-2` cascade, GPU Top-K/penalty verify, `Q4-G32`/`I8`/`F32` KV cache, and continuous batched Metal 4 runtime
- `src/qwen4/` — `Qwen4-35B-A3B` MoE (`qwen4-moe`) CPU oracle, `HINT8-PC` GPU converter, `RFRT v1` I/O + zero-copy GPU / CPU-mmap Engram tables, Vision, `DFlash-2` cascade + continuous-batched Q4-G64 native `MTP-N`, and continuous batched Metal 4 runtime
- `src/qwen38/` — `Qwen3.8-27B` / `Qwen3.5` Gated DeltaNet + Hybrid PHOTON (`qwen38-hybrid-photon`) converter, Vision (3D M-RoPE), batched `DFlash-2` / continuous-batched Q4-G64 `MTP-N` (hardware indirect early-exit) / `SuffixDecoding` drafters, packed multi-slot prefill, and continuous batched Metal 4 runtime
- `src/model/` — Unified `RFRT v1` schema, validator, zero-copy reader/writer, `SafetensorsFile`, and `ByteTokenizer`/`BpeTokenizer`
- `src/generation/`, `src/vision/`, `src/scheduler/` — CPU/Metal `HierGen`/`RecGen`, SigLIP ViT + Apple `ImageIO`, memory budgets, and `ConcurrentScheduler`
- `src/training/`, `src/conversion/` — Pure-Zig autograd, Metal GPU trainer (`mmap` token shards, gradient accumulation, atomic `RFTS v1` crash-resume, `HINT8` export), Streaming WSP compiler, Offline-Teacher LoRA, and BF16-NAX distillation
- `src/serve/` — OpenAI HTTP/1.1 + SSE server (`SO_NOSIGPIPE`, SIMD JSON escaping, continuous batching for `Muse`, `Qwen4`, and `Qwen3.8`), pure-Zig HF Jinja2 template engine (`jinja.zig`), streaming `<think>`/tool-call parser, JSON Schema logit masking, LRU prefix cache, and `refract chat`
- `src/cli.zig`, `src/main.zig` — Standalone `refract` CLI
- `kernels/` — Independently authored Metal 4 (`metal4.0` / `metal4.1`) compute kernels (`probe.metal`, `photon_ops.metal`, `photon_int8.metal`, `photon_train.metal`, `vision_ops.metal`, `qwen38_gdn.metal`, `qwen38_dflash2.metal`, `qwen4_moe.metal`, `muse_glimmer.metal`)
- `tests/` — Verification suites covering core ABI, PHOTON parity/long-context/vision/serving/scale-training, Jinja2/JSON Schema, NAX W8A8, pure 8-bit GPTQ, `Qwen3.8-27B` Hybrid PHOTON + batched `DFlash-2`, `Qwen4-35B-A3B` MoE `HINT8-PC`, and `Muse-Glimmer-1.5-30B` `HINT8-PC`
- `benchmarks/` — Serialized benchmark driver (`bench.zig`) and flat Vanilla comparison baseline (`vanilla_metal.zig`)
- `docs/` — [PHOTON_SPEC.md](docs/PHOTON_SPEC.md), [TENSOR_ABI.md](docs/TENSOR_ABI.md), [CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md), [PROVENANCE.md](docs/PROVENANCE.md), and ADRs (`docs/adr/`)
- `research/` — [sources.lock.md](research/sources.lock.md), [EXPOSURE_LOG.md](research/EXPOSURE_LOG.md), and [PAPER_DISCREPANCIES.md](research/PAPER_DISCREPANCIES.md)

## Sponsor & Support

Refract is an independent open-source project built from scratch in Zig and Metal 4. If you find Refract useful or want to help accelerate its development, consider supporting the project via [Ko-fi](https://ko-fi.com/cerebralcoding/goal?g=1) or [GitHub Sponsors](https://github.com/sponsors/CerebralCoding). Contributions directly support continued independent engineering, additional compute and training hardware for larger open checkpoints, and upcoming Linux/CUDA backend support.

## License

Refract is licensed under the **Apache License, Version 2.0** (`Copyright 2026 Sebastian Christiansen`). See [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [docs/PROVENANCE.md](docs/PROVENANCE.md) for license terms, acknowledgements, attribution, and clean-room provenance details.
