# Refract

[![macOS 26.0+ Apple Silicon](https://img.shields.io/badge/macOS_26.0%2B-Apple_Silicon-1d1d1f?style=flat-square&logo=apple&logoColor=white)](#requirements)
[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-f7a41d?style=flat-square&logo=zig&logoColor=white)](https://ziglang.org)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-0969da?style=flat-square)](LICENSE)
[![Support on Ko-fi](https://img.shields.io/badge/Ko--fi-Support-FF5E5B?style=flat-square&logo=kofi&logoColor=white)](https://ko-fi.com/cerebralcoding/goal?g=1)

Hardware-native **Zig + Metal 4** inference and hierarchical autoregressive engine for **Apple Silicon** (`macOS 26.0+ arm64`), supporting:

- **Canonical Pure 8-Bit `HINT8-PC` + Apple M5 NAX W8A8:** 256-point signed Walsh–Hadamard rotated per-channel `int8` weights with native `int8 × int8 → int32`, Dual-FP16 (`hi+lo`) exact small-M (`M = 1..8`), and FP16-in `half × int8` Apple M5 (`MTLGPUFamilyApple10`) Neural Accelerator (NAX) execution, native Metal 4 command queues, two-tier `MTLResidencySet` (1 s keepalive), native `MTL4Compiler` + persistent `MTL4Archive` PSO disk cache, zero-copy `mmap` `RFRT v1` loading, and `INT8` KV caches.
- **`Muse-Glimmer-1.5-30B` (`muse-glimmer`):** 52-layer dense `[Local SWA-2048 × 3, Global NoPE]` transformer (`16:1` GQA, sigmoid output gate, 1M context with selectable `--kv-quant q4|i8|f32`), `BM=64×BN=64` NAX prefill FlashAttention, `M = 2..16` `BK64-SG8` stacked4 + SWA-2048 Split-K64×64 verify, embedded 50-layer ViT-G/14 Vision tower (`hd=96` NAX FlashAttention), embedded INT8 `DFlash-2` block-16 (FP16/16-split fast `lm_head` screening) + SuffixDecoding cascade with `<atem:function_calls>` tool-call drafting, `1 ms` channel-header prefix cache, `K<=128` Bitonic GPU Split-V Top-K / `sum_exp` / penalty verification, zero-SRAM `64×64` NAX, and continuous batched decode (`B = 2..8`).
- **`Qwen4-35B-A3B` MoE (`qwen4-moe`, native architecture — non-PHOTON):** 40-layer hybrid Gated DeltaNet + Qwen Sparse Attention + 256-expert top-8 MoE + 4-stream Hyper-Connections + 1M context, `295.8 ms` warm zero-copy `mmap` load, `20.27 GiB` zero-copy GPU / `0 B` VRAM CPU-mmap Engram N-gram tables, embedded 27-layer Vision tower, `M = 1..8` Dual-FP16 NAX Hyper-Connections / MoE shared & multi-slot / `lm_head` (with opt-in 2-bit coarse-2 `lm_head` argmax screening), dual embedded drafters (default INT8 `DFlash-2` + SuffixDecoding cascade and opt-in continuous-batched Q4-G64 native `MTP-N`), and continuous batched MoE decode (`B = 2..8`).
- **`Qwen3.8-27B` / `Qwen3.5` (`qwen38-hybrid-photon`, native GDN+Attention default with optional coarse PHOTON):** 48 Gated DeltaNet + 16 full-attention layers running lossless dense NAX attention up to 256K by default (`--recall exact`) with optional `--recall coarse` Hybrid PHOTON KV compression, embedded Vision tower (3D M-RoPE), zero-copy `mmap` load, `<1 ms` header prefix cache, fused 1-barrier/tok GDN + in-register pending replay, Dual-FP16 (`hi+lo`) exact `M = 3..8` NAX verify + `BLOCK_K=64` tuning & FP16-in `half × int8` verify, parallelized `B = 2..8` Split-K SDPA, `K<=128` Bitonic GPU Top-K, and lossless speculative drafting (zero-drift target-hidden Q4-G64 `MTP-N` + SAM Tier-1 + V2 rate/nucleus GPU early-exit, FP16/16-split Q2-rescore `DFlash-2` `lm_head`, and hybrid `SAM → DFlash-2 ↔ MTP` `cascade`).
- **PHOTON Hierarchical Architecture (`photon-hierarchical`):** Clean-room implementation of the ACL 2026 **PHOTON** hierarchical architecture with Split-Region SWA (`W=128`), JEPA/EMA + scheduled `RecGen` (`0` lower-encoder decode dispatches), `INT8 KV^(2)`, trainable Lightning-Indexer sparse recall (`H=16` halo), optional SigLIP Vision tower, and pure-Zig + Metal training/distillation (`zig build train`, `zig build convert`).

> [!WARNING]
> **Experimental / Pre-Release Software (`0.5.13-experimental`)**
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

- **Unified `RFRT v1` Binary Format ([docs/CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md)):** Single `FORMAT_VERSION = 1` container with 64-byte aligned payloads, zero-copy `mmap` loading, SHA-256 integrity checks, and header-dispatched `arch_tag` (`"photon-hierarchical"`, `"qwen38-hybrid-photon"`, `"qwen4-moe"`, `"muse-glimmer"`).
- **Pure 8-Bit `HINT8-PC` & Metal 4 NAX:** Deterministic 256-point signed Fast Walsh–Hadamard Transform (`H_256 · D(seed)`) + per-channel FP32-scaled `int8` weights (inspired by David Tai's [HINT8 / TurboNAX](https://github.com/davidtai/turbonax)), native M5 NAX `W8A8` (`int8 × int8 → int32`), Dual-FP16 (`hi+lo`) exact `M = 1..8`, and FP16-in (`half × int8`) verify/prefill/MoE kernels, two-tier `MTLResidencySet` keepalive + persistent `MTL4Archive` PSO disk caching, fused FWHT-256 decode GEMV, `K<=128` Bitonic GPU Top-K, and continuous batched decode.
- **Pure-Zig OpenAI Serving & Chat (`refract serve` + `refract chat`):** Native HTTP/1.1 + SSE server (`127.0.0.1:8080` default) auto-detecting `RFRT v1` `arch_tag`, 6-thread parallel BPE tokenizer, pure-Zig Hugging Face Jinja2 chat-template engine (`src/serve/jinja.zig`) with special-token provenance, streaming `<think>` reasoning separation, multi-family tool-call parsing & `JsonMask` constrained decoding (unconstrained speculative fast-path + DFA bitset cache), multimodal `image_url` decoding via Apple `ImageIO`, LRU prefix caching, `--api-key` auth, and Prometheus `/metrics`.

## Pre-Converted Pure 8-Bit Checkpoints (Hugging Face)

| Model | Hugging Face Repo | Size | Architecture & Bundled Components | Recommended Mac |
|---|---|---:|---|---|
| **Muse-Glimmer-1.5-30B** | [CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8](https://huggingface.co/CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8) | `30.42 GiB` (`30.32 GiB` GPU) | `muse-glimmer` (`HINT8-PC`), 1M ctx (`q4\|i8\|f32` KV), 50L ViT-G/14 Vision, embedded `DFlash-2` | `>= 48 GiB` UMA |
| **Qwen4-35B-A3B** | [CerebralCoding/Qwen4-35B-A3B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8) | `55.08 GiB` (`33.93 GiB` GPU) | `qwen4-moe` (`HINT8-PC`), 1M ctx, 20.27 GiB zero-copy GPU / CPU-mmap Engram, 27L Vision, embedded `DFlash-2` + native `MTP` | `>= 64 GiB` UMA |
| **Qwen3.8-27B** | [CerebralCoding/Qwen3.8-27B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen3.8-27B-Refract-HINT8) | `32.57 GiB` (`29.27 GiB` GPU) | `qwen38-hybrid-photon` (`HINT8-PC`), 256K ctx, 27L Vision, native `MTP`, embedded `DFlash-2` | `>= 48 GiB` UMA |

## Verified Apple M5 Max Benchmarks

### 1. `Qwen4-35B-A3B` Pure 8-Bit Showdown (`llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Head-to-head `llmprobe` benchmark (192-token forced decode, `prefill_chunk = 8,192`, `kv_quant = i8`, `--max-concurrency 8`) comparing **Refract ([CerebralCoding/Qwen4-35B-A3B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8): official BF16-derived `HINT8-PC`, zero-copy GPU PLE Engram on 128 GiB UMA / `0 B` VRAM CPU-mmap fallback on 64 GiB Macs, 8-slot self-contained prefix cache) in opt-in `--draft-mode mtp` on `0.5.12-experimental` (continuous batched Q4-G64 native MTP-N + KV-only MTP prefill, `34.49 GiB` GPU weights, `60.85 GiB` wired, `295.8 ms` warm zero-copy `mmap` load) and default `--draft-mode cascade` (`0.5.10-experimental` baseline — not re-run for `0.5.12`; `incoai/Qwen4-35B-A3B-DFlash2` + SuffixDecoding, `33.93 GiB` GPU weights, `59.48 GiB` wired)** against **`mlx-serve 26.12.6` ([ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit](https://huggingface.co/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit): MLX `0.33.0`, 8-bit Affine-G64 + MTP exact + PLD, `kv8`, `--max-concurrent 8`)**:

| Metric | Refract `cascade` (`0.5.10`, Greedy `t=0`) | Refract `cascade` (`0.5.10`, Creative `t=1.0, top_p=0.95`) | Refract `mtp` (`0.5.12`, Greedy `t=0`) | Refract `mtp` (`0.5.12`, Creative `t=1.0, top_p=0.95`) | `mlx-serve 26.12.6` (Greedy) | `mlx-serve 26.12.6` (Creative) | Best Greedy Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short-prompt decode (median) | `172.9 tok/s` (`183.8` max, `184.0` sust) | `176.5 tok/s` (`188.7` max, `163.5` sust) | **`184.4 tok/s`** (`184.8` max, `183.3` sust) | **`178.1 tok/s`** (`183.0` max, `162.9` sust) | `169.2 tok/s` (`170.9` sust) | `157.4 tok/s` (`151.7` sust) | **`+9.0%`** (`mtp`) / **`+13.2%`** creative (`mtp`) |
| Short-prompt TTFT (median) | `66 ms` | `67 ms` | **`65 ms`** | **`66 ms`** | `91 ms` | `93 ms` | **`1.40×` faster** (`mtp`) |
| Prefill (`10.4K` prompt, median) | **`6,987.9 tok/s`** | **`6,961.3 tok/s`** | `6,891.5 tok/s` | `6,878.5 tok/s` | `5,744.8 tok/s` | `5,772.9 tok/s` | **`+21.6%`** (`cascade`) / **`+20.0%`** (`mtp`) |
| Unseen prefill (`6.9K` prompt, median) | **`7,239.8 tok/s`** | **`7,224.6 tok/s`** | `7,169.1 tok/s` | `7,166.0 tok/s` | `5,937.7 tok/s` | `5,927.3 tok/s` | **`+21.9%`** (`cascade`) / **`+20.7%`** (`mtp`) |
| Speculative decode (predictable / novel) | **`365.2`** / **`142.9 tok/s`** (`2.56×`) | **`456.7`** / `137.6 tok/s` (`3.32×`) | `263.6` / `139.3 tok/s` (`1.89×`) | `277.3` / **`147.1 tok/s`** (`1.89×`) | `313.7` / `142.5 tok/s` (`2.20×`) | `333.4` / `138.1 tok/s` (`2.41×`) | **`+16.4%`** / **`+0.3%`** (`cascade`) |
| Prefix cache warm TTFT (`10.6K` exact / next-turn) | `2 ms` (`769×`) / **`77 ms`** (`20.2×`) | `2 ms` (`770×`) / **`85 ms`** (`18.4×`) | **`<1 ms`** (`>1,555×`) / `79 ms` (`19.9×`) | **`1 ms`** (`1,557×`) / `86 ms` (`18.4×`) | `56 ms` (`32.7×`) / `142 ms` (`13.1×`) | `57 ms` (`32.2×`) / `141 ms` (`13.2×`) | **`>56×`** (`mtp`) / **`1.84×`** (`cascade`) |
| Concurrent batching (`2` / `4` / `6` / `8` streams agg.) | **`309.2`** / **`441.9`** / **`587.8`** / **`596.3 tok/s`** (`449.8–956.7` dec sum) | **`318.4`** / `372.1` / **`490.6`** / **`496.8 tok/s`** (`530.0–895.8` dec sum) | `273.9` / `398.3` / `508.4` / `547.4 tok/s` (`338.3–751.0` dec sum) | `279.1` / **`408.9`** / `480.4` / `480.0 tok/s` (`350.8–644.6` dec sum) | `168.0` / `194.7` / `231.3` / `245.2 tok/s` | `134.2` / `214.3` / `225.0` / `260.2 tok/s` | **`1.84×–2.54×`** (`cascade`) / **`1.63×–2.23×`** (`mtp`) |
| Context scaling `16K` (decode / prefill) | `151.4` / **`6,918 tok/s`** | `136.0` / **`6,904 tok/s`** | **`158.5`** / `6,829 tok/s` | `142.1` / `6,815 tok/s` | `137.8` / `5,836 tok/s` | **`152.3`** / `5,815 tok/s` | **`+15.0%`** (`mtp`) / **`+18.5%`** (`cascade`) |

### 2. `Qwen3.8-27B` Pure 8-Bit Showdown (`llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Head-to-head `llmprobe` v2 benchmark (192-token forced decode, `kv_quant = i8`, `--max-concurrency 8`, default exact dense NAX attention) comparing **Refract `0.5.12-experimental` ([CerebralCoding/Qwen3.8-27B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen3.8-27B-Refract-HINT8): official [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) in `HINT8-PC` + embedded Vision, zero-copy `mmap` load, `<1 ms` header prefix cache, fused 1-barrier/tok GDN + in-register pending replay, FP16-in HINT8 small-M & Apple10 NAX `half × int8` verify, parallelized `B = 2..8` Split-K SDPA, `K<=128` Bitonic GPU Top-K, `JsonMask` unconstrained fast-path + 6-thread BPE) in both `--draft-mode cascade` (`z-lab/Qwen3.8-27B-DFlash2` block-16 with Q2-rescore `lm_head` + hybrid `SAM → DFlash-2 ↔ MTP` cascade, `29.27 GiB` GPU weights / `31.03 GiB` total GPU) and `--draft-mode mtp` (zero-drift target-hidden Q4-G64 native MTP-N + SAM Tier-1 + V2 rate/nucleus GPU early-exit, `27.60 GiB` GPU weights / `29.06 GiB` total GPU)** against **`mlx-serve 26.12.6` (MLX `0.33.0`, local 64-layer `Qwen3.8-27B-Uncensored-MLX-8bit`: 8-bit Affine-G64 + MTP exact + DFlash-2 + PLD, `kv8`, `--max-concurrent 8`)**:

| Metric | Refract `cascade` (Greedy `t=0`) | Refract `cascade` (Creative `t=1.0, top_p=0.95`) | Refract `mtp` (Greedy `t=0`) | Refract `mtp` (Creative `t=1.0, top_p=0.95`) | `mlx-serve 26.12.6` (Greedy) | Best Greedy Delta |
|---|---:|---:|---:|---:|---:|---:|
| Short-prompt decode (median) | **`218.9 tok/s`** (`176.6–219.4`, `219.1` sust) | `60.2 tok/s` (`70.9` sust) | `218.4 tok/s` (`95.8–218.6`, `67.7` sust) | **`62.5 tok/s`** (`57.6` sust) | `84.2 tok/s` (`84.3` sust) | **`2.60×` faster** (`cascade`) / **`2.59×`** (`mtp`) |
| Short-prompt TTFT (median) | **`105 ms`** (`104–105 ms`) | `105 ms` | `105 ms` (`104–106 ms`) | `105 ms` (`105–106 ms`) | `195 ms` | **`1.86×` faster** |
| Prefill (`10.4K` prompt, median) | `1,524.0 tok/s` | **`1,525.5 tok/s`** | **`1,526.5 tok/s`** | `1,524.9 tok/s` | `1,193.6 tok/s` | **`+27.9%`** (`mtp`) |
| Unseen prefill (`6.9K` prompt, median) | `1,616.2 tok/s` | `1,616.5 tok/s` | **`1,621.8 tok/s`** | **`1,625.4 tok/s`** | `1,196.8 tok/s` | **`+35.5%`** (`mtp`) |
| Speculative decode (predictable / novel) | **`217.0`** / `45.3 tok/s` (`4.79×`) | **`119.6`** / `36.4 tok/s` (`3.28×`) | `214.5` / **`216.9 tok/s`** (`0.99×`) | `82.6` / **`44.5 tok/s`** (`1.86×`) | `187.4` / `60.9 tok/s` (`3.08×`) | **`+15.8%`** spec (`cascade`) / **`3.56×`** novel (`mtp`; `-25.6%` `cascade`) |
| Prefix cache warm TTFT (`10.6K` exact / sibling / next-turn) | **`1 ms`** (`6,961×`) / **`120 ms`** (`58.0×`) / **`183 ms`** (`38.5×`) | `1 ms` (`6,958×`) / `121 ms` (`57.5×`) / **`184 ms`** (`38.2×`) | **`1 ms`** (`6,954×`) / **`120 ms`** (`58.0×`) / `186 ms` (`37.8×`) | **`<1 ms`** (`>6,955×`) / `121 ms` (`57.5×`) / `190 ms` (`37.1×`) | `101 ms` (`88.0×`) / `170 ms` (`52.3×`) / `303 ms` (`29.6×`) | **`101×`** / **`1.42×`** / **`1.66×`** (`cascade`) |
| Concurrent batching (`2` / `4` / `6` / `8` streams agg.) | **`136.1`** / **`202.7`** / **`238.0`** / **`262.5 tok/s`** (`178.6–421.5` dec sum) | `121.1` / **`207.3`** / **`230.6`** / **`274.1 tok/s`** (`170.3–467.5` dec sum) | `121.7` / `175.7` / `214.5` / `235.5 tok/s` (`153.4–341.7` dec sum) | **`131.7`** / `174.5` / `204.0` / `224.1 tok/s` (`173.6–368.9` dec sum) | `55.5` / `85.9` / `72.9` / `87.0 tok/s` (`69.5–111.0` dec sum) | **`2.36×–3.26×`** (`cascade`) / **`2.05×–2.94×`** (`mtp`) |
| Context scaling prefill (`512` / `4.2K` / `8.2K` / `16.3K`) | `1,632` / `1,665` / **`1,599`** / **`1,376 tok/s`** | **`1,939`** / `1,650` / **`1,598`** / `1,370 tok/s` | **`1,643`** / **`1,675`** / `1,574` / `1,373 tok/s` | `1,635` / **`1,672`** / `1,572` / **`1,373 tok/s`** | `1,051` / `1,261` / `1,179` / `1,139 tok/s` | **`1.21×–1.56×`** |
| Context scaling decode (`512` / `4.2K` / `8.2K` / `16.3K`) | `66.6` / `54.9` / `62.9` / `59.7 tok/s` | `46.5` / **`57.3`** / `53.8` / **`59.1 tok/s`** | `48.5` / `54.1` / `75.6` / `75.3 tok/s` | **`57.7`** / `55.5` / **`59.8`** / **`59.1 tok/s`** | **`96.5`** / **`83.3`** / **`84.5`** / **`76.2 tok/s`** | `-10.5%` (`8.2K`) / `-1.2%` (`16.3K`, `mtp`) |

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
- `src/metal/` — Objective-C/C Metal 4 ABI bridge (`bridge.h`, `bridge.m` with native `MTL4CommandQueue`, two-tier `MTLResidencySet` + 1 s keepalive, native `MTL4Compiler` + persistent `MTL4Archive` PSO disk cache, and chunked `>4 GiB` blits) and kernel/runtime wrappers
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
