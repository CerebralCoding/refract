# Refract

[![macOS 26.0+ Apple Silicon](https://img.shields.io/badge/macOS_26.0%2B-Apple_Silicon-1d1d1f?style=flat-square&logo=apple&logoColor=white)](#requirements)
[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-f7a41d?style=flat-square&logo=zig&logoColor=white)](https://ziglang.org)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-0969da?style=flat-square)](LICENSE)
[![Support on Ko-fi](https://img.shields.io/badge/Ko--fi-Support-FF5E5B?style=flat-square&logo=kofi&logoColor=white)](https://ko-fi.com/cerebralcoding/goal?g=1)

Hardware-native **Zig + Metal 4** inference and hierarchical autoregressive engine for **Apple Silicon** (`macOS 26.0+ arm64`), supporting:

- **Canonical Pure 8-Bit `HINT8-PC` + Apple M5 NAX W8A8:** 256-point signed Walsh–Hadamard rotated per-channel `int8` weights with native `int8 × int8 → int32` Apple M5 (`MTLGPUFamilyApple10`) Neural Accelerator (NAX) execution, native Metal 4 command queues & residency sets, and `INT8` KV caches.
- **`Muse-Glimmer-1.5-30B` (`muse-glimmer`):** 52-layer dense `[Local SWA-2048 × 3, Global NoPE]` transformer (`16:1` GQA, sigmoid output gate, 1M context with selectable `--kv-quant q4|i8|f32`), `BM=64×BN=64` NAX prefill FlashAttention, embedded 50-layer ViT-G/14 Vision tower (`hd=96` NAX FlashAttention), embedded INT8 `DFlash-2` block-16 + SuffixDecoding cascade with `<atem:function_calls>` tool-call drafting, GPU Split-V Top-K / `sum_exp` / penalty verification, and continuous batched decode (`B = 2..8`).
- **`Qwen4-35B-A3B` MoE (`qwen4-moe`, native architecture — non-PHOTON):** 40-layer hybrid Gated DeltaNet + Qwen Sparse Attention + 256-expert top-8 MoE + 4-stream Hyper-Connections + 1M context, 20 GiB CPU-mmap Engram N-gram tables (`0 B` GPU VRAM), embedded 27-layer Vision tower, embedded INT8 `DFlash-2` block-diffusion + SuffixDecoding cascade drafter, and continuous batched MoE decode.
- **`Qwen3.8-27B` / `Qwen3.5` (`qwen38-hybrid-photon`, native GDN+Attention default with optional coarse PHOTON):** 48 Gated DeltaNet + 16 full-attention layers running lossless dense NAX attention up to 256K by default (`--recall-mode exact`), with optional `--recall-mode coarse` Hybrid PHOTON KV compression, embedded Vision tower (3D M-RoPE), packed multi-slot prefill + continuous batched speculative decode (`B = 2..8`), and lossless speculative drafting (single-CB fused `MTP-1`, `SuffixDecoding`, batched `DFlash-2`, and `cascade`).
- **PHOTON Hierarchical Architecture (`photon-hierarchical`):** Clean-room implementation of the ACL 2026 **PHOTON** hierarchical architecture with Split-Region SWA (`W=128`), JEPA/EMA + scheduled `RecGen` (`0` lower-encoder decode dispatches), `INT8 KV^(2)`, trainable Lightning-Indexer sparse recall (`H=16` halo), optional SigLIP Vision tower, and pure-Zig + Metal training/distillation (`refract-train`, `refract-convert`).

> [!WARNING]
> **Experimental / Pre-Release Software (`0.5.8-experimental`)**
>
> Refract is an **experimental research inference engine** under active development and is **not production-ready**. CLI flags, HTTP/SSE serving endpoints, internal Zig/Metal APIs, and the `RFRT v1` binary checkpoint format may change without notice prior to `1.0`.
>
> - **Independent research implementation:** Refract has no official affiliation with, endorsement by, or compatibility certification from Fujitsu Limited, Qwen / Alibaba Cloud, Meta Superintelligence Labs, or Apple, and makes no claim of patent clearance or compatibility with unpublished proprietary weights or conversion pipelines.
> - **No bundled weights in git:** Model checkpoints (`.rfrt`) are never committed to this repository and live locally in gitignored `zig-out/models/` (pre-converted checkpoints are published on Hugging Face: [CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8](https://huggingface.co/CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8), [CerebralCoding/Qwen4-35B-A3B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8), and [CerebralCoding/Qwen3.8-27B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen3.8-27B-Refract-HINT8)).

## Requirements

- **Hardware / OS:** macOS `26.0+` on Apple Silicon (`aarch64-macos.26.0`, Mach-O `minos 26.0`; verified live on Apple M5 Max, 128 GiB UMA, macOS `27.2.1`)
- **Compiler:** Zig `0.17.1`
- **Metal Toolchain:** Xcode `27.2` Metal Toolchain (`-std=metal4.0` / AIR 2.8 default for `macOS 26.0+`; `-std=metal4.1` / AIR 2.9 automatic on `-Dtarget=aarch64-macos.27.0` or explicit `-Dmetal-std=metal4.1`)
- **Runtime Dependencies:** Native Apple frameworks only (`Metal`, `Foundation`, `ImageIO`, `CoreGraphics`, `CoreFoundation`, `libobjc`, `libSystem`) — zero Python, JavaScript, MLX, PyTorch, or llama.cpp dependencies

## Architecture Highlights

- **Unified `RFRT v1` Binary Format ([docs/CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md)):** Single `FORMAT_VERSION = 1` container with 64-byte aligned payloads, SHA-256 integrity checks, and header-dispatched `arch_tag` (`"photon-hierarchical"`, `"qwen38-hybrid-photon"`, `"qwen4-moe"`, `"muse-glimmer"`).
- **Pure 8-Bit `HINT8-PC` & Metal 4 NAX:** Deterministic 256-point signed Fast Walsh–Hadamard Transform (`H_256 · D(seed)`) + per-channel FP32-scaled `int8` weights (inspired by David Tai's [HINT8 / TurboNAX](https://github.com/davidtai/turbonax)), native M5 NAX `W8A8` (`int8 × int8 → int32`) prefill and grouped MoE kernels, fused FWHT-256 decode GEMV, and continuous batched decode.
- **Pure-Zig OpenAI Serving & Chat (`refract serve` + `refract chat`):** Native HTTP/1.1 + SSE server (`127.0.0.1:8080` default) auto-detecting `RFRT v1` `arch_tag`, pure-Zig Hugging Face Jinja2 chat-template engine (`src/serve/jinja.zig`) with special-token provenance, streaming `<think>` reasoning separation, multi-family tool-call parsing & JSON Schema constrained decoding, multimodal `image_url` decoding via Apple `ImageIO`, LRU prefix caching, `--api-key` auth, and Prometheus `/metrics`.

## Pre-Converted Pure 8-Bit Checkpoints (Hugging Face)

| Model | Hugging Face Repo | Size | Architecture & Bundled Components | Recommended Mac |
|---|---|---:|---|---|
| **Muse-Glimmer-1.5-30B** | [CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8](https://huggingface.co/CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8) | `30.42 GiB` (`31.05 GiB` GPU) | `muse-glimmer` (`HINT8-PC`), 1M ctx (`q4\|i8\|f32` KV), 50L ViT-G/14 Vision, embedded `DFlash-2` | `>= 48 GiB` UMA |
| **Qwen4-35B-A3B** | [CerebralCoding/Qwen4-35B-A3B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8) | `55.08 GiB` (`33.93 GiB` GPU) | `qwen4-moe` (`HINT8-PC`), 1M ctx, 20.27 GiB zero-copy GPU / CPU-mmap Engram, 27L Vision, embedded `DFlash-2` + native `MTP` | `>= 64 GiB` UMA |
| **Qwen3.8-27B** | [CerebralCoding/Qwen3.8-27B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen3.8-27B-Refract-HINT8) | `32.57 GiB` (`29.27 GiB` GPU) | `qwen38-hybrid-photon` (`HINT8-PC`), 256K ctx, 27L Vision, MTP-1, embedded `DFlash-2` | `>= 48 GiB` UMA |

## Verified Apple M5 Max Benchmarks

### 1. `Qwen4-35B-A3B` Pure 8-Bit Showdown (`llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Head-to-head `llmprobe` benchmark (192-token forced decode, `prefill_chunk = 8,192`, `kv_quant = i8`, `--max-concurrency 8`) comparing **Refract `0.5.8-experimental` ([CerebralCoding/Qwen4-35B-A3B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8): official BF16-derived `HINT8-PC`, zero-copy GPU PLE Engram on 128 GiB UMA / `0 B` VRAM CPU-mmap fallback on 64 GiB Macs, 8-slot self-contained prefix cache) in both default `--draft-mode cascade` (`incoai/Qwen4-35B-A3B-DFlash2` + SuffixDecoding, `33.93 GiB` GPU weights, `59.46 GiB` wired) and opt-in `--draft-mode mtp` (on-the-fly Q4-G64 native MTP-N, `34.49 GiB` GPU weights, `60.84 GiB` wired, `337 ms` warm zero-copy mmap load)** against **`mlx-serve 26.12.3` ([ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit](https://huggingface.co/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit): 8-bit Affine-G64 + MTP-6 + PLD)**:

| Metric | Refract `0.5.8` `cascade` (Greedy `t=0`) | Refract `0.5.8` `cascade` (Creative `t=1.0, top_p=0.95`) | Refract `0.5.8` `mtp` (Greedy `t=0`) | Refract `0.5.8` `mtp` (Creative `t=1.0, top_p=0.95`) | `mlx-serve 26.12.3` (Greedy) | Best Greedy Delta |
|---|---:|---:|---:|---:|---:|---:|
| Short-prompt decode (median) | **`196.7 tok/s`** (`205.8` max) | `163.5 tok/s` (`190.3` max) | `188.6 tok/s` (`200.9` max) | **`206.4 tok/s`** (`212.1` max) | `173.2 tok/s` | **`+13.6%`** (`cascade`) |
| Short-prompt TTFT (median) | **`64 ms`** | **`66 ms`** | `67 ms` | `68 ms` | `85 ms` | **`1.33×` faster** (`cascade`) |
| Prefill (`10.4K` prompt, median) | **`7,007.4 tok/s`** | **`6,974.6 tok/s`** | `6,541.7 tok/s` | `6,557.6 tok/s` | `5,895.3 tok/s` | **`+18.9%`** (`cascade`) |
| Unseen prefill (`6.9K` prompt, median) | **`7,301.7 tok/s`** (`7,315.0` max) | **`7,216.2 tok/s`** (`7,249.5` max) | `6,842.6 tok/s` | `6,839.4 tok/s` | `6,052.2 tok/s` | **`+20.6%`** (`cascade`) |
| Speculative decode (predictable / novel) | **`423.4`** / **`139.7 tok/s`** (`3.03×`) | **`484.5`** / `138.7 tok/s` (`3.49×`) | `266.5` / `138.6 tok/s` (`1.92×`) | `276.1` / **`140.6 tok/s`** (`1.96×`) | `370.9` / `135.3 tok/s` (`2.74×`) | **`+14.2%`** / **`+3.3%`** (`cascade`) |
| Prefix cache warm TTFT (`10.6K` exact / next-turn) | **`2 ms`** (`764×`) / **`78 ms`** (`19.8×`) | **`3 ms`** (`513×`) / **`82 ms`** (`19.0×`) | `4 ms` (`408×`) / `80 ms` (`20.7×`) | `3 ms` (`546×`) / `85 ms` (`19.5×`) | `56 ms` (`32.1×`) / `131 ms` (`13.9×`) | **`28.0×`** / **`1.68×`** (`cascade`) |
| Concurrent batching (`2` / `4` / `6` / `8` streams agg.) | **`341.0`** / **`447.0`** / **`622.0`** / **`634.7 tok/s`** (`577.0–1,048.9` dec sum) | **`317.9`** / **`416.5`** / **`509.3`** / **`531.1 tok/s`** (`487.6–901.3` dec sum) | `166.7` / `244.3` / `336.1` / `390.2 tok/s` (`186.3–461.8` dec sum) | `152.7` / `240.5` / `315.3` / `358.2 tok/s` (`168.7–417.5` dec sum) | `136.4` / `202.9` / `249.5` / `264.2 tok/s` | **`2.20×–2.50×`** (`cascade`) |
| Context scaling `16K` (decode / prefill) | `144.8` / **`6,951 tok/s`** | `131.3` / **`6,945 tok/s`** | **`173.4`** / `6,473 tok/s` | **`159.4`** / `6,481 tok/s` | `140.7` / `5,927 tok/s` | **`+23.2%`** (`mtp`) / **`+17.3%`** (`cascade`) |

### 2. `Qwen3.8-27B` Pure 8-Bit Showdown (`llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Head-to-head `llmprobe` v2 benchmark (192-token forced decode, `kv_quant = i8`, `--max-concurrency 8`, default `--recall-mode exact` lossless dense NAX attention, official [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) weights on both sides) comparing **Refract `0.5.8-experimental` ([CerebralCoding/Qwen3.8-27B-Refract-HINT8](https://huggingface.co/CerebralCoding/Qwen3.8-27B-Refract-HINT8): native `Qwen3.8-27B` in `HINT8-PC` + embedded Vision + `z-lab/Qwen3.8-27B-DFlash2` block-16 + SuffixDecoding cascade, `29.27 GiB` GPU weights / `30.53 GiB` total GPU at 32K ctx, zero-blit ping-pong GDN verify, 32-row GQA NAX SDPA, packed multi-slot prefill, and batched continuous speculative decode)** against **`mlx-serve 26.12.3` ([ddalcu/Qwen3.8-27B-MLX-Serve-8bit](https://huggingface.co/ddalcu/Qwen3.8-27B-MLX-Serve-8bit): 8-bit Affine-G64 + MTP + DFlash-2 + PLD, `kv8`)**:

| Metric | Refract `0.5.8` (`HINT8-PC` + `DFlash-2` cascade) | `mlx-serve 26.12.3` (`8-bit` + MTP/DFlash/PLD) | Delta |
|---|---:|---:|---:|
| Short-prompt decode (median) | **`247.5 tok/s`** (`247.8` max) | `88.8 tok/s` | **`2.79×` faster** |
| Short-prompt TTFT (median) | **`160 ms`** (`141–160 ms`) | `198 ms` | **`1.24×` faster** |
| Prefill (`10.4K` prompt, median) | **`1,483.2 tok/s`** | `1,205.5 tok/s` | **`+23.0%`** |
| Unseen prefill (`6.9K` prompt, median) | **`1,580.3 tok/s`** | `1,219.0 tok/s` | **`+29.6%`** |
| Speculative decode (predictable / novel) | **`245.6`** / `46.4 tok/s` (`5.29×`) | `186.7` / **`58.2 tok/s`** (`3.21×`) | **`+31.5%`** spec |
| Prefix cache warm TTFT (`10.6K` exact / next-turn) | **`4 ms`** (`1,791×`) / **`195 ms`** (`37.1×`) | `101 ms` (`87.9×`) / `361 ms` (`24.8×`) | **`25.3×`** / **`1.85×`** |
| Concurrent batching (`2` / `4` / `6` / `8` streams agg.) | **`140.1`** / **`198.1`** / **`232.9`** / **`270.9 tok/s`** (`0.3–1.2s` worst TTFT) | `54.1` / `95.6` / `75.4` / `87.4 tok/s` | **`2.07×–3.10×`** |
| Context scaling prefill (`512` / `4.2K` / `8.2K` / `16.3K`) | **`1,768`** / **`1,626`** / **`1,560`** / **`1,314 tok/s`** | `1,060` / `1,255` / `1,181` / `1,138 tok/s` | **`1.15×–1.67×`** |
| Context scaling `16K` decode | **`68.8 tok/s`** | `66.9 tok/s` | **`+2.8%`** |

### 3. `Muse-Glimmer-1.5-30B` Pure 8-Bit (`llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Performance verified on **`Refract 0.5.8-experimental`** ([CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8](https://huggingface.co/CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8), `--kv-quant i8 --max-context 32768 --max-concurrency 8`, `draft_mode=cascade`, `30.32 GiB` GPU weights / `31.82 GiB` total GPU, `2.80 s` load); full `llmprobe` conformance/capability/fidelity suite previously verified on `0.5.1-experimental` (`100%` Surface Core `9/9`, `97.4%` Conformance `76/78`, `100%` Model Capability `36/36` strong, `100%` Engine Fidelity `36/36` Cloze / `3/3` byte-exact greedy / `36/36` logprob consistency):

| Metric | Greedy (`t=0`) | Creative (`t=1.0, top_p=0.95`) |
|---|---:|---:|
| Forced 192-tok decode (median / range) | **`75.1 tok/s`** (`67.7–77.1`) | **`55.8 tok/s`** (`54.6–57.0`) |
| Short-prompt TTFT (median) | **`146 ms`** | **`146 ms`** |
| Prefill (`8.9K` prompt / unseen) | **`1,669.8`** / **`1,694.9 tok/s`** | **`1,668.0`** / **`1,695.0 tok/s`** |
| Speculative decode (predictable / novel, median of 3) | **`157.3`** / **`47.4 tok/s`** | **`109.0`** / **`40.8 tok/s`** |
| Context scaling decode (`557` / `4.2K` / `8.2K` / `16.3K`) | **`75.5`** / **`68.5`** / **`59.2`** / **`54.0 tok/s`** | **`68.7`** / **`59.7`** / **`50.0`** / **`63.6 tok/s`** |
| Prefix cache (`9.3K` exact / sibling / next-turn TTFT) | **`68 ms`** (`82.5×`) / **`133 ms`** / **`216 ms`** | **`68 ms`** (`82.5×`) / **`133 ms`** / **`207 ms`** |
| Continuous batching (`×2` / `×4` / `×6` / `×8` agg. / decode sum) | **`144.8–240.4`** / **`266.4–581.4 tok/s`** | **`99.2–183.6`** / **`195.7–391.3 tok/s`** |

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
  --dflash2-dir /path/to/Qwen4-35B-A3B-DFlash2-Agent \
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
- `src/muse/` — `Muse-Glimmer-1.5-30B` (`muse-glimmer`) CPU oracle, `HINT8-PC` GPU converter, `RFRT v1` I/O, 50-layer ViT-G/14 Vision tower, `DFlash-2` cascade, GPU Top-K/penalty verify, `Q4-G32`/`I8`/`F32` KV cache, and continuous batched Metal 4 runtime
- `src/qwen4/` — `Qwen4-35B-A3B` MoE (`qwen4-moe`) CPU oracle, `HINT8-PC` GPU converter, `RFRT v1` I/O + CPU-mmap Engram tables, Vision + `DFlash-2` cascade, and continuous batched Metal 4 runtime
- `src/qwen38/` — `Qwen3.8-27B` / `Qwen3.5` Gated DeltaNet + Hybrid PHOTON (`qwen38-hybrid-photon`) converter, Vision (3D M-RoPE), batched `DFlash-2` / single-CB fused `MTP-1` / `SuffixDecoding` drafters, packed multi-slot prefill, and continuous batched Metal 4 runtime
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
