# Refract

Hardware-native **Zig + Metal 4** inference and hierarchical autoregressive engine for **Apple Silicon** (`macOS 26.0+ arm64`), supporting:

- **Canonical Pure 8-Bit `HINT8-PC` + Apple M5 NAX W8A8:** 256-point signed Walsh–Hadamard rotated per-channel `int8` weights with native `int8 × int8 → int32` Apple M5 (`MTLGPUFamilyApple10`) Neural Accelerator (NAX) execution, native Metal 4 command queues & residency sets, and `INT8` KV caches.
- **`Qwen4-35B-A3B` MoE (`qwen4-moe`):** 40-layer hybrid Gated DeltaNet + Qwen Sparse Attention + 256-expert top-8 MoE + 4-stream Hyper-Connections + 1M context, 20 GiB CPU-mmap Engram N-gram tables (`0 B` GPU VRAM), embedded 27-layer Vision tower, embedded INT8 `DFlash-2` block-diffusion + SuffixDecoding cascade drafter, and continuous batched MoE decode.
- **`Qwen3.8-27B` / `Qwen3.5` Hybrid PHOTON (`qwen38-hybrid-photon`):** Gated DeltaNet + full attention + Asymmetric Hybrid PHOTON coarse compression, embedded Vision tower (3D M-RoPE), and lossless speculative drafting (`MTP-1`, `SuffixDecoding`, `DFlash-2`, and `cascade`).
- **PHOTON Hierarchical Architecture (`photon-hierarchical`):** Clean-room implementation of the ACL 2026 **PHOTON** hierarchical architecture with Split-Region SWA (`W=128`), JEPA/EMA + scheduled `RecGen` (`0` lower-encoder decode dispatches), `INT8 KV^(2)`, trainable Lightning-Indexer sparse recall (`H=16` halo), optional SigLIP Vision tower, and pure-Zig + Metal training/distillation.

> [!WARNING]
> **Experimental / Pre-Release Software (`0.1.0-experimental`)**
>
> Refract is an **experimental research inference engine** under active development and is **not production-ready**. CLI flags, HTTP/SSE serving endpoints, internal Zig/Metal APIs, and the `RFRT v1` binary checkpoint format may change without notice prior to `1.0`.
>
> - **Independent research implementation:** Refract has no official affiliation with, endorsement by, or compatibility certification from Fujitsu Limited, Qwen / Alibaba Cloud, or Apple, and makes no claim of patent clearance or compatibility with unpublished proprietary weights or conversion pipelines.
> - **No bundled weights in git:** Model checkpoints (`.rfrt`) are never committed to this repository and live locally in gitignored `zig-out/models/`.
> - **Honest quality & training-budget caveats:** Local single-machine `SmolPHOTON-{135M,360M,1.7B,3B}` distillations (`10.13M–84.60M` tokens) reach strong `2K–16K` NIAH recall (`45%–75%` `2K`, `35%` `16K` on `3B`) via Lightning-Indexer routing, but still trail dense 2T–11T-token teachers on general WikiText-2 PPL; `SmolVLM-PHOTON-256M/500M` are zero-shot multimodal grafts.

## Requirements

- **Hardware / OS:** macOS `26.0+` on Apple Silicon (`aarch64-macos.26.0`, Mach-O `minos 26.0`; verified live on Apple M5 Max, 128 GiB UMA, macOS `27.2.1`)
- **Compiler:** Zig `0.17.1`
- **Metal Toolchain:** Xcode `27.2` Metal Toolchain (`-std=metal4.0` / AIR 2.8 default for `macOS 26.0+`; `-std=metal4.1` / AIR 2.9 automatic on `-Dtarget=aarch64-macos.27.0` or explicit `-Dmetal-std=metal4.1`)
- **Runtime Dependencies:** Native Apple frameworks only (`Metal`, `Foundation`, `ImageIO`, `CoreGraphics`, `CoreFoundation`, `libobjc`, `libSystem`) — zero Python, JavaScript, MLX, PyTorch, or llama.cpp dependencies

## Architecture Highlights

- **Unified `RFRT v1` Binary Format ([docs/CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md)):** Single `FORMAT_VERSION = 1` container with 64-byte aligned payloads, SHA-256 integrity checks, and header-dispatched `arch_tag` (`"photon-hierarchical"`, `"qwen38-hybrid-photon"`, `"qwen4-moe"`).
- **Pure 8-Bit `HINT8-PC` & Metal 4 NAX:** Deterministic 256-point signed Fast Walsh–Hadamard Transform (`H_256 · D(seed)`) + per-channel FP32-scaled `int8` weights, native M5 NAX `W8A8` (`int8 × int8 → int32`) prefill and grouped MoE kernels, fused FWHT-256 decode GEMV, and continuous batched decode.
- **Pure-Zig OpenAI Serving & Chat (`refract serve` + `refract chat`):** Native HTTP/1.1 + SSE server (`127.0.0.1:8080` default) auto-detecting `RFRT v1` `arch_tag`, pure-Zig Hugging Face Jinja2 chat-template engine (`src/serve/jinja.zig`) with special-token provenance, streaming `<think>` reasoning separation, multi-family tool-call parsing & JSON Schema constrained decoding, multimodal `image_url` decoding via Apple `ImageIO`, LRU prefix caching, `--api-key` auth, and Prometheus `/metrics`.

## Verified Apple M5 Max Benchmarks

### 1. `Qwen4-35B-A3B` Pure 8-Bit Showdown (`llmprobe`, Apple M5 Max 128 GiB)

Head-to-head `llmprobe` v2 benchmark (192-token forced decode, `prefill_chunk = 8,192`, `1M` max context, `kv_quant = 8`) comparing **Refract (`HINT8-PC` + embedded `DFlash-2-Agent` + SuffixDecoding cascade, `33.93 GiB` GPU weights, `972.5 ms` cold load, `20 GiB` CPU-mmap Engram)** against **`mlx-serve 26.12.2` (8-bit Affine-G64 + MTP-6 + PLD)**:

| Metric | Refract (`HINT8-PC` + `DFlash-2` cascade) | `mlx-serve` (`8-bit` + MTP/PLD) | Delta |
|---|---:|---:|---:|
| Short-prompt decode (median) | **`169.7 tok/s`** | `160.2 tok/s` | **`+5.9%`** |
| Short-prompt TTFT (median) | **`76 ms`** | `104 ms` | **`1.37×` faster** |
| Prefill (`10.4K` prompt, median) | **`6,344.1 tok/s`** | `5,790.4 tok/s` | **`+9.6%`** |
| Unseen prefill (`6.9K` prompt, median) | **`6,429.0 tok/s`** | `5,468.9 tok/s` | **`+17.6%`** |
| Speculative decode (predictable / novel) | **`323.8`** / `127.1 tok/s` (`6.40` tok/step) | `262.5` / `133.2 tok/s` (`6.00` tok/step) | **`+23.4%`** spec |
| Prefix cache warm TTFT (`10.5K` exact / next-turn) | **`2 ms`** (`845×`) / **`92 ms`** (`18.6×`) | `56 ms` (`32.7×`) / `143 ms` (`13.0×`) | **`28×`** / **`1.55×`** |
| Concurrent batching (`4` / `8` streams agg.) | **`231.6`** / **`334.3 tok/s`** | `183.3` / `242.6 tok/s` | **`+26.4%`** / **`+37.8%`** |
| Context scaling `16K` (decode / prefill / spec) | **`137.6`** / **`6,271`** / **`310.4 tok/s`** | `127.5` / `5,811` / `160.7 tok/s` | **`+7.9%`** / **`+7.9%`** / **`+93.2%`** |
| Load stability (`loadDrift`) | **`-0.2%`** (`steady`) | `+4.8%` (`steady`) | — |

### 2. `Qwen3.8-27B` Pure 8-Bit `HINT8-PC` + Vision + `DFlash-2` (`llmprobe`, Apple M5 Max 128 GiB)

Single-file `RFRT v1` (`qwen38-hybrid-photon`) bundle (`26.90B` LM + `1.49B` coarse + Vision + `DFlash-2` / `MTP-1`) built via Streaming WSP Stage A (`46.0 s`, `639 MiB` peak GPU). Head-to-head `llmprobe` v2 comparison against `mlx-serve 26.12.2` (8-bit):

- **Short-Prompt Decode (median):** **`252.2 tok/s`** vs `mlx-serve` `97.4 tok/s` (**`2.59×`**)
- **Prefill Throughput:** **`1,463.7 tok/s`** (`10.4K` prompt) / **`1,567.5 tok/s`** (`6.9K` unseen) vs `mlx-serve` `1,193.0` / `1,201.5 tok/s` (**`+22.7%`** / **`+30.5%`**)
- **Concurrent Batching (`2 / 4 / 6 / 8` streams agg.):** **`161.2 / 169.8 / 166.0 / 160.5 tok/s`** vs `mlx-serve` `98.3 / 95.7 / 67.4 / 74.8 tok/s` (**`1.64×–2.46×`**)
- **Long-Context & Speculative Parity:** `100%` lossless greedy match across `none` / `suffix` / `mtp` / `external` / `dflash2` / `cascade`, with `6.4×` smaller `32K` and `11.0×` smaller `64K` KV state (`202 MiB` vs `2,232 MiB`).

### 3. Hierarchical `SmolPHOTON` Scaling Matrix (`135M → 3B` & `SmolVLM-256M/500M`)

Serialized live Apple M5 Max results (`RecGen` + `i8-nax16` + `kv-i8` + physical lower-encoder release, `0` lower-encoder decode dispatches); full breakdowns in [benchmarks/PERF_PASS.md](benchmarks/PERF_PASS.md), [benchmarks/VS_VANILLA.md](benchmarks/VS_VANILLA.md), [benchmarks/LONG_CONTEXT.md](benchmarks/LONG_CONTEXT.md), [benchmarks/SMOLLM3_3B.md](benchmarks/SMOLLM3_3B.md), and [benchmarks/BENCHMARKS.md](benchmarks/BENCHMARKS.md):

| Model (`zig-out/models/`, `is_synthetic_fixture=false`) | Total Params (`RecGen` Res.) | Distill Tokens | `val_ppl_512` `K=4` (Teacher) | Distant Needle Recall (`K=4`) | Live M5 Max `i8-nax16` Decode (`short` / `2K+` `K=4`) | Post-Release GPU |
|---|---:|---:|---:|---|---|---:|
| **`SmolPHOTON-135M`** (`28L` U-Net) | `165.6M` (`133.8M`) | `84.60M` | `35.379` (`14.7`) | `45%` `2K` / `25%` `4K` / `75%` `2K` Multi | **`1,881`** / **`1,624`** tok/s (`19.2K` `c=32` `8K`) | `214–219 MB` |
| **`SmolPHOTON-360M`** (`32L` zero-drop) | `428.4M` (`338.0M`) | `23.52M` | `34.387` (`11.7`) | `65%` `2K` / `40%` `4K` / `75%` `2K` Multi | **`1,146`** / **`1,025`** tok/s (`12.7K` `c=32` `8K`) | `466–475 MB` |
| **`SmolPHOTON-1.7B`** (`24L` zero-drop) | `1,871.3M` (`1,443.5M`) | `27.42M` | `25.533` (`8.4`) | `75%` `2K` / `20%` `4K` / `81.3%` `2K` Multi | **`566`** / **`543`** tok/s (`24.6×` vs Vanilla `c=16` `8K`) | `1,696–1,806 MB` |
| **`SmolPHOTON-3B`** (`36L` `SmolLM3`, `64K`) | `3,437.5M` (`2,668.8M`) | `10.13M` | `43.514` (`9.9`) | `65%` `2K` / `45%` `4K` / `40%` `8K` / `35%` `16K` | **`285`** / **`262`** tok/s (`9.0×` at `32K`, `21.5×` `c=16`) | `3,314–3,353 MB` |
| **`SmolVLM-PHOTON-256M` / `500M`** | `259.3M` / `526.9M` | Zero-shot graft | — | `64×` patch-to-KV compression | `22.2 ms` SigLIP, **`1,122`** / **`1,022`** tok/s (`500M`) | `224` / `465 MB` |

## Build, Test & Standalone CLI

```sh
# Build standalone release binary (macOS 26.0+ arm64, embedded MSL 4.0 / AIR 2.8 metallibs)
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
# Convert Qwen4-35B-A3B 8-bit MLX checkpoint (+ optional DFlash-2 drafter) to canonical pure 8-bit HINT8-PC RFRT v1
./zig-out/bin/refract convert-qwen4 \
  --source /path/to/Qwen4-35B-A3B-MLX-Serve-8bit \
  --dflash2-dir /path/to/Qwen4-35B-A3B-DFlash2-Agent \
  --output zig-out/models/qwen4-35b-a3b-hint8.rfrt

# Serve any RFRT v1 checkpoint (auto-detects qwen4-moe, qwen38-hybrid-photon, or photon-hierarchical)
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

# Convert & generate with Qwen3.8-27B Hybrid PHOTON + Vision + DFlash-2
./zig-out/bin/refract convert-qwen38 \
  --teacher-dir /path/to/Qwen3.8-27B \
  --draft-dir /path/to/Qwen3.8-27B-DFlash2 \
  --out zig-out/models/qwen38-27b-hint8.rfrt
./zig-out/bin/refract generate-qwen38 \
  --model zig-out/models/qwen38-27b-hint8.rfrt \
  --tokenizer /path/to/tokenizer.json \
  --prompt "Write a Zig ring buffer:" --draft-mode cascade --stats

# Inspect, verify parity, generate, or chat with dense/multimodal PHOTON checkpoints
./zig-out/bin/refract inspect --model zig-out/models/smolphoton-1.7b.rfrt
./zig-out/bin/refract generate \
  --model zig-out/models/smolphoton-1.7b.rfrt \
  --tokenizer zig-out/hf-cache/SmolLM2-1.7B/tokenizer.json \
  --prompt "The history of science is" --max-tokens 64 --stats
./zig-out/bin/refract chat \
  --model zig-out/models/smolphoton-3b.rfrt \
  --tokenizer zig-out/hf-cache/SmolLM3-3B/tokenizer.json \
  --demo-tools --max-tokens 96
```

## Repository Layout

- `src/core/` — Core Tensor ABI (`dtype`, `shape`, `tensor`, `quant` including `HINT8-PC`, `errors`)
- `src/metal/` — Objective-C/C Metal 4 ABI bridge (`bridge.h`, `bridge.m` with native Metal 4 command queues, residency sets, and chunked `>4 GiB` blits) and kernel/runtime wrappers
- `src/photon/` — Normative FP32 PHOTON config, parameter accounting, `f64`-accumulated reference ops, and forward/loss passes
- `src/qwen4/` — `Qwen4-35B-A3B` MoE (`qwen4-moe`) CPU oracle, `HINT8-PC` GPU converter, `RFRT v1` I/O + CPU-mmap Engram tables, Vision + `DFlash-2` cascade, and continuous batched Metal 4 runtime
- `src/qwen38/` — `Qwen3.8-27B` / `Qwen3.5` Gated DeltaNet + Hybrid PHOTON (`qwen38-hybrid-photon`) converter, Vision (3D M-RoPE), `DFlash-2` / `MTP` / `SuffixDecoding` drafters, and Metal 4 runtime
- `src/model/` — Unified `RFRT v1` schema, validator, zero-copy reader/writer, `SafetensorsFile`, and `ByteTokenizer`/`BpeTokenizer`
- `src/generation/`, `src/vision/`, `src/scheduler/` — CPU/Metal `HierGen`/`RecGen`, SigLIP ViT + Apple `ImageIO`, memory budgets, and `ConcurrentScheduler`
- `src/training/`, `src/conversion/` — Pure-Zig autograd, Metal GPU trainer, Streaming WSP compiler, Offline-Teacher LoRA, and BF16-NAX distillation
- `src/serve/` — OpenAI HTTP/1.1 + SSE server, pure-Zig HF Jinja2 template engine (`jinja.zig`), streaming `<think>`/tool-call parser, JSON Schema logit masking, LRU prefix cache, and `refract chat`
- `src/cli.zig`, `src/main.zig` — Standalone `refract` CLI
- `kernels/` — Independently authored Metal 4 (`metal4.0` / `metal4.1`) compute kernels (`probe.metal`, `photon_ops.metal`, `photon_int8.metal`, `photon_train.metal`, `vision_ops.metal`, `qwen38_gdn.metal`, `qwen38_dflash2.metal`, `qwen4_moe.metal`)
- `tests/` — 47 verification suites covering core ABI, PHOTON parity/long-context/vision/serving, Jinja2/JSON Schema, NAX W8A8, `Qwen3.8-27B` Hybrid PHOTON + `DFlash-2`, and `Qwen4-35B-A3B` MoE `HINT8-PC`
- `benchmarks/` — Serialized benchmark driver (`bench.zig`), fair flat Vanilla comparison baseline (`vanilla_metal.zig`), raw JSON results, and analysis
- `docs/` — [PHOTON_SPEC.md](docs/PHOTON_SPEC.md), [TENSOR_ABI.md](docs/TENSOR_ABI.md), [CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md), [PROVENANCE.md](docs/PROVENANCE.md), [STATUS.md](docs/STATUS.md), [VISION_PLAN.md](docs/VISION_PLAN.md), and ADRs (`docs/adr/`)
- `research/` — [HILLCLIMB.md](research/HILLCLIMB.md), [sources.lock.md](research/sources.lock.md), [EXPOSURE_LOG.md](research/EXPOSURE_LOG.md), [PAPER_DISCREPANCIES.md](research/PAPER_DISCREPANCIES.md), [TRAINING.md](research/TRAINING.md), [CONVERSION.md](research/CONVERSION.md), [VERIFICATION.md](research/VERIFICATION.md), [VISION_RESULTS.md](research/VISION_RESULTS.md)

## Sponsor & Support

Refract is an independent open-source project built from scratch in Zig and Metal 4. If you find Refract useful or want to help accelerate its development, consider supporting the project via [GitHub Sponsors](https://github.com/sponsors/CerebralCoding). Sponsorship directly supports continued independent engineering, additional compute and training hardware for larger open checkpoints, and upcoming Linux/CUDA backend support.

## License

Refract is licensed under the **Apache License, Version 2.0** (`Copyright 2026 Sebastian Christiansen`). See [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [docs/PROVENANCE.md](docs/PROVENANCE.md) for license terms, acknowledgements, attribution, and clean-room provenance details.
