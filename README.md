# Refract

Hardware-native **Zig + Metal 4** hierarchical autoregressive language and vision-language engine for **Apple Silicon** (`macOS 26.0+ arm64`), built on the published **ACL 2026 PHOTON** hierarchical architecture with **Split-Region SWA (`W=128`)**, **JEPA/EMA + Scheduled `RecGen`**, **INT8 Global `KV^(2)`**, **Trainable Lightning-Indexer Sparse Recall with built-in `H=16` Causal Warm-Up Halo**, **Apple M5 NAX INT8 (`i8-nax16` / `bf16-nax`)**, and an **optional SigLIP Vision Tower**.

> [!WARNING]
> **Experimental / Pre-Release Software (`0.1.0-experimental`)**
>
> Refract is an **experimental research inference engine** under active development and is **not production-ready**. CLI flags, HTTP/SSE serving endpoints, internal Zig/Metal APIs, and the `RFRT` binary checkpoint format may change without notice prior to `1.0`.
>
> - **Independent research implementation:** Refract has no official affiliation with, endorsement by, or compatibility certification from Fujitsu Limited, and makes no claim of patent clearance or compatibility with Fujitsu's unpublished conversion process or proprietary weights.
> - **No bundled weights in git:** Model checkpoints (`.rfrt`) are never committed to this repository. BF16-NAX distillation (`SmolPHOTON-135M`/`360M`/`1.7B`/`3B`) and Apache-2.0 `SmolVLM-256M`/`500M` imports run locally into gitignored `zig-out/models/`.
> - **Honest quality & training-budget caveats:** On a single Apple M5 Max, `T=2,048` copy-weighted `SmolPHOTON-{135M,360M,1.7B,3B}` checkpoints (`10.13M`–`84.60M` distillation tokens) reach **`45%–75%` `2K` NIAH**, **`20%–45%` `4K` NIAH**, **`15%–40%` `8K` NIAH**, **`35%` `16K` NIAH (`8×` extrap. on `3B`)**, and **`75%–81.3%` `2K` 2-Fact Multi-Needle** verbatim recall at `85%–100%` Lightning-Indexer routing hit. However, under these single-machine distillation budgets they still trail 2T–11T-token Vanilla teachers on general WikiText-2 PPL (`5.9–10.8` vs `23.0–37.3`) and drop on early `10%–30%` `16K` depths or unseen tool-call argument schemas (`10.13M`-tok `3B`). `SmolVLM-PHOTON-256M`/`500M` are zero-shot multimodal grafts without VQA/captioning fine-tuning yet.

## Architecture Highlights

- **Unified Hierarchical Runtime:** Arbitrary-depth `L >= 1` hierarchical encoders/decoders (`HierGen`, `HierGen-Meta`, `RecGen` with physical lower-encoder GPU weight & KV release and `0` lower-encoder decode dispatches), `W=128` Split-Region SWA in `dec[1]`, JEPA/EMA Smooth-L1 `L_rec` + scheduled `RecGen` (`p=0.30`), symmetric per-token-per-head `INT8 KV^(2)`, trainable Lightning-Indexer sparse fine-block recall with built-in `H=16` causal warm-up halo, shared Two-Pass Split-K FlashDecoding & `simdgroup_float8x8` FlashAttention-2 prefill, optional SigLIP Vision tower (`VisionHeader`, tiled Flash-SDPA, dual post-prefill GPU release), pure-Zig + Metal training/distillation, and standalone `refract` CLI.
- **Single Clean `RFRT` Format:** Single `FORMAT_VERSION = 1` binary schema ([docs/CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md)) with first-class SWA & Lightning Indexer fields, 64-byte alignment, whole-file SHA-256 verification, and a single optional feature flag (`FLAG_HAS_VISION_TOWER`). Note that this format remains subject to pre-`1.0` changes.

## Requirements

- **Hardware / OS:** macOS `26.0+` on Apple Silicon (`aarch64-macos.26.0`, Mach-O `minos 26.0`; verified live on Apple M5 Max, 128 GiB UMA, macOS `27.2.1`)
- **Compiler:** Zig `0.17.1`
- **Metal Toolchain:** Xcode `27.2` Metal Toolchain (`-std=metal4.0` / AIR 2.8 default for `macOS 26.0+`; `-std=metal4.1` / AIR 2.9 automatic on `-Dtarget=aarch64-macos.27.0` or explicit `-Dmetal-std=metal4.1`)
- **Runtime Dependencies:** Native Apple frameworks only (`Metal`, `Foundation`, `ImageIO`, `CoreGraphics`, `CoreFoundation`, `libobjc`, `libSystem`) — zero Python, JavaScript, MLX, PyTorch, or llama.cpp dependencies

## Verified Apple M5 Max Scaling Matrix (`135M -> 360M -> 1.7B -> 3B` & `SmolVLM-256M/500M`)

All quality metrics are exact FP32 on identical held-out WikiText-2 (`2,016` targets at `T=64`; `T=512 > 4×W`) and distant verbatim Needle (`dist >> W=128`) splits; all CLI speeds are serialized live on **Apple M5 Max** using default `RecGen` + `i8-nax16` + `kv-i8` + physical lower-encoder release (`0` lower-encoder decode dispatches, `8,192` max context):

| Model (`zig-out/models/`, `is_synthetic_fixture=false`) | Total Params (`RecGen` Res.) | Distill Tokens | `val_ppl_64` (Teacher) | `val_ppl_512` `K=4` / `K=0` (Teacher) | Distant Needle Recall (`K=4`) | `192`-tok `RecGen` Drift (`5`-tok / `160`-tok) | CLI Parity (`RecGen`) | Live M5 Max `i8-nax16` Decode (`short` / `2K+` `K=0` / `2K+` `K=4`) | Post-Release Live GPU `driver` |
|---|---:|---:|---:|---:|---|---|---|---|---:|
| **`SmolPHOTON-135M`** (`28L` U-Net, `T=2,048`) | `165.6M` (`133.8M`) | `84.60M` | **`59.171`** (`34.1`) | **`35.379`** / `35.685` (`14.7`) | `32.8%` `T=512` full (`45%` `2K` / `25%` `4K` / **`75%` `2K` Multi**) | **`100.0%`** / **`100.0%`** | **`2.6e-5`** | **`1,881`** / **`1,794`** / **`1,624`** tok/s (`66.8K` `8K` prefill) | `214–219 MB` |
| **`SmolPHOTON-360M`** (`32L` zero-drop, `T=2,048`) | `428.4M` (`338.0M`) | `23.52M` | **`59.807`** (`26.4`) | **`34.387`** / `35.022` (`11.7`) | **`65%` `2K` / `40%` `4K` / `75%` `2K` Multi** (`100%` hit, `1.69` `2K` PPL) | **`100.0%`** / **`100.0%`** | **`1.8e-5`** | **`1,146`** / **`1,092`** / **`1,025`** tok/s (`30.7K` `8K` prefill) | `466–475 MB` |
| **`SmolPHOTON-1.7B`** (`24L` zero-drop, `T=2,048`) | `1,871.3M` (`1,443.5M`) | `27.42M` | **`46.409`** (`19.5`) | **`25.533`** / `30.363` (`8.4`) | **`75%` `2K` / `20%` `4K` / `15%` `8K` / `81.3%` `2K` Multi** (`100%` `2K` hit, `1.28` `2K` PPL, `35.9%` `T=512` full) | **`100.0%`** (`KL=0.0000`) / `76.6%` (`cos_d=0.0000`, `div=147`) | **`4.1e-5` / `4.8e-5`** | **`566`** / **`556`** / **`543`** tok/s (`28.7K` `7.5K` live prefill, `70.3%` peak BW) | `1,696–1,806 MB` (`-558 MB` rel.) |
| **`SmolPHOTON-3B`** (`36L` zero-drop `SmolLM3`, `64K` native, `T=2,048`) | **`3,437.5M`** (`2,668.8M`) | **`10.13M`** | `76.655` (`24.8`, `128K` V) | `43.514` / `45.176` (`9.9`, `+33.0%` coarse) | **`55%` `1K` / `65%` `2K` / `45%` `4K` / `40%` `8K` / `35%` `16K` / `75%` `2K` Multi** (`85%–100%` hit, `1.09` `2K` Multi PPL) | **`100.0%`** (`KL=0.0000`) / **`100.0%`** (`first_div=null`) | **`4.2e-5` / `5.3e-5`** | **`285`** / **`276`** / **`262`** tok/s (`272/259` flat at `32K`, **`9.0×`/`8.6×`** vs Vanilla) | **`3,314–3,353 MB`** (`-986 MB` rel.) |
| **`SmolVLM-PHOTON-256M`** (SigLIP-512 + `135M`) | `259.3M` (`133.8M`) | Zero-shot graft | — | — | — | — | `<=1e-4` | `23.3 ms` SigLIP, `976` (`K=0`) / `808` (`K=4`) tok/s (pre-pass) | `224–227 MB` (`-158 MB` dual) |
| **`SmolVLM-PHOTON-500M`** (SigLIP-512 + `360M`) | `526.9M` (`338.0M`) | Zero-shot graft | — | — | — | — | `<=1e-4` | `22.2 ms` SigLIP, **`1,122`** (`K=0`) / **`1,022`** (`K=4`) tok/s | `465–473 MB` (`-221 MB` dual) |

- **Apple M5 Max Single-Stream Performance Pass ([benchmarks/PERF_PASS.md](benchmarks/PERF_PASS.md)):** 2-stage GPU `argmax_f32` + multi-step fused CommandBuffer greedy decode (`64 -> 4` CBs), M5 Max kernel fusions (`matvec_i8_qkv`, `matvec_i8_swiglu`, `matvec_i8_add_residual`, fused `residual_add_rmsnorm[_to_f16]`, fused `rope_qk_{swa_ring,kv}_append`, 8-SG `head_dim==64` SWA SDPA, `-41%` dispatches, `621.5 GB/s` isolated `1.7B LMHead`), and bit-identical incremental `K=4` recall-slot dedup caching (`67%–100%` block reuse on `2K–8K` prompts) lift decode **`+80%–110%`** at `135M` (`1,881 / 1,624 tok/s`), **`+52%–76%`** at `360M` (`1,146 / 1,025 tok/s`), **`+21%–40%`** at `1.7B` (`566 / 543 tok/s`, `431.7 GB/s` GPU = `70.3%` of `614 GB/s` peak, `K=4` at `97.7%–97.9%` of `K=0`), and **`+58%–74%`** on `SmolVLM-500M` (`1,122 / 1,022 tok/s`). All shared low-level fused kernels are wired identically into `benchmarks/vanilla_metal.zig` (`2.41×–5.16×` faster under identical single-step ITL loop at `ctx=64–7,936`); naive RTN `q4_g32` was benchmarked and cleanly dropped due to `+18.7%–80.9%` `val_ppl_512` loss.
- **Apples-to-Apples vs Vanilla `SmolLM2` on Apple M5 Max ([benchmarks/VS_VANILLA.md](benchmarks/VS_VANILLA.md) & [benchmarks/LONG_CONTEXT.md](benchmarks/LONG_CONTEXT.md)):** Using a benchmark-only flat `LlamaForCausalLM` Metal runner (`benchmarks/vanilla_metal.zig`, sharing identical `i8-nax16`, `kv-i8`, **Two-Pass Split-K FlashDecoding**, and **`simdgroup_float8x8` FlashAttention-2 prefill** kernels; verified `2.67e-5–5.22e-5 <= 1e-4` FP32 CPU-vs-Metal parity, `16/16` tokens, `0` leaks), Split-K lifts Vanilla `8K` decode `5.39×–16.40×` (`16.5/16.2/19.4 -> 270.6/159.4/104.6 tok/s`). Against that fair Split-K baseline, Refract (`SmolPHOTON`) delivers **`2.91×–4.24×`** faster `8K` decode and **`12.82×–19.13×`** faster `64K` (`65,472`) decode (staying flat at `921 / 689 / 440 tok/s` `K=0` and `783 / 571 / 380 tok/s` `K=4` vs Vanilla `61.1 / 38.6 / 23.0 tok/s`), **`55×–60×`** faster `64K` prefill (`7.08 s` vs `412.1 s` at `1.7B`), **`50×–61×`** smaller `64K` KV (`114.8 MiB` vs `6.38 GiB` at `1.7B`, `4.79×` lower live GPU `driver` memory), and at `c=8` concurrent `8,192`-ctx `1.7B` sessions **`4.76×`** (`K=0`, `665.5` vs `139.7 tok/s`) / **`3.98×`** (`K=4`, `556.5 tok/s`) aggregate throughput in **`1.84–2.04 GiB`** vs **`8.35 GiB`** GPU memory.
- **Tier 2 Real `1K–8K` NIAH, Multi-Needle & Long-Doc PPL ([benchmarks/LONG_CONTEXT.md](benchmarks/LONG_CONTEXT.md)):** On deterministic held-out WikiText-2 `1K/2K/4K/8K × 5-depth` NIAH (`80` trials/model, strictly disjoint eval tags `dist >= 160 >> W=128`) and `2K/4K` 2-Fact Multi-Needle (`16` trials/length), `T=2,048` answer-weighted continuation (`--needle-answer-weight 25.0 --kl-mode full`) lifts `SmolPHOTON-135M`, `SmolPHOTON-360M`, and **`SmolPHOTON-1.7B`** (`K=4`, `0` lower disp.) to **`45.0%` / `65.0%` / `75.0%` `2K` NIAH `full_exact`** (vs Vanilla `135M/360M/1.7B` `10% / 25% / 20%`; `1.7B` hits `94.9%` `tok_exact` & `1.28` PPL at `2K`, `90%` hit & `7.81` PPL at `8K`), **`25.0%` / `40.0%` / `20.0%` `4K` NIAH**, **`5.0%` / `15.0%` / `15.0%` `8K` NIAH**, and **`75.0%` / `75.0%` / `81.3%` `2K` 2-Fact Multi-Needle `both_full`** (`100%` simultaneous `both_hit`, `1.7B` `1.22` PPL & `96.9%` `tok_exact` vs Vanilla `0% / 0% / 18.8%`; `K=0` ablation `0.0%` across every cell). On `16,384`-token Long-Doc PPL, `SmolPHOTON-1.7B` scales strictly monotonically (`23.598 -> 23.101 -> 22.952`, `-6.42` PPL vs own `K=0`), and out-of-the-box `refract generate --stats` recalls unseen `2.5K` / `3.9K` / `7.5K` WikiText-2 passcodes verbatim at **`534–541 tok/s`** (`16.4K–28.7K tok/s` prefill, `1,806 MB` live GPU, `0` lower dispatches).
- **Apple M5 Max Batched `M = c` NAX Concurrency Pass ([benchmarks/PERF_PASS.md](benchmarks/PERF_PASS.md)):** True weight-sharing batched `M = c` `RecGen` decode (`ExecutionMode.batched_nax`, specialized `16×64` / `32×64` M5 Max NAX `W8A16` tiles reaching **`35.4 TFLOP/s`** at `M = 32`, batched synchronized & staggered chunk rollovers, batched 2-stage GPU `argmax_f32`, optional `C_1 = 4` fused greedy CB, `0` lower dispatches, `0` leaks) scales `ctx = 7,936` (`8K`) concurrent decode to **`19,156` / `14,196 tok/s`** (`21,309` / `15,292` `f=4`) on `135M`, **`12,738` / `9,599 tok/s`** (`13,606` / `10,128` `f=4`) on `360M`, and **`7,036` / `6,260 tok/s`** (`7,282` / `6,419` `f=4`, `196–220 tok/s`/req, `3.10–3.49 ms` p50 ITL, `3.30–3.51 GiB` live GPU) on **`1.7B`** at **`c = 32`**. Against a fair batched NAX + Split-K Vanilla `SmolLM2-1.7B` runner (`benchmarks/vanilla_metal.zig`, `0.000e0` FP32 parity) at `c = 16`, `ctx = 7,936`, `SmolPHOTON-1.7B K=4` delivers **`4,386 tok/s`** (`4,603` `f=4`, `274 tok/s`/req, `2.53 ms` ITL, `504 MB` KV, `2.46 GiB` live GPU) vs Vanilla **`178.6 tok/s`** (`11.2 tok/s`/req, `88.6 ms` ITL, `13.06 GB` KV, `14.74 GiB` live GPU) — **`24.6×` (`25.8×` fused) faster** in **`6.0×` less GPU memory** (`25.9×` smaller KV).
- **Flagship `SmolPHOTON-3B` (`SmolLM3-3B`, `64K` Native Context, [benchmarks/SMOLLM3_3B.md](benchmarks/SMOLLM3_3B.md)):** Distilled zero-drop `36L` (`9L/stack` U-Net, `3.44B` params, `16:4` GQA, `head_dim=128`, `V=128,256`, `13.75 GB` `RFRT v1`) in `10.13M` tokens on M5 Max (`60%` FineWeb-Edu + `20%` disjoint needles + `20%` disjoint ChatML/tools, `< 82 GiB` peak UMA). Reaches **`55% / 65% / 45% / 40% / 35%` `1K–16K` NIAH `full_exact`** (`85%–100%` hit, `0%` at `K=0`), **`75.0%` `2K` 2-Fact Multi-Needle** (`1.094` PPL, `97.1%` tok, `100%` `both_hit`), monotonic `1K–8K` Long-Doc PPL (`38.92 -> 37.31`), and **`100.0%` `192`-tok `RecGen` agreement** on both prompts. Against Fair Split-K / Batched-NAX Vanilla `SmolLM3-3B` (`5.59e-5` / `0.000e0` FP32 parity), `SmolPHOTON-3B` delivers **`9.02×` (`K=0`, `271.5 tok/s`) / `8.61×` (`K=4`, `259.3 tok/s`) faster `32K` decode** (`57.6×–57.9×` faster prefill, `44.6×–50.8×` smaller KV) and **`21.51×` (`K=0`, `2,746.6 tok/s`) / `19.96×` (`K=4`, `2,548.5 tok/s`) faster `c = 16` `8K` batched decode** (scaling to **`4,276.8 / 3,908.7 tok/s`** at `c = 32` in `4.97–5.12 GiB`).
- **Pure-Zig OpenAI Serving & Tool-Calling Engine (`refract serve` + `refract chat`):** Native Zig HTTP/1.1 + SSE server (`127.0.0.1:8080` default) backed by a dedicated continuous-batching `ConcurrentScheduler` (`ExecutionMode.batched_nax`) worker with ChatML formatting, multimodal base64 `image_url` decoding via Apple `ImageIO`, streaming UTF-8 / stop-sequence / `<tool_call>` parser, constrained JSON / tool-call logit masking, and bounded LRU `B`-aligned coarse prefix caching (`<= 1e-4` exact parity). Live-verified on `SmolPHOTON-3B` (`GET /health`, `GET /v1/models`, streaming SSE factual chat + `<|im_end|>` stop, autonomous `tool_choice: "auto"` & constrained `tool_choice: "required"` OpenAI `tool_calls`, Turn 2 `role: "tool"` prefix-cache hits `cached_tokens = 128–192`, and `refract chat --demo-tools`).
- **Verification Matrix (`zig build test --summary all`):** `231/231` live Apple M5 Max tests pass across 40 suites (`live_buffer_count == 0`).
- **Synthetic FP32 Concurrency & Scaling Benchmarks ([benchmarks/BENCHMARKS.md](benchmarks/BENCHMARKS.md)):** On the explicit `16.5M` synthetic fixture (`is_synthetic_fixture=true`), multi-queue concurrent Metal scheduling (`c=8`) scales `RecGen` `1,793 -> 4,472 tok/s` (`2.49×`, `0.0` bit-identical parity), and `32,768`-token `RecGen` holds `5.0×` lower encoder KV than `HierGen` with `0 B` lower-encoder KV.

## Build, Test & Standalone CLI

```sh
# Build standalone release binary (macOS 26.0+ arm64, embedded MSL 4.0 / AIR 2.8 metallibs)
zig build -Doptimize=ReleaseFast

# Optional: build shaders with MSL 4.1 (AIR 2.9, macOS 27.0+) or explicit MSL 4.0
zig build -Dmetal-std=metal4.0
zig build -Dmetal-std=metal4.1

# Run full 231-test live Apple Silicon verification matrix
zig build test --summary all

# Hardware & Metal 4 capability probe + GPU self-test
./zig-out/bin/refract probe
./zig-out/bin/refract --version
```

### Standalone `refract` CLI Examples

`refract generate` defaults out of the box to **`--mode recgen`**, **`--quant i8-nax16`** (when M5+ NAX is available, else `i8` on Metal / `f32` on CPU), **`--kv-quant i8`** (on Metal), **physical lower-encoder release** (`--keep-lower-encoders` to opt out), and the checkpoint's **`sparse_recall_top_k`** (`--sparse-recall-k 0` for max-speed ablation):

```sh
# Inspect & SHA-256 validate any RFRT checkpoint (>2 GiB safe)
./zig-out/bin/refract inspect --model zig-out/models/smolphoton-1.7b.rfrt

# Verify CPU FP32 reference vs Metal GPU parity (RecGen + lower-encoder release + Lightning Indexer)
./zig-out/bin/refract parity \
  --model zig-out/models/smolphoton-1.7b.rfrt \
  --tokenizer zig-out/hf-cache/SmolLM2-1.7B/tokenizer.json \
  --prompt "The history of science is" \
  --mode recgen --max-tokens 16 --release-lower-encoders

# Generate with out-of-the-box defaults (RecGen + i8-nax16 + kv-i8 + Lightning Indexer + lower-encoder release)
./zig-out/bin/refract generate \
  --model zig-out/models/smolphoton-1.7b.rfrt \
  --tokenizer zig-out/hf-cache/SmolLM2-1.7B/tokenizer.json \
  --prompt "The history of science is" \
  --max-tokens 64 --stats

# Multimodal Metal generation with automatic dual post-prefill GPU release (vision tower + lower encoders)
./zig-out/bin/refract generate \
  --model zig-out/models/smolvlm-photon-500m.rfrt \
  --image path/to/image.png \
  --tokenizer zig-out/hf-cache/SmolVLM-500M/tokenizer.json \
  --prompt "Describe this image:" \
  --max-tokens 32 --stats

# OpenAI-compatible HTTP/1.1 + SSE local server (loopback 127.0.0.1:8080, batched_nax, coarse prefix cache, constrained tool calling)
./zig-out/bin/refract serve \
  --model zig-out/models/smolphoton-3b.rfrt \
  --tokenizer zig-out/hf-cache/SmolLM3-3B/tokenizer.json \
  --host 127.0.0.1 --port 8080

# Interactive local chat REPL (or automated multi-turn tool-calling + prefix-cache demo with --demo-tools)
./zig-out/bin/refract chat \
  --model zig-out/models/smolphoton-3b.rfrt \
  --tokenizer zig-out/hf-cache/SmolLM3-3B/tokenizer.json \
  --demo-tools --max-tokens 96

# Pure-Zig training, BF16-NAX dense->PHOTON conversion, VLM import, and benchmarks
zig build train -Doptimize=ReleaseFast -- --out zig-out/train-out
zig build convert -Doptimize=ReleaseFast -- --help
zig build convert-vlm -Doptimize=ReleaseFast -- --preset 500m
zig build bench -Doptimize=ReleaseFast -- --json benchmarks/results/m5_max_g6.json
zig build bench -Doptimize=ReleaseFast -- --vs-vanilla --json benchmarks/results/m5_max_vs_vanilla.json
zig build bench -Doptimize=ReleaseFast -- --longctx --json benchmarks/results/m5_max_longctx_splitk.json
zig build bench -Doptimize=ReleaseFast -- --longctx-eval --json benchmarks/results/m5_max_longctx_niah.json
zig build bench -Doptimize=ReleaseFast -- --perf-pass --json benchmarks/results/m5_max_perf_pass1.json
zig build bench -Doptimize=ReleaseFast -- --perf-batch --json benchmarks/results/m5_max_perf_pass2.json
```

## Repository Layout

- `src/core/` — Core Tensor ABI (`dtype`, `shape`, `tensor`, `quant`, `errors`)
- `src/metal/` — Minimal Objective-C/C Metal ABI bridge (`bridge.h`, `bridge.m` with chunked >4 GiB blits), device/buffer/pipeline/profiler wrappers, `PhotonKernelLib`, `Int8KernelLib`, `TrainKernelLib`, `VisionKernelLib`, `MetalPhotonWeights`, and `MetalSession`
- `src/photon/` — Normative FP32 PHOTON config, exact parameter accounting, `f64`-accumulated ops, weights, arbitrary-`T`/`L` forward pass, and token/JEPA consistency loss
- `src/model/` — Unified `RFRT` checkpoint schema (chunked >2 GiB I/O), strict validator, zero-copy reader/writer, `SafetensorsFile`, and `ByteTokenizer`/`BpeTokenizer`
- `src/generation/` — CPU reference `HierGen`, `HierGen-Meta`, `RecGen`, deterministic sampler, drift diagnostics, and `RFRT` weight bridge
- `src/vision/` — SigLIP ViT CPU oracle, Apple `ImageIO`/`CoreGraphics` bridge, multimodal hybrid prefill, and Apache-2.0 `SmolVLM` importer
- `src/scheduler/` — `MemoryBudget`, `MultimodalBudget`, and `ConcurrentScheduler`
- `src/training/` — Pure-Zig FP32 reverse-mode autograd, matched Vanilla Transformer baseline, Metal GPU trainer, and `refract-train` CLI
- `src/conversion/` — Dense `LlamaForCausalLM` / `SmolLM3ForCausalLM` -> PHOTON initialization (`smol135m`, `smol360m`, `smol1.7b`, `smol3b`), BF16-NAX Metal distillation (Stage-0 hidden alignment, full/top-K KL, JEPA/EMA, Lightning Indexer, ChatML/tool mix), and `refract-convert` CLI
- `src/serve/` — Pure-Zig OpenAI HTTP/1.1 + SSE serving engine (`server.zig`), ChatML/tool formatter (`template.zig`), streaming UTF-8/stop/`<tool_call>` parser (`tool_parser.zig`), constrained JSON/tool-call logit mask (`json_mask.zig`), bounded LRU coarse prefix cache (`prefix_cache.zig`), and interactive `refract chat` REPL (`chat.zig`)
- `src/cli.zig`, `src/main.zig` — Standalone `refract` CLI
- `kernels/` — Independently authored Metal 4 (`metal4.0` / `metal4.1`) compute kernels (`probe.metal`, `photon_ops.metal`, `photon_int8.metal`, `photon_train.metal`, `vision_ops.metal`)
- `tests/` — 40 verification suites (`231` tests) covering the unified Refract architecture, Vision `V0`–`V5`, Split-K FlashDecoding, `64K` long-context scaling, Tier 2 NIAH/answer-weight parity, single-stream fusions, batched `M = c` NAX parity & session isolation, HTTP/SSE/tool-calling/prefix-cache E2E, pure-Zig Jinja2 templating, full JSON Schema masking & `<think>` reasoning separation, multi-family (`SmolLM3-3B`, `Qwen2.5`, `Qwen3`, `Qwen3.5`/`Qwen3.8-27B` Gated DeltaNet), chunked prefill-decode interleaving, M5 Turbo-NAX (`64×128` + W8A8 Hadamard), Streaming WSP + Offline-Teacher LoRA conversion, `1,140 tok/s` `32K` W8A8 prefill, and 8-bit `Q38P v1` + lossless speculative drafting (Native MTP-1, External `Qwen3.5-0.8B`, Adaptive SuffixDecoding, and `DFlash-2` block-diffusion cascade)
- `benchmarks/` — Pure-Zig serialized benchmark driver (`bench.zig`), flat Vanilla comparison baseline (`vanilla_metal.zig`), raw JSON results, and analysis
- `docs/` — [PHOTON_SPEC.md](docs/PHOTON_SPEC.md), [TENSOR_ABI.md](docs/TENSOR_ABI.md), [CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md), [PROVENANCE.md](docs/PROVENANCE.md), [STATUS.md](docs/STATUS.md), [VISION_PLAN.md](docs/VISION_PLAN.md), and ADRs (`docs/adr/`)
- `research/` — [HILLCLIMB.md](research/HILLCLIMB.md), [sources.lock.md](research/sources.lock.md), [EXPOSURE_LOG.md](research/EXPOSURE_LOG.md), [PAPER_DISCREPANCIES.md](research/PAPER_DISCREPANCIES.md), [TRAINING.md](research/TRAINING.md), [CONVERSION.md](research/CONVERSION.md), [VERIFICATION.md](research/VERIFICATION.md), [VISION_RESULTS.md](research/VISION_RESULTS.md)

## License

Refract is licensed under the **Apache License, Version 2.0** (`Copyright 2026 Sebastian Christiansen`). See [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [docs/PROVENANCE.md](docs/PROVENANCE.md) for license terms, acknowledgements, attribution, and clean-room provenance details.
