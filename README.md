# Refract

Hardware-native **Zig + Metal 4** implementation of the published **ACL 2026 PHOTON** hierarchical autoregressive language-model architecture — plus the proven **Refract-v2** extensions (`Vision V0–V5`, `W=128` Split-Region SWA, JEPA/EMA + `INT8 KV^(2)`, Lightning-Indexer Sparse Recall with built-in `H=16` Causal Warm-Up Halo, and Apple M5 NAX `i8-nax16` / `bf16-nax`) — for **Apple Silicon** (`macOS 26.0+ arm64`).

> **Release Classification: Research Prototype (`v0.1.0-prototype`)**
>
> Refract delivers a clean, standalone Apple Silicon engine (`macOS 26.0+ arm64`) built directly on top of the frozen canonical ACL 2026 PHOTON base (`W=0, kv_quant=f32, sparse_k=0, idx=0`):
> - **Frozen Canonical PHOTON Core (`G0`–`G7`):** Arbitrary-depth `L >= 1` hierarchy, CPU FP32 reference oracle, `HierGen` / `HierGen-Meta` / `RecGen` with physical lower-encoder GPU weight & KV cache release (`0` lower-encoder decode dispatches), custom MSL 4.0/4.1 kernels with `<= 1e-4` CPU/GPU parity, multi-session concurrent Metal scheduler, pure-Zig training, and standalone `refract` CLI.
> - **Proven Refract-v2 Winners Only:** Every opt-in extension in the active runtime is a verified empirical win (`Vision V0–V5` SigLIP + tiled Flash-SDPA + dual GPU release, `W=128` Split-Region SWA, JEPA/EMA Smooth-L1 `L_rec` + scheduled `RecGen` + `INT8 KV^(2)`, trainable Lightning-Indexer sparse fine-block recall + built-in `H=16` causal warm-up halo, and M5 NAX `i8-nax16` / `bf16-nax`). Non-winning experimental rungs (looped `enc[L]`, parallel MTP heads, unguided sparse recall, and Coarse-MoE) have been pruned cleanly with retired `RFRT` v2 flag bits (`1<<3`, `1<<4`, unguided `1<<5`, `1<<7`) returning `error.RetiredFeatureFlag`.
> - **Honest limitations:** No official Fujitsu affiliation, patent clearance, or compatibility with Fujitsu's unpublished conversion process or weights is claimed. No pretrained weights are bundled in git; BF16-NAX distillation (`SmolPHOTON-135M`/`360M`/`1.7B`, including `T=2,048` `*-longctx` continuations) and Apache-2.0 `SmolVLM-256M`/`500M` `RFRT` v2 imports run locally into gitignored `zig-out/models/`. At `6.95M`–`84.60M` tokens on a single M5 Max, `T=2,048` copy-weighted `SmolPHOTON-{135M,360M}-longctx` models break `full_exact = 0%` (reaching **`45%–65%` `2K` NIAH**, **`25%–40%` `4K` NIAH**, and **`75%` `2K` 2-Fact Multi-Needle** verbatim recall at `100%` Lightning-Indexer routing hit) while narrowing WikiText-2 PPL (`34.387` `val_ppl_512`), though they still trail 2T–11T-token Vanilla `SmolLM2` on general WikiText-2 PPL (`5.9–10.8` vs `30.9–32.2`) and drop on `8K` (`4×` extrapolation) early depths. `SmolVLM-PHOTON-256M`/`500M` v2 are zero-shot multimodal grafts without VQA/captioning fine-tuning yet.

## Requirements

- **Hardware / OS:** macOS `26.0+` on Apple Silicon (`aarch64-macos.26.0`, Mach-O `minos 26.0`; verified live on Apple M5 Max, 128 GiB UMA, macOS `27.2.1`)
- **Compiler:** Zig `0.17.1`
- **Metal Toolchain:** Xcode `27.2` Metal Toolchain (`-std=metal4.0` / AIR 2.8 default for `macOS 26.0+`; `-std=metal4.1` / AIR 2.9 automatic on `-Dtarget=aarch64-macos.27.0` or explicit `-Dmetal-std=metal4.1`)
- **Runtime Dependencies:** Native Apple frameworks only (`Metal`, `Foundation`, `ImageIO`, `CoreGraphics`, `CoreFoundation`, `libobjc`, `libSystem`) — zero Python, JavaScript, MLX, PyTorch, or llama.cpp dependencies

## Verified Apple M5 Max Scaling Matrix (`135M -> 360M -> 1.7B` & `SmolVLM-256M/500M` v2)

All quality metrics are exact FP32 on identical held-out WikiText-2 (`2,016` targets at `T=64`; `21,973` targets at `T=512 > 4×W`) and `64`-trial distant verbatim Needle (`dist 303..406 >> W=128`) splits; all CLI speeds are serialized live on **Apple M5 Max** (`--quant i8-nax16 --kv-quant i8 --mode recgen --release-lower-encoders`, `0` lower-encoder decode dispatches, `8,192` max context):

| Model (`zig-out/models/`, `is_synthetic_fixture=false`) | Total Params (`RecGen` Res.) | Distill Tokens | `val_ppl_64` (Teacher) | `val_ppl_512` `K=4` / `K=0` (Teacher) | `64`-Trial Needle `K=4` (`hit` / `ppl` / `tok_ex`) | `192`-tok `RecGen` Drift (`5`-tok / `160`-tok) | CLI Parity (`K=0` / `K=4`) | Live M5 Max `i8-nax16` Decode (`short` / `2K+` `K=0` / `2K+` `K=4`) | Post-Release Live GPU `driver` |
|---|---:|---:|---:|---:|---|---|---|---|---:|
| **`SmolPHOTON-135M`** (Rung 8 dense, `28L` U-Net) | `165.6M` (`133.8M`) | `59.22M` | `62.971` (`34.1`) | `38.052` / `38.348` (`14.7`) | `98.4%` / `23.59` / `32.52%` | **`100.0%`** / **`100.0%`** | `5.3e-5` / `8.0e-5` | **`1,156`** / `907` / `816` tok/s | `224–227 MB` |
| **`SmolPHOTON-360M` v2** (Rung 7, `32L` zero-drop) | `428.4M` (`338.0M`) | `12.26M` | `66.411` (`26.4`) | `39.776` / `40.278` (`11.7`) | **`100.0%`** / `34.27` / `25.23%` | **`100.0%`** / **`100.0%`** | `5.3e-5` / `6.0e-5` | **`830`** / `711` / `594` tok/s | `488–494 MB` |
| **`SmolPHOTON-135M-longctx`** (`T=2,048` cont., `28L`) | `165.6M` (`133.8M`) | `84.60M` | **`59.171`** (`34.1`) | **`35.379`** / `35.685` (`14.7`) | `50.0%` / `33.74` / `46.81%` (**`32.8%` full**; **`45%` `2K` / `75%` Multi**) | **`100.0%`** / **`100.0%`** | `—` / `3.2e-5` | `—` / `—` / **`784`** tok/s (`19.6K` prefill) | `230 MB` |
| **`SmolPHOTON-360M-longctx`** (`T=2,048` cont., `32L`) | `428.4M` (`338.0M`) | `23.52M` | **`59.807`** (`26.4`) | **`34.387`** / `35.022` (`11.7`) | **`96.9%`** / **`6.40`** / **`62.31%`** (**`20.3%` full**; **`65%` `2K` / `40%` `4K` / `75%` Multi**) | **`100.0%`** / **`100.0%`** | `—` / `4.6e-5` | `—` / `652` (`4K`) / **`630`** (`2K`) / **`546`** (`4K`) tok/s (`17.8K` prefill) | `498 MB` |
| **`SmolPHOTON-1.7B` v2** (Rung 10, `24L` zero-drop) | **`1,871.3M`** (`1,443.5M`) | **`6.95M`** | `60.976` (`19.5`) | `37.466` / `43.836` (`8.4`) | **`100.0%`** / `9.50` (`12.7×`↓) / `45.59%` | **`100.0%`** (`KL=0.0000`) / **`100.0%`** (`KL=0.0000`) | **`5.4e-5`** / **`5.5e-5`** | **`493`** / **`448`** / **`377`** tok/s (`2,395` prefill) | **`1,778–1,805 MB`** (`-558 MB` rel.) |
| **`SmolVLM-PHOTON-256M` v2** (SigLIP-512 + `135M` v2) | `259.3M` (`133.8M`) | Zero-shot graft | — | — | — | — | `<=1e-4` | `23.3 ms` SigLIP, **`976`** (`K=0`) / **`808`** (`K=4`) tok/s | `224–227 MB` (`-158 MB` dual) |
| **`SmolVLM-PHOTON-500M` v2** (SigLIP-512 + `360M` v2) | `526.9M` (`338.0M`) | Zero-shot graft | — | — | — | — | `<=1e-4` | `23.3 ms` SigLIP, **`701`** (`K=0`) / **`593`** (`K=4`) tok/s | `489–494 MB` (`-241 MB` dual) |

- **Apples-to-Apples vs Vanilla `SmolLM2` on Apple M5 Max ([benchmarks/VS_VANILLA.md](benchmarks/VS_VANILLA.md) & [benchmarks/LONG_CONTEXT.md](benchmarks/LONG_CONTEXT.md)):** Using a benchmark-only flat `LlamaForCausalLM` Metal runner (`benchmarks/vanilla_metal.zig`, sharing identical `i8-nax16`, `kv-i8`, **Two-Pass Split-K FlashDecoding**, and **`simdgroup_float8x8` FlashAttention-2 prefill** kernels; verified `2.67e-5–4.58e-5 <= 1e-4` Split-K-active FP32 CPU-vs-Metal parity, `16/16` tokens, `0` leaks across `135M`/`360M`/`1.7B`), Split-K lifts Vanilla `8K` decode **`5.39×–16.40×`** (`16.5/16.2/19.4 -> 270.6/159.4/104.6 tok/s`). Against that fair Split-K baseline, `SmolPHOTON` v2 still delivers **`2.91×–4.24×`** faster `8K` decode and **`12.82×–19.13×`** faster `64K` (`65,472`) decode (staying flat at `921 / 689 / 440 tok/s` `K=0` and `783 / 571 / 380 tok/s` `K=4` vs Vanilla `61.1 / 38.6 / 23.0 tok/s`), **`55×–60×`** faster `64K` prefill (`7.08 s` vs `412.1 s` at `1.7B`), **`50×–61×`** smaller `64K` KV (`114.8 MiB` vs `6.38 GiB` at `1.7B`, `4.79×` lower live GPU `driver` memory), and at `c=8` concurrent `8,192`-ctx `1.7B` sessions **`4.76×`** (`K=0`, `665.5` vs `139.7 tok/s`) / **`3.98×`** (`K=4`, `556.5 tok/s`) aggregate throughput in **`1.84–2.04 GiB`** vs **`8.35 GiB`** GPU memory (`>8K` exceeds `SmolLM2`'s native `8K` RoPE window and measures strictly hardware scaling; 2T–11T-token Vanilla `SmolLM2` still leads on WikiText-2 PPL `19.5`/`8.4` vs `61.0`/`37.5` and 64-trial Needle copy `88.2%`/`39.1%` vs `45.6%`/`0.0%`).
- **Tier 2 Real `1K–8K` NIAH, Multi-Needle & Long-Doc PPL ([benchmarks/LONG_CONTEXT.md#part-ii-tier-2--real-1k8k-long-context-quality-niah-heatmaps-multi-needle--t--2048-continuation](benchmarks/LONG_CONTEXT.md)):** On deterministic held-out WikiText-2 `1K/2K/4K/8K × 5-depth` NIAH (`80` trials/model, strictly disjoint eval tags `dist >= 160 >> W=128`) and `2K/4K` 2-Fact Multi-Needle (`16` trials/length), `T=2,048` answer-weighted continuation (`--needle-answer-weight 25.0`, `--kl-mode full`) lifts `SmolPHOTON-135M-longctx` and `SmolPHOTON-360M-longctx` (`K=4`, `0` lower disp.) from `0.0%` to **`45.0%` / `65.0%` `2K` NIAH `full_exact`** (vs Vanilla `135M/360M/1.7B` `10% / 25% / 20%`), **`25.0%` / `40.0%` `4K` NIAH** (vs Vanilla `5% / 30% / 25%`), **`5.0%` / `15.0%` `8K` NIAH** (vs Vanilla `5% / 20% / 20%`), and **`75.0%` / `75.0%` `2K` 2-Fact Multi-Needle `both_full`** (`100%` simultaneous `both_hit`, vs Vanilla `0% / 0% / 18.8%`; `K=0` ablation `0.0%` across every cell), while improving `1K–4K` Long-Doc PPL (`32.95 -> 32.23` on `135M-longctx`; `31.54 -> 30.94 -> 31.05` on `360M-longctx`) and demonstrating live verbatim `4,087`-token `i8-nax16` recall (`17,753 tok/s` prefill, `546 tok/s` decode, `497.5 MB` live GPU).
- **Verification Matrix (`zig build test --summary all`):** `155/155` tests pass across 27 suites (`live_buffer_count == 0`) covering canonical ACL 2026 PHOTON (`G0`–`G7`), Vision `V0`–`V5`, Split-K FlashDecoding, `64K` long-context scaling, and Tier 2 answer-weighted `T=2,048` distillation & NIAH causality (`longctx_test.zig`), and all proven Refract-v2 extensions (`W=128` SWA, JEPA/EMA + `INT8 KV^(2)`, Lightning-Indexer Sparse Recall + built-in `H=16` halo, `1.7B` `32:32` MHA 6L/stack geometry, and retired-flag rejection).
- **Synthetic FP32 Concurrency & Scaling Benchmarks ([benchmarks/BENCHMARKS.md](benchmarks/BENCHMARKS.md)):** On the explicit `16.5M` synthetic fixture (`is_synthetic_fixture=true`), multi-queue concurrent Metal scheduling (`c=8`) scales `RecGen` `1,793 -> 4,472 tok/s` (`2.49×`, `0.0` bit-identical parity), and `32,768`-token `RecGen` holds `5.0×` lower encoder KV than `HierGen` with `0 B` lower-encoder KV.

## Build, Test & Standalone CLI

```sh
# Build standalone release binary (macOS 26.0+ arm64, embedded MSL 4.0 / AIR 2.8 metallibs)
zig build -Doptimize=ReleaseFast

# Optional: build shaders with MSL 4.1 (AIR 2.9, macOS 27.0+) or explicit MSL 4.0
zig build -Dmetal-std=metal4.0
zig build -Dmetal-std=metal4.1

# Run full 155-test live Apple Silicon verification matrix
zig build test --summary all

# Hardware & Metal 4 capability probe + GPU self-test
./zig-out/bin/refract probe
./zig-out/bin/refract --version
```

### Standalone `refract` CLI Examples

```sh
# Inspect & SHA-256 validate any RFRT v1/v2 checkpoint (>2 GiB safe)
./zig-out/bin/refract inspect --model zig-out/models/smolphoton-1.7b-v2.rfrt

# Verify CPU FP32 reference vs Metal GPU parity (RecGen + lower-encoder release + Lightning Indexer)
./zig-out/bin/refract parity \
  --model zig-out/models/smolphoton-1.7b-v2.rfrt \
  --tokenizer zig-out/hf-cache/SmolLM2-1.7B/tokenizer.json \
  --prompt "The history of science is" \
  --mode recgen --max-tokens 16 --release-lower-encoders --sparse-recall-k 0

# Run M5 NAX INT8 generation with INT8 global KV, Lightning Indexer recall (built-in H=16 halo), and lower-encoder release
./zig-out/bin/refract generate \
  --model zig-out/models/smolphoton-1.7b-v2.rfrt \
  --tokenizer zig-out/hf-cache/SmolLM2-1.7B/tokenizer.json \
  --prompt "The history of science is" \
  --mode recgen --backend metal --quant i8-nax16 --kv-quant i8 \
  --sparse-recall-k 4 --max-tokens 64 --release-lower-encoders --stats

# Run multimodal Metal generation with dual post-prefill GPU release (vision tower + lower encoders)
./zig-out/bin/refract generate \
  --model zig-out/models/smolvlm-photon-500m-v2.rfrt \
  --image zig-out/models/test_pattern_red_stripes.png \
  --tokenizer zig-out/hf-cache/SmolVLM-500M/tokenizer.json \
  --prompt "Describe this image:" \
  --mode recgen --backend metal --quant i8-nax16 --kv-quant i8 \
  --sparse-recall-k 4 --max-tokens 32 --release-lower-encoders --stats

# Pure-Zig training (tiny learned RFRT v1), BF16-NAX dense->PHOTON conversion, VLM import, and benchmarks
zig build train -Doptimize=ReleaseFast -- --out zig-out/train-out
zig build convert -Doptimize=ReleaseFast -- --help
zig build convert-vlm -Doptimize=ReleaseFast -- --preset 500m-v2
zig build bench -Doptimize=ReleaseFast -- --json benchmarks/results/m5_max_g6.json
zig build bench -Doptimize=ReleaseFast -- --vs-vanilla --json benchmarks/results/m5_max_vs_vanilla.json
zig build bench -Doptimize=ReleaseFast -- --longctx --json benchmarks/results/m5_max_longctx_splitk.json
zig build bench -Doptimize=ReleaseFast -- --longctx-eval --json benchmarks/results/m5_max_longctx_niah.json
```

## Repository Layout

- `src/core/` — Core Tensor ABI (`dtype`, `shape`, `tensor`, `quant`, `errors`)
- `src/metal/` — Minimal Objective-C/C Metal ABI bridge (`bridge.h`, `bridge.m` with chunked >4 GiB blits), device/buffer/pipeline/profiler wrappers, `PhotonKernelLib`, `Int8KernelLib`, `TrainKernelLib`, `VisionKernelLib`, `MetalPhotonWeights`, and `MetalSession`
- `src/photon/` — Normative FP32 PHOTON config, exact parameter accounting, `f64`-accumulated ops, weights, arbitrary-`T`/`L` forward pass, and token/consistency loss
- `src/model/` — Versioned `RFRT` v1/v2 checkpoint schema (chunked >2 GiB I/O), strict validator, zero-copy reader/writer, `SafetensorsFile`, and `ByteTokenizer`/`BpeTokenizer`
- `src/generation/` — CPU reference `HierGen`, `HierGen-Meta`, `RecGen`, deterministic sampler, drift diagnostics, and `RFRT` weight bridge
- `src/vision/` — SigLIP ViT CPU oracle, Apple `ImageIO`/`CoreGraphics` bridge, multimodal hybrid prefill, and Apache-2.0 `SmolVLM` importer
- `src/scheduler/` — `MemoryBudget`, `MultimodalBudget`, and `ConcurrentScheduler`
- `src/training/` — Pure-Zig FP32 reverse-mode autograd, matched Vanilla Transformer baseline, Metal GPU trainer, and `refract-train` CLI
- `src/conversion/` — Dense `LlamaForCausalLM` -> PHOTON initialization (`smol135m`, `smol360m`, `smol1.7b`), BF16-NAX Metal distillation (Stage-0 hidden alignment, full/top-K KL, JEPA/EMA, Lightning Indexer), and `refract-convert` CLI
- `src/cli.zig`, `src/main.zig` — Standalone `refract` CLI
- `kernels/` — Independently authored Metal 4 (`metal4.0` / `metal4.1`) compute kernels (`probe.metal`, `photon_ops.metal`, `photon_int8.metal`, `photon_train.metal`, `vision_ops.metal`)
- `tests/` — 27 verification suites (`155` tests) covering canonical ACL 2026 PHOTON (`G0`–`G7`), Vision `V0`–`V5`, Split-K, `64K` long-context scaling & Tier 2 NIAH/answer-weight parity, and proven Refract-v2 extensions
- `benchmarks/` — Pure-Zig serialized benchmark driver (`bench.zig`), raw JSON results, and analysis
- `docs/` — [PHOTON_SPEC.md](docs/PHOTON_SPEC.md), [TENSOR_ABI.md](docs/TENSOR_ABI.md), [CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md), [PROVENANCE.md](docs/PROVENANCE.md), [STATUS.md](docs/STATUS.md), and ADRs (`docs/adr/`)
- `research/` — [HILLCLIMB.md](research/HILLCLIMB.md), [sources.lock.md](research/sources.lock.md), [EXPOSURE_LOG.md](research/EXPOSURE_LOG.md), [PAPER_DISCREPANCIES.md](research/PAPER_DISCREPANCIES.md), [TRAINING.md](research/TRAINING.md), [VISION_RESULTS.md](research/VISION_RESULTS.md)
