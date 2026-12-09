# Refract

Hardware-native **Zig + Metal** implementation of the published **PHOTON** hierarchical autoregressive language-model architecture for **Apple Silicon** (`macOS arm64`).

> **Release Classification: Research Prototype (`v0.1.0-prototype`)**
>
> Refract delivers a verified, standalone Apple Silicon engine (`macOS 26.0+ arm64`) implementing the published ACL 2026 PHOTON hierarchy (`L >= 1`, uniform/nonuniform chunks), CPU FP32 reference oracle, `HierGen` and `RecGen` (with observable physical lower-encoder GPU weight and KV cache release), custom Metal 4 compute kernels with CPU/GPU parity (`<= 1e-4`), a multi-session concurrent Metal scheduler, pure-Zig training + matched Vanilla Transformer baseline on tiny learned checkpoints, and the standalone `refract` CLI.
>
> **Honest limitations:** No official Fujitsu affiliation, patent clearance, or compatibility with Fujitsu's unpublished conversion process or weights is claimed. No pretrained weights are bundled in git; BF16-NAX distillation (`SmolPHOTON-135M`/`360M`) and Apache-2.0 `SmolVLM-256M`/`500M` `RFRT` v2 imports run locally into gitignored `zig-out/models/`. The current `SmolVLM-PHOTON-256M`/`500M` checkpoints are zero-shot multimodal grafts (pretrained SigLIP-Base-512 + `4×4` projector onto text-distilled PHOTON backbones) without VQA/captioning fine-tuning yet.

## Requirements

- **Hardware / OS:** macOS `26.0+` on Apple Silicon (`aarch64-macos.26.0`, Mach-O `minos 26.0`; verified live on Apple M5 Max, macOS `27.2.1`)
- **Compiler:** Zig `0.17.1`
- **Metal Toolchain:** Xcode `27.2` with installed Metal Toolchain (`xcodebuild -showComponent MetalToolchain`). Defaults to MSL `4.0` (`-std=metal4.0`, AIR 2.8, `-mmacosx-version-min=26.0`) on `macOS 26.x` targets for genuine `macOS 26.0+` compatibility; MSL `4.1` (`-std=metal4.1`, AIR 2.9, requires `macOS 27.0+`) is the automatic default when targeting `macOS 27.0+` (`-Dtarget=aarch64-macos.27.0`) and is also selectable via `-Dmetal-std=metal4.1`
- **Runtime Dependencies:** Native macOS frameworks only (`Metal.framework`, `Foundation.framework`, `ImageIO.framework`, `CoreGraphics.framework`, `CoreFoundation.framework`, `libobjc`, `libSystem`) — zero external inference runtimes, image libraries, or scripting dependencies

## Build, Test & Standalone CLI

```sh
# Build release standalone binary (targets macOS 26.0+ arm64 with embedded MSL 4.0 / AIR 2.8 metallibs)
zig build -Doptimize=ReleaseFast

# Optional: build shaders with MSL 4.1 (AIR 2.9, requires macOS 27.0+ Metal runtime)
zig build -Dmetal-std=metal4.1

# Optional: explicit MSL 4.0 or macOS 27.0+ deployment target override
zig build -Dmetal-std=metal4.0
zig build -Dtarget=aarch64-macos.27.0

# Run the complete 147-test verification matrix on Apple Silicon
zig build test --summary all

# Hardware & Metal 4 / MSL 4.1 capability probe + GPU self-test
zig build probe
./zig-out/bin/refract probe
./zig-out/bin/refract --version
```

### Standalone `refract` CLI Subcommands

```sh
# Train tiny learned RFRT v1 checkpoints (pure Zig, outputs into zig-out/train-out/)
zig build train -Doptimize=ReleaseFast -- --out zig-out/train-out

# Strictly validate & inspect an RFRT v1 checkpoint (SHA-256, hierarchy, residency groups)
./zig-out/bin/refract inspect --model zig-out/train-out/photon_l2_alpha025.rfrt

# Run hardware-native Apple Silicon Metal generation (HierGen or RecGen with lower-encoder release)
./zig-out/bin/refract generate \
  --model zig-out/train-out/photon_l2_alpha025.rfrt \
  --prompt "The coastal observatory records " \
  --mode recgen --backend metal --max-tokens 64 \
  --release-lower-encoders --stats

# Verify CPU reference vs Apple Silicon Metal parity on any RFRT v1 checkpoint
./zig-out/bin/refract parity \
  --model zig-out/train-out/photon_l2_alpha025.rfrt \
  --prompt "The coastal observatory records " \
  --mode recgen --max-tokens 32 --release-lower-encoders

# Import Apache-2.0 SmolVLM-256M & SmolVLM-500M SigLIP + 4x4 projector into RFRT v2 (outputs into zig-out/models/)
zig build convert-vlm -Doptimize=ReleaseFast -- --preset both

# Run multimodal Metal generation with dual post-prefill GPU release (vision + lower encoders)
./zig-out/bin/refract generate \
  --model zig-out/models/smolvlm-photon-500m.rfrt \
  --image zig-out/models/test_pattern_red_stripes.png \
  --tokenizer zig-out/hf-cache/SmolVLM-500M/tokenizer.json \
  --prompt "Describe this image:" \
  --mode recgen --backend metal --quant i8-nax16 --max-tokens 32 \
  --release-lower-encoders --stats

# Run reproducible serialized Apple Silicon Metal benchmarks (synthetic FP32 fixture)
zig build bench -Doptimize=ReleaseFast -- --json benchmarks/results/m5_max_g6.json
```

## Verified Apple M5 Max Highlights

All measurements were captured directly on **Apple M5 Max** (18-core CPU, 40-core `MTLGPUFamilyApple10` GPU, 128 GiB unified memory, macOS `27.2.1`, Zig `0.17.1`, MSL `4.1`):

- **Verification Matrix (`zig build test --summary all`):** `147/147` tests pass across 25 suites — core Tensor ABI, Metal probe, FP32 PHOTON CPU oracle, `RFRT` v1/v2 schema & anti-spoofing (including explicit rejection of retired experimental flag bits), `HierGen`/`RecGen`, custom MSL 4.0/4.1 compute + INT8/BF16 NAX + Flash-SDPA vision + Coarse-MoE kernels, CPU-vs-Metal parity, pure-Zig training/conversion/distillation, concurrent multi-session & `MultimodalBudget` scheduling, Apple `ImageIO` bridge, multimodal hybrid prefill & dual post-prefill release, opt-in Refract-v2 extensions (`W=128` SWA, JEPA/EMA + INT8 global KV, Lightning-Indexer sparse fine-block recall, asymmetric Coarse MoE in `enc[L]`), and standalone CLI E2E.
- **Vision-Language (`V0`–`V5`, [research/VISION_RESULTS.md](research/VISION_RESULTS.md)):** Clean-room SigLIP ViT + native Apple `ImageIO`/`CoreGraphics` + `RFRT` v2 + Path C Level-1 hybrid prefill (`64×` patch-to-`KV^(2)` compression):
  - Tiled `simdgroup_float8x8` Flash-SDPA (`kernels/vision_ops.metal`) reduces `512×512` SigLIP-Base-512 `i8-nax16` tile latency from `134.08 ms` -> **`14.91 ms`** (**`8.99×`** speedup; `12× SDPA = 8.07 ms`; `<= 1e-4` FP32 parity).
  - Pure-Zig Apache-2.0 `SmolVLM-256M`/`500M` zero-shot grafts (`259.2M` / `526.7M` params, `V=49,152 -> 49,280`) run live on Apple M5 Max in `i8-nax16` at **`30.9 ms` / `38.0 ms` TTFT** and **`493–830` / `426–571` tok/s**, physically freeing both `vision_tower_group` and `lower_encoder_group` post-prefill (`-165.7 MiB` -> `216.0 MiB` resident on `256M`; `-258.8 MiB` -> `470.3 MiB` resident on `500M`, `0` vision & `0` lower-encoder decode dispatches).
- **Tiny Learned Model & Consistency Study ([research/TRAINING.md](research/TRAINING.md)):** Pure-Zig FP32 training (900 steps, ~138K matched parameters, byte-level original prose corpus, strictly token-only PPL = `exp(token_nll)`):
  - `photon_L1_C2` (`137,688` params): val PPL `5.136` vs matched `vanilla_transformer` (`138,192` params) val PPL `6.025`.
  - `photon_L2_C2x2` (`138,024` params): `alpha=0.00` val PPL `5.728` (`RecGen` cosine distance `1.0110`); `alpha=0.25` (`stop_grad_target=true`) val PPL `6.059` (`RecGen` cosine distance `0.1482`, **6.8x lower**).
  - Mandate §10 overfit check: `NLL 5.5270 -> 0.00254` (PPL `1.0025`), `36/36` exact byte reproduction.
- **Synthetic FP32 Runtime & Concurrency Benchmarks ([benchmarks/BENCHMARKS.md](benchmarks/BENCHMARKS.md)):** Explicitly synthetic 16.5M-parameter `L=2, C=[4,4], R=[2,2]` FP32 fixture (`is_synthetic_fixture = true`, not comparable to H200 BF16 600M paper workloads):
  - Multi-queue concurrent Metal scheduling (`c = 8`, prompt `128`, out `128`): `HierGen` `1,356.9 -> 3,861.2 tok/s` aggregate (`466.5 tok/s` per request, **2.85x**); `RecGen` `1,793.0 -> 4,471.6 tok/s` aggregate (`539.2 tok/s` per request, **2.49x** vs serial `RecGen`), with `0.0` bit-identical scheduler parity.
  - Long-context memory scaling (`128 -> 32,768` tokens): local `dec_kv` stays constant at `98,304 B`; at `32,768`, `RecGen` holds `16.06 MiB` logical encoder KV vs `HierGen` `80.31 MiB` (**5.0x** lower) with `0 B` lower-encoder KV.
  - Observable lower-encoder GPU release (`ctx = 8,192`): tracked Metal allocated drops `-31,805,440 B` (`-30.33 MiB`) and live `[MTLDevice currentAllocatedSize]` drops `-31,801,344 B` (`-30.33 MiB`) with `0` post-prefill lower-encoder GPU dispatches.

## Repository Layout

- `src/core/` — Core Tensor ABI (`dtype`, `shape`, `tensor`, `errors`)
- `src/metal/` — Minimal Objective-C/C Metal ABI bridge (`bridge.h`, `bridge.m`), device/buffer/pipeline/profiler wrappers, `PhotonKernelLib`, `MetalPhotonWeights`, and `MetalSession`
- `src/photon/` — Normative FP32 PHOTON config, exact parameter accounting, ops, weights, arbitrary-`T`/`L` forward pass, and token/consistency loss
- `src/model/` — Versioned `RFRT` v1 checkpoint schema, strict validator, zero-copy reader/writer, and `ByteTokenizer`/`TableTokenizer`
- `src/generation/` — CPU reference `HierGen`, `HierGen-Meta`, `RecGen`, deterministic sampler, drift diagnostics, and `RFRT` weight bridge
- `src/scheduler/` — `MemoryBudget` and `ConcurrentScheduler` (admission control, backpressure, cancellation, multi-queue execution)
- `src/training/` — Pure-Zig FP32 reverse-mode autograd, matched Vanilla Transformer baseline, AdamW trainer, and `refract-train` CLI
- `src/cli.zig`, `src/main.zig` — Standalone `refract` CLI
- `kernels/` — Independently authored Metal 4 (`metal4.0` / `metal4.1`) compute kernels (`probe.metal`, `photon_ops.metal`, `photon_int8.metal`, `photon_train.metal`, `vision_ops.metal`, `photon_moe.metal`)
- `tests/` — 25 verification suites (`147` tests) covering canonical ACL 2026 PHOTON (`G0`–`G7`), Vision `V0`–`V5`, and winning Refract-v2 opt-in extensions (`SWA`, `JEPA/INT8-KV`, `Lightning Indexer`, `Coarse MoE`)
- `benchmarks/` — Pure-Zig serialized benchmark driver (`bench.zig`), raw JSON results, and analysis
- `docs/` — [PHOTON_SPEC.md](docs/PHOTON_SPEC.md), [TENSOR_ABI.md](docs/TENSOR_ABI.md), [CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md), [PROVENANCE.md](docs/PROVENANCE.md), [PLAN.md](docs/PLAN.md), [STATUS.md](docs/STATUS.md)
- `research/` — [sources.lock.md](research/sources.lock.md), [EXPOSURE_LOG.md](research/EXPOSURE_LOG.md), [PAPER_DISCREPANCIES.md](research/PAPER_DISCREPANCIES.md), [TRAINING.md](research/TRAINING.md), [CONVERSION_DESIGN.md](research/CONVERSION_DESIGN.md)
