# Refract

Hardware-native **Zig + Metal** implementation of the published **PHOTON** hierarchical autoregressive language-model architecture for **Apple Silicon** (`macOS arm64`).

> **Release Classification: Research Prototype (`v0.1.0-prototype`)**
>
> Refract delivers a verified, standalone Apple Silicon engine (`macOS 26.0+ arm64`) implementing the published ACL 2026 PHOTON hierarchy (`L >= 1`, uniform/nonuniform chunks), CPU FP32 reference oracle, `HierGen` and `RecGen` (with observable physical lower-encoder GPU weight and KV cache release), custom Metal 4 compute kernels with CPU/GPU parity (`<= 1e-4`), a multi-session concurrent Metal scheduler, pure-Zig training + matched Vanilla Transformer baseline on tiny learned checkpoints, and the standalone `refract` CLI.
>
> **Honest limitations:** No official Fujitsu affiliation, patent clearance, or compatibility with Fujitsu's unpublished conversion process or weights is claimed. No Pile-scale pretrained 600M–1.2B weights are bundled (only tiny pure-Zig learned checkpoints trained on an original ~10 KB corpus and explicitly tagged synthetic fixtures). Metal inference currently runs FP32 baseline kernels; quantized kernels (FP16/BF16/INT4) and Transformer-to-PHOTON conversion experiments (`C2`–`C3`) remain future work.

## Requirements

- **Hardware / OS:** macOS `26.0+` on Apple Silicon (`aarch64-macos.26.0`, Mach-O `minos 26.0`; verified live on Apple M5 Max, macOS `27.2.1`)
- **Compiler:** Zig `0.17.1`
- **Metal Toolchain:** Xcode `27.2` with installed Metal Toolchain (`xcodebuild -showComponent MetalToolchain`). Defaults to MSL `4.0` (`-std=metal4.0`, AIR 2.8, `-mmacosx-version-min=26.0`) on `macOS 26.x` targets for genuine `macOS 26.0+` compatibility; MSL `4.1` (`-std=metal4.1`, AIR 2.9, requires `macOS 27.0+`) is the automatic default when targeting `macOS 27.0+` (`-Dtarget=aarch64-macos.27.0`) and is also selectable via `-Dmetal-std=metal4.1`
- **Runtime Dependencies:** Native macOS frameworks only (`Metal.framework`, `Foundation.framework`, `libobjc`, `libSystem`) — zero external inference runtimes or scripting dependencies

## Build, Test & Standalone CLI

```sh
# Build release standalone binary (targets macOS 26.0+ arm64 with embedded MSL 4.0 / AIR 2.8 metallibs)
zig build -Doptimize=ReleaseFast

# Optional: build shaders with MSL 4.1 (AIR 2.9, requires macOS 27.0+ Metal runtime)
zig build -Dmetal-std=metal4.1

# Optional: explicit MSL 4.0 or macOS 27.0+ deployment target override
zig build -Dmetal-std=metal4.0
zig build -Dtarget=aarch64-macos.27.0

# Run the complete 73-test verification matrix on Apple Silicon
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

# Run reproducible serialized Apple Silicon Metal benchmarks (synthetic FP32 fixture)
zig build bench -Doptimize=ReleaseFast -- --json benchmarks/results/m5_max_g6.json
```

## Verified Apple M5 Max Highlights

All measurements were captured directly on **Apple M5 Max** (18-core CPU, 40-core `MTLGPUFamilyApple10` GPU, 128 GiB unified memory, macOS `27.2.1`, Zig `0.17.1`, MSL `4.1`):

- **Verification Matrix (`zig build test --summary all`):** `73/73` tests pass across 11 suites — core Tensor ABI overflow/alignment (`5`), Metal probe & residency (`5`), FP32 PHOTON CPU oracle & 600M/900M/1.2B exact parameter counts (`9`), `RFRT` v1 checkpoint schema & anti-spoofing (`10`), `HierGen` CPU (`11`), custom MSL 4.1 compute kernels (`7`), `RecGen` CPU + lower-encoder release (`7`), end-to-end CPU-vs-Metal parity across 120 rollouts & 8*B long-horizon (`6`), pure-Zig autograd/training/overfit (`6`), concurrent multi-session scheduler (`4`), and learned-model-on-Metal E2E + CLI (`3`).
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
- `kernels/` — Independently authored Metal 4 (`metal4.0` / `metal4.1`) compute kernels (`probe.metal`, `photon_ops.metal`)
- `tests/` — 11 verification suites covering all Mandate §12 acceptance criteria
- `benchmarks/` — Pure-Zig serialized benchmark driver (`bench.zig`), raw JSON results, and analysis
- `docs/` — [PHOTON_SPEC.md](docs/PHOTON_SPEC.md), [TENSOR_ABI.md](docs/TENSOR_ABI.md), [CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md), [PROVENANCE.md](docs/PROVENANCE.md), [PLAN.md](docs/PLAN.md), [STATUS.md](docs/STATUS.md)
- `research/` — [sources.lock.md](research/sources.lock.md), [EXPOSURE_LOG.md](research/EXPOSURE_LOG.md), [PAPER_DISCREPANCIES.md](research/PAPER_DISCREPANCIES.md), [TRAINING.md](research/TRAINING.md), [CONVERSION_DESIGN.md](research/CONVERSION_DESIGN.md)
