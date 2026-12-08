# Refract

Independent, Apple Silicon–native Zig and Metal implementation of the published PHOTON hierarchical autoregressive language-model architecture.

> **Status: Gate G0 Research & Infrastructure Prototype (`0.0.1-g0`)**
>
> Refract is in its foundational G0 phase. Only the core Tensor ABI, native Metal capability/compute/profiling infrastructure, and synthetic GPU parity self-tests are implemented. No PHOTON model architecture, inference runtime, trained weights, or Fujitsu compatibility claims exist yet.

## Requirements

- macOS on Apple Silicon (`arm64` / `aarch64-macos`)
- Zig `0.17.1`
- Xcode with installed Metal Toolchain (`xcodebuild -showComponent MetalToolchain`)

## Build, Test & Hardware Probe

```sh
# Build the library, compile kernels/probe.metal (MSL 4.1), and install zig-out/bin/refract
zig build

# Run core Tensor ABI tests and Apple Silicon CPU-vs-Metal parity tests
zig build test

# Run the Apple Silicon Metal capability probe and synthetic compute self-test
zig build probe
# or equivalently:
zig build run -- probe
```

Optional shader standard override:

```sh
zig build -Dmetal-std=metal4.0
```

## Layout

- `src/core/` — Core Tensor ABI (`dtype`, `shape`, `tensor`, `errors`)
- `src/metal/` — Minimal Objective-C/C Metal ABI bridge (`bridge.h`, `bridge.m`), Zig wrappers (`device`, `buffer`, `pipeline`, `profiler`, `probe`)
- `kernels/probe.metal` — Synthetic compute kernels (`probe_vec_add_f32`, `probe_dot_partial_f32`, `probe_reduce_sum_f32`) for end-to-end build, dispatch, profiling, and CPU/GPU parity verification
- `tests/` — Unit tests for Tensor ABI invariants and Metal compute parity
- `docs/TENSOR_ABI.md` — Core Tensor ABI specification, Metal ownership contract, and verified local toolchain/hardware probe output
