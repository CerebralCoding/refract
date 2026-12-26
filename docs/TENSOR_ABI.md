# Refract Core Tensor ABI, Metal Ownership Contract & Toolchain Audit

Status: Metal 4 ABI contract (`0.5.13-experimental`; G0 hardware/probe baseline captured 2026-12-08)  
Target: macOS `26.0+` `arm64` / Apple Silicon only (Zig + Metal)

## 1. Verified Local Toolchain & Hardware Audit

### Host & Toolchain Pin

| Component | Verified Value |
|---|---|
| Pinned Zig version | `0.17.1` (`/opt/homebrew/Cellar/zig/0.17.1/bin/zig`) |
| Pinned deployment target | `macOS 26.0+` (`aarch64-macos.26.0`, Mach-O `LC_BUILD_VERSION minos 26.0`, ObjC/Metal `-mmacosx-version-min=26.0`; `< 26.0` rejected in `build.zig`) |
| Host macOS / Zig native | macOS `27.2.1` (Build `26B131`), page size `16384` bytes (`aarch64-macos.27.2.1`) |
| Apple Silicon SoC | `Apple M5 Max` |
| CPU topology | 18 physical cores (`6 Super` + `12 Performance`) |
| GPU | `Apple M5 Max`, 40 GPU cores, `MTLGPUFamilyApple10` |
| Unified memory | `137,438,953,472` bytes (`128.00 GiB`) |
| Xcode / SDK | `Xcode 27.2` (Build `27B52`), `MacOSX.sdk` (`27.2`) |
| Metal Toolchain | `com.apple.dt.toolchain.Metal.32023.922.4` (Build `27B47`, installed) |
| Metal compiler | `Apple metal version 32023.922 (metalfe-32023.922.4)` (`AIR-LLD 32023.922`) |
| Metal / MSL target | Metal 4 (`MTLGPUFamilyMetal4 = 5002`); default `-std=metal4.0` (AIR 2.8, `-mmacosx-version-min=26.0`) for `macOS 26.0+` compatibility; `-Dmetal-std=metal4.1` (AIR 2.9, `MTLLanguageVersion4_1`, requires `macOS 27.0+`) also verified |
| Git version | `2.56.1` |
| Git hook `prepare-commit-msg` | `no-claude-attribution-message` |
| Git hook `commit-msg` | `no-claude-attribution-message` |
| Git hook `reference-transaction` | `no-claude-attribution-transaction` |

### Metal Shader Compilation Note

On Xcode 27.2, bare `xcrun metal` invokes the `XcodeDefault.xctoolchain` stub and fails with a missing-toolchain diagnostic even when `MetalToolchain` is installed. Invoking `xcrun --toolchain Metal metal` resolves the installed `Metal.xctoolchain` cryptex directly and supports both `.metal -> .air` (`-c`) and `.air -> .metallib` linking reproducibly inside `build.zig`.

Empirically verified AIR / deployment-target behavior on `metalfe-32023.922.4` / `AIR-LLD 32023.922`:
- `-std=metal4.0 -mmacosx-version-min=26.0` compiles to `air64_v28-apple-macosx26.0.0` and links cleanly with `air-lld -arch air64_v28 -platform_version macos 26.0.0 27.2` (zero warnings, true `macOS 26.0+` `.metallib`). This is the default in `build.zig` when targeting `macOS 26.x`.
- `-std=metal4.1` compiles to `air64_v29-apple-macosx27.0.0` (requiring `macOS 27.0+`); linking AIR 2.9 with `-mmacosx-version-min=26.0` causes `air-lld` to ignore the `.air` input (`file AIR version (2.9) is bigger than the one of the target being linked (2.8)`). Accordingly, `build.zig` defaults to `-std=metal4.1` when `-Dtarget` specifies `macOS 27.0+` and automatically passes `-mmacosx-version-min=27.0` to the Metal toolchain if `-Dmetal-std=metal4.1` is explicitly requested on a `macOS 26.x` target.

### Metal 4 Capability Assessment (G0 vs G4+)

Live device probing on this Apple M5 Max confirms full Metal 4 runtime availability:
- `MTLGPUFamilyMetal3 = true`, `MTLGPUFamilyMetal4 = true`
- `MTL4CommandQueue = true`, `MTL4Compiler = true`, `MTLTensor = true`, `MTLTensorAttachments = true` (macOS 27.0 API)
- `queryTimestampFrequency = 24,000,000 Hz`, `supports_bfloat16 = true`

**Metal 4 runtime architecture (`macOS 26.0+`):**
- Uses native Metal 4 command submission (`MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4CommandAllocator`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`), two-tier `MTLResidencySet` residency tracking with a 1-second background `requestResidency` keepalive, native `MTL4Compiler` PSO compilation, and automatic persistent `MTL4Archive` PSO disk caching with offline-compiled MSL 4.0 shaders (`-std=metal4.0`, AIR 2.8, `macOS 26.0+`; `-Dmetal-std=metal4.1` / AIR 2.9 also verified on `macOS 27.0+`).

---

## 2. Core Tensor ABI (`src/core/**`)

### 2.1 Element Data Types (`src/core/dtype.zig`)

| `DType` | ABI Tag (`u8`) | Size (bytes) | Natural Align | Buffer Align (Rec.) | Notes |
|---|---:|---:|---:|---:|---|
| `f32` | `0` | 4 | 4 | 16 | Baseline CPU oracle & G1/G4 parity reference |
| `f16` | `1` | 2 | 2 | 16 | IEEE binary16 |
| `bf16` | `2` | 2 | 2 | 16 | `Bf16` packed `u16` with round-to-nearest-even `f32` conversion |
| `u32` | `3` | 4 | 4 | 16 | Token IDs, indices, counters |
| `i32` | `4` | 4 | 4 | 16 | Signed indices / offsets |
| `u8` | `5` | 1 | 1 | 16 | Raw bytes / packed metadata |

Unknown tags, names, or Zig types fail explicitly with `CoreError.UnsupportedDType`.

### 2.2 Shapes & Strides (`src/core/shape.zig`)

- **Rank bound:** `MAX_RANK = 8`, stored inline as fixed-size value types (`rank: u8`, `dims: [8]usize`, unused trailing entries zeroed).
- **Empty-tensor policy:** Dimensions of size `0` are valid and explicitly represent empty tensors (`isEmpty() == true`, `numel() == 0`, `byteSize() == 0`, `requiredSpanElements() == 0`). Rank-0 scalars have `numel() == 1`.
- **Overflow protection:** `Shape.init`, `numel`, `byteSize`, `Strides.rowMajor`, `elementOffset`, `requiredSpanElements`, and `requiredSpanBytes` all use checked integer arithmetic (`std.math.mul` / `std.math.add`) and return `ShapeOverflow`, `ByteSizeOverflow`, or `StrideOverflow` on overflow.
- **Contiguity:** `Strides.isRowMajorContiguous` verifies canonical C-order strides while treating size-1 axes as unconstrained (their only valid coordinate is `0`).
- **Broadcasting:** `Shape.broadcastWith` and `Strides.broadcastTo` implement right-aligned broadcasting with `0`-stride expansion; incompatible shapes return `IncompatibleBroadcast`.

### 2.3 Descriptors & Ownership (`src/core/tensor.zig`)

- `TensorDesc` is a pointer-free value descriptor (`dtype`, `shape`, `strides`, `byte_offset`, `alignment`) shared across CPU reference code, Metal dispatch validation, and future checkpoint I/O.
  - Alignment must be a power of two and `>= dtype.alignment()`.
  - `byte_offset` must be a multiple of `dtype.alignment()`, and `byte_offset + requiredSpanBytes()` must not overflow.
  - `validateBacking(base_addr, total_bytes)` enforces both bounds (`ByteOffsetOutOfBounds`, `BufferTooSmall`) and effective address alignment (`(base_addr + byte_offset) % alignment == 0`).
  - Zero-copy views: `reshape` (requires contiguous + equal `numel`), `transpose`, and `sliceAxis` (updates `byte_offset` with checked arithmetic and downgrades alignment to `dtype.alignment()` if shifted off the prior boundary).
- `HostTensor` enforces explicit storage ownership via a tagged union (`owned`, `borrowed_mut`, `borrowed_const`):
  - `owned` allocations use 16-byte alignment and are freed deterministically by `deinit()`.
  - `borrowed_const` views reject mutable access (`asSliceMut`, `rawBytesMut`, `viewMut`) with `CoreError.ReadOnlyViolation`.
  - `deinit()` on borrowed views is a safe no-op.

### 2.4 Error Contract (`src/core/errors.zig`)

Unsupported types, ranks, non-contiguous reshapes, misaligned buffers, out-of-range slices, missing Metal kernels, private-buffer CPU mapping attempts, and invalid threadgroup configurations return explicit errors in `CoreError` / `MetalError` rather than silently falling back.

---

## 3. Metal Buffer, Dispatch & Profiling Contract (`src/metal/**`)

### 3.1 Minimal Objective-C/C ABI Bridge (`src/metal/bridge.h`, `src/metal/bridge.m`)

- Links only native `Metal.framework`, `Foundation.framework`, and `libc`.
- Compiled with `-mmacosx-version-min=<target>` (default `26.0`), `-fobjc-arc -fno-objc-exceptions -Wall -Wextra -Werror`.
- All Objective-C objects crossing the C ABI boundary use explicit `CFBridgingRetain` / `CFBridgingRelease` inside `@autoreleasepool` scopes.
- Zig bindings (`src/metal/c_abi.zig`) declare the C ABI explicitly without `@cImport` macro leakage.

### 3.2 Memory Ownership & Accounting (`src/metal/device.zig`, `src/metal/buffer.zig`)

- `StorageMode`:
  - `.shared` (`MTLResourceStorageModeShared`): CPU/GPU unified-memory accessible; `asBytesMut`/`asSliceMut`/`writeSlice`/`readSlice` permitted.
  - `.private` (`MTLResourceStorageModePrivate`): GPU-only residency; CPU mapping fails explicitly with `MetalError.PrivateBufferNotCpuAccessible`; host transfers use explicit blit copies (`CommandBuffer.encodeBlitCopy`).
- Zero-length Metal buffer allocation fails explicitly with `MetalError.BufferAllocationFailed`; allocations exceeding `device.info.max_buffer_length` fail with `MetalError.BufferSizeExceedsDeviceMax`.
- Every `Buffer` owns its `MTLBuffer` handle, is assigned to a two-tier `MTLResidencySet` (`REFRACT_METAL_RESIDENCY_LONG_LIVED` for persistent weights/caches/KV buffers or `REFRACT_METAL_RESIDENCY_TRANSIENT` for short-lived allocations, with `AUTO` routing), and updates `Device.accounting` on `init` and `deinit`:
  - The long-lived residency set is kept wired by a background 1-second `requestResidency` keepalive loop and is never re-committed by transient allocation churn; live counters are exposed via `refract_metal_device_query_residency_stats`.
  - Tracks `logical_shared_bytes`, `logical_private_bytes`, `allocated_shared_bytes` (`MTLBuffer.allocatedSize`), `allocated_private_bytes`, `peak_allocated_bytes`, and `live_buffer_count`.
  - Exposes live Metal driver residency via `Device.driverCurrentAllocatedBytes()` (`[MTLDevice currentAllocatedSize]`).

### 3.3 Batched Dispatch, Persistent PSO Cache & Profiling (`src/metal/pipeline.zig`, `src/metal/profiler.zig`)

- `Library` loads precompiled `.metallib` bytes (`newLibraryWithData:error:`) or files (`newLibraryWithURL:error:`), computing the library SHA-256 for pipeline cache keying. `probe.metallib` is compiled at build time and embedded via `@embedFile("probe_metallib")`.
- `Pipeline` compiles compute pipelines through native `MTL4Compiler` (`MTL4ComputePipelineDescriptor` + optional `MTL4Archive` lookup). `Pipeline.initManyParallel` compiles batches concurrently across up to 8 threads with automatic persistent `MTL4Archive` disk caching (default `~/Library/Caches/refract/mtl4-pso`, configurable via `REFRACT_PSO_CACHE_DIR` or disabled via `REFRACT_NO_PSO_CACHE=1`), keyed by device registry ID, macOS build (`kern.osversion`), `metal_std`, library SHA-256, and job descriptors, using atomic temp-file + rename writes and automatic recovery on corrupt or incompatible archives.
- `CommandBuffer` + `ComputeEncoder` support encoding multiple compute dispatches sequentially inside one encoder/command buffer without per-primitive CPU/GPU synchronization (demonstrated by the 2-stage dot-product reduction in `kernels/probe.metal`).
- `ComputeEncoder` validates threadgroup dimensions against both `device.info.max_threads_per_threadgroup` and `pipeline.max_total_threads_per_threadgroup`.
- `Profiler` records `TimingSample` entries separating:
  - `host_encode_ns` (command buffer creation to commit, `CLOCK_UPTIME_RAW`),
  - `host_submit_to_complete_ns` (commit to `waitUntilCompleted` return),
  - `kernel_schedule_duration_ns` (`MTLCommandBuffer.kernelEndTime - kernelStartTime`),
  - `gpu_duration_ns` (`MTLCommandBuffer.GPUEndTime - GPUStartTime`),
  - `dispatch_count` and `gpu_timestamps_valid`.

---

## 4. Verified Local Hardware Probe Output

Executed on 2026-12-08 via `zig build run -- probe` (and `zig build probe`) on Apple M5 Max:

```text
=== Refract Apple Silicon Metal Probe ===
build_version                  : 0.0.1-g0
metal_shader_std               : metal4.1
metal_device_name              : Apple M5 Max
metal_device_count             : 1
metal_registry_id              : 0x1000006ce
has_unified_memory             : true
recommended_max_working_set    : 115448725504 bytes (107.52 GiB)
max_buffer_length              : 86586540032 bytes (80.64 GiB)
max_threadgroup_memory         : 32768 bytes
max_threads_per_threadgroup    : (1024, 1024, 1024)
highest_apple_gpu_family       : Apple10
gpu_families                   : Apple7=true Apple8=true Apple9=true Apple10=true Apple11=false
metal_api_families             : Metal3=true Metal4=true
metal4_runtime_probes          : MTL4CommandQueue=true MTL4Compiler=true MTLTensor=true MTLTensorAttachments=true
gpu_timestamp_frequency_hz     : 24000000
supports_bfloat16              : true
embedded_probe_metallib_bytes  : 16228

=== Metal Compute & Memory Self-Test (Synthetic Fixture) ===
pipeline_limits                : max_tg=1024 simd_width=32
vec_add_f32 (N=65537)         : max_abs_err=0.000e0 host_submit=2641.4us gpu=4.8us (valid=true)
dot_2stage_f32 (N=65537)      : cpu_f64=-16.722656 gpu_f32=-16.722656 abs_err=0.000e0 rel_err=0.000e0 dispatches=2 host_submit=161.8us gpu=5.9us (valid=true)
private_blit (65536 bytes)   : verified=true host_submit=259.5us gpu=127.5us (valid=true)
tracked_buffer_accounting      : live_buffers=0 live_allocated=0 peak_allocated=835584
driver_current_allocated_bytes : before=458752 peak=1294336 after=458752
profiler_summary               : samples=3 total_dispatches=3 total_host_submit=3062.8us total_gpu=138.1us
self_test_status               : PASS
```

Note that `driver_current_allocated_bytes` rose from `458,752` to `1,294,336` bytes (`+835,584` bytes, matching `peak_allocated` to the byte for three 16 KiB-page-aligned 262,148-byte buffers) and returned to `458,752` bytes upon buffer `deinit()`.
