# Refract Gate G6 Apple Silicon Metal Benchmarks

All measurements below were captured directly from live serialized execution on Apple M5 Max using pure Zig 0.17.1 + native Apple Metal (`zig build bench -Doptimize=ReleaseFast -- --json benchmarks/results/m5_max_g6.json`). Raw machine-readable output is stored in [`results/m5_max_g6.json`](results/m5_max_g6.json).

> **Provenance & Scope Notice:** All runs use a deterministic **synthetic FP32 fixture** (`is_synthetic_fixture = true`, `weight_seed = 20260601`, `prompt_seed = 20260602`) matching the published PHOTON 2-level compression ratio (`L = 2`, `C = [4, 4]`, `B = 16`, `R = [2, 2]`). These numbers measure hardware-native Apple Silicon runtime scaling and scheduling efficiency; they are not directly comparable to published NVIDIA H200 BF16 600M–1.2B aggregate paper benchmarks.

## 1. Environment, Build & Fixture Metadata

| Field | Verified Value |
|---|---|
| Hardware | `Apple M5 Max`, `MTLGPUFamilyApple10`, unified memory (`110,100 MiB` recommended working set) |
| Metal Capabilities | `Metal3 = true`, `Metal4 = true`, `MTL4CommandQueue = true`, `MTLTensor = true`, `bfloat16 = true`, timestamp freq `24 MHz` |
| Toolchain / Build | Zig `0.17.1`, `-Doptimize=ReleaseFast`, `-Dmetal-std=metal4.1` (`metal4.0` also verified) |
| Fixture Geometry | `synthetic-L2-d256-C4x4-R2x2-V4096-N4` (`L = 2`, `C = [4, 4]`, `R = [2, 2]`, `V = 4096`, `D_0_enc = 64`, `D = 256`, `d_ff = 768`, `8/8` heads, `head_dim = 32`, `N = 4` layers/stack, FP32) |
| Total Parameters | `16,526,848` (`lower_encoder_group = 14,696,448 B`, `core_decode_group = 51,429,376 B`) |
| Command | `zig build bench -Doptimize=ReleaseFast -- --json benchmarks/results/m5_max_g6.json` |

## 2. Profile-Driven Optimization Summary (Before vs After)

Profiling the G4 baseline (`serial_per_session`) on Apple M5 Max revealed three primary bottlenecks:
1. **Per-step host-submit synchronization (`~110–190 us` per command buffer)** while host encoding itself took only `2.7–7.9 us` per dispatch.
2. **GPU core underutilization under single-session serial dispatch**: small 1-token decode grids (`rmsnorm_f32 [1, 256]`, `causal_sdpa_f32` with 8 heads, `matvec_f32 [1, 256]`) under-occupy M5 Max's 40 GPU cores when serialized across `K` sessions.
3. **Per-step `vocab_size * 4` CPU `memcpy` on unified memory** copying `.shared` `logits_readback` into a separate host slice.

Measured optimizations implemented while preserving frozen G4 parity (`<= 1e-4` vs CPU, `0.0` bit-identical diff across all scheduler modes):
- **Zero-copy UMA `last_logits`**: `MetalSession.last_logits` directly aliases `.shared` `logits_readback` (zero host allocation, zero per-step copy).
- **Intra-layer `MTLDispatchTypeConcurrent` with scoped buffer barriers**: executes independent `W_q/W_k/W_v`, `RoPE(Q)/RoPE(K)`, and `W_gate/W_up` dispatches concurrently inside every Transformer layer (`16 -> 12` serial barrier epochs/layer).
- **Batched multi-session `CommandBuffer` (`batched_command_buffer`)**: encodes all active sessions for a decode tick into 1 shared `CommandBuffer` (`1032 -> 136` CBs at `c = 8`, **7.6x fewer submits**, **+36–59%** aggregate decode throughput).
- **Multi-queue async concurrent execution (`concurrent_queues`)**: dispatches each active session asynchronously onto independent `MTLCommandQueue`s (`commit` all, then `wait`), enabling simultaneous hardware execution across M5 Max's 40 GPU cores with L2/SLC weight reuse (**2.49x–2.85x** aggregate decode speedup at `c = 8`, **2.0x–2.8x** lower p50/p95 ITL).
- **`MTL4CommandQueue` assessment**: live probing confirms `MTL4CommandQueue = true`, but isolated profiling shows host encoding is already `< 1%` of wall time (`2.7–7.9 us` vs `50–200 ms`), so Metal 4 command allocators are deferred until larger batch/layer counts make host encode overhead material.

## 3. Cold vs Warm Latency (`prompt = 128`, `output = 128`)

| Mode | State | Prefill (ms) | Prefill (tok/s) | Decode (ms) | Decode (tok/s) | TTFT (ms) | ITL p50 (ms) | ITL p95 (ms) | Decode GPU (ms) | Decode Submit (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hier_gen` | cold | 13.43 | 9,533 | 133.32 | 960.1 | 14.30 | 0.386 | 3.051 | 92.50 | 126.95 |
| `hier_gen` | warm | 5.34 | 23,982 | 123.91 | 1,033.0 | 5.71 | 0.376 | 3.015 | 93.99 | 117.69 |
| `rec_gen` | cold | 7.70 | 16,624 | 111.40 | 1,149.1 | 8.18 | 0.371 | 2.694 | 83.84 | 105.79 |
| `rec_gen` | warm | 5.29 | 24,198 | 117.44 | 1,089.9 | 5.66 | 0.393 | 2.920 | 87.46 | 111.97 |

*Note:* Apple Silicon GPU DVFS ramps clocks up under sustained load (notice sustained runs below reaching `1,623–1,796 tok/s` single-stream decode vs `960–1,090 tok/s` at lower P-states).

## 4. Long-Context & Memory Scaling (`128 -> 32,768` tokens)

| Prompt | Output | Mode | Prefill (ms) | Prefill (tok/s) | Decode (tok/s) | ITL p50 (ms) | Enc KV Logical (B) | Enc KV Alloc (B) | Lower Enc KV Alloc (B) | Dec KV Alloc (B) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | `hier_gen` | 5.34 | 23,974 | 931.6 | 0.414 | 655,360 | 737,280 | 589,824 | 98,304 |
| 128 | 128 | `rec_gen` | 6.45 | 19,830 | 798.1 | 0.492 | 131,072 | 147,456 | **0** | 98,304 |
| 512 | 128 | `hier_gen` | 8.93 | 57,338 | 685.2 | 0.485 | 1,638,400 | 1,720,320 | 1,376,256 | 98,304 |
| 512 | 128 | `rec_gen` | 13.40 | 38,199 | 799.4 | 0.484 | 327,680 | 344,064 | **0** | 98,304 |
| 2,048 | 128 | `hier_gen` | 18.38 | 111,455 | 682.8 | 0.477 | 5,570,560 | 5,652,480 | 4,521,984 | 98,304 |
| 2,048 | 128 | `rec_gen` | 12.06 | 169,799 | 1,034.6 | 0.411 | 1,114,112 | 1,130,496 | **0** | 98,304 |
| 8,192 | 128 | `hier_gen` | 61.50 | 133,212 | 889.6 | 0.310 | 21,299,200 | 21,381,120 | 17,104,896 | 98,304 |
| 8,192 | 128 | `rec_gen` | 34.78 | 235,555 | 1,671.8 | 0.281 | 4,259,840 | 4,276,224 | **0** | 98,304 |
| 32,768 | 128 | `hier_gen` | 435.90 | 75,174 | 479.0 | 0.313 | 84,213,760 | 84,295,680 | 67,436,544 | 98,304 |
| 32,768 | 128 | `rec_gen` | 486.35 | 67,375 | 798.2 | 0.368 | 16,842,752 | 16,859,136 | **0** | 98,304 |
| 128 | 512 | `hier_gen` | 5.58 | 22,928 | 810.4 | 0.350 | 1,638,400 | 1,720,320 | 1,376,256 | 98,304 |
| 128 | 512 | `rec_gen` | 6.05 | 21,151 | 897.9 | 0.362 | 327,680 | 344,064 | **0** | 98,304 |
| 2,048 | 512 | `hier_gen` | 20.81 | 98,404 | 866.6 | 0.361 | 6,553,600 | 6,635,520 | 5,308,416 | 98,304 |
| 2,048 | 512 | `rec_gen` | 5.67 | 361,486 | 1,753.8 | 0.283 | 1,310,720 | 1,327,104 | **0** | 98,304 |

Key verified scaling invariants:
- **Bounded local decoder KV**: `dec_kv_alloc` stays strictly constant at **`98,304 B` (96 KiB)** across `128 -> 32,768` tokens.
- **Exact `O(T / B)` coarse KV scaling**: at `32,768 + 128` tokens, `.rec_gen` holds `16.06 MiB` logical encoder KV (**5.0x smaller** than `.hier_gen`'s `80.31 MiB`, and **16.0x smaller** than a flat 4-layer KV cache), with `0 B` allocated for lower encoder KV.

## 5. Concurrency Sweep (`c = 1, 2, 4, 8`, `prompt = 128`, `output = 128`)

Aggregate decode throughput and per-request decode rate are reported strictly separately (Mandate §§2, 13):

| Concurrency | Mode | Execution Strategy | Agg Decode (tok/s) | Per-Req Decode (tok/s) | Speedup vs Serial | Mean TTFT (ms) | ITL p50 (ms) | ITL p95 (ms) | CBs | GPU (ms) | Submit (ms) | Peak Tracked (MiB) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `hier_gen` | `serial_per_session` | 1,623.3 | 1,623.0 | 1.00x | 3.93 | 0.286 | 1.828 | 129 | 54.08 | 76.27 | 63.98 |
| 1 | `hier_gen` | `batched_command_buffer` | 1,630.2 | 1,630.3 | 1.00x | 4.00 | 0.283 | 1.829 | 129 | 54.39 | 75.77 | 63.98 |
| 1 | `hier_gen` | `concurrent_queues` | 1,582.4 | 1,582.5 | 0.97x | 3.56 | 0.283 | 1.865 | 129 | 54.06 | 77.94 | 63.98 |
| 1 | `rec_gen` | `serial_per_session` | 1,762.5 | 1,762.2 | 1.00x | 3.46 | 0.284 | 1.641 | 129 | 48.07 | 70.35 | 63.98 |
| 1 | `rec_gen` | `batched_command_buffer` | 1,796.4 | 1,796.2 | 1.02x | 3.50 | 0.281 | 1.644 | 129 | 46.52 | 69.37 | 63.98 |
| 1 | `rec_gen` | `concurrent_queues` | 1,788.8 | 1,788.7 | 1.01x | 4.93 | 0.281 | 1.640 | 129 | 48.22 | 70.35 | 63.98 |
| 2 | `hier_gen` | `serial_per_session` | 1,584.8 | 789.1 | 1.00x | 6.83 | 0.575 | 3.429 | 258 | 108.09 | 155.45 | 64.90 |
| 2 | `hier_gen` | `batched_command_buffer` | 1,853.5 | 916.3 | 1.17x | 6.82 | 0.430 | 3.556 | 130 | 105.49 | 132.78 | 64.90 |
| 2 | `hier_gen` | `concurrent_queues` | **3,123.9** | **1,521.4** | **1.97x** | 8.52 | **0.297** | **2.065** | 258 | 61.67 | 83.07 | 64.90 |
| 2 | `rec_gen` | `serial_per_session` | 1,845.0 | 917.1 | 1.00x | 8.25 | 0.586 | 2.765 | 258 | 94.82 | 135.83 | 64.90 |
| 2 | `rec_gen` | `batched_command_buffer` | 2,080.0 | 1,021.1 | 1.13x | 8.78 | 0.436 | 3.239 | 130 | 96.45 | 121.43 | 64.90 |
| 2 | `rec_gen` | `concurrent_queues` | **3,234.0** | **1,583.0** | **1.75x** | 8.49 | **0.307** | **1.906** | 258 | 58.33 | 81.06 | 64.90 |
| 4 | `hier_gen` | `serial_per_session` | 1,252.1 | 313.0 | 1.00x | 16.64 | 2.177 | 8.277 | 516 | 306.23 | 399.97 | 66.73 |
| 4 | `hier_gen` | `batched_command_buffer` | 1,266.4 | 307.9 | 1.01x | 31.73 | 1.087 | 10.966 | 132 | 373.82 | 410.93 | 66.73 |
| 4 | `hier_gen` | `concurrent_queues` | **2,917.8** | **702.6** | **2.33x** | 20.26 | **0.568** | **3.247** | 516 | 103.38 | 175.97 | 66.73 |
| 4 | `rec_gen` | `serial_per_session` | 1,003.1 | 248.9 | 1.00x | 20.18 | 1.856 | 16.405 | 516 | 431.74 | 502.95 | 66.75 |
| 4 | `rec_gen` | `batched_command_buffer` | 1,063.9 | 258.6 | 1.06x | 35.83 | 1.052 | 17.227 | 132 | 449.67 | 469.67 | 66.75 |
| 4 | `rec_gen` | `concurrent_queues` | **1,865.5** | **449.3** | **1.86x** | 30.57 | **1.238** | **6.220** | 516 | 199.05 | 249.92 | 66.75 |
| 8 | `hier_gen` | `serial_per_session` | 1,356.9 | 164.9 | 1.00x | 67.26 | 3.425 | 15.901 | 1,032 | 589.78 | 761.81 | 70.40 |
| 8 | `hier_gen` | `batched_command_buffer` | 2,157.5 | 263.0 | 1.59x | 29.95 | 1.335 | 15.052 | 136 | 422.88 | 458.08 | 70.40 |
| 8 | `hier_gen` | `concurrent_queues` | **3,861.2** | **466.5** | **2.85x** | 28.19 | **1.285** | **5.823** | 1,032 | 189.08 | 247.93 | 70.40 |
| 8 | `rec_gen` | `serial_per_session` | 1,793.0 | 222.2 | 1.00x | 30.54 | 3.415 | 10.237 | 1,032 | 378.05 | 555.40 | 70.43 |
| 8 | `rec_gen` | `batched_command_buffer` | 2,430.9 | 294.7 | 1.36x | 30.89 | 1.355 | 12.840 | 136 | 373.40 | 413.66 | 70.43 |
| 8 | `rec_gen` | `concurrent_queues` | **4,471.6** | **539.2** | **2.49x** | 28.25 | **1.211** | **5.108** | 1,032 | 165.22 | 219.94 | 70.43 |

## 6. Observable RecGen Lower-Encoder GPU Residency Release (`ctx = 8,192`)

| Metric | Before Release | After Release | Measured Delta |
|---|---:|---:|---:|
| Tracked Metal Allocated Bytes | 153,861,376 B (146.73 MiB) | 122,055,936 B (116.40 MiB) | **-31,805,440 B (-30.33 MiB)** |
| — `lower_encoder_group` weights | 14,696,448 B | 0 B | -14,696,448 B (`14,689,280 B` tensors) |
| — `enc_kv[0]` private KV cache | 17,104,896 B | 0 B | -17,104,896 B |
| — `open_enc_states[1]` buffer | 4,096 B | 0 B | -4,096 B |
| Live `[MTLDevice currentAllocatedSize]` | 154,566,656 B (147.41 MiB) | 122,765,312 B (117.08 MiB) | **-31,801,344 B (-30.33 MiB)** |
| Post-release Decode (`128` tokens) | — | **1,683.4 tok/s** | **`0` lower-encoder dispatches** |

## 7. Per-Kernel Serialized Attribution (Isolated 1-Dispatch CBs)

Explicitly tagged as serialized attribution (1 dispatch per command buffer; not batched throughput):

| Kernel | Shape | Mean GPU (us) | Mean Host Submit (us) | Mean Host Encode (us) |
|---|---|---:|---:|---:|
| `causal_sdpa_f32 (coarse)` | `q=1 kv=512 h=8 hd=32` | 68.79 | 174.43 | 3.66 |
| `matmul_f32 (prefill)` | `[32, 256]x[256, 256]` | 31.64 | 152.86 | 2.73 |
| `matvec_f32` | `[1, 256]x[768, 256]` | 22.15 | 129.32 | 2.87 |
| `chunk_concat_f32` | `[1, 4, 64]` | 20.01 | 108.39 | 3.53 |
| `rope_f32` | `[1, 8, 32]` | 19.93 | 142.66 | 2.68 |
| `matvec_f32 (lm_head)` | `[1, 256]x[4096, 256]` | 6.65 | 125.01 | 2.69 |
| `causal_sdpa_f32 (local)` | `q=1 kv=5 h=8 hd=32` | 5.64 | 192.59 | 6.90 |
| `embed_lookup_f32` | `[1, 256]` | 4.89 | 127.54 | 2.70 |
| `converter_proj_f32` | `[1, 256]->[2, 256]` | 3.97 | 120.98 | 3.31 |
| `matvec_f32` | `[1, 256]x[256, 256]` | 3.60 | 174.03 | 7.87 |
| `rmsnorm_f32` | `[1, 256]` | 3.41 | 132.38 | 5.55 |
| `residual_add_f32` | `[256]` | 2.69 | 128.93 | 2.76 |
| `kv_cache_append_f32` | `[1, 8, 32]` | 2.49 | 119.37 | 2.82 |
| `silu_mul_f32` | `[768]` | 2.21 | 126.70 | 2.76 |
