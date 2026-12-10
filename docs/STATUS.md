# Refract Current Status & Experimental Roadmap

- **Version:** `0.1.0-experimental` (Experimental Pre-Release)
- **Last Updated:** `2026-12-10`
- **Target Platform:** Apple Silicon (`aarch64-macos.26.0`, Mach-O `minos 26.0`), Zig `0.17.1`, Metal 4 (`-std=metal4.0` / `-std=metal4.1`), native Apple frameworks only
- **Verification Status:** `231/231` live Apple M5 Max tests passing across 40 suites (`live_buffer_count == 0`)

> **Pre-Release Notice:** Refract is an experimental research inference engine. CLI flags, HTTP/SSE serving APIs, internal modules, and the `RFRT` binary checkpoint schema remain subject to breaking changes before `1.0`.

---

## 1. Subsystem Status

| Subsystem | Status | Primary Locations | Verified Capabilities |
|---|---|---|---|
| **Core Tensor ABI & Metal 4 Bridge** | Implemented & Verified | `src/core/`, `src/metal/bridge.{h,m}`, `kernels/probe.metal`, [TENSOR_ABI.md](TENSOR_ABI.md) | Checked stride/byte math, explicit GPU buffer residency accounting (`live_buffer_count == 0`), chunked `>4 GiB` private blits, MSL `4.0` & `4.1` builds |
| **PHOTON CPU Oracle & `RFRT` v1 IO** | Implemented & Verified | `src/photon/`, `src/model/`, [PHOTON_SPEC.md](PHOTON_SPEC.md), [CHECKPOINT_SCHEMA.md](CHECKPOINT_SCHEMA.md) | Arbitrary depth `L >= 1`, asymmetric per-stack `enc_layers`/`dec_layers`, `f64`-accumulated FP32 reference, single `FORMAT_VERSION = 1` schema (`FLAG_HAS_VISION_TOWER`, `FLAG_HAS_QKV_BIAS`, `FLAG_HAS_QK_NORM`, `FLAG_HAS_NOPE_MASK`, `FLAG_HAS_STRIDE_ROPE`), explicit `head_dim != D/H`, Llama-3/YaRN/Nyquist-stride RoPE, chunked `>2 GiB` I/O, SHA-256 validation, `ShardedSafetensors`, `ByteTokenizer` & `BpeTokenizer` (`encodeWithSpans`) |
| **Hierarchical Generation Runtime** | Implemented & Verified | `src/generation/`, `src/metal/photon_runtime.zig`, `kernels/photon_ops.metal` | `HierGen`, `HierGen-Meta`, and `RecGen` with `<= 1e-4` CPU-vs-Metal FP32 parity, physical post-prefill release of lower encoders (`0` lower-encoder decode dispatches), chunked prefill-decode interleaving, full sampling (`min_p`, repetition/presence/frequency penalties, raw `f64` pre-temperature `logprobs`) |
| **Long-Context & Recall Stack** | Implemented & Verified | `src/metal/`, `kernels/photon_ops.metal`, [ADR-0002](adr/ADR-0002-dec1-split-region-swa.md), [ADR-0003](adr/ADR-0003-jepa-lrec-and-int8-kv.md), [ADR-0007](adr/ADR-0007-lightning-indexer.md) | `W=128` Split-Region SWA in `dec[1]`, JEPA/EMA Smooth-L1 `L_rec` + scheduled `RecGen` (`p=0.30`), symmetric per-token-per-head `INT8 KV^(2)`, trainable Lightning-Indexer sparse recall with built-in `H=16` causal warm-up halo, Two-Pass Split-K FlashDecoding & `simdgroup_float8x8` FlashAttention-2 prefill (`64K` verified) |
| **Apple M5 Max NAX Performance & Batching** | Implemented & Verified | `kernels/photon_{int8,train}.metal`, `src/metal/{int8,train}_kernels.zig`, `src/scheduler/`, [PERF_PASS.md](../benchmarks/PERF_PASS.md) | `64×128` + `8×8` L2-swizzled NAX tiles + Split-K (`64.5 TF/s` BF16 = `98.8%` peak), 128-bit `uint4` decode GEMV (`890 GB/s`), per-SG Split-K `M=5..16` `batched_nax` (`733 GB/s`), native `int8×int8→int32` W8A8 Block-Hadamard prefill (`99.7 TOP/s` GEMM / `91.3 TOP/s` E2E), chunked prefill-decode interleaving & mixed sampling in `batched_nax` |
| **Qwen3.8-27B / Qwen3.5 Gated DeltaNet** | Implemented & Verified | `src/qwen38/`, `kernels/qwen38_gdn.metal`, `tests/qwen38_test.zig` | Full `Qwen3_5ForConditionalGeneration` CPU oracle + Metal 4 kernels (`conv1d`+SiLU, FP32 Gated DeltaNet recurrence + chunked WY prefill, partial RoPE `rotary_dim=64`, `attn_output_gate`, `(1+w)` RMSNorm folding, `head_dim=256`), Asymmetric Hybrid PHOTON (`54×` smaller `256K` state on `Qwen3.8-27B`), live `Qwen/Qwen3.5-0.8B` `2.50e-5` parity (`16/16`, `295 tok/s`) |
| **Optional Vision Tower (SigLIP)** | Implemented & Verified | `src/vision/`, `kernels/vision_ops.metal`, [ADR-0001](adr/ADR-0001-vision-support.md), [VISION_PLAN.md](VISION_PLAN.md), [VISION_RESULTS.md](../research/VISION_RESULTS.md) | Pure-Zig SigLIP ViT oracle, native Apple `ImageIO`/`CoreGraphics` decoding, tiled `simdgroup_float8x8` Flash-SDPA (`8.99×` faster), hybrid Level-1 prefill, dual post-prefill GPU release (`vision_tower_group` + `lower_encoder_group`), Apache-2.0 `SmolVLM-256M`/`500M` importer |
| **Pure-Zig Jinja2 & Hardened OpenAI Serving** | Implemented & Verified | `src/serve/`, `src/cli.zig` | Pure-Zig HF Jinja2 chat template engine (`src/serve/jinja.zig`, zero Metal coupling) + byte-origin special-token provenance, full JSON Schema constrained decoding, O(N) `<think>` / Gemma `<|channel>thought` reasoning split, multi-family tool parser (XML/Hermes/Llama-3/Mistral + loop guard), SSE keepalives/`include_usage`/EOF drain, `--api-key` auth, Prometheus `/metrics`, `/v1/{tokenize,detokenize}`, `logprobs`, LRU prefix-cache eviction, `503` backpressure, `--timeout`, and `refract chat` |
| **Pure-Zig Training, WSP Compiler & LoRA** | Implemented & Verified | `src/training/`, `src/conversion/{wsp,lora,metal_distill}.zig`, `kernels/photon_train.metal`, [TRAINING.md](../research/TRAINING.md), [HILLCLIMB.md](../research/HILLCLIMB.md) | Streaming 1-layer-at-a-time WSP Stage A compiler (ShortGPT BI, retrieval-head scoring & indexer pullback, weighted SVD, Prior-Centered Woodbury Dual Ridge, BOS-sink `conv[1]`, `10,172×` step-0 drop on `SmolLM3-3B`), Offline-Teacher top-K cache (`RFTK`) + Frozen-Backbone Rank-16 GPU LoRA (`60 GiB` saved on `Qwen3-8B`), multi-family `Llama`/`SmolLM3`/`Qwen2.5`/`Qwen3`/`Mistral` teachers |
| **Benchmarks & Parity Comparisons** | Verified on Apple M5 Max | `benchmarks/`, [BENCHMARKS.md](../benchmarks/BENCHMARKS.md), [VS_VANILLA.md](../benchmarks/VS_VANILLA.md), [LONG_CONTEXT.md](../benchmarks/LONG_CONTEXT.md), [SMOLLM3_3B.md](../benchmarks/SMOLLM3_3B.md) | Fair flat Vanilla Metal runner sharing identical `i8-nax16`, `kv-i8`, Split-K FlashDecoding, FlashAttention-2 prefill, fused low-level kernels, and batched NAX decode; raw JSON traces in `benchmarks/results/` |

---

## 2. Verified Model Checkpoints (Local `zig-out/models/`, Not Bundled in Git)

All models below are exported locally via `refract-convert` or `refract-convert-vlm` (`is_synthetic_fixture = false`, `validation_status: VALID`, `<= 1e-4` CPU-vs-Metal FP32 `RecGen` parity, `0` lower-encoder decode dispatches):

| Model | Params (`RecGen` Res.) | Distill Budget | Verified M5 Max Speed (`i8-nax16`, `kv-i8`) | Verified Quality / Retrieval Highlights | Current Experimental Caveats |
|---|---:|---:|---|---|---|
| **`SmolPHOTON-135M`** | `165.6M` (`133.8M`) | `84.60M` tok (`T=2,048`) | `1,881` / `1,624` tok/s (`K=0`/`K=4`); `19.2K` / `14.2K` tok/s `c=32` `8K` | `val_ppl_512 = 35.379`; `45%` `2K` NIAH; `75%` `2K` 2-Fact Multi-Needle; `100%` `192`-tok `RecGen` agree | Trails dense teacher general WikiText-2 PPL (`14.7` vs `35.4`) |
| **`SmolPHOTON-360M`** | `428.4M` (`338.0M`) | `23.52M` tok (`T=2,048`) | `1,146` / `1,025` tok/s (`K=0`/`K=4`); `12.7K` / `9.6K` tok/s `c=32` `8K` | `val_ppl_512 = 34.387`; `65%` `2K` / `40%` `4K` NIAH; `75%` `2K` Multi-Needle; `100%` `192`-tok `RecGen` agree | Trails dense teacher general WikiText-2 PPL (`11.7` vs `34.4`) |
| **`SmolPHOTON-1.7B`** | `1,871.3M` (`1,443.5M`) | `27.42M` tok (`T=2,048`) | `566` / `543` tok/s (`70.3%` BW); `7.0K` / `6.3K` tok/s `c=32` `8K` (`24.6×` vs Vanilla `c=16`) | `val_ppl_512 = 25.533`; `75%` `2K` / `20%` `4K` / `15%` `8K` NIAH; `81.3%` `2K` Multi-Needle; monotonic `16K` Long-Doc PPL | Trails dense teacher general WikiText-2 PPL (`8.4` vs `25.5`); `160`-tok `RecGen` diverges at step `147` |
| **`SmolPHOTON-3B`** (`SmolLM3-3B`, `64K` native) | `3,437.5M` (`2,668.8M`) | `10.13M` tok (`T=2,048`) | `285` / `262` tok/s (`9.0×`/`8.6×` at `32K`); `4.3K` / `3.9K` tok/s `c=32` `8K` (`21.5×`/`20.0×` at `c=16`) | `55% / 65% / 45% / 40% / 35%` `1K–16K` NIAH; `75%` `2K` Multi-Needle; `100%` `192`-tok `RecGen` agree; live `refract serve` tool calling | Early `10.13M`-tok budget trails teacher PPL (`9.9` vs `43.5`); degrades on early `10%–30%` `16K` depths and unseen tool-call argument schemas |
| **`SmolVLM-PHOTON-256M` / `500M`** | `259.3M` / `526.9M` | Zero-shot graft | `22.2–23.3 ms` SigLIP GPU; `1,122` / `1,022` tok/s (`500M`), `-158` / `-221 MB` dual release | Verified hybrid multimodal prefill, `64×` patch-to-KV compression, and dual GPU release | Zero-shot grafts only; multimodal VQA/captioning fine-tuning not yet run |
| **`Qwen2.5-PHOTON-0.5B`** (`flags=0x2`, QKV bias) | `670.9M` (`547.4M`) | `50`-step `--freeze-backbone` (`70.6%` mem saved) | **`1,021.7 tok/s`** (`8.4 ms` TTFT, `-239 MB` rel.) | `7.33e-5` parity (`16/16`), `100%` `RecGen` agree, live Qwen2.5 Jinja `refract serve` verified | Short smoke polish (`50` steps); full distillation pending |
| **`Qwen3-PHOTON-0.6B`** (`flags=0x4`, QK-norm, `head_dim=128`) | `799.2M` (`650.2M`) | `50`-step BF16-NAX smoke | **`759.8 tok/s`** (`16.5 ms` TTFT, `-418 MB` rel.) | `3.62e-5` parity (`16/16`), live Qwen3 `<think>` Jinja `refract serve` verified | Short smoke polish (`50` steps); full distillation pending |
| **`Qwen3-PHOTON-8B`** (`flags=0x14`, asymmetric WSP + LoRA) | `8,498.4M` (`7,940.2M`) | Stage A WSP (`122s`, `17.3 GiB`) + `254K`-tok Offline-Teacher LoRA (`35.0 GiB` peak, `-60.1 GiB` saved) | **`72.8 tok/s`** (`49.8 ms` TTFT, `9.94 GB` live GPU after `-1.07 GB` rel.) | `full-dec1` step-0 `val_ppl_64 = 61.9`; asymmetric `10,658 -> 166.2` in `6.7 min`; `4/4` parity (`~3e-6` rel) | Early `254K`-tok LoRA smoke; longer Stage B polish needed for full quality |
| **`Qwen3.8-27B` (8-bit `Q38P v1` + MTP-1 / `DFlash-2`)** (Gated DeltaNet + Hybrid PHOTON) | `26.90B` LM + `1.49B` coarse + `425M` MTP (`28.12 GiB` `i8`) + opt. `1.80 GiB` `DFlash-2` | Streaming WSP Stage A (`46.0s`, `639 MiB` peak GPU) | **`1,140 tok/s` flat `1K–32K` W8A8 prefill** (`28.7s` vs `195.8s` Vanilla = **`6.81×`**); Chat **`40–48 tok/s`** (`2.2–2.6×`); Zig code **`59.7`** (`dflash2`) / **`72.4 tok/s`** (`cascade`, **`3.92×`**); `32K` **`81.5`** (`dflash2`, **`6.80×`**) / **`135.9 tok/s`** (`cascade`, **`11.35×`** vs Vanilla `12.0`); `64K` `c=32` **`33.4 GiB`** vs Vanilla **OOM** | `100%` lossless greedy match across `none`/`suffix`/`mtp`/`external`/`dflash2`/`cascade`; `6.4×` smaller `32K` & `11.0×` smaller `64K` state (`202 MiB` vs `2,232 MiB`) | Stage A zero-shock WSP only (short-context exact; long-context `enc[2]` coarse recall benefits from optional Stage B polish) |

---

## 3. Architecture Decision Records

| ADR | Topic | Current Disposition |
|---|---|---|
| [ADR-0001](adr/ADR-0001-vision-support.md) | Optional SigLIP Vision Tower (`VisionHeader`, Level-1 hybrid prefill, dual release) | **Active** (`FLAG_HAS_VISION_TOWER`) |
| [ADR-0002](adr/ADR-0002-dec1-split-region-swa.md) | `dec[1]` Split-Region Sliding-Window Attention (`W=128`) | **Active (Default)** |
| [ADR-0003](adr/ADR-0003-jepa-lrec-and-int8-kv.md) | Norm-Aware JEPA/EMA `L_rec`, Scheduled `RecGen`, Symmetric `INT8 KV^(2)` | **Active (Default)** |
| [ADR-0004](adr/ADR-0004-looped-coarse-encoder-lpt.md) | Looped Coarse Encoder (`enc[L]` LPT) | **Retired / Pruned** (neutral quality, slower decode) |
| [ADR-0005](adr/ADR-0005-dec1-chunk-mtp-speculation.md) | `dec[1]` Chunk-Local MTP Speculation | **Retired / Pruned** (regressed long-context decode; coalesced small-M kernels retained) |
| [ADR-0006](adr/ADR-0006-sparse-fine-block-recall.md) | Unguided `enc[L]`-Attention Sparse Recall | **Superseded by ADR-0007** (routing hit only `3.13%` without dedicated indexer) |
| [ADR-0007](adr/ADR-0007-lightning-indexer.md) | Trainable Lightning-Indexer Sparse Recall (+ built-in `H=16` causal halo) | **Active (Default)** |
| [ADR-0008](adr/ADR-0008-asymmetric-coarse-moe.md) | Asymmetric Coarse MoE in `enc[L]` | **Retired / Pruned** (failed strict `RecGen` drift gate on short cold-start prompts) |

---

## 4. Experimental Roadmap (Pre-`1.0`)

1. **General Language Modeling Recovery:** Scale single-machine and multi-run distillation token budgets beyond `10M–85M` tokens to close the remaining WikiText-2 and open-domain perplexity gap against dense `SmolLM2`/`SmolLM3` teachers while preserving `RecGen` stability and NIAH recall.
2. **Long-Horizon `16K–64K` Retrieval Coverage:** Extend training context beyond `T=2,048` to close early-depth (`10%–30%`) `16K+` NIAH recall drop-offs.
3. **Multimodal VLM Fine-Tuning:** Run frozen-ViT multimodal distillation on `SmolVLM-PHOTON-256M`/`500M` to upgrade them from zero-shot grafts to verified VQA/captioning models.
4. **Serving & Tool-Calling Hardening:** Broaden ChatML/tool-calling distillation across diverse unseen tool schemas, expand OpenAI API coverage (additional parameters, concurrency controls, observability), and harden `refract serve` for sustained interactive workloads.
5. **Linux/CUDA Backend & Multi-GPU Training:** Add a Linux/CUDA compute backend and multi-GPU training/distillation support while keeping core host modules (including the pure-Zig Jinja2 chat template engine in `src/serve/jinja.zig`) strictly platform-independent with zero Metal coupling.
6. **Pre-`1.0` Format & API Stabilization:** Freeze `RFRT` checkpoint metadata, CLI flags, and Zig library interfaces only after quality, multimodal, and serving tracks mature.

---

## 5. Clean-Room Provenance & Licensing

- **Provenance & Clean-Room Attestation:** [PROVENANCE.md](PROVENANCE.md), [EXPOSURE_LOG.md](../research/EXPOSURE_LOG.md), and [sources.lock.md](../research/sources.lock.md)
- **License:** Apache License, Version 2.0 ([LICENSE](../LICENSE), [NOTICE](../NOTICE))
