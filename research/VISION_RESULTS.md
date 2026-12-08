# Refract Vision (`V1`–`V5`) — Live Apple M5 Max Verification & Results

- **Date:** 2026-12-08
- **Hardware / Toolchain:** Apple M5 Max (18-core CPU, 40-core `MTLGPUFamilyApple10` GPU, 128 GiB unified memory, macOS `27.2.1`), Zig `0.17.1`, Xcode `27.2` Metal Toolchain (MSL `4.0` default targeting `macOS 26.0+`, Mach-O `LC_BUILD_VERSION minos 26.0`; MSL `4.1` also verified)
- **Normative Architecture:** [`docs/adr/ADR-0001-vision-support.md`](../docs/adr/ADR-0001-vision-support.md) & [`docs/VISION_PLAN.md`](../docs/VISION_PLAN.md)
- **External Open-Weight Provenance (Apache-2.0 Only):**
  - `HuggingFaceTB/SmolVLM-256M-Instruct` (`d039ab0d4b9311b617e8ffec1d06c8464364aeb3`, `apache-2.0`)
  - `HuggingFaceTB/SmolVLM-500M-Instruct` (`753c1752602b5e739af7a7fa6947a635051897a3`, `apache-2.0`)
  - Pure-Zig safetensors import (`src/vision/smolvlm_import.zig`, `zig build convert-vlm`) — zero Python, PyTorch, JS, shell scripts, or third-party image libraries (`otool -L` links ONLY Apple OS frameworks: `CoreFoundation`, `CoreGraphics`, `Foundation`, `ImageIO`, `Metal`, `libSystem`, `libobjc`).

> **Honest Zero-Shot Graft Disclosure:** Both `SmolVLM-PHOTON-256M` (`259.2M`) and `SmolVLM-PHOTON-500M` (`526.7M`) checkpoints evaluated below are **zero-shot multimodal grafts**: pretrained Apache-2.0 `SigLIP-Base-Patch16-512` (`86.43M`) + pretrained `4×4` modality projectors (`7.08M` / `11.80M`) grafted at `injection_level = 1` (ADR-0001 Path C) onto our text-only BF16-NAX-distilled `SmolPHOTON-135M` and `SmolPHOTON-360M` LM backbones, with `+128` multimodal special-token vocabulary expansion (`49,152 -> 49,280`). **No multimodal VQA/captioning fine-tuning (Stage-1/Stage-2 distillation) has been run yet.** Accordingly, these runs verify exact binary format validity, Metal 4 / M5+ NAX compute performance, causal visual sensitivity across distinct images, and live dual post-prefill GPU memory release — they do **not** claim VQA accuracy or fluent image captioning.

---

## 1. Tiled Flash-SDPA Vision Kernel Optimization (`kernels/vision_ops.metal`)

Replaced the naive per-query `vit_bidirectional_sdpa_f32` kernel (which re-read `K`/`V` from DRAM for every single query row) with a high-occupancy tiled threadgroup-cached online-softmax FlashAttention kernel:
- **`head_dim <= 64` fast path:** `B_r = 32, B_c = 32` hardware `simdgroup_float8x8` FlashAttention-2 (4 SIMD-groups / 128 threads, coalesced `packed_float4` tile loads, `+4` padded threadgroup strides avoiding 32-bank conflicts, 32-lane hardware `simd_max`/`simd_sum` online softmax, lazy `tg_o` rescaling).
- **`64 < head_dim <= 256` tiled path:** `B_r = 8, B_c = 16` threadgroup-cached online-softmax FlashAttention (2 queries/SIMD-group, `8×` DRAM K/V reuse).
- **`head_dim > 256`:** Exact general fallback.
- **Parity:** Strict `<= 1e-4` FP32 parity against pure-Zig CPU oracle `src/vision/vit_cpu.zig` preserved across `head_dim = 64`, `head_dim = 80`, odd `n_tokens = 37`, and full multi-layer SigLIP (`112/112` tests pass; `live_buffer_count == 0`).

### Single `512×512` `SigLIP-Base-Patch16-512` Tile Latency (`REFRACT_VISION_BENCH=1`, Apple M5 Max)

Measured over 5 timed iterations after warmup (`12` ViT layers, `1,024` patches, `D_v = 768`, `d_ff = 3,072`, `4×4` pixel shuffle, `[64, 12288] -> [64, 960]` projector):

| Configuration | Precision | GPU Time (ms) | Host Submit-to-Complete (ms) | Dispatches | Speedup vs Baseline |
|---|---|---:|---:|---:|---:|
| Baseline (`0593570`, naive SDPA) | `i8-nax16` | `134.08 ms` | — | `221` | `1.00×` |
| **Tiled Flash-SDPA (`12× SDPA` alone)** | `f32` | **`8.07 ms`** (`0.67 ms`/layer) | — | `12` | — |
| **Tiled Flash-SDPA (full tile)** | `f32` | **`38.27 ms`** | `39.39 ms` | `148` | **`3.50×`** |
| **Tiled Flash-SDPA (full tile)** | `i8` (W8A32 NAX) | **`24.04 ms`** | `24.90 ms` | `148` | **`5.58×`** |
| **Tiled Flash-SDPA (full tile)** | **`i8-nax16` (W8A16 NAX)** | **`14.91 ms`** | **`15.84 ms`** | `221` | **`8.99×`** |

---

## 2. Pure-Zig `SmolVLM` -> `RFRT` v2 Checkpoints (`zig build convert-vlm`)

Both checkpoints were imported directly from Apache-2.0 Hugging Face `.safetensors` weights into gitignored `zig-out/models/` (`is_synthetic_fixture = false`, `FLAG_HAS_VISION_TOWER`, `injection_level = 1`, `WeightGroup.vision_tower = 3`), expanding vocabulary `49,152 -> 49,280` (`+128` multimodal rows, including `<image>` ID `49190`) with verbatim base rows and exact ridge-regularized Cholesky projection into `enc_embed`:

| Metric (`refract inspect`) | `SmolVLM-PHOTON-256M-L2-U7` | `SmolVLM-PHOTON-500M-L2-U8` |
|---|---:|---:|
| Base LM Checkpoint | `smolphoton-135m-nax-distilled.rfrt` | `smolphoton-360m-nax-distilled.rfrt` |
| Vision + Connector Source | `SmolVLM-256M-Instruct` (`d039ab0d`) | `SmolVLM-500M-Instruct` (`753c1752`) |
| Format / Validation | `RFRT v2` / **`VALID`** (`is_synthetic_fixture=false`) | `RFRT v2` / **`VALID`** (`is_synthetic_fixture=false`) |
| Vocabulary (`enc_embed` Ridge RMSE) | `49,152 -> 49,280` (`RMSE = 0.039246`) | `49,152 -> 49,280` (`RMSE = 0.024605`) |
| Vision Tower (`WeightGroup = 3`) | `93,510,912` params (`198` tensors, `374.04 MB`) | `98,229,504` params (`198` tensors, `392.92 MB`) |
| Lower Encoder (`WeightGroup = 0`) | `31,877,568` params (`65` tensors, `127.51 MB`) | `90,486,720` params (`74` tensors, `361.95 MB`) |
| Core Decode (`WeightGroup = 1+2`) | `133,774,272` params (`202` tensors, `535.10 MB`) | `337,978,560` params (`229` tensors, `1,351.91 MB`) |
| **Total Parameters / Tensors** | **`259,162,752`** (`465` tensors) | **`526,694,784`** (`501` tensors) |
| Checkpoint File Size (`FP32`) | `1,036,682,784 B` (`988.66 MiB`) | `2,106,813,536 B` (`2,009.21 MiB`) |
| Whole-File SHA-256 | `628168056cb99332...3356a971d587` | `84bd3f4b2fd1b07b...c7fc674edd097e2` |

---

## 3. Live Standalone CLI Verification on Apple M5 Max (`refract generate --image`)

Command shape (pure-Zig generated `512×512` geometric PNGs in gitignored `zig-out/models/`):
```sh
./zig-out/bin/refract generate \
  --model zig-out/models/smolvlm-photon-{256m,500m}.rfrt \
  --image zig-out/models/test_pattern_red_stripes.png \
  --tokenizer zig-out/hf-cache/SmolVLM-{256M,500M}/tokenizer.json \
  --prompt "Describe this image:" \
  --mode recgen --backend metal --quant <f32|i8|i8-nax16> \
  --max-tokens 32 --release-lower-encoders --stats
```

### Live Performance & Dual Post-Prefill GPU Driver Release (`[MTLDevice currentAllocatedSize]`)

| Model | Quant | TTFT (ms) | Decode (tok/s) | Vision Dispatches (`pre/dec`) | Lower Enc Decode Dispatches | Live GPU Driver Drop (`before -> after`) | Total Freed (Driver) | Steady-State Live GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`256M`** (`259.2M`) | `f32` | `94.79` | `293.3` | `148 / 0` | **`0`** | `1,065.45 MB -> 541.87 MB` | **`-499.3 MiB`** (`-49.1%`) | `516.8 MiB` |
| **`256M`** (`259.2M`) | `i8` | `42.94` | `829.6` | `148 / 0` | **`0`** | `400.16 MB -> 226.44 MB` | **`-165.7 MiB`** (`-43.4%`) | **`216.0 MiB`** |
| **`256M`** (`259.2M`) | `i8-nax16` | **`30.91`** | `493.0`–`633.6` | `221 / 0` | **`0`** | `400.18 MB -> 226.46 MB` | **`-165.7 MiB`** (`-43.4%`) | **`216.0 MiB`** |
| **`500M`** (`526.7M`) | `f32` | `96.21` | `181.9` | `148 / 0` | **`0`** | `2,160.75 MB -> 1,363.94 MB` | **`-759.9 MiB`** (`-36.9%`) | `1,300.8 MiB` |
| **`500M`** (`526.7M`) | `i8` | `66.60` | `326.9` | `148 / 0` | **`0`** | `764.46 MB -> 493.14 MB` | **`-258.8 MiB`** (`-35.5%`) | **`470.3 MiB`** |
| **`500M`** (`526.7M`) | `i8-nax16` | **`37.97`**–`47.81` | **`425.7`–`571.3`** | `221 / 0` | **`0`** | `764.49 MB -> 493.17 MB` | **`-258.8 MiB`** (`-35.5%`) | **`470.3 MiB`** |

*Exact dual-release breakdown on `500M i8-nax16`:* `vision_alloc_freed = 103,071,744 B` (`98.30 MiB`) + `lower_weights_freed = 126,304,256 B` (`120.45 MiB`) + `lower_session_freed = 41,958,400 B` (`40.01 MiB`) = **`271,334,400 B` (`258.76 MiB`)** reclaimed immediately after prefill, matching live `[MTLDevice currentAllocatedSize]` drop (`764,493,824 -> 493,174,784 B`) to within 16 KiB!

### Visual Sensitivity Verification (Two Distinct `512×512` PNG Inputs, Identical Prompt `"Describe this image:"`)

- **`SmolVLM-PHOTON-256M` (`i8-nax16`):**
  - `test_pattern_red_stripes.png`: `"- 1 the study of the the study of the the study of the the world’s the world’s the world’s the world’s"`
  - `test_pattern_blue_checker.png`: `"- 1 the study of the the study of the the study of the, the researchers found the world’s the world’s the most common,"`
- **`SmolVLM-PHOTON-500M` (`i8-nax16`):**
  - `test_pattern_red_stripes.png`: `"\n- 1 the 19 the 19 the 19 the 19 the 19 the 19 the 19"`
  - `test_pattern_blue_checker.png`: `" 200 the 20 the 19, and the most the 19 the 19 the 19 the 19"`
- *(Unit test `tests/vision_v4_v5_test.zig` also directly asserts `max_abs_diff(logits_img_a, logits_img_b) > 1e-3` on Apple Silicon Metal.)*

---

## 4. `MultimodalBudget` (`V5`) Multi-Frame Video & Concurrency Accounting

Implemented `MultimodalBudget` in [`src/scheduler/budget.zig`](../src/scheduler/budget.zig) and verified in [`tests/vision_v4_v5_test.zig`](../tests/vision_v4_v5_test.zig):
- **Exact `64.0×` Patch-to-`KV^(2)` Compression:** `1,024` patches/frame (`512×512`, `p=16`) -> `64` Level-1 tokens (`4×4` merge) -> **`16` Level-2 `KV^(2)` slots** (`C_2 = 4`). Scales cleanly from `1` image (`16` visual slots) to `5`-tile AnyRes (`80` visual slots) to `64`-frame video (`1,024` visual slots + `256` text slots = `1,280` total `KV^(2)` slots).
- **$O(1)$ Local Decoder KV Invariance:** `kv_dec_local_logical_bytes` remains strictly constant across `1`, `5`, and `64` frames.
- **Dual-Release Multi-Session Video Capacity:** Verified `c = 1`, `c = 8`, and `c = 32` concurrent 64-frame video + 4K text sessions fit comfortably inside Apple M5 Max's 80% working-set budget (`86 GiB`) for both `SmolVLM-PHOTON-256M` and `SmolVLM-PHOTON-500M`, while tight budgets (`64 MiB`) cleanly reject oversized concurrency.

---

## 5. Next Steps (Post-V5 Multimodal Distillation)

1. Run Stage-1 frozen-ViT/frozen-LM projector + `chunker[2]` + `+128` special-token KL alignment against the dense `SmolVLM-256M/500M` teachers on permissive Apache-2.0/CC-BY image-text captions.
2. Run Stage-2 frozen-ViT joint multimodal PHOTON distillation ($\mathcal{L}_{\text{token}} + \mathcal{L}_{\text{KL}} + \alpha \mathcal{L}_{\text{rec}}$) to achieve fluent VQA/captioning while keeping `HierGen`-vs-`RecGen` multimodal drift minimal.
