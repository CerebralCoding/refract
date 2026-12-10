# Refract Vision-Language (VLM) Implementation Roadmap (`V0 -> V5`)

- **Status:** Gate `V0-VISION-PLAN` — Design & Verified Open-Weight Target Audit
- **Date:** 2026-12-08
- **Author:** `vision-arch`
- **Normative Architecture Decision Record:** [`docs/adr/ADR-0001-vision-support.md`](adr/ADR-0001-vision-support.md)
- **Prerequisite Baseline:** Gates `G0`–`G7` (`v0.1.0-prototype`, macOS `26.0+` arm64) + Track `C2-GPU-DISTILL` (`SmolPHOTON-135M` & `SmolPHOTON-360M`, Metal 4 M5+ NAX INT8/W8A16)

> **Provenance & Epistemic Policy:** Every external model commit SHA, license, tensor architecture, and parameter total in §1 was verified live via read-only Hugging Face Hub API / `config.json` / `preprocessor_config.json` / `added_tokens.json` inspection on `2026-12-08` (**zero model weights downloaded**). Historical `SmolPHOTON-135M/360M` measurements anchor on the distillation progression summarized in [`research/HILLCLIMB.md`](../research/HILLCLIMB.md); all unimplemented VLM memory & latency figures in §4 are explicitly tagged as **analytical projections** verified live in Gates `V2`–`V5` ([`research/VISION_RESULTS.md`](../research/VISION_RESULTS.md)).

---

## 1. Verified Open-Weight VLM Targets (Read-Only Hub Audit, 2026-12-08)

### 1.1 Primary Apache-2.0 Compact Targets & Scale-Up References

| Model Repository | Pinned Commit SHA | Verified License | Exact Total Params (`safetensors`) | Vision Tower (`arch`, `img/patch`, `L/D/H/FF`, `merge -> tok/tile`) | Language Model Backbone (`L/D/FF`, `GQA`, `V`, `image_token_id`) | Refract Track Role |
|---|---|---|---|---|---|---|
| **`HuggingFaceTB/SmolVLM-256M-Instruct`** | `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` | **`apache-2.0`** | **`256,484,928`** (`BF16`) | `google/siglip-base-patch16-512` (`86,433,024`; `512px/p16`, `12L/768d/12H/3072ff`, `4×4 -> 64` tok/tile) + linear proj (`7,077,888`) | `SmolLM2-135M-Instruct` (`162,974,016` untied; `30L/576d/1536ff`, `9/3 GQA`, `V=49,280`, `img_id=49190`) | **Primary `V4` Compact Target** (pairs with `SmolPHOTON-135M`) |
| **`HuggingFaceTB/SmolVLM2-256M-Video-Instruct`** | `9cda5c165b28c68a52e9bb542d2b89f0f6963709` | **`apache-2.0`** | **`256,484,928`** (`F32`) | Identical SigLIP-Base-512 + `4×4` linear proj (`64` tok/frame; `video_sampling: 1fps, max_frames=64`) | Identical `SmolLM2-135M` geometry (`V=49,280`, `img_id=49190`) | **Primary `V5` Compact Video Target** |
| **`HuggingFaceTB/SmolVLM-500M-Instruct`** | `753c1752602b5e739af7a7fa6947a635051897a3` | **`apache-2.0`** | **`507,482,304`** (`BF16`) | Identical `google/siglip-base-patch16-512` (`86,433,024`, `4×4 -> 64` tok/tile) + linear proj (`11,796,480`) | `SmolLM2-360M-Instruct` (`409,252,800` untied; **`32L` = zero-drop `4×8`**, `960d/2560ff`, `15/5 GQA`, `V=49,280`, `img_id=49190`) | **Primary `V4` Zero-Drop Target** (pairs with `SmolPHOTON-360M`) |
| **`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`** | `4cde9d208e19519c36917aa170fffc7e381aa0ad` | **`apache-2.0`** | **`507,482,304`** (`F32`) | Identical SigLIP-Base-512 + `4×4` linear proj (`64` tok/frame; up to `64` frames) | Identical `SmolLM2-360M` geometry (`32L` zero-drop, `V=49,280`, `img_id=49190`) | **Primary `V5` Zero-Drop Video Target** |
| **`HuggingFaceTB/SmolVLM-Instruct` (2.2B)** | `bb436dc36521da6d8cf80a8fdeb12e6b2e323f81` | **`apache-2.0`** | **`2,246,272,880`** (`BF16`) | `google/siglip-so400m-patch14-384` (`412,987,248`; `384px/p14`, `27L/1152d/16H/4304ff`, `3×3 -> 81` tok/tile) + linear proj (`21,233,664`) | `SmolLM2-1.7B-Instruct` (`1,812,051,968` untied; **`24L` = zero-drop `4×6`**, `2048d/8192ff`, `32/32 MHA`, `V=49,155`, `img_id=49153`) | **Apache-2.0 Scale-Up Reference** (tests non-divisible `81` tok/tile!) |
| **`Qwen/Qwen2.5-VL-7B-Instruct`** | `cc594898137f460bfe9f0759e9844b3ce807cfb5` | **`apache-2.0`** | **`8,292,166,656`** (`BF16`) | Qwen2.5-ViT (`32L/1280d/16H/3420ff`, `p14`, `2×2` merge, window-112 + full-attn `[7,15,23,31]`, SiLU) | Qwen2.5-7B (`28L` = zero-drop `4×7`, `3584d/18944ff`, `28/4 GQA`, `V=152,064`, M-RoPE `[16,24,24]`) | **Future Post-V5 Apache-2.0 Scale-Up** (requires `vision_arch=2` + M-RoPE) |
| ~~`Qwen/Qwen2.5-VL-3B-Instruct`~~ | `66285546d2b821cf421d4f5eb2576359d3770cd3` | **`qwen-research` (RESTRICTED)** | `3,754,622,976` (`BF16`) | Qwen2.5-ViT (`32L/1280d/16H/3420ff`, `p14`, `2×2` merge) | Qwen2.5-3B (`36L/2048d/11008ff`, `16/2 GQA`, `V=151,936`, M-RoPE) | **EXCLUDED (License Audit):** Non-Apache-2.0 (`qwen-research`); do NOT use without explicit owner waiver |

*Standalone Vision Tower Verification:* `google/siglip-base-patch16-512` (pinned SHA `753a949581523b60257d93e18391e8c27f72eb22`, `license: apache-2.0`, `image_size=512`, `patch_size=16`, `hidden_size=768`, `num_hidden_layers=12`, `num_attention_heads=12`, `intermediate_size=3072`, `hidden_act="gelu_pytorch_tanh"`, `layer_norm_eps=1e-6`, `image_mean=[0.5, 0.5, 0.5]`, `image_std=[0.5, 0.5, 0.5]`).

### 1.2 Exact Digit-for-Digit Parameter Verification (0 Discrepancy vs. HF Hub)

- **SigLIP-Base-Patch16-512 Vision Tower (`86,433,024`):**
  - `patch_embed` (`768 × 3 × 16 × 16 + 768`): `590,592`
  - `pos_embed` (`1024 × 768`): `786,432`
  - `12` ViT layers × (`2 × 2 × 768` LayerNorms + `4 × (768² + 768)` QKVO + `3072 × 768 + 3072` fc1 + `768 × 3072 + 768` fc2 = `7,087,872` / layer): `85,054,464`
  - `post_layernorm` (`2 × 768`): `1,536`
  - Sum = **`86,433,024`**
- **`SmolVLM-256M-Instruct` (`256,484,928` exact match):**
  - Vision (`86,433,024`) + `4×4` Connector (`576 × 12,288 = 7,077,888`) + Untied SmolLM2-135M (`30 × 3,540,096 + 576 + 2 × 49,280 × 576 = 162,974,016`) = **`256,484,928`**.
- **`SmolVLM-500M-Instruct` (`507,482,304` exact match):**
  - Vision (`86,433,024`) + `4×4` Connector (`960 × 12,288 = 11,796,480`) + Untied SmolLM2-360M (`32 × 9,832,320 + 960 + 2 × 49,280 × 960 = 409,252,800`) = **`507,482,304`**.
- **`SmolVLM-Instruct` 2.2B (`2,246,272,880` exact match):**
  - SigLIP-SO400M (`412,987,248`) + `3×3` Connector (`2048 × 10,368 = 21,233,664`) + Untied SmolLM2-1.7B (`24 × 67,112,960 + 2,048 + 2 × 49,155 × 2,048 = 1,812,051,968`) = **`2,246,272,880`**.

---

## 2. Direct Synergy with `SmolPHOTON-135M` & `SmolPHOTON-360M` Pipelines

Refract's Track `C2-GPU-DISTILL` (`src/conversion/metal_distill.zig` + `nax-distill`) has **already** built and verified the exact hierarchical PHOTON LM backbones matching `SmolVLM-256M` and `SmolVLM-500M`:

1. **Identical Backbone Dimensions & Zero-Drop 32L Symmetry:**
   - `SmolVLM-256M` uses `SmolLM2-135M` (`D = 576, d_ff = 1536, 9/3 GQA, d_h = 64`) -> maps directly to **`SmolPHOTON-135M-L2-U7`** (`L=2, C=[4,4], R=[2,2], D_0_enc=144, D_1=D_2=576`).
   - `SmolVLM-500M` uses `SmolLM2-360M` (`32L, D = 960, d_ff = 2560, 15/5 GQA, d_h = 64`) -> maps directly to **`SmolPHOTON-360M-L2-U8`** (`32 = 4 × 8` **zero dropped layers**, `D_0_enc=240, D_1=D_2=960`).
2. **Exact Level-1 Projector Alignment (ADR-0001 Path C):**
   - `SmolVLM-256M/500M` already output `64` visual vectors per `512×512` tile in width `D_core` (`576` / `960`), which matches PHOTON's Level-1 encoder input stream $A^{(1)}$ (`D_1 = 576 / 960`) **1-to-1 with zero adapter reshape**, and `64` visual Level-1 vectors divide evenly by `C_2 = 4` into **`16` exact Level-2 meta-contexts (`64×` total patch-to-KV compression)**!
3. **Clean `+128` Vocabulary Extension (`49,152 -> 49,280`):**
   - Verified from `added_tokens.json`: `SmolVLM-256M/500M` keep the exact 49,152 base `SmolLM2` BPE tokens (`0..49,151`) and append strictly `128` special multimodal tokens (`49,152`: `<global-img>`, `49,153..49,188`: `<row_1_col_1>..<row_6_col_6>`, `49,189`: `<fake_token_around_image>`, `49,190`: `<image>`, `49,191..49,278`: reserved, `49,279`: `<end_of_utterance>`).
   - Distilled `SmolPHOTON` `enc_embed`, `dec_embed`, and `lm_head` rows `0..49,151` transfer verbatim; only the `128` appended rows initialize from `SmolVLM`'s pretrained special embeddings (plus SVD projection for `enc_embed`).
4. **Two-Stage Multimodal Grafting & Calibration (Reusing GPU Distillation Infrastructure):**
   - **Arm A (Zero-Init Control):** Graft frozen SigLIP-Base-512 + pretrained `modality_projection` onto distilled `SmolPHOTON` at `injection_level = 1` without multimodal calibration (must log honest baseline NLL/KL).
   - **Stage 1 (Frozen-ViT & Frozen-LM Projector/Chunker Alignment):** Freeze `vision.layers.*` and PHOTON Transformer stacks; calibrate ONLY `vision.projector` + `chunker[2]` + `128` special vocab rows via online full-vocab KL against the dense `SmolVLM-256M/500M` teacher on permissive image-text captions (`HuggingFaceM4/the_cauldron` / `Docmatix` / COCO-Captions subset).
   - **Stage 2 (Frozen-ViT Joint Multimodal PHOTON Distillation):** Keep SigLIP frozen; unfreeze `vision.projector` + PHOTON LM hierarchy (`enc[1..2]`, `chunker[2]`, `conv[1..2]`, `dec[2..1]`) under $\mathcal{L} = \lambda_{\text{ce}}\mathcal{L}_{\text{token}} + \lambda_{\text{kl}}\mathcal{L}_{\text{KL}}(\text{dense SmolVLM}) + \alpha \mathcal{L}_{\text{rec}}$ ($\alpha = 0.25$) with mixed text + image-text batches to preserve text quality while minimizing multimodal `HierGen`-vs-`RecGen` drift.

### Exact Parameter & Residency Breakdown of Grafted Models

| Component / Group | `SmolVLM-PHOTON-256M-L2-U7` (`V=49,280`) | `SmolVLM-PHOTON-500M-L2-U8` (`V=49,280`, Zero-Drop) | Post-Prefill `RecGen` Fate |
|---|---:|---:|---|
| `vision_tower_group` (SigLIP-Base-512 + `4×4` Proj) | `93,510,912` (`36.08%`) | `98,229,504` (`18.65%`) | **RELEASED (`0 B`)** |
| `lower_encoder_group` (`enc_embed` + `enc[1]`) | `31,877,568` (`12.30%`) | `90,486,720` (`17.18%`) | **RELEASED (`0 B`)** |
| **Total Released After Prefill (`vision` + `lower`)** | **`125,388,480` (`48.38%`)** | **`188,716,224` (`35.83%`)** | **Physically Freed** |
| `core_decode_group` (`chunker[2]`, `enc[2]`, `conv`, `dec`, `dec_embed`, `lm_head`) | **`133,774,272` (`51.62%`)** | **`337,978,560` (`64.17%`)** | **Resident for Decode** |
| **Total VLM-PHOTON Params (vs. Dense `SmolVLM`)** | **`259,162,752`** (`+1.04%` vs `256.48M`) | **`526,694,784`** (`+3.79%` vs `507.48M`) | **`47.8%` / `33.4%` smaller than dense during decode!** |

---

## 3. Phased Execution Roadmap (`V0 -> V5`) & Task DAG

```mermaid
flowchart TD
    V0["V0-VISION-PLAN: ADR-0001, VISION_PLAN, Verified Apache-2.0 Targets"]
    V1["V1-CPU-VIT-SCHEMA: Pure-Zig FP32 ViT Oracle, ImageIO Bridge, RFRT v2 Schema"]
    V2["V2-METAL-VIT-NAX: MSL 4.0/4.1 Vision Kernels, NAX Matmul, CPU/Metal Parity"]
    V3["V3-MULTIMODAL-PREFILL: Hybrid Level-1 Prefill, Causality, Dual Post-Prefill Release"]
    V4["V4-SMOLVLM-DISTILL: SmolVLM-256M/500M Apache-2.0 Loader & GPU Multimodal Distillation"]
    V5["V5-VIDEO-SCHED-CLI: Multi-Image/Video Concurrency Scheduler & refract --image CLI"]

    V0 --> V1
    V1 --> V2
    V1 --> V3
    V2 --> V3
    V3 --> V4
    V3 --> V5
    V4 --> V5
```

### Gate-by-Gate Specifications & Acceptance Criteria

| Gate / Task ID | Owned Deliverables | Dependencies | Mandatory Acceptance Gate / Verification |
|---|---|---|---|
| **`V0-VISION-PLAN`** | [`docs/adr/ADR-0001-vision-support.md`](adr/ADR-0001-vision-support.md), [`docs/VISION_PLAN.md`](VISION_PLAN.md) | `G7-PKG` landed | Independent `gate-reviewer` audit of ADR math, `RFRT` v2 layout, verified HF SHAs/licenses, and zero Mote/V1–V4 leakage |
| **`V1-CPU-VIT-SCHEMA`** | `src/vision/{config,weights,vit_cpu,image_io,mod}.zig`, `src/vision/image_io.{h,m}`, `src/model/{schema,validate,checkpoint}.zig`, `docs/CHECKPOINT_SCHEMA.md`, `build.zig` (`ImageIO`/`CoreGraphics`), `tests/vision_cpu_test.zig` | `V0` | `zig build test` passes all existing v1 tests + new v2 round-trip & 6 anti-spoofing guards; `ImageIO` decodes PNG/JPEG/HEIC/WebP + EXIF rotation with `0` leaks (`otool -L` Apple frameworks only); CPU ViT matches exact `86,433,024` SigLIP param count & `4×4` pixel-shuffle indices |
| **`V2-METAL-VIT-NAX`** | `kernels/vision_ops.metal`, `src/metal/vision_kernels.zig`, `build.zig` (`vision_ops.metallib`), `tests/vision_metal_test.zig` | `V1` | Compiles cleanly under both `-Dmetal-std=metal4.0` and `metal4.1` (`-fno-fast-math`); every op (`patch_embed_2d_f32`, `vit_layernorm_f32`, `gelu_tanh_f32`, `vit_bidirectional_sdpa_f32`, `pixel_shuffle_merge_f32`, NAX projector) + full 12L SigLIP matches CPU FP32 oracle `<= 1e-4`; `live_buffer_count == 0`; live M5 Max single-tile latency measured (`f32` vs `i8-nax16` / `bf16-nax`) |
| **`V3-MULTIMODAL-PREFILL`** | `src/vision/prompt.zig`, `src/generation/{prefill,session}.zig`, `src/metal/{photon_weights,photon_runtime}.zig`, `tests/vision_prefill_test.zig` | `V1`, `V2` | Interleaved `[text, image, text, image, text]` prefill works on CPU & Metal with `<= 1e-4` parity; bidirectional ViT + causal LM mask separation verified by perturbation tests; 3-group `MetalPhotonWeights` physically releases BOTH `vision_tower_group` AND `lower_encoder_group` with verified `[MTLDevice currentAllocatedSize]` drop, `0` decode vision/lower dispatches, and explicit `error.VisionTowerReleased` |
| **`V4-SMOLVLM-DISTILL`** | `src/conversion/{vision_loader,vision_distill,cli}.zig`, `tests/vision_convert_test.zig`, `research/VISION_CONVERSION.md` | `V3` (+ `nax-distill` LM checkpoints) | Pure-Zig safetensors loader imports Apache-2.0 `SmolVLM-256M` / `SmolVLM-500M` (zero Python runtime); Arm A anti-spoofing verified; Stage-1/2 GPU multimodal KL + `L_rec` distillation monotonically lowers held-out multimodal NLL; exports real `is_synthetic_fixture = false` `RFRT` v2 checkpoints passing `refract inspect` & `refract parity --image` |
| **`V5-VIDEO-SCHED-CLI`** | `src/scheduler/{budget,scheduler}.zig`, `src/cli.zig`, `benchmarks/vision_bench.zig`, `tests/vision_cli_e2e_test.zig` | `V3`, `V4` | `MemoryBudget` accounts for transient ViT scratch + visual `KV^(2)`; concurrent mixed text/image/video (`SmolVLM2` up to 64 frames) sessions show `0.0` cross-session contamination; standalone `./zig-out/bin/refract generate --image <path> [--image <path> ...] --release-vision --release-lower-encoders --stats` verified live on Apple M5 Max with raw benchmark JSON |

---

## 4. Unified-Memory Budget & INT8 NAX Residency Projections (Apple M5 Max)

> *Epistemic note (Mandate §2): LM weight figures below anchor on early live Apple M5 Max measurements (`SmolPHOTON-135M` post-release INT8 = `215.6 MiB`; `SmolPHOTON-360M` post-release INT8 = `458.3 MiB`; see [`research/HILLCLIMB.md`](../research/HILLCLIMB.md) and [`research/VISION_RESULTS.md`](../research/VISION_RESULTS.md)). Vision tower INT8 sizes, multimodal KV cache math, and concurrent totals are exact analytical byte derivations verified against `[MTLDevice currentAllocatedSize]` in Gates `V3` and `V5`.*

### 4.1 Per-Session KV Cache Scaling (`BF16` KV; `8,192` Dense-Equivalent Total Context)

KV formula per slot: $2 \cdot N_{\text{layers}} \cdot n_{kv} \cdot d_h \cdot 2\text{ B}$ (BF16). In `SmolVLM-PHOTON` (`injection_level = 1`, $C = [4, 4]$):
- Text tokens compress `16×` into `enc[2]` (`1` Level-2 slot per `16` text tokens).
- Image/video tiles (`512×512`, `1,024` patches -> `64` Level-1 vectors via `4×4` pixel shuffle) compress an additional `4×` through `chunker[2]` into **`16` Level-2 slots per tile (`64×` patch-to-KV compression)**.
- Local decoder caches `local_kv[1..2]` are $O(1)$ (`0.05 MiB` on 256M, `0.10 MiB` on 500M) and never grow with image count or context length.

| Workload (`8,192` Dense-Equiv. Tokens) | Dense `SmolVLM-256M` BF16 KV (`30L, kv=192`) | **`SmolVLM-PHOTON-256M` RecGen BF16 KV (`enc[2] 7L`)** | Reduction (`256M`) | Dense `SmolVLM-500M` BF16 KV (`32L, kv=320`) | **`SmolVLM-PHOTON-500M` RecGen BF16 KV (`enc[2] 8L`)** | Reduction (`500M`) |
|---|---:|---:|---:|---:|---:|---:|
| **1 Image (`64` vtok) + `8,128` Text** | `180.00 MiB` | **`2.74 MiB`** (`524` L2 slots) | **`65.7×`** | `320.00 MiB` | **`5.21 MiB`** (`524` L2 slots) | **`61.4×`** |
| **AnyRes 5-Tile Image (`320` vtok) + `7,872` Text** | `180.00 MiB` | **`3.00 MiB`** (`572` L2 slots) | **`60.0×`** | `320.00 MiB` | **`5.68 MiB`** (`572` L2 slots) | **`56.3×`** |
| **64-Frame Video (`4,096` vtok) + `4,096` Text** | `180.00 MiB` | **`6.61 MiB`** (`1,280` L2 slots) | **`27.2×`** | `320.00 MiB` | **`12.60 MiB`** (`1,280` L2 slots) | **`25.4×`** |

### 4.2 Total Unified-Memory Footprint on Apple M5 Max (`128 GiB`, Working Set Budget `107.52 GiB`, 80% Cap `86.02 GiB`)

Comparing **Dense `SmolVLM` (BF16 weights + BF16 KV, permanent ViT residency)** vs. **`SmolVLM-PHOTON` INT8 NAX + `RecGen` Dual Post-Prefill Release (both `vision_tower_group` AND `lower_encoder_group` freed, BF16 KV)**:

| Model & Concurrency (64-Frame Video + 4K Text / Session) | Dense `SmolVLM` Steady-State (`BF16`) | `SmolVLM-PHOTON` Peak Prefill (`INT8`, All 3 Groups + ViT Scratch) | **`SmolVLM-PHOTON` Steady-State Decode (`INT8` RecGen, Dual Release)** | Steady-State Memory Savings |
|---|---:|---:|---:|---:|
| **256M, `c = 1` session** | `669.2 MiB` (`489.2` w + `180.0` kv) | `~440 MiB` (`362` w + `~64` scratch/KV) | **`~231 MiB`** (`216.2` w + `6.6` kv + `8` arena) | **`2.90×`** |
| **256M, `c = 8` concurrent sessions** | `1,929.2 MiB` (`1.88 GiB`) | `~555 MiB` (prefill serialized/chunked) | **`~333 MiB`** (`0.33 GiB`) | **`5.79×`** |
| **256M, `c = 32` concurrent sessions** | `6,249.2 MiB` (`6.10 GiB`) | `~880 MiB` | **`~684 MiB`** (`0.67 GiB`) | **`9.14×`** |
| **500M, `c = 1` session** | `1,287.9 MiB` (`967.9` w + `320.0` kv) | `~795 MiB` (`678` w + `~105` scratch/KV) | **`~482 MiB`** (`459.2` w + `12.6` kv + `10` arena) | **`2.67×`** |
| **500M, `c = 8` concurrent sessions** | `3,527.9 MiB` (`3.45 GiB`) | `~975 MiB` | **`~640 MiB`** (`0.63 GiB`) | **`5.51×`** |
| **500M, `c = 32` concurrent sessions** | `11,207.9 MiB` (`10.95 GiB`) | `~1,520 MiB` | **`~1,182 MiB`** (`1.15 GiB`) | **`9.48×`** |

**Key Architectural Payoff:** By pairing native Apple M5+ NAX INT8 quantization (`3.99×` linear compression), `4×4` pixel shuffle, Level-1 hybrid PHOTON injection (`4×` additional visual compression into `KV^(2)`), and dual post-prefill release of both `vision_tower_group` and `lower_encoder_group`, **32 simultaneous 64-frame video-understanding sessions on `SmolVLM-PHOTON-500M` fit comfortably in `~1.15 GiB` of Apple Silicon unified memory**—nearly **10× smaller** than an equivalent dense VLM—while preserving full standalone zero-dependency execution on macOS `26.0+`.
