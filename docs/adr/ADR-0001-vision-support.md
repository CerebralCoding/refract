# ADR-0001: Clean-Room Vision-Language (VLM) Support for Refract PHOTON

- **Status:** Proposed (Gate `V0-VISION-PLAN`, awaiting independent review & owner sign-off)
- **Date:** 2026-12-08
- **Author:** `vision-arch`
- **Task ID:** `V0-VISION-PLAN`
- **Target Platform:** macOS `26.0+` `arm64` / Apple Silicon (Zig `0.17.1`, Metal 4 / MSL `4.0`–`4.1`, M5+ NAX `MTLGPUFamilyApple10`)
- **Normative References:**
  - [`docs/PHOTON_SPEC.md`](../PHOTON_SPEC.md) (§2, §3, §5, §6)
  - [`docs/CHECKPOINT_SCHEMA.md`](../CHECKPOINT_SCHEMA.md) (`RFRT` v1)
  - [`docs/TENSOR_ABI.md`](../TENSOR_ABI.md) (§1–§3)
  - [`docs/PLAN.md`](../PLAN.md) (§3–§4)
  - [`docs/MANDATE.md`](../MANDATE.md) (§2, §4, §5, §8, §11, §12)
- **Companion Roadmap:** [`docs/VISION_PLAN.md`](../VISION_PLAN.md)

> **Clean-Room & Provenance Notice:** This ADR is independently authored for Refract's hierarchical PHOTON architecture. Per `docs/MANDATE.md` §4–§5, zero code, shaders, layouts, or Qwen3VL vision-tower assumptions from Mote (`E1`) or unofficial PHOTON repositories (`V1`–`V4`) were inspected or inherited. All external model metadata referenced in this ADR and `docs/VISION_PLAN.md` was verified read-only from public Apache-2.0 Hugging Face Hub API / `config.json` manifests (no weights downloaded).

---

## 1. Context & Trigger

Refract (`v0.1.0-prototype`, Gates `G0`–`G7` + Track `C2-GPU-DISTILL`) currently implements a pure-Zig + native-Metal hierarchical autoregressive **text-only** PHOTON engine supporting arbitrary depth $L \ge 1$, `HierGen` / `HierGenMeta` / `RecGen`, INT8 per-row M5+ NAX (`mpp::tensor_ops::matmul2d`) acceleration, multi-session concurrent scheduling, and physical post-prefill release of lower-encoder Metal weight buffers and KV caches (`PHOTON_SPEC.md` §6.5).

Adding native **Vision-Language Model (VLM)** inference—encoding still images, tiled high-resolution images, and multi-frame video sequences interleaved with text prompts—touches six cross-module contracts, triggering a formal ADR per `docs/PLAN.md` §4:

1. **PHOTON Prefill & Causality Contract (`docs/PHOTON_SPEC.md`):** Where visual embeddings enter the $L$-level hierarchy, how interleaved `[text, image, text, ...]` boundaries align with chunk strides $C_1 \dots C_L$, and how bidirectional ViT self-attention composes with strictly causal PHOTON encoders/decoders.
2. **Checkpoint Binary Schema (`docs/CHECKPOINT_SCHEMA.md`, `src/model/schema.zig`):** Extending `RFRT` v1 to backwards-compatible `RFRT` v2 with an optional `VisionHeader`, canonical vision tensor manifest, `WeightGroup.vision_tower`, and strict anti-spoofing checks.
3. **Residency & RecGen Release Contract (`src/metal/photon_weights.zig`, `src/metal/photon_runtime.zig`):** Extending the 2-group weight split (`lower_encoder_group`, `core_decode_group`) to a 3-group split adding physically releasable `vision_tower_group`.
4. **Native Image Decoding ABI (`src/vision/image_io.*`):** Adding a zero-third-party-dependency macOS `ImageIO` / `CoreGraphics` bridge without violating Mandate §2's minimal native-framework linkage policy.
5. **Custom Metal 4 / M5+ NAX Vision Kernels (`kernels/vision_ops.metal`):** Adding independently authored MSL 4.0/4.1 vision primitives (2D patch embedding, LayerNorm, tanh-GELU, bidirectional SDPA, pixel-shuffle spatial merge, and NAX linear projections).
6. **Scheduler Memory Budgeting & CLI (`src/scheduler/budget.zig`, `src/cli.zig`):** Accounting for transient ViT scratch + visual KV occupancy and exposing repeatable `--image <path>` / `--release-vision` flags.

---

## 2. Injection-Level Decision (Math & Contracts)

### 2.1 Candidate Architectural Paths

In an $L$-level PHOTON model (`PHOTON_SPEC.md` §2.2), an input prompt traverses five distinct representations:
$$t \xrightarrow{\text{enc\_embed}} X^{(0)} \in \mathbb{R}^{T \times D_0^{\text{enc}}} \xrightarrow{\mathcal{C}^{(1)}} A^{(1)} \in \mathbb{R}^{M_1 \times D_1} \xrightarrow{\mathcal{F}^{(1)}} X^{(1)} \xrightarrow{\mathcal{C}^{(2)}} \dots \xrightarrow{\mathcal{C}^{(L)}} A^{(L)} \in \mathbb{R}^{M_L \times D_L} \xrightarrow{\mathcal{F}^{(L)}} X^{(L)}.$$

Given an image tile decoded to $N_p = (H/P)(W/P)$ patches, encoded by a Vision Transformer into $V \in \mathbb{R}^{N_p \times D_v}$, and spatially merged by factor $s \times s$ into $N_v = N_p / s^2$ visual vectors of width $s^2 D_v$, three injection points into PHOTON are possible:

| Dimension / Criterion | **Path A: Level-0 Token-Stream Injection** (`injection_level = 0`) | **Path B: Direct Level-$L$ Coarse Latent Injection** (`injection_level = L`) | **Path C: Modality-Aligned Hybrid Prefill** (`injection_level = 1`, *Selected Default for $L \ge 2$*) |
|---|---|---|---|
| **Injection Stream & Width** | Replaces `<image>` slots in $X^{(0)}$ (width $D_0^{\text{enc}} = D_{\text{core}} / C_1$) | Injects directly into $A^{(L)}$ (width $D_L = D_{\text{core}}$) | Injects projected visual vectors directly into $A^{(1)}$ (width $D_1 = D_{\text{core}}$) |
| **Bottleneck vs. Pretrained VLM Projectors** | **Severe mismatch:** forces $s^2 D_v$ (`12,288`) through narrow $D_0^{\text{enc}}$ (`144` / `240`) before `concat`; cannot reuse pretrained `[D_core, s^2 D_v]` projectors | Width matches $D_{\text{core}}$, **but skips all $N_{\text{enc},1}$ layers of $\mathcal{F}^{(1)}$** (teacher layers `0..7` in `SmolPHOTON`), preventing low-level multimodal fusion | **Exact 1:1 width match (`D_1 = 576 / 960`)** with pretrained `SmolVLM` projectors; visual vectors enter $\mathcal{F}^{(1)}$ (teacher layers `0..7`) natively |
| **Prefill Compression & KV Cost per 512×512 Tile (`64` merged tokens)** | Runs $\mathcal{F}^{(1)}$ over `16` chunks (`64 / 4`) and $\mathcal{F}^{(2)}$ over `4` coarse chunks; requires a second projector if an image lands in an open `dec[1]` chunk | Runs only $\mathcal{F}^{(2)}$ over `64` coarse slots (`0` compression by $\mathcal{C}^{(2)}$ -> **4× larger `KV^(2)`** than Path C) or demands aggressive projector pooling | Runs $\mathcal{F}^{(1)}$ over `64` visual vectors, then $\mathcal{C}^{(2)}$ compresses `4×` into **`16` top-level `KV^(2)` slots** (**`64×`** total patch-to-KV compression from `1,024` patches!) |
| **Arbitrary Interleaved `[text, image, text, ...]` Prompts** | Simple token-index substitution, but trailing `<image>` leaks into `dec[1]` | Forces flushing/padding an entire meta-context ($B = 16$ tokens) before every image | Clean `C_1`-aligned flush before each image (`<= C_1 - 1 = 3` pad tokens max); **zero padding on trailing post-image text** |
| **Post-Prefill `RecGen` Residency Release** | Releases `vision_tower` + `lower_encoder` (`enc_embed`, `enc[1]`, `KV^(1)`) | Releases `vision_tower` + `lower_encoder` | Releases **`vision_tower` + `lower_encoder` (`enc_embed`, `enc[1]`, `KV^(1)`)**; all visual memory survives inside compact `KV^(2)` |

### 2.2 Normative Decision: Path C (Modality-Aligned Hybrid Prefill, `injection_level = 1` Default)

Refract adopts **Path C — Modality-Aligned Hybrid Prefill** as the normative multimodal prefill contract:

- **Default for $L \ge 2$ (`injection_level = 1`):** Projected visual vectors $V_{\text{proj}} \in \mathbb{R}^{N_v \times D_1}$ are injected directly into the **Level-1 encoder input stream $A^{(1)}$**, bypassing `enc_embed` and `chunker[1]` (which are text-token operators) while passing through $\mathcal{F}_\theta^{(1)}$, $\mathcal{C}_\theta^{(2)}$, $\mathcal{F}_\theta^{(2)}$, $\dots$, $\mathcal{F}_\theta^{(L)}$.
- **Configurable schema support for `injection_level` $\in \{0, 1, \dots, L\}$:**
  - `injection_level == 0` is permitted for $L = 1$ models or future native end-to-end PHOTON VLMs trained with $D_0^{\text{enc}}$ visual projectors (requiring $N_v$ visual vectors to occupy closed Level-1 chunks before generation begins; an image MUST NOT remain inside the active open `pending_tokens` window of $\mathcal{G}_\theta^{(1)}$).
  - `injection_level == L` is permitted for research ablations comparing coarse-only bypass against Level-1 injection.
  - Any `injection_level > num_levels` fails validation with `error.InvalidVisionConfig`.

### 2.3 Interleaved Prompt Representation & Exact Chunk-Boundary Alignment Rules

A multimodal prompt is represented explicitly as an ordered sequence of typed segments (never smuggled via untyped magic byte sequences):

```zig
pub const PromptSegment = union(enum) {
    text: []const u32,      // tokenized BPE/byte token IDs (must not contain raw unexpanded image_token_id)
    image: ImageInputRef,   // decoded/preprocessed tile tensor [num_tiles, 3, H, W]
};
```

Let a prompt decompose into alternating segments $[S_0, S_1, \dots, S_{K-1}]$ where the last image occurs at index $k_{\text{last}}$ (if no image is present, execution delegates verbatim to existing text-only `PHOTON_SPEC.md` §5.1 with bit-identical results).

**Exact Alignment Rules (`injection_level = 1`):**

1. **Pre-Image Text Segments ($k < k_{\text{last}}$, text length $t_k$):**
   - Partition text tokens into $q_1^{(k)} = \lfloor t_k / C_1 \rfloor$ full Level-1 chunks plus remainder $r_1^{(k)} = t_k \bmod C_1$.
   - If $r_1^{(k)} > 0$: **right-pad** strictly the single trailing open text chunk of segment $S_k$ with $p_k = C_1 - r_1^{(k)} \in [1, C_1 - 1]$ copies of `pad_token_id` (explicitly recorded in `GenerationTraceCounters.multimodal_align_pad_tokens += p_k`).
   - Encode the $\lceil t_k / C_1 \rceil$ closed chunks via `enc_embed` + $\mathcal{C}_\theta^{(1)}$ to produce $A^{(1)}_k \in \mathbb{R}^{\lceil t_k / C_1 \rceil \times D_1}$.
   - *Why right-pad closed pre-image text instead of left-padding?* Per `PHOTON_SPEC.md` §6.1, left-padding is forbidden because it shifts all subsequent chunk boundaries. Closing a pre-image text segment to a $C_1$ boundary guarantees that every visual vector starts on an exact Level-1 boundary with at most $C_1 - 1$ (`3`) explicit pad tokens, and never touches the post-image generation target alignment.
2. **Image Segments ($S_k = \text{image}$ with $T_{\text{tiles}}$ tiles, each producing $N_v = (H/P/s)^2$ vectors):**
   - Run the ViT independently per tile -> pixel-shuffle -> projector -> $A^{(1)}_k \in \mathbb{R}^{(T_{\text{tiles}} \cdot N_v) \times D_1}$.
   - Append $A^{(1)}_k$ contiguously to the Level-1 stream $A^{(1)}$.
   - *Divisibility across higher levels ($l \ge 2$):* `A^(1)` is a uniform stream of $D_1$-dimensional vectors. For `SmolVLM-256M`/`500M` ($N_v = 64$, $C_2 = 4$), every single tile produces $64 / 4 = 16$ **exact** Level-2 meta-contexts with zero remainder. For non-divisible tile counts (e.g., `SmolVLM-Instruct` 2.2B with $N_v = 81$, $C_2 = 4$), higher chunkers $\mathcal{C}_\theta^{(2 \dots L)}$ group consecutive Level-1 states seamlessly across the $A^{(1)}$ stream without inventing image-internal padding.
3. **Final Trailing Text Segment ($k > k_{\text{last}}$, length $t_{\text{tail}} \ge 0$):**
   - **Zero padding!** Encode only the $q_1^{(\text{tail})} = \lfloor t_{\text{tail}} / C_1 \rfloor$ complete Level-1 chunks into $A^{(1)}$; keep the $r_1 = t_{\text{tail}} \bmod C_1$ trailing tokens in `pending_tokens` for $\mathcal{G}_\theta^{(1)}$.
   - If $t_{\text{tail}} == 0$ (prompt ends immediately on an image), `pending_tokens` is empty ($r_1 = 0$) and $\mathcal{G}_\theta^{(1)}$ initializes directly from $U^{(1)}$ (`local_kv[1].len == R_1`) to emit the first generated token!
4. **Bottom-Up Hierarchical Prefill on Unified $A^{(1)}$ (`length M_1_total`):**
   - Run $\mathcal{F}_\theta^{(1)}$ once over all $M_{1,\text{total}}$ vectors in $A^{(1)}$ (populating `KV^(1)` of length $M_{1,\text{total}}$ and producing $X^{(1)}$).
   - For $l = 2 \dots L$: chunk the $q_l = \lfloor M_{l-1,\text{total}} / C_l \rfloor$ complete chunks of $X^{(l-1)}$ via $\mathcal{C}_\theta^{(l)}$ and run $\mathcal{F}_\theta^{(l)}$ (populating `KV^(l)` of length $q_l$), retaining trailing `open_enc_states[l]` of length $r_l = M_{l-1,\text{total}} \bmod C_l$.
   - Initialize open-chunk local decoders $\mathcal{G}_\theta^{(L \dots 1)}$ identically to `PHOTON_SPEC.md` §5.1 Step 2.
5. **Context Limit Enforcement (`T_max`):**
   - Effective Level-1 occupancy is $M_{1,\text{total}} = \sum_{\text{img}} (T_{\text{tiles}} \cdot N_v) + \sum_{\text{text}} q_1$. If $M_{1,\text{total}} > M_{1,\max} = \lfloor T_{\max} / C_1 \rfloor$, prefill MUST fail immediately with `error.ContextLengthExceeded` before allocating ViT/KV scratch.

### 2.4 Attention Mask Separation & Positional Indexing

| Stage | Attention Mask | Cross-Tile / Cross-Turn Isolation | Positional Encoding |
|---|---|---|---|
| **Vision Tower (`ViT`, $N_v$ layers)** | **Full Bidirectional** ($\mathcal{M}_{\text{vit}}[q, k] = 0\;\forall q, k \in [0, N_p)$) | **Strict block-diagonal isolation:** each $H \times W$ tile runs as an independent batch item (`batch = T_tiles`); tile $a$ NEVER attends to tile $b$ inside ViT | **Learned 2D Absolute** (`vision.pos_embed: [N_p, D_v]`, SigLIP default); optional `rope_2d` reserved in schema for future Qwen2.5-VL-class ViTs |
| **PHOTON Encoders ($\mathcal{F}_\theta^{(1 \dots L)}$)** | **Strict Lower-Triangular Causal** (`PHOTON_SPEC.md` §2.4) | Interleaved `[Text_0, Image_0, Text_1, Image_1, Text_2]` obeys strict chronological causality: `Text_0` cannot see `Image_0`; `Text_1` sees `Text_0 + Image_0`; `Image_1` sees `Text_0 + Image_0 + Text_1` | **Standard 1D Monotonic RoPE** over Level-$l$ positions `0 .. M_l - 1` (YaRN applies identically to encoder stacks only) |
| **PHOTON Decoders ($\mathcal{G}_\theta^{(1 \dots L)}$)** | **Chunk-Local Causal** (span $\le R_l + C_l - 1$) | Zero cross-chunk attention (`PHOTON_SPEC.md` §2.4) | **Chunk-Local 1D RoPE** `0 .. R_l + C_l - 2`, reset at every chunk boundary |

*Causality Justification:* Keeping $\mathcal{F}_\theta^{(1 \dots L)}$ strictly lower-triangular causal (rather than adding bidirectional visual blocks inside the LM encoder) is both mathematically clean and performance-optimal: the 12-layer SigLIP ViT has *already* computed 12 layers of dense 2D bidirectional spatial self-attention across all $1,024$ patches prior to pixel-shuffle. Preserving lower-triangular causality inside $\mathcal{F}_\theta^{(1 \dots L)}$ keeps Refract's existing KV caches, prefix sharing, and `PHOTON_SPEC.md` §2.5 causality invariants 100% intact.

### 2.5 Dual Post-Prefill Residency Release (RecGen Advantage)

A unique Apple Silicon advantage of combining a Vision Tower with PHOTON `RecGen` is **two-stage physical weight release**:

```text
  Prefill Phase (Active Metal Groups):
  ┌───────────────────────┐  ┌───────────────────────┐  ┌──────────────────────────────┐
  │  vision_tower_group   │  │  lower_encoder_group  │  │      core_decode_group       │
  │  SigLIP ViT + Proj    │─▶│  enc_embed + enc[1]   │─▶│ chunker[2] + enc[2] + KV^(2) │
  │  (+ ViT scratch buf)  │  │  (+ KV^(1))           │  │ conv[2,1] + dec[2,1] + head  │
  └───────────────────────┘  └───────────────────────┘  └──────────────────────────────┘
             │                          │
             ▼ RELEASED after prefill   ▼ RELEASED after prefill (RecGen)
             ✕ freed (0 B resident)     ✕ freed (0 B resident)

  Decode Phase (RecGen Steady-State Residency):
  ┌────────────────────────────────────────────────────────────────────────────────────┐
  │ ONLY core_decode_group + compressed KV^(2) (16 slots / 512px tile) + O(1) local_kv │
  └────────────────────────────────────────────────────────────────────────────────────┘
```

- **Residency Groups in `MetalPhotonWeights` (`src/metal/photon_weights.zig`):**
  1. `vision_tower_group: ?Buffer` (`WeightGroup.vision_tower`) — released via `releaseVisionTower()` once all active sessions finish multimodal prefill and have `retain_vision_for_multiturn == false`. Valid in **both** `HierGen` and `RecGen`!
  2. `lower_encoder_group: ?Buffer` (`WeightGroup.lower_encoder`) — released via existing `releaseLowerEncoders()` in `RecGen` when `retain_encoder_for_multiturn == false`.
  3. `core_decode_group: Buffer` (`WeightGroup.top_encoder` + `WeightGroup.decoder_and_head`) — remains GPU-resident for all token generation.
- **Zero Silent Reloads:** Attempting to encode a new image after `releaseVisionTower()` MUST fail explicitly with `error.VisionTowerReleased` (mirroring `error.LowerEncodersReleased`). Multi-turn image chat explicitly sets `retain_vision_for_multiturn = true` in `SessionConfig`.
- **Measured Verification (Mandate §11):** `MetalWeightsReleaseReport` is extended with `vision_tensor_bytes_released`, `vision_allocated_bytes_released`, and live `[MTLDevice currentAllocatedSize]` before/after drop.

---

## 3. `RFRT` v2 Checkpoint Schema Extension

### 3.1 Backwards-Compatible Binary Layout (`src/model/schema.zig`, `docs/CHECKPOINT_SCHEMA.md`)

`RFRT` v1 files (`format_version == 1`) remain 100% valid with zero behavioral changes. `RFRT` v2 (`format_version == 2`) adds an optional fixed **96-byte `VisionHeader`** (Section B2) gated by header flag bit 1:

- `FORMAT_VERSION_V1: u32 = 1`
- `FORMAT_VERSION_V2: u32 = 2`
- `FLAG_IS_SYNTHETIC_FIXTURE: u32 = 1 << 0` (`0x0000_0001`)
- `FLAG_HAS_VISION_TOWER: u32 = 1 << 1` (`0x0000_0002`, **valid ONLY when `format_version == 2`**)
- `KNOWN_FLAGS_MASK_V1 = 0x0000_0001`; `KNOWN_FLAGS_MASK_V2 = 0x0000_0003`

```text
+---------------------------------------------------------------+  offset 0
| Section A: Fixed File Header (128 bytes, format_version = 2)  |
+---------------------------------------------------------------+  offset 128 (= meta_offset)
| Section B1: Hierarchy Metadata (40 + 40 * L bytes)            |
+---------------------------------------------------------------+  offset 128 + 40 + 40*L
| Section B2: VisionHeader (96 bytes, present iff flag bit 1=1) |
+---------------------------------------------------------------+  offset table_offset
| Section C: Tensor Directory Table (table_size bytes)          |
+---------------------------------------------------------------+  64B zero pad
| Section D: 64-Byte Aligned Tensor Payload (payload_size B)    |
+---------------------------------------------------------------+  file_size - 32
| Section E: SHA-256 Digest Trailer (32 bytes, covers 0..end-32)|
+---------------------------------------------------------------+
```

When `format_version == 2` and `FLAG_HAS_VISION_TOWER == 0`, `meta_size == 40 + 40 * L` (text-only v2). When `FLAG_HAS_VISION_TOWER != 0`, `meta_size == 40 + 40 * L + 96`.

### 3.2 `VisionHeader` Binary Record (96 Bytes, All Little-Endian)

| Offset | Size | Type | Field | Normative Constraint |
|---:|---:|---|---|---|
| `0` | 4 | `u32` | `vision_arch` | `1 = siglip_vit` (V1–V4 target); `2 = qwen25_vit` (reserved, rejected until implemented); `0` or other -> `InvalidVisionConfig` |
| `4` | 4 | `u32` | `image_size` | `>= patch_size`; MUST satisfy `image_size % (patch_size * spatial_merge_size) == 0` |
| `8` | 4 | `u32` | `patch_size` | `>= 1` (e.g., `16` for SigLIP-Base-512, `14` for SigLIP-SO400M-384) |
| `12` | 4 | `u32` | `spatial_merge_size` | `>= 1` (e.g., `4` for 4×4 pixel shuffle, `3` for 3×3, `1` for no merge) |
| `16` | 4 | `u32` | `vision_hidden_dim` ($D_v$) | `>= 2`; MUST satisfy `vision_hidden_dim % vision_heads == 0` and `(vision_hidden_dim / vision_heads) % 2 == 0` |
| `20` | 4 | `u32` | `vision_layers` ($N_v$) | `>= 1` (e.g., `12` or `27`) |
| `24` | 4 | `u32` | `vision_heads` ($n_{h,v}$) | `>= 1` (e.g., `12` or `16`) |
| `28` | 4 | `u32` | `vision_mlp_dim` ($d_{\text{ff},v}$) | `>= 1` (e.g., `3072` or `4304`) |
| `32` | 4 | `u32` | `image_token_id` | MUST satisfy `image_token_id < vocab_size` (e.g., `49190`) |
| `36` | 4 | `f32` | `vision_norm_eps` | Finite and `> 0.0` (e.g., `1e-6`) |
| `40` | 1 | `u8` | `projector_type` | `0 = linear_no_bias` (SmolVLM/Idefics3), `1 = linear_bias`, `2 = mlp_gelu_2layer` |
| `41` | 1 | `u8` | `injection_level` | `0 <= injection_level <= num_levels` (`1` = Level-1 hybrid default) |
| `42` | 1 | `u8` | `vision_pos_mode` | `0 = learned_2d` (SigLIP), `1 = rope_2d` (reserved) |
| `43` | 1 | `u8` | `num_channels` | MUST equal `3` (RGB) |
| `44` | 4 | `u32` | `projector_hidden_dim` | MUST be `0` when `projector_type` is linear; `>= 1` when `mlp_gelu_2layer` |
| `48` | 12 | `[3]f32` | `image_mean` | Finite per-channel RGB mean (e.g., `[0.5, 0.5, 0.5]`) |
| `60` | 12 | `[3]f32` | `image_std` | Finite and strictly `> 0.0` per channel (e.g., `[0.5, 0.5, 0.5]`) |
| `72` | 4 | `u32` | `vision_start_token_id` | `0xFFFF_FFFF` if unused, else `< vocab_size` (e.g., `49189`) |
| `76` | 4 | `u32` | `vision_end_token_id` | `0xFFFF_FFFF` if unused, else `< vocab_size` |
| `80` | 16 | `[16]u8` | `reserved` | MUST be all `0x00` (`NonZeroPadding` / `InvalidVisionConfig`) |

*Self-contained normalization:* Embedding `image_mean` and `image_std` directly in `VisionHeader` eliminates any runtime dependency on external Hugging Face `preprocessor_config.json` files.

### 3.3 `WeightGroup` Extension & Canonical Vision Tensor Naming Table

Extend `WeightGroup` in `src/model/schema.zig`:

```zig
pub const WeightGroup = enum(u8) {
    lower_encoder = 0,
    top_encoder = 1,
    decoder_and_head = 2,
    vision_tower = 3,
};
```

Let $N_p = (\text{image\_size} / \text{patch\_size})^2$, $D_{\text{proj\_in}} = D_v \cdot \text{spatial\_merge\_size}^2$, and $D_{\text{proj\_out}} = D_0^{\text{enc}}$ if `injection_level == 0`, else $D_{\text{injection\_level}}$. Every tensor below belongs to `WeightGroup.vision_tower` and uses the checkpoint `dtype`:

| Canonical Name | Shape (Row-Major) | Presence Condition |
|---|---|---|
| `vision.patch_embed.weight` | `[D_v, 3, patch_size, patch_size]` | Always (when `FLAG_HAS_VISION_TOWER`) |
| `vision.patch_embed.bias` | `[D_v]` | Always |
| `vision.pos_embed.weight` | `[N_p, D_v]` | Present **iff** `vision_pos_mode == learned_2d` |
| `vision.layers.{i}.ln1.weight` | `[D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.ln1.bias` | `[D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.attn.w_q` | `[D_v, D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.attn.b_q` | `[D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.attn.w_k` | `[D_v, D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.attn.b_k` | `[D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.attn.w_v` | `[D_v, D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.attn.b_v` | `[D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.attn.w_o` | `[D_v, D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.attn.b_o` | `[D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.ln2.weight` | `[D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.ln2.bias` | `[D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.mlp.fc1.weight` | `[d_ff_v, D_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.mlp.fc1.bias` | `[d_ff_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.mlp.fc2.weight` | `[D_v, d_ff_v]` | For `i = 0 .. N_v - 1` |
| `vision.layers.{i}.mlp.fc2.bias` | `[D_v]` | For `i = 0 .. N_v - 1` |
| `vision.post_ln.weight` | `[D_v]` | Always |
| `vision.post_ln.bias` | `[D_v]` | Always |
| `vision.projector.weight` | `[D_proj_out, D_proj_in]` | Present **iff** `projector_type` is `linear_no_bias` or `linear_bias` |
| `vision.projector.bias` | `[D_proj_out]` | Present **iff** `projector_type == linear_bias` |
| `vision.projector.fc1.weight` / `.bias` | `[D_proj_hid, D_proj_in]` / `[D_proj_hid]` | Present **iff** `projector_type == mlp_gelu_2layer` |
| `vision.projector.fc2.weight` / `.bias` | `[D_proj_out, D_proj_hid]` / `[D_proj_out]` | Present **iff** `projector_type == mlp_gelu_2layer` |

*Exact count check:* For `siglip_vit` ($N_v = 12$, `learned_2d`, `linear_no_bias`): $3 + 12 \times 16 + 2 + 1 = 198$ vision tensors (`86,433,024 + D_proj_out * 12,288` parameters).

### 3.4 Strict Anti-Spoofing & Validation Rules

`validateBytes` in `src/model/validate.zig` extends its deterministic validation sequence with six hard vision guards:

1. **Flag-Version Coupling:** `format_version == 1` with `FLAG_HAS_VISION_TOWER != 0` fails with `error.UnsupportedFlags`.
2. **Unconfigured Vision Tensor Rejection:** Any checkpoint without `FLAG_HAS_VISION_TOWER` that contains a tensor prefixed with `"vision."` fails with `error.UnexpectedTensor`.
3. **Header & Dimension Consistency:** When `FLAG_HAS_VISION_TOWER != 0`, validates `meta_size == 40 + 40*L + 96`, zeroed `reserved`, checked integer arithmetic on `N_p`, `D_proj_in`, and total vision parameter count, divisibility `image_size % (patch_size * spatial_merge_size) == 0`, `D_v % n_h_v == 0`, even `head_dim_v`, `image_token_id < vocab_size`, and exact match between `vision.projector.*` output rows and `targetInjectionDim(injection_level)`.
4. **Exact Manifest Equivalence:** Missing, extra, duplicate, wrong-dtype, or wrong-shape vision tensors fail with `MissingTensor` / `UnexpectedTensor` / `TensorShapeMismatch` / `ParameterCountMismatch`.
5. **Whole-File Integrity:** Section E SHA-256 covers Section B2 (`VisionHeader`) and all vision tensor payloads in constant time.
6. **Runtime Capability Guard:** Supplying `--image` to a text-only checkpoint fails immediately with `error.ModelDoesNotSupportVision` (zero silent ignoring of images).

---

## 4. Zero-Dependency macOS Image Pipeline (`ImageIO` / `CoreGraphics`)

To preserve Mandate §2's strict minimal native-framework linkage (`otool -L` contains only Apple OS frameworks and `libSystem`, with zero third-party image libraries such as `stb_image`, `libpng`, `libjpeg`, or `OpenCV`), Refract decodes images using Apple's native **`ImageIO.framework`** (`CGImageSource`) and **`CoreGraphics.framework`** (`CGContext`, `CGColorSpace`):

- **Files:** `src/vision/image_io.h`, `src/vision/image_io.m`, `src/vision/image_io.zig`.
- **Compilation Flags (`build.zig`):** `-mmacosx-version-min=26.0 -fobjc-arc -fno-objc-exceptions -Wall -Wextra -Werror`, linking `-framework ImageIO -framework CoreGraphics` alongside existing `Metal`/`Foundation`/`CoreFoundation`.
- **Supported Input Formats (Native OS Codecs):** PNG, JPEG, HEIC/HEIF, WebP, TIFF, BMP, GIF — from filesystem path or in-memory byte slice.
- **Two-Stage Deterministic Architecture (Why Split Decode vs. Resize/Normalize):**
  1. **ObjC/C Bridge (`image_io.m`):** Decodes encoded image bytes via `CGImageSourceCreateWithURL` / `CGImageSourceCreateWithData`, validates dimensions against a strict anti-OOM cap (`max_dim = 16,384`, `max_pixels = 67,108,864`), applies EXIF orientation (`kCGImagePropertyOrientation`), and renders into a canonical sRGB `RGBA8` buffer (`kCGColorSpaceSRGB`, `kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big`).
  2. **Pure-Zig Preprocessor (`image_io.zig`):** Performs deterministic aspect-preserving bilinear resize, optional AnyRes high-resolution tiling (`SmolVLM` grid: up to `r × c` `512×512` crops + `1` global `512×512` thumbnail, configurable `max_tiles`), and planar FP32 RGB normalization:
     $$x_{\text{norm}}[t, c, y, x] = \frac{\text{u8\_to\_f32}(\text{rgb}[t, y, x, c]) / 255.0 - \text{mean}[c]}{\text{std}[c]}.$$
  - *Engineering Benefit:* Keeping resize + normalization in pure Zig guarantees bit-exact reproducibility across macOS minor releases and lets all `V1`–`V3` unit and CPU/Metal parity tests run on deterministic in-memory RGB buffers without touching external files.

```c
// Minimal C ABI surface in src/vision/image_io.h
typedef enum RefractImageStatus {
    REFRACT_IMG_OK = 0,
    REFRACT_IMG_ERR_FILE_NOT_FOUND = 1,
    REFRACT_IMG_ERR_UNSUPPORTED_FORMAT = 2,
    REFRACT_IMG_ERR_CORRUPT_DATA = 3,
    REFRACT_IMG_ERR_DIMENSIONS_EXCEEDED = 4,
    REFRACT_IMG_ERR_OUT_OF_MEMORY = 5,
} RefractImageStatus;

typedef struct RefractDecodedImage {
    uint8_t *rgba_pixels; // width * height * 4 bytes, sRGB RGBA8, upright (EXIF applied)
    uint32_t width;
    uint32_t height;
} RefractDecodedImage;

RefractImageStatus refract_image_decode_file(const char *path, uint32_t max_dim, RefractDecodedImage *out);
RefractImageStatus refract_image_decode_memory(const uint8_t *data, size_t len, uint32_t max_dim, RefractDecodedImage *out);
void refract_image_free(RefractDecodedImage *img);
```

---

## 5. Metal 4 / M5+ NAX Vision Kernels

All vision kernels live in a dedicated shader module `kernels/vision_ops.metal` (compiled at build time into `vision_ops.metallib` under both `-std=metal4.0` for `macOS 26.0+` and `-std=metal4.1` for `macOS 27.0+`, with `-O2 -fno-fast-math` matching `kernels/photon_ops.metal`) and are dispatched by `src/metal/vision_kernels.zig` inside **one single concurrent `MTLCommandBuffer` per multimodal prefill** (zero per-layer CPU/GPU syncs).

### 5.1 Kernel Inventory & Precision Strategy

| Kernel Name (`kernels/vision_ops.metal`) | Operation | Grid / Tiling Strategy | Precision & M5+ NAX Path |
|---|---|---|---|
| `patch_embed_2d_f32` | Non-overlapping `P × P` RGB patch im2col extraction `[T_tiles, 3, H, W] -> [T_tiles * N_p, 3*P*P]` + fused `pos_embed` add after linear GEMM | 1 thread per output element (coalesced `float4` reads on planar `CHW`) | FP32 staging -> linear GEMM (`M = T_tiles * 1024, K = 768, N = 768`) hits **64×64 NAX** at 100% tile occupancy! |
| `vit_layernorm_f32` | Full LayerNorm $\frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$ (distinct from PHOTON's RMSNorm) | 1 threadgroup (4–8 SIMD groups) per token row; two-pass/Welford FP32 `simd_sum` | Strict FP32 mean/variance accumulation (`PHOTON_SPEC.md` §3.6) |
| `gelu_tanh_f32` | PyTorch tanh-GELU $\frac{x}{2}\big(1 + \tanh(\sqrt{\frac{2}{\pi}}(x + 0.044715 x^3))\big)$ (+ optional fused residual/bias) | Elementwise `float4` vectorized | Strict FP32 |
| `vit_bidirectional_sdpa_f32` | Unmasked full-grid Flash-style multi-head SDPA over `[T_tiles, n_h_v, N_p, d_h_v]` (`N_p = 1024, d_h = 64`) | Tiled online-softmax (`B_r = 32, B_c = 32`) in 32 KiB threadgroup memory; zero `[N_p, N_p]` materialization in DRAM; block-diagonal across `T_tiles` | Strict FP32 softmax & accumulator; zero causal mask |
| `pixel_shuffle_merge_f32` | Spatial $s \times s$ merge `[T_tiles, H_p, W_p, D_v] -> [T_tiles, (H_p/s)*(W_p/s), s^2 D_v]` | Coalesced 2D spatial gather matching Idefics3/SmolVLM row-major sub-patch channel order `(sh, sw, c)` | FP32 (bandwidth-bound, `< 0.05 ms`) |
| `projector_mlp` (dispatched via `photon_kernels` / `int8_kernels`) | Linear (`[64*T_tiles, 12288] -> [64*T_tiles, D_1]`) or 2-layer GELU MLP | Reuses verified `matmul_f32` (FP32), `matmul_i8_nax_f32` (W8A32 NAX), `matmul_i8_nax_f16_f32` (W8A16 NAX), and planned `matmul_bf16_nax_f32` (`mpp::tensor_ops::matmul2d`) | **100% NAX-eligible** (`M >= 64 >> nax_min_m = 8`) |

### 5.2 Analytical Roofline Projection on Apple M5 Max (Target to Verify in Gate V2)

> *Epistemic note (Mandate §2): The latency range below is an analytical first-principles roofline projection, NOT a measured benchmark. Actual timings will be measured and recorded verbatim in Gate `V2`.*

For one `512×512` tile through `SigLIP-Base-Patch16-512` (`12L`, $D_v = 768$, $d_{\text{ff},v} = 3072$, $N_p = 1024$) + `4×4` projector to $D_1 = 960$:
- **Total GEMM + SDPA FLOPs:** Patch embed (`1.21 GFLOP`) + 12 layers × (`14.50 GFLOP` linear GEMMs + `3.22 GFLOP` bidirectional SDPA) + projector (`1.51 GFLOP`) = **`215.3 GFLOP`**.
- **Weight Traffic:** `98.2M` params = `~99 MiB` in per-row INT8 (`~187 MiB` in BF16).
- Because every ViT linear GEMM runs at batch $M = 1024 \cdot T_{\text{tiles}}$ (an exact multiple of `64×64` M5+ NAX `mpp::tensor_ops::matmul2d` tiles), compute saturates all 40 Apple10 GPU cores cleanly. Analytical target for Gate `V2`: **`< 10 ms` (`~3–8 ms` projected)** per `512×512` tile in `i8-nax16` / `bf16-nax` on Apple M5 Max.

---

## 6. Alternatives Considered

1. **Pure Level-0 Token-Stream Injection (Path A) as default:** Rejected as default because PHOTON's `enc_embed` width is intentionally compressed ($D_0^{\text{enc}} = D_{\text{core}} / C_1 = 144 / 240$), creating an artificial bottleneck for visual features and breaking 1:1 compatibility with pretrained `SmolVLM` projectors (`D = 576 / 960`). Retained as an optional `injection_level = 0` schema mode for $L = 1$ models.
2. **Direct Level-$L$ Coarse Bypass (Path B) as default:** Rejected as default because bypassing $\mathcal{F}_\theta^{(1)}$ skips teacher layers `0..7` (needed for low-level vision-language alignment in converted models) and eliminates $\mathcal{C}_\theta^{(2)}$'s `4×` visual KV compression unless the projector itself aggressively pools spatial detail. Retained as `injection_level = L` for ablation experiments.
3. **Bidirectional Visual Attention Inside $\mathcal{F}_\theta^{(1 \dots L)}$:** Rejected because SigLIP already runs 12 layers of full 2D bidirectional self-attention over all 1,024 patches; adding non-causal blocks inside the LM encoders complicates KV-cache reuse and prefix caching with negligible representation gain.
4. **Third-Party Image Libraries (`stb_image`, `libpng`, `libjpeg`):** Rejected under Mandate §2; Apple's native `ImageIO` / `CoreGraphics` supports PNG/JPEG/HEIC/WebP with zero vendored C code and zero third-party license exposure.
5. **Inheriting Qwen3VL / M-RoPE / Dynamic Windowed ViT First:** Rejected per Mandate §5 ("Do not inherit [Mote's] vision tower... blindly"). Starting with clean-room SigLIP (`learned_2d` + standard bidirectional ViT + pixel-shuffle) pairs directly with our existing Apache-2.0 `SmolPHOTON-135M` and `SmolPHOTON-360M` models (`SmolVLM-256M` / `500M`), while leaving `vision_arch = 2` / `vision_pos_mode = 1` cleanly extensible for future Apache-2.0 `Qwen2.5-VL-7B`-class scale-up.

---

## 7. Affected Modules, Dependent Owners & Verification Plan

### 7.1 Module Ownership Map

| Module / Path | Change Summary | Primary Gate | Dependent Consumers |
|---|---|---|---|
| `src/vision/config.zig`, `weights.zig`, `vit_cpu.zig`, `mod.zig` | Pure-Zig FP32 CPU ViT oracle, pixel-shuffle, projector, synthetic deterministic fixture | `V1` | `V2` parity, `V3` CPU prefill, `V4` conversion |
| `src/vision/image_io.{h,m,zig}` | Native macOS `ImageIO`/`CoreGraphics` bridge + pure-Zig bilinear resize & normalization | `V1` | `V3` prefill, `V5` CLI & video frames |
| `src/model/schema.zig`, `validate.zig`, `checkpoint.zig`, `docs/CHECKPOINT_SCHEMA.md` | `RFRT` v2 `VisionHeader` (96B), `FLAG_HAS_VISION_TOWER`, `WeightGroup.vision_tower`, anti-spoofing guards | `V1` | `V3` weights loader, `V4` exporter, `V5` CLI `inspect` |
| `kernels/vision_ops.metal`, `src/metal/vision_kernels.zig` | Independently authored MSL 4.0/4.1 ViT kernels + M5+ NAX `matmul2d` integration | `V2` | `V3` Metal prefill, `V4` GPU multimodal distill |
| `src/metal/photon_weights.zig`, `src/metal/photon_runtime.zig`, `src/generation/{prefill,session}.zig` | 3-group residency (`vision_tower_group`), interleaved segment prefill (`injection_level`), dual post-prefill release | `V3` | `V4` eval, `V5` scheduler & CLI |
| `src/conversion/**` | `SmolVLM-256M/500M` safetensors vision+projector loader, Stage-1/2 GPU multimodal distillation | `V4` | `V5` end-to-end VLM demos & benchmarks |
| `src/scheduler/budget.zig`, `src/scheduler/scheduler.zig` | Transient ViT scratch admission accounting, multi-image/video concurrent request scheduling | `V5` | `V5` benchmarks |
| `src/cli.zig`, `build.zig` | `--image <path>` (repeatable), `--release-vision`, `inspect`/`parity` vision support, `ImageIO`/`CoreGraphics` linkage | `V1`, `V2`, `V5` | Standalone `refract` binary |

### 7.2 Mandatory Verification Plan (Extending Mandate §12 Test Matrix)

| Test Category | Acceptance Criterion | Gate |
|---|---|---|
| **Schema & Anti-Spoofing (`RFRT` v1 + v2)** | All existing v1 tests pass unchanged; v2 round-trip exact; v1+vision flag, unconfigured `vision.*` tensors, wrong projector output dim, bad `image_token_id`, non-zero reserved bytes, and 1-bit corruptions rejected with exact errors | `V1` |
| **ImageIO Bridge & Preprocessor** | Synthetic PNG/JPEG/HEIC/WebP decode to exact sRGB RGBA8; EXIF orientation verified; corrupt/oversized inputs return typed errors; zero `CGImage`/memory leaks; `otool -L` confirms native Apple frameworks only | `V1` |
| **CPU ViT Oracle & Spatial Merge** | Exact `86,433,024` SigLIP param count; patch-permutation & bidirectional attention verified; `4×4` pixel-shuffle sub-patch channel ordering verified against analytic indices | `V1` |
| **CPU-vs-Metal ViT Parity** | Every kernel in `vision_ops.metal` AND full 12-layer SigLIP + pixel-shuffle + projector matches FP32 CPU oracle within `<= 1e-4` (`live_buffer_count == 0`); INT8/NAX error bounds measured and recorded | `V2` |
| **Multimodal Causality & Mask Separation** | Perturbing patch `p` of `Image_0` alters all patches of `Image_0` inside ViT (bidirectional) and alters `Text_1` logits, while producing exact `0.0` change in `Text_0` logits; perturbing `Image_1` produces exact `0.0` change in `Text_1` logits | `V3` |
| **Dual Post-Prefill Residency Release** | `releaseVisionTower()` + `releaseLowerEncoders()` both reduce tracked bytes AND live `[MTLDevice currentAllocatedSize]`; decode logs `0` vision dispatches and `0` lower-encoder dispatches; re-invoking image prefill returns `error.VisionTowerReleased` | `V3` |
| **Conversion Anti-Spoofing & Drift** | Arm A zero-init fails quality gate (anti-spoofing PASS); Stage-1/2 distillation improves multimodal NLL/KL monotonically; `HierGen` vs `RecGen` multimodal drift reported honestly | `V4` |
| **Concurrent VLM Scheduling & CLI** | Interleaved text-only + single-image + multi-image/video sessions run concurrently with `0.0` cross-session contamination, exact `MemoryBudget` enforcement, and `refract parity --image` PASS | `V5` |
