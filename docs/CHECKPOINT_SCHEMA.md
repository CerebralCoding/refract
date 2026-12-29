# Refract Unified Checkpoint Schema (`RFRT`)

- **Status**: Normative Model I/O Contract (`src/model/**`, single-version unified `RFRT` for text and multimodal checkpoints)
- **Upstream Architectural Spec**: [`docs/PHOTON_SPEC.md`](PHOTON_SPEC.md) (§3, §6, §8), [`docs/adr/ADR-0001-vision-support.md`](adr/ADR-0001-vision-support.md), [`docs/adr/ADR-0002-dec1-split-region-swa.md`](adr/ADR-0002-dec1-split-region-swa.md), [`docs/adr/ADR-0007-lightning-indexer.md`](adr/ADR-0007-lightning-indexer.md)
- **Core Tensor ABI**: [`docs/TENSOR_ABI.md`](TENSOR_ABI.md) (§2)
- **Clean-Room & Anti-Spoofing Policy**: [`docs/MANDATE.md`](MANDATE.md) (§2, §7, §8, §12)

---

## 1. Design Principles

1. **Unified Multi-Architecture Container (`arch_tag` Dispatch)**: Every `RFRT v1` file shares a 128-byte fixed header (`magic = "RFRT"`, `format_version = 1`) and dispatches via the 32-byte `arch_tag` at offset `16..48` into one of five supported architectures:
   - `"photon-hierarchical"` — ACL 2026 PHOTON hierarchical encoder/decoder (`src/model/**`), with Section B hierarchy metadata ($L, C_l, R_l$, SWA $W$, sparse recall $K$, Lightning Indexer $D_{\text{idx}}, H_{\text{idx}}$), optional SigLIP `VisionHeader`, and whole-file SHA-256 trailer.
   - `"qwen38-hybrid-photon"` — Native `Qwen3.8-27B` / `Qwen3.5` GDN+Attention + optional coarse PHOTON + Qwen-VL Vision + `DFlash-2` (`src/qwen38/q38p_io.zig`), with a 512-byte metadata block (`meta_size = 512`) and whole-file SHA-256 trailer.
   - `"qwen4-moe"` — Native `Qwen4-35B-A3B` MoE + GDN + QSA + 4-stream HC + CPU-mmap Engram + Vision + `DFlash-2` (`src/qwen4/rfrt_io.zig`, non-PHOTON), with a 512-byte metadata block (`header_size = 640`), 4 KiB-aligned CPU-mmap Engram zone, and header+table SHA-256 trailer.
   - `"muse-glimmer"` — Native Muse Glimmer hybrid-attention multimodal model (`src/muse/rfrt_io.zig`), with a 512-byte metadata block (`header_size = 640`) and SHA-256 trailer.
   - `"inkling2-loop"` — Native looped-core hybrid-quant MoE + Vision + DSpark/DFlash-2 (`src/inkling2/rfrt_io.zig`), combining HINT8 dense projections and optional Affine-U8-G64 token embeddings (`FLAG_IK2_EMBED_A8G64`) with verbatim native non-BF16 expert tensors (`fp4_e2m1_packed`, `fp8_e4m3`, `fp8_ue8m0`), 256-byte zero-copy payload alignment, and SHA-256 trailer.
2. **Zero-Copy Apple Silicon Alignment**: All tensor payloads are stored in canonical row-major little-endian layout with strict **64-byte** (`PAYLOAD_ALIGNMENT = 64`) or **256-byte** (`PAYLOAD_ALIGNMENT_256 = 256`, for zero-copy HINT8 / NVFP4 / MXFP8 banks) alignment (plus 4 KiB zone alignment for `qwen4-moe` CPU-mmap Engram tables), ready for zero-copy `mmap` and Metal `newBufferWithBytesNoCopy`.
3. **Strict Provenance & Synthetic Fixture Marking**: Synthetic test fixtures MUST set `is_synthetic_fixture = 1` (or `FLAG_Q38P_SYNTHETIC_FIXTURE`) and record their deterministic `provenance_seed` and `spec_version`. Never present synthetic fixtures as trained weights.
4. **Hard Anti-Spoofing & Integrity**: Foreign formats (including `"GGUF"`), unrecognized `arch_tag` values, unknown format versions, unknown flag bits, missing/extra/duplicate/mismatched tensors, overlapping/unaligned payloads, integer overflows, truncations, and 1-bit corruptions fail explicitly with typed errors.

---

## 2. Binary File Layout (All Little-Endian)

```text
+---------------------------------------------------------------+  offset 0
| Section A: Fixed File Header (128 bytes)                      |
+---------------------------------------------------------------+  offset 128 (= meta_offset)
| Section B: Hierarchy Metadata (48 + 40 * L bytes)             |
|   + Optional Section B2: VisionHeader (96 bytes, if vision)   |
+---------------------------------------------------------------+  offset table_offset
| Section C: Tensor Directory Table (table_size bytes)          |
+---------------------------------------------------------------+  table_offset + table_size
| Zero Padding to 64-byte boundary (0..63 bytes, all 0x00)      |
+---------------------------------------------------------------+  offset payload_offset (% 64 == 0)
| Section D: 64-Byte Aligned Tensor Payload (payload_size bytes)|
|   - Each tensor starts at payload_offset + rel_offset (%64=0) |
|   - Zero-filled inter-tensor / trailing padding to 64 bytes   |
+---------------------------------------------------------------+  offset file_size - 32
| Section E: SHA-256 Digest Trailer (32 bytes)                  |
|   - SHA-256(bytes[0 .. file_size - 32])                       |
+---------------------------------------------------------------+  offset file_size
```

### 2.1 Section A — Fixed File Header (128 bytes)

| Offset | Size | Type | Field | Normative Constraint |
|---:|---:|---|---|---|
| `0` | 4 | `[4]u8` | `magic` | Exact ASCII `"RFRT"`. `"GGUF"` fails explicitly with `UnsupportedFormatGguf`; any other value fails with `InvalidMagic`. |
| `4` | 4 | `u32` | `format_version` | MUST equal `1` (`FORMAT_VERSION`). Any other value fails with `UnsupportedFormatVersion`. |
| `8` | 4 | `u32` | `flags` | Lower bits `0..15` carry architecture-specific flags (`photon-hierarchical`: bits `0..6` = `VISION_TOWER`, `QKV_BIAS`, `QK_NORM`, `NOPE_MASK`, `STRIDE_ROPE`, `HINT8_WEIGHTS`, `HETEROGENEOUS_LAYERS`; `qwen38-hybrid-photon`: bits `0..7`; `qwen4-moe`: bits `0..7`; `muse-glimmer`: bits `0..4`; `inkling2-loop`: arch-specific feature flags). Shared upper-half container flags (`HeaderFlags`): bit `16` (`0x0001_0000`, `FLAG_HYBRID_NATIVE_QUANT`) marks checkpoints combining native non-BF16 trained weights (`fp8_e4m3`, `fp8_ue8m0`, `fp4_e2m1_packed`) with dense/HINT8 weights; bit `17` (`0x0002_0000`, `FLAG_PAYLOAD_ALIGN_256`) marks 256-byte Section D payload alignment. |
| `12` | 4 | `u32` | `header_size` | MUST equal `128` for `"photon-hierarchical"` and `"qwen38-hybrid-photon"` (or total fixed header+meta bytes for `"qwen4-moe"`, `"muse-glimmer"`, `"inkling2-loop"`). |
| `16` | 32 | `[32]u8` | `arch_tag` | NUL-padded ASCII architecture dispatch tag (`model.peekRfrtArchKind`): `"photon-hierarchical"`, `"qwen38-hybrid-photon"`, `"qwen4-moe"`, `"muse-glimmer"`, or `"inkling2-loop"`. Any other tag fails with `UnsupportedArchitecture`. |
| `48` | 16 | `[16]u8` | `spec_version` | Non-empty printable ASCII (e.g. `"photon-spec-g0"`) followed by `0x00` padding to 16 bytes (`InvalidMetadata`). |
| `64` | 8 | `u64` | `provenance_seed` | Deterministic fixture/run RNG seed (`0` if unseeded). |
| `72` | 8 | `u64` | `meta_offset` | MUST equal `128`. |
| `80` | 8 | `u64` | `meta_size` | `48 + 40 * num_levels + (96 if FLAG_HAS_VISION_TOWER else 0)` for `"photon-hierarchical"`; `512` for `"qwen38-hybrid-photon"` and `"qwen4-moe"`. |
| `88` | 8 | `u64` | `table_offset` | MUST equal `meta_offset + meta_size`. |
| `96` | 8 | `u64` | `table_size` | Exact byte length of Section C. |
| `104` | 8 | `u64` | `payload_offset` | MUST equal `alignUp(table_offset + table_size, payload_alignment)` and `payload_offset % payload_alignment == 0`. |
| `112` | 8 | `u64` | `payload_size` | Total byte length of Section D; MUST satisfy `payload_size % payload_alignment == 0`. |
| `120` | 4 | `u32` | `tensor_count` | Number of tensor directory entries; MUST match canonical manifest count. |
| `124` | 4 | `u32` | `payload_alignment` | MUST equal `64` (`PAYLOAD_ALIGNMENT`) or `256` (`PAYLOAD_ALIGNMENT_256`) (`InvalidAlignment`). |

Total file length MUST satisfy `file_size == payload_offset + payload_size + 32` (checked arithmetic; shorter fails with `TruncatedFile`, longer fails with `TrailingData`).

### 2.2 Section B — `"photon-hierarchical"` Metadata (`48 + 40 * L` bytes)

*(Sections 2.2–4 below specify the `"photon-hierarchical"` payload contract enforced by `src/model/validate.zig`. For `"qwen38-hybrid-photon"` and `"qwen4-moe"`, the 512-byte metadata block, 128-byte tensor table entries, and trailer checksums are validated by `src/qwen38/q38p_io.zig` and `src/qwen4/rfrt_io.zig` respectively.)*

#### Base Metadata Block (48 bytes)

| Offset | Size | Type | Field | Constraint |
|---:|---:|---|---|---|
| `0` | 4 | `u32` | `num_levels` ($L$) | `1 <= L <= 8` (`MAX_LEVELS`) |
| `4` | 4 | `u32` | `vocab_size` ($V$) | `>= 1` |
| `8` | 4 | `u32` | `enc_embed_dim` ($D_0^{\text{enc}}$) | `>= 1` (NOT constrained by `head_dim` parity per `PHOTON_SPEC.md` §3.2) |
| `12` | 4 | `u32` | `dec_embed_dim` ($D_0^{\text{dec}}$) | `>= 1` (equals core $D$ in all published configs) |
| `16` | 4 | `u32` | `max_seq_len` ($T_{\max}$) | `0` (runtime-chosen) or `>= B = C_1 * ... * C_L` |
| `20` | 4 | `f32` | `rope_theta` | Finite and `> 0.0` (IEEE-754 little-endian bits; default `10000.0`) |
| `24` | 4 | `f32` | `norm_eps` | Finite and `> 0.0` (IEEE-754 little-endian bits; default `1e-5`) |
| `28` | 1 | `u8` | `start_latent_mode` | `0 = learned` (default), `1 = zeros` |
| `29` | 1 | `u8` | `dtype` | `core.DType` tag; MUST be floating-point: `0 = f32`, `1 = f16`, `2 = bf16` |
| `30` | 1 | `u8` | `is_synthetic_fixture` | `0 = trained/real checkpoint`, `1 = deterministic synthetic test fixture`; any other value fails with `InvalidMetadata` |
| `31` | 1 | `u8` | `reserved` | MUST be `0x00` (`InvalidMetadata`) |
| `32` | 4 | `u32` | `local_swa_window` | Required `dec[1]` split-region SWA window $W$ (`>= 1`, default `128`) |
| `36` | 4 | `u32` | `sparse_recall_top_k` | Required default sparse fine-block recall top-$K_{\text{blk}}$ (`1 <= K <= 64`, default `4`; still overridable to `0` at runtime via `--sparse-recall-k 0`) |
| `40` | 4 | `u32` | `lightning_indexer_dim` | Required Lightning Indexer hidden width $D_{\text{idx}}$ (`1 <= D_idx <= 1024`, default `128`, divisible by `lightning_indexer_heads`) |
| `44` | 4 | `u32` | `lightning_indexer_heads` | Required Lightning Indexer head count $H_{\text{idx}}$ (`1 <= H_idx <= 64`, default `4`, divides `lightning_indexer_dim`) |

#### Per-Level Metadata Record (40 bytes × $L$, ordered `lvl = 0 .. L - 1` for 1-based $l = \text{lvl} + 1$)

| Offset | Size | Type | Field | Constraint |
|---:|---:|---|---|---|
| `0` | 4 | `u32` | `chunk_size` ($C_l$) | `>= 1`; cumulative product $B = \prod_{l=1}^L C_l$ checked against overflow |
| `4` | 4 | `u32` | `prefix_len` ($R_l$) | `>= 1` |
| `8` | 4 | `u32` | `hidden_dim` ($D_l$) | `>= 1`; if `chunker_type == concat`, MUST equal `C_l * prev_enc_dim` |
| `12` | 4 | `u32` | `d_ff` ($d_{\text{ff}, l}$) | `>= 1` |
| `16` | 4 | `u32` | `n_heads` ($n_{h, l}$) | `>= 1` |
| `20` | 4 | `u32` | `n_kv_heads` ($n_{kv, l}$) | `>= 1` and `n_heads % n_kv_heads == 0` |
| `24` | 4 | `u32` | `head_dim` ($d_{h, l}$) | `>= 2` and `head_dim % 2 == 0`; `n_heads * head_dim` checked against overflow |
| `28` | 4 | `u32` | `enc_layers` ($N_{\text{enc}, l}$) | `>= 1` |
| `32` | 4 | `u32` | `dec_layers` ($N_{\text{dec}, l}$) | `>= 1` |
| `36` | 1 | `u8` | `chunker_type` | `0 = concat`, `1 = rmsnorm_linear`, `2 = pos_linear`, `3 = linear` |
| `37` | 3 | `[3]u8` | `reserved` | MUST be all `0x00` (`InvalidMetadata`) |

#### Section B2 — Optional `VisionHeader` (96 bytes, iff `FLAG_HAS_VISION_TOWER`)

Present immediately after the `L` per-level metadata records iff `(flags & FLAG_HAS_VISION_TOWER) != 0`:

| Offset | Size | Type | Field | Constraint |
|---:|---:|---|---|---|
| `0` | 4 | `u32` | `vision_arch` | `1 = siglip_vit`; `2 = qwen25_vit` (reserved, rejected until implemented); else `InvalidVisionConfig` |
| `4` | 4 | `u32` | `image_size` | `>= patch_size * spatial_merge_size` and divisible by `patch_size * spatial_merge_size` |
| `8` | 4 | `u32` | `patch_size` | `>= 1` |
| `12` | 4 | `u32` | `spatial_merge_size` | `>= 1` |
| `16` | 4 | `u32` | `vision_hidden_dim` ($D_v$) | `>= 2`; divisible by `vision_heads` with even `head_dim_v >= 2` |
| `20` | 4 | `u32` | `vision_layers` ($N_v$) | `>= 1` |
| `24` | 4 | `u32` | `vision_heads` ($n_{h,v}$) | `>= 1` |
| `28` | 4 | `u32` | `vision_mlp_dim` ($d_{\text{ff},v}$) | `>= 1` |
| `32` | 4 | `u32` | `image_token_id` | `< vocab_size` |
| `36` | 4 | `f32` | `vision_norm_eps` | Finite and `> 0.0` |
| `40` | 1 | `u8` | `projector_type` | `0 = linear_no_bias`, `1 = linear_bias`, `2 = mlp_gelu_2layer` |
| `41` | 1 | `u8` | `injection_level` | `0 <= injection_level <= num_levels` (`0` -> $D_0^{\text{enc}}$, $l \ge 1$ -> $D_l$) |
| `42` | 1 | `u8` | `vision_pos_mode` | `0 = learned_2d`; `1 = rope_2d` (reserved, rejected until implemented) |
| `43` | 1 | `u8` | `num_channels` | MUST equal `3` (RGB) |
| `44` | 4 | `u32` | `projector_hidden_dim` | `0` for linear projectors; `>= 1` for `mlp_gelu_2layer` |
| `48` | 12 | `[3]f32` | `image_mean` | Finite per-channel RGB mean |
| `60` | 12 | `[3]f32` | `image_std` | Finite and strictly `> 0.0` per channel |
| `72` | 4 | `u32` | `vision_start_token_id` | `0xFFFF_FFFF` if unused, else `< vocab_size` |
| `76` | 4 | `u32` | `vision_end_token_id` | `0xFFFF_FFFF` if unused, else `< vocab_size` |
| `80` | 16 | `[16]u8` | `reserved` | MUST be all `0x00` (`NonZeroPadding`) |

### 2.3 Section C — Tensor Directory Table

Contains `tensor_count` contiguous variable-length entries spanning exactly `table_size` bytes:

| Field | Type | Constraint |
|---|---|---|
| `name_len` | `u16` | `1 <= name_len <= 128` |
| `dtype_tag` | `u8` | Valid `core.DType` ABI tag |
| `rank` | `u8` | `0 <= rank <= core.MAX_RANK (8)` |
| `reserved` | `u32` | MUST be `0` |
| `dims` | `[rank]u64` | Each dimension fits `usize`; `Shape.numel()` and `Shape.byteSize(dtype)` checked against overflow |
| `payload_rel_offset` | `u64` | Relative to `payload_offset`; MUST satisfy `payload_rel_offset % 64 == 0` |
| `byte_size` | `u64` | MUST equal `shape.byteSize(dtype)` and `payload_rel_offset + byte_size <= payload_size` |
| `name` | `[name_len]u8` | Printable ASCII canonical tensor name (no NUL bytes) |

### 2.4 Section D — Tensor Payload & Section E — SHA-256 Trailer

- Scalar tensors are dense row-major (C-contiguous) little-endian (`f32=0`, `f16=1`, `bf16=2`, `u32=3`, `i32=4`, `u8=5`, `i8=6`).
- **Canonical Pure 8-Bit Rotated 2D Weight DTypes (`K % 256 == 0`, seed `0x5245_4652`, 256-pt signed FWHT):**
  - `hint8_pc` (`TensorDtype = 9`, canonical pure 8-bit): `[N * K] i8` row-major Hadamard-rotated weights immediately followed by `[N] f32` per-channel scales. Streamed directly into Metal `HINT8-PC` / `StackedHint8Bank` buffers with zero load-time rotation and single-scale inner loops.
  - `hint8_b256` (`TensorDtype = 7`, 8.125 bpw): `[N * K] i8` row-major rotated weights immediately followed by `[(K / 256) * N] f32` block-major little-endian scales.
- **First-Class Native Non-BF16 / Hybrid-Quant DTypes (`FLAG_HYBRID_NATIVE_QUANT`, arbitrary rank):**
  - `fp8_e4m3` (`TensorDtype = 10`, 1 B/elem): OCP / NVIDIA FP8 E4M3FN storage (used for MXFP8 weights and NVFP4 block scales).
  - `fp8_ue8m0` (`TensorDtype = 11`, 1 B/elem): OCP MXFP8 UE8M0 power-of-two scale exponent (`2^(bits - 127)`).
  - `fp4_e2m1_packed` (`TensorDtype = 12`, 1 B/packed pair): packed 2×4-bit E2M1 per byte (NVFP4 weights; low nibble = element 0, high nibble = element 1). Stored tensor dimensions follow the packed-byte extents (e.g. `[E, out, in/2]`), matching safetensors verbatim (`byte_size = numel`).
- `CheckpointWriter` / `Q38pStreamWriter` emit tensors aligned to `payload_alignment` (`64` or `256` bytes) with deterministic `0x00` padding.
- Section E is the 32-byte `SHA-256` digest computed over `bytes[0 .. file_size - 32]`.

### 2.5 Hybrid Variant (`arch_tag = "qwen38-hybrid-photon"`)

All-in-one self-contained bundle using the identical 128-byte Section A fixed header (`magic = "RFRT"`, `format_version = 1`, `arch_tag = "qwen38-hybrid-photon"`, `meta_offset = 128`, `meta_size = 512`, total header `640` bytes = 64-byte aligned), followed by:
1. 512-byte Qwen3.8/Qwen3.5 Hybrid PHOTON metadata block (`128..640`):
   - `128..308` (180 B): Core LLM + Hybrid PHOTON config (vocab/hidden/MLP/GDN/full-attn/RoPE+YaRN/SWA/coarse/indexer) + `selected_coarse_layers[16]`.
   - `308..380` (72 B): Embedded Vision Tower + 3D M-RoPE metadata (`vision_depth`, `vision_hidden_size`, `vision_intermediate_size`, `vision_num_heads`, `vision_in_channels`, `vision_patch_size`, `vision_temporal_patch_size`, `vision_spatial_merge_size`, `vision_num_position_embeddings`, `vision_out_hidden_size`, `vision_start_token_id`, `vision_end_token_id`, `image_token_id`, `video_token_id`, `mrope_section[3]`, `mrope_interleaved`); zeroed when `FLAG_Q38P_HAS_VISION` is clear.
   - `380..480` (100 B): Embedded DFlash-2 Drafter metadata (`dflash2_hidden_size`, `dflash2_intermediate_size`, `dflash2_num_hidden_layers`, `dflash2_num_attention_heads`, `dflash2_num_key_value_heads`, `dflash2_head_dim`, `dflash2_rms_norm_eps`, `dflash2_rope_theta`, `dflash2_sliding_window`, `dflash2_num_target_layers`, `dflash2_block_size`, `dflash2_conv_group_size`, `dflash2_conv_kernel_size`, `dflash2_mask_token_id`, `dflash2_selector_rank`, `dflash2_selector_top_k`, `dflash2_num_target_taps`, `dflash2_target_layer_ids[8]`); zeroed when `FLAG_Q38P_HAS_DRAFTER` is clear.
   - `480..640` (160 B): Reserved zero padding.
2. `num_hidden_layers` bytes of per-layer type tags (`0 = linear_attention`, `1 = full_attention`), zero-padded to 64-byte alignment (`table_offset`).
3. `num_tensors` fixed 128-byte tensor directory entries (`name[80]`, `dtype`, `ndim`, `shape[4]`, `data_offset`, `byte_len`), zero-padded to `data_offset`.
4. 64-byte aligned payloads + 32-byte SHA-256 trailer:
   - **LLM Backbone**: canonical on-disk `hint8_pc` when `K % 256 == 0`; `embed_tokens` as `f16`/`f32`; `lm_head`, coarse, and MTP linears as per-row `i8` `.q`/`.s`.
   - **Embedded Vision Tower** (`FLAG_Q38P_HAS_VISION`, `9 + 12 * vision_depth` tensors prefixed `model.visual.*`): linear/projection/`pos_embed` weights in `f16` (or `f32` for synthetic fixtures; `model.visual.patch_embed.proj.weight` stored as 2D `[D_vis, patch_in]`); all LayerNorm weights/biases and linear biases in `f32`.
   - **Embedded DFlash-2 Drafter** (`FLAG_Q38P_HAS_DRAFTER`, `6 + 15 * dflash2_num_hidden_layers` tensors prefixed `dflash2.*`): linear and selector codebook weights in `f16` (or `f32` for synthetic fixtures); 1D RMSNorm weights and 3D dynamic conv `base_kernel` (`[2, 2, D]`) in `f32`.
   - **Anti-Spoofing**: `Q38pReader.open` rejects with `error.CorruptHeader` if `hasVision()` mismatches presence of `model.visual.*` tensors, `hasDrafter()` mismatches presence of `dflash2.*` tensors, or either embedded config fails validation (`VisionMetadata.validate()`, `DFlash2Config.validate()`).

---

## 3. Canonical Tensor Naming Table (Levels $l = 1 \dots L$)

Checkpoint tensor names use 1-based level indices `l = 1 .. L` (0-based runtime index is `lvl = l - 1`) and 0-based layer indices `i = 0 .. N - 1`.

Define for each level $l \in \{1, \dots, L\}$:
- `prev_enc_dim` $= D_0^{\text{enc}}$ if $l = 1$, else $D_{l-1}$
- `dec_dim` $= D_0^{\text{dec}}$ if $l = 1$, else $D_{l-1}$
- `q_dim` $= n_{h, l} \cdot d_{h, l}$, `kv_dim` $= n_{kv, l} \cdot d_{h, l}$

### 3.1 Global Embeddings, Output Head, Starting Latent & Lightning Indexer

| Canonical Name | Shape | Presence Condition | Weight Group |
|---|---|---|---|
| `enc_embed.weight` | `[V, D_0_enc]` | Always (untied) | `lower_encoder` (or `top_encoder` if $L=1$) |
| `dec_embed.weight` | `[V, D_0_dec]` | Always (untied) | `decoder_and_head` |
| `lm_head.weight` | `[V, D_0_dec]` | Always (untied) | `decoder_and_head` |
| `start_latent` | `[D_L]` | Present **iff** `start_latent_mode == learned` | `decoder_and_head` |
| `indexer.w_q` | `[D_idx, D_L]` | Always required | `decoder_and_head` (`core_decode_group`) |
| `indexer.w_k` | `[D_idx, D_L]` | Always required | `decoder_and_head` (`core_decode_group`) |
| `indexer.w_head` | `[H_idx]` | Always required | `decoder_and_head` (`core_decode_group`) |

### 3.2 Per-Level Tensors (Repeated for $l = 1 \dots L$)

#### Context Chunker $\mathcal{C}_\theta^{(l)}$ (`lower_encoder` for $l < L$; `top_encoder` for $l = L$)

| `chunker_type` | Canonical Name | Shape |
|---|---|---|
| `concat` | *(none — 0 parameters)* | — |
| `rmsnorm_linear` | `level.{l}.chunker.norm.weight` | `[C_l * prev_enc_dim]` |
| `rmsnorm_linear` | `level.{l}.chunker.proj.weight` | `[D_l, C_l * prev_enc_dim]` |
| `rmsnorm_linear` | `level.{l}.chunker.proj.bias` | `[D_l]` |
| `pos_linear` | `level.{l}.chunker.pos_emb` | `[C_l, prev_enc_dim]` |
| `pos_linear` | `level.{l}.chunker.proj.weight` | `[D_l, C_l * prev_enc_dim]` |
| `pos_linear` | `level.{l}.chunker.proj.bias` | `[D_l]` |
| `linear` | `level.{l}.chunker.proj.weight` | `[D_l, C_l * prev_enc_dim]` |
| `linear` | `level.{l}.chunker.proj.bias` | `[D_l]` |

#### Context Encoder $\mathcal{F}_\theta^{(l)}$ (`lower_encoder` for $l < L$; `top_encoder` for $l = L$)

For each encoder layer `i = 0 .. enc_layers - 1`:

| Canonical Name | Shape |
|---|---|
| `level.{l}.encoder.layers.{i}.attn_norm.weight` | `[D_l]` |
| `level.{l}.encoder.layers.{i}.attn.w_q` | `[q_dim, D_l]` |
| `level.{l}.encoder.layers.{i}.attn.w_k` | `[kv_dim, D_l]` |
| `level.{l}.encoder.layers.{i}.attn.w_v` | `[kv_dim, D_l]` |
| `level.{l}.encoder.layers.{i}.attn.w_o` | `[D_l, q_dim]` |
| `level.{l}.encoder.layers.{i}.ffn_norm.weight` | `[D_l]` |
| `level.{l}.encoder.layers.{i}.ffn.w_gate` | `[d_ff, D_l]` |
| `level.{l}.encoder.layers.{i}.ffn.w_up` | `[d_ff, D_l]` |
| `level.{l}.encoder.layers.{i}.ffn.w_down` | `[D_l, d_ff]` |

Followed by `level.{l}.encoder.final_norm.weight` (`[D_l]`).

#### Context Converter $\mathcal{U}_\theta^{(l)}$ (`decoder_and_head`)

| Canonical Name | Shape |
|---|---|
| `level.{l}.converter.weight` | `[R_l * dec_dim, D_l]` |
| `level.{l}.converter.bias` | `[R_l * dec_dim]` |

*(Row-major layout with prefix index `r` as the outer axis: `U[r, d] = y[r * dec_dim + d]`.)*

#### Context Decoder $\mathcal{G}_\theta^{(l)}$ (`decoder_and_head`)

For each decoder layer `i = 0 .. dec_layers - 1`:

| Canonical Name | Shape |
|---|---|
| `level.{l}.decoder.layers.{i}.attn_norm.weight` | `[dec_dim]` |
| `level.{l}.decoder.layers.{i}.attn.w_q` | `[q_dim, dec_dim]` |
| `level.{l}.decoder.layers.{i}.attn.w_k` | `[kv_dim, dec_dim]` |
| `level.{l}.decoder.layers.{i}.attn.w_v` | `[kv_dim, dec_dim]` |
| `level.{l}.decoder.layers.{i}.attn.w_o` | `[dec_dim, q_dim]` |
| `level.{l}.decoder.layers.{i}.ffn_norm.weight` | `[dec_dim]` |
| `level.{l}.decoder.layers.{i}.ffn.w_gate` | `[d_ff, dec_dim]` |
| `level.{l}.decoder.layers.{i}.ffn.w_up` | `[d_ff, dec_dim]` |
| `level.{l}.decoder.layers.{i}.ffn.w_down` | `[dec_dim, d_ff]` |

Followed by `level.{l}.decoder.final_norm.weight` (`[dec_dim]`).

### 3.3 Vision Tower & Multimodal Projector Tensors (`WeightGroup.vision_tower = 3`, iff `FLAG_HAS_VISION_TOWER`)

Let $N_p = (\text{image\_size} / \text{patch\_size})^2$, $D_{\text{proj\_in}} = D_v \cdot \text{spatial\_merge\_size}^2$, and $D_{\text{proj\_out}} = D_0^{\text{enc}}$ if `injection_level == 0`, else $D_{\text{injection\_level}}$:

| Canonical Name | Shape | Presence Condition |
|---|---|---|
| `vision.patch_embed.weight` / `.bias` | `[D_v, 3, P, P]` / `[D_v]` | Always |
| `vision.pos_embed.weight` | `[N_p, D_v]` | Iff `vision_pos_mode == learned_2d` |
| `vision.layers.{i}.ln1.{weight,bias}` | `[D_v]` | `i = 0 .. N_v - 1` |
| `vision.layers.{i}.attn.{w_q,w_k,w_v,w_o}` | `[D_v, D_v]` | `i = 0 .. N_v - 1` |
| `vision.layers.{i}.attn.{b_q,b_k,b_v,b_o}` | `[D_v]` | `i = 0 .. N_v - 1` |
| `vision.layers.{i}.ln2.{weight,bias}` | `[D_v]` | `i = 0 .. N_v - 1` |
| `vision.layers.{i}.mlp.fc1.{weight,bias}` | `[d_ff_v, D_v]` / `[d_ff_v]` | `i = 0 .. N_v - 1` |
| `vision.layers.{i}.mlp.fc2.{weight,bias}` | `[D_v, d_ff_v]` / `[D_v]` | `i = 0 .. N_v - 1` |
| `vision.post_ln.{weight,bias}` | `[D_v]` | Always |
| `vision.projector.weight` | `[D_proj_out, D_proj_in]` | Iff `projector_type` is `linear_no_bias` or `linear_bias` |
| `vision.projector.bias` | `[D_proj_out]` | Iff `projector_type == linear_bias` |
| `vision.projector.fc1.{weight,bias}` | `[D_proj_hid, D_proj_in]` / `[D_proj_hid]` | Iff `projector_type == mlp_gelu_2layer` |
| `vision.projector.fc2.{weight,bias}` | `[D_proj_out, D_proj_hid]` / `[D_proj_out]` | Iff `projector_type == mlp_gelu_2layer` |

---

## 4. Strict Validation & Anti-Spoofing Rules

`validateBytes` executes validation in deterministic order so structural/anti-spoofing violations always report their exact root cause:

1. **Foreign Format & Magic Rejection**:
   - Prefix `"GGUF"` $\to$ `error.UnsupportedFormatGguf`.
   - Prefix $\neq$ `"RFRT"` $\to$ `error.InvalidMagic`.
   - `format_version != 1` $\to$ `error.UnsupportedFormatVersion`.
2. **Header, Flags, Architecture & Provenance Validation**:
   - Rejects truncated headers (`TruncatedFile`), wrong `header_size` (`InvalidHeader`), any flag bit outside `0x3F` (`FLAG_HAS_VISION_TOWER | FLAG_HAS_QKV_BIAS | FLAG_HAS_QK_NORM | FLAG_HAS_NOPE_MASK | FLAG_HAS_STRIDE_ROPE | FLAG_HAS_HINT8_WEIGHTS`) (`UnsupportedFlags`), `payload_alignment != 64` (`InvalidAlignment`), unrecognized `arch_tag` (`UnsupportedArchitecture`), invalid `spec_version` (`InvalidMetadata`).
   - Rejects section offset/size integer overflow (`IntegerOverflow`), non-contiguous sections (`InvalidHeader`), unaligned `payload_offset` / `payload_size` (`InvalidAlignment`), truncated or oversized files (`TruncatedFile` / `TrailingData`), and non-zero header-to-payload gap bytes (`NonZeroPadding`).
3. **Hierarchy & Vision Metadata Invariants**:
   - Validates `L`, `V`, `D_0_enc`, `D_0_dec`, `max_seq_len`, `rope_theta`, `norm_eps`, `start_latent_mode`, floating-point `dtype`, `is_synthetic_fixture in {0, 1}`, zeroed reserved bytes, required `local_swa_window >= 1`, `1 <= sparse_recall_top_k <= 64`, `1 <= lightning_indexer_dim <= 1024`, `1 <= lightning_indexer_heads <= 64` dividing `lightning_indexer_dim`, and every `LevelMeta` (`C_l`, `R_l`, `D_l`, `d_ff`, `n_heads`, `n_kv_heads`, `head_dim % 2 == 0`, `n_heads % n_kv_heads == 0`, `concat` dimension identity `D_l == C_l * prev_enc_dim`, checked cumulative strides and total parameter count).
   - Validates `meta_size == 48 + 40 * L + (96 if FLAG_HAS_VISION_TOWER else 0)` (`InvalidMetadataSize`); when vision is enabled, validates zeroed `VisionHeader.reserved` (`NonZeroPadding`) and all `VisionHeader` dimensions, divisibility, finite normalization parameters, token IDs, and `injection_level <= L` (`InvalidVisionConfig`).
4. **Tensor Table & Payload Geometry**:
   - Rejects truncated/overlong tables (`TruncatedTable` / `InvalidTableSize`), invalid names/dtypes/ranks, dimension or byte-size overflow (`IntegerOverflow`), `byte_size != shape.byteSize(dtype)` (`TensorByteSizeMismatch`), `payload_rel_offset % 64 != 0` (`UnalignedTensorOffset`), out-of-bounds payloads (`TensorOutOfBounds`), duplicate tensor names (`DuplicateTensor`), and overlapping payload byte ranges (`OverlappingTensorData`).
5. **Exact Canonical Manifest Equivalence**:
   - Rejects any `"vision.*"` tensor on a text-only checkpoint (`UnexpectedTensor`), any unexpected/extra tensor (`UnexpectedTensor`), any missing required tensor (including `indexer.{w_q,w_k,w_head}`) (`MissingTensor`), any shape mismatch including projector output dim vs. `targetInjectionDim(injection_level)` (`TensorShapeMismatch`), any dtype mismatch (`TensorDTypeMismatch`), and any total parameter count discrepancy across LM + vision (`ParameterCountMismatch`).
6. **Whole-File SHA-256 Digest & Runtime Capability Guard**:
   - Verifies `SHA-256(bytes[0 .. file_size - 32]) == trailer` in constant time (covering Section B2 `VisionHeader` and all vision payloads); any 1-bit flip fails with `error.ChecksumMismatch`.
   - `CheckpointReader.requireVision()` rejects text-only checkpoints with `error.ModelDoesNotSupportVision`.
