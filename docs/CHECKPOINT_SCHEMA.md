# Refract Versioned Checkpoint Schema (`RFRT` v1 / v2)

- **Status**: Normative Model I/O Contract (`src/model/**`, `RFRT` v1 text-only + backwards-compatible `RFRT` v2 multimodal vision extension)
- **Upstream Architectural Spec**: [`docs/PHOTON_SPEC.md`](PHOTON_SPEC.md) (§3, §6, §8), [`docs/adr/ADR-0001-vision-support.md`](adr/ADR-0001-vision-support.md) (§3), [`docs/adr/ADR-0002-dec1-split-region-swa.md`](adr/ADR-0002-dec1-split-region-swa.md) (§5), [`docs/adr/ADR-0004-looped-coarse-encoder-lpt.md`](adr/ADR-0004-looped-coarse-encoder-lpt.md) (§4), [`docs/adr/ADR-0005-dec1-chunk-mtp-speculation.md`](adr/ADR-0005-dec1-chunk-mtp-speculation.md) (§4), [`docs/adr/ADR-0006-sparse-fine-block-recall.md`](adr/ADR-0006-sparse-fine-block-recall.md) (§4), [`docs/adr/ADR-0007-lightning-indexer.md`](adr/ADR-0007-lightning-indexer.md) (§3), & [`docs/adr/ADR-0008-asymmetric-coarse-moe.md`](adr/ADR-0008-asymmetric-coarse-moe.md) (§3)
- **Core Tensor ABI**: [`docs/TENSOR_ABI.md`](TENSOR_ABI.md) (§2)
- **Clean-Room & Anti-Spoofing Policy**: [`docs/MANDATE.md`](MANDATE.md) (§2, §7, §8, §12)

---

## 1. Design Principles

1. **PHOTON-Native Explicit Hierarchy**: Every checkpoint explicitly declares its hierarchical depth $L$, per-level chunk sizes $C_1 \dots C_L$, converter prefix lengths $R_1 \dots R_L$, encoder/decoder dimensions, layer counts, chunker variants, and starting latent mode.
2. **Zero-Copy Apple Silicon Alignment**: All tensor payloads are stored in canonical row-major little-endian layout with strict **64-byte alignment** (both section base and per-tensor relative offsets), ready for zero-copy `mmap` and Metal `newBufferWithBytesNoCopy` in Gate G4+.
3. **Strict Provenance & Synthetic Fixture Marking**: Synthetic test fixtures MUST set `FLAG_IS_SYNTHETIC_FIXTURE` (`flags & 0x1 != 0`) and record their deterministic `provenance_seed` and `spec_version`. Never present synthetic fixtures as trained weights.
4. **Hard Anti-Spoofing & Integrity**: Foreign formats (including `"GGUF"`), non-PHOTON architecture tags, missing/extra/duplicate/mismatched tensors, overlapping/unaligned payloads, integer overflows, truncations, and 1-bit payload corruptions fail explicitly with typed errors.

---

## 2. Binary File Layout (All Little-Endian)

```text
+---------------------------------------------------------------+  offset 0
| Section A: Fixed File Header (128 bytes)                      |
+---------------------------------------------------------------+  offset 128 (= meta_offset)
| Section B: Hierarchy Metadata (40 + 40 * L bytes)             |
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

| Offset | Size | Type | Field | Normative Constraint (v1 / v2) |
|---:|---:|---|---|---|
| `0` | 4 | `[4]u8` | `magic` | Exact ASCII `"RFRT"`. `"GGUF"` fails explicitly with `UnsupportedFormatGguf`; any other value fails with `InvalidMagic`. |
| `4` | 4 | `u32` | `format_version` | MUST equal `1` (canonical text-only) or `2` (optional vision tower, `dec[1]` split-region SWA, looped top coarse encoder `enc[L]`, `dec[1]` parallel MTP heads, `enc[L]`-indexed sparse fine-block recall, trainable Lightning Indexer, and/or asymmetric coarse MoE in `enc[L]`). Any other value fails with `UnsupportedFormatVersion`. |
| `8` | 4 | `u32` | `flags` | Bit `0` (`0x0000_0001`): `is_synthetic_fixture`. Bit `1` (`0x0000_0002`): `FLAG_HAS_VISION_TOWER` (v2 only). Bit `2` (`0x0000_0004`): `FLAG_HAS_SWA_WINDOW` (v2 only; MUST be set iff `local_swa_window > 0`). Bit `3` (`0x0000_0008`): `FLAG_HAS_LOOPED_TOP_ENCODER` (v2 only; MUST be set iff `top_encoder_loops > 1`). Bit `4` (`0x0000_0010`): `FLAG_HAS_MTP_HEADS` (v2 only; MUST be set iff `mtp_num_heads > 0`). Bit `5` (`0x0000_0020`): `FLAG_HAS_SPARSE_RECALL` (v2 only; MUST be set iff `sparse_recall_top_k > 0`). Bit `6` (`0x0000_0040`): `FLAG_HAS_LIGHTNING_INDEXER` (v2 only; MUST be set iff `lightning_indexer_dim > 0`). Bit `7` (`0x0000_0080`): `FLAG_HAS_COARSE_MOE` (v2 only; MUST be set iff `moe_num_experts > 0`). Bits `8..31` reserved and MUST be `0` (`UnsupportedFlags`). |
| `12` | 4 | `u32` | `header_size` | MUST equal `128` (`InvalidHeader`). |
| `16` | 32 | `[32]u8` | `arch_tag` | Exact ASCII `"photon-hierarchical"` followed by `0x00` padding to 32 bytes. Any other tag (e.g. `"llama"`, `"transformer"`, `"qwen3"`) fails with `UnsupportedArchitecture`. |
| `48` | 16 | `[16]u8` | `spec_version` | Non-empty printable ASCII (e.g. `"photon-spec-g0"`) followed by `0x00` padding to 16 bytes (`InvalidMetadata`). |
| `64` | 8 | `u64` | `provenance_seed` | Deterministic fixture/run RNG seed (`0` if unseeded). |
| `72` | 8 | `u64` | `meta_offset` | MUST equal `128`. |
| `80` | 8 | `u64` | `meta_size` | MUST equal `40 + 40 * num_levels + (96 if FLAG_HAS_VISION_TOWER else 0) + (8 if FLAG_HAS_LIGHTNING_INDEXER else 0) + (24 if FLAG_HAS_COARSE_MOE else 0)`. |
| `88` | 8 | `u64` | `table_offset` | MUST equal `meta_offset + meta_size`. |
| `96` | 8 | `u64` | `table_size` | Exact byte length of Section C. |
| `104` | 8 | `u64` | `payload_offset` | MUST equal `alignUp(table_offset + table_size, 64)` and `payload_offset % 64 == 0`. |
| `112` | 8 | `u64` | `payload_size` | Total byte length of Section D; MUST satisfy `payload_size % 64 == 0`. |
| `120` | 4 | `u32` | `tensor_count` | Number of tensor directory entries; MUST match canonical manifest count. |
| `124` | 4 | `u32` | `payload_alignment` | MUST equal `64` (`InvalidAlignment`). |

Total file length MUST satisfy `file_size == payload_offset + payload_size + 32` (checked arithmetic; shorter fails with `TruncatedFile`, longer fails with `TrailingData`).

### 2.2 Section B — Hierarchy Metadata (`40 + 40 * L` bytes)

#### Base Metadata Block (40 bytes)

| Offset | Size | Type | Field | Constraint |
|---:|---:|---|---|---|
| `0` | 4 | `u32` | `num_levels` ($L$) | `1 <= L <= 8` (`MAX_LEVELS`) |
| `4` | 4 | `u32` | `vocab_size` ($V$) | `>= 1` |
| `8` | 4 | `u32` | `enc_embed_dim` ($D_0^{\text{enc}}$) | `>= 1` (NOT constrained by `head_dim` parity per `PHOTON_SPEC.md` §3.2) |
| `12` | 4 | `u32` | `dec_embed_dim` ($D_0^{\text{dec}}$) | `>= 1` (equals core $D$ in all published configs) |
| `16` | 4 | `u32` | `max_seq_len` ($T_{\max}$) | `0` (runtime-chosen) or `>= B = C_1 * ... * C_L` |
| `20` | 4 | `f32` | `rope_theta` | Finite and `> 0.0` (IEEE-754 little-endian bits; default `10000.0`) |
| `24` | 4 | `f32` | `norm_eps` | Finite and `> 0.0` (IEEE-754 little-endian bits; default `1e-5`) |
| `28` | 1 | `u8` | `start_latent_mode` | `0 = learned` (default), `1 = zeros` (Tables 16–18 parity) |
| `29` | 1 | `u8` | `dtype` | `core.DType` tag; MUST be floating-point: `0 = f32`, `1 = f16`, `2 = bf16` |
| `30` | 2 | `u16` | `mtp_num_heads` | Optional parallel chunk-conditioned MTP speculation head count $K$ in `dec[1]` (ADR-0005, `0 <= K <= 16`). `0` = disabled; `> 0` requires `format_version == 2` and `FLAG_HAS_MTP_HEADS` set (mismatch rejected). |
| `32` | 4 | `u32` | `local_swa_window` | Optional `dec[1]` split-region SWA window $W$ (ADR-0002). `0` = canonical PHOTON; `> 0` requires `format_version == 2` and `FLAG_HAS_SWA_WINDOW` set (mismatch rejected). |
| `36` | 4 | `u32` | `top_encoder_loops` | Optional looped top coarse encoder `enc[L]` pass count $R$ (ADR-0004). `0` on disk when `FLAG_HAS_LOOPED_TOP_ENCODER == 0` (decoded as `1`, canonical single-pass); `>= 2` requires `format_version == 2` and `FLAG_HAS_LOOPED_TOP_ENCODER` set (mismatch rejected). |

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
| `37` | 1 | `u8` | `reserved` | MUST be `0x00` |
| `38` | 2 | `u16` | `sparse_recall_top_k` / `reserved` | For `lvl == 0` (`dec[1]`): optional `enc[L]`-indexed sparse fine-block recall top-$K_{\text{blk}}$ (ADR-0006, `0 <= K <= 64`, `> 0` requires `format_version == 2`, `FLAG_HAS_SPARSE_RECALL` set, and `local_swa_window > 0`; mismatch rejected). For `lvl >= 1`: MUST be `0x0000` (`InvalidMetadata`). |

#### Section B2 — Optional `VisionHeader` (96 bytes, RFRT v2 with `FLAG_HAS_VISION_TOWER`)

Present immediately after the `L` per-level metadata records iff `format_version == 2` and `(flags & FLAG_HAS_VISION_TOWER) != 0`:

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

#### Section B3 — Optional `IndexerHeader` (8 bytes, RFRT v2 with `FLAG_HAS_LIGHTNING_INDEXER`)

Present immediately after the `L` per-level metadata records (and Section B2 `VisionHeader` if present) iff `format_version == 2` and `(flags & FLAG_HAS_LIGHTNING_INDEXER) != 0` (ADR-0007 §3):

| Offset | Size | Type | Field | Constraint |
|---:|---:|---|---|---|
| `0` | 2 | `u16` | `lightning_indexer_dim` ($D_{\text{idx}}$) | `1 <= D_idx <= 1024`; requires `local_swa_window > 0` and `D_idx % H_idx == 0` |
| `2` | 2 | `u16` | `lightning_indexer_heads` ($H_{\text{idx}}$) | `1 <= H_idx <= 64`; divides `lightning_indexer_dim` |
| `4` | 4 | `[4]u8` | `reserved` | MUST be all `0x00` (`NonZeroPadding`) |

#### Section B4 — Optional `CoarseMoEHeader` (24 bytes, RFRT v2 with `FLAG_HAS_COARSE_MOE`)

Present immediately after Section B (and optional Sections B2 `VisionHeader` and B3 `IndexerHeader` if present) iff `format_version == 2` and `(flags & FLAG_HAS_COARSE_MOE) != 0` (ADR-0008 §3):

| Offset | Size | Type | Field | Constraint |
|---:|---:|---|---|---|
| `0` | 4 | `u32` | `moe_num_experts` ($E$) | `1 <= E <= 256` (`0` with flag set -> `UnsupportedFlags`) |
| `4` | 4 | `u32` | `moe_top_k` ($K_e$) | `1 <= K_e <= E` and `K_e <= 64` |
| `8` | 4 | `u32` | `moe_num_shared_experts` ($S$) | `0 <= S <= 16` |
| `12` | 4 | `u32` | `moe_intermediate_size` ($D_{\text{exp}}$) | `>= 1` |
| `16` | 1 | `u8` | `moe_norm_topk_prob` | `0 = false`, `1 = true` (`> 1` -> `InvalidMetadata`) |
| `17` | 7 | `[7]u8` | `reserved` | MUST be all `0x00` (`NonZeroPadding`) |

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

- Tensor data is dense row-major (C-contiguous) in little-endian element representation (`f32`, IEEE `f16`, or `bf16` `u16`).
- `CheckpointWriter` emits tensors in canonical manifest order, 64-byte aligned, with deterministic `0x00` padding between tensors and at the end of Section D.
- Section E is the 32-byte `SHA-256` digest computed over `bytes[0 .. file_size - 32]` (covering Fixed Header + Hierarchy Metadata + Tensor Directory Table + Alignment Padding + Full Tensor Payload).

---

## 3. Canonical Tensor Naming Table (Levels $l = 1 \dots L$)

Checkpoint tensor names use 1-based level indices `l = 1 .. L` (matching `PHOTON_SPEC.md` §3/§8; 0-based runtime index is `lvl = l - 1`) and 0-based layer indices `i = 0 .. N - 1`.

Define for each level $l \in \{1, \dots, L\}$:
- `prev_enc_dim` $= D_0^{\text{enc}}$ if $l = 1$, else $D_{l-1}$
- `dec_dim` $= D_0^{\text{dec}}$ if $l = 1$, else $D_{l-1}$
- `q_dim` $= n_{h, l} \cdot d_{h, l}$, `kv_dim` $= n_{kv, l} \cdot d_{h, l}$

### 3.1 Global Embeddings, Output Head & Top-Level Starting Latent

| Canonical Name | Shape | Presence Condition | Weight Group |
|---|---|---|---|
| `enc_embed.weight` | `[V, D_0_enc]` | Always (untied) | `lower_encoder` (or `top_encoder` if $L=1$) |
| `dec_embed.weight` | `[V, D_0_dec]` | Always (untied) | `decoder_and_head` |
| `lm_head.weight` | `[V, D_0_dec]` | Always (untied) | `decoder_and_head` |
| `start_latent` | `[D_L]` | Present **iff** `start_latent_mode == learned` | `decoder_and_head` |
| `top_enc_loop.in_alpha` | `[1]` | Present **iff** `top_encoder_loops > 1` | `top_encoder` |
| `top_enc_loop.out_alpha` | `[1]` | Present **iff** `top_encoder_loops > 1` | `top_encoder` |
| `mtp.head.{i}.proj` | `[D_0_dec, 2 * D_0_dec]` | Present for `i = 0 .. mtp_num_heads - 1` **iff** `mtp_num_heads > 0` | `decoder_and_head` |
| `indexer.w_q` | `[D_idx, D_L]` | Present **iff** `lightning_indexer_dim > 0` | `decoder_and_head` |
| `indexer.w_k` | `[D_idx, D_L]` | Present **iff** `lightning_indexer_dim > 0` | `decoder_and_head` |
| `indexer.w_head` | `[H_idx]` | Present **iff** `lightning_indexer_dim > 0` | `decoder_and_head` |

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
| `level.{l}.encoder.layers.{i}.ffn.w_gate` | `[d_ff, D_l]` *(dense; omitted for $l = L$ when `FLAG_HAS_COARSE_MOE` is set)* |
| `level.{l}.encoder.layers.{i}.ffn.w_up` | `[d_ff, D_l]` *(dense; omitted for $l = L$ when `FLAG_HAS_COARSE_MOE` is set)* |
| `level.{l}.encoder.layers.{i}.ffn.w_down` | `[D_l, d_ff]` *(dense; omitted for $l = L$ when `FLAG_HAS_COARSE_MOE` is set)* |

When `FLAG_HAS_COARSE_MOE` is set (`moe_num_experts > 0`), for top-level encoder $l = L$ ONLY (`WeightGroup.top_encoder` / `core_decode_group`, NEVER `lower_encoder`), each layer `i = 0 .. enc_layers - 1` replaces `ffn.w_{gate,up,down}` with:

| Canonical Name | Shape |
|---|---|
| `level.{L}.encoder.layers.{i}.moe.router.weight` | `[E, D_L]` |
| `level.{L}.encoder.layers.{i}.moe.experts.{e}.w_gate` | `[D_exp, D_L]` (`e = 0 .. E - 1`) |
| `level.{L}.encoder.layers.{i}.moe.experts.{e}.w_up` | `[D_exp, D_L]` (`e = 0 .. E - 1`) |
| `level.{L}.encoder.layers.{i}.moe.experts.{e}.w_down` | `[D_L, D_exp]` (`e = 0 .. E - 1`) |
| `level.{L}.encoder.layers.{i}.moe.shared.{s}.w_gate` | `[D_exp, D_L]` (`s = 0 .. S - 1`) |
| `level.{L}.encoder.layers.{i}.moe.shared.{s}.w_up` | `[D_exp, D_L]` (`s = 0 .. S - 1`) |
| `level.{L}.encoder.layers.{i}.moe.shared.{s}.w_down` | `[D_L, D_exp]` (`s = 0 .. S - 1`) |

Followed by the per-stack final RMSNorm:

| Canonical Name | Shape |
|---|---|
| `level.{l}.encoder.final_norm.weight` | `[D_l]` |

#### Context Converter $\mathcal{U}_\theta^{(l)}$ (`decoder_and_head`)

| Canonical Name | Shape |
|---|---|
| `level.{l}.converter.weight` | `[R_l * dec_dim, D_l]` |
| `level.{l}.converter.bias` | `[R_l * dec_dim]` |

*(Row-major layout with prefix index `r` as the outer axis: `U[r, d] = y[r * dec_dim + d]`, matching `PHOTON_SPEC.md` §3.4.)*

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

Followed by the per-stack final RMSNorm:

| Canonical Name | Shape |
|---|---|
| `level.{l}.decoder.final_norm.weight` | `[dec_dim]` |

### 3.3 Vision Tower & Multimodal Projector Tensors (`WeightGroup.vision_tower = 3`, RFRT v2 with `FLAG_HAS_VISION_TOWER`)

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
   - `format_version` not in `{1, 2}` $\to$ `error.UnsupportedFormatVersion`.
   - `format_version == 1` with `FLAG_HAS_VISION_TOWER != 0` $\to$ `error.UnsupportedFlags`.
2. **Header, Architecture & Provenance Validation**:
   - Rejects truncated headers (`TruncatedFile`), wrong `header_size` (`InvalidHeader`), reserved flag bits (`UnsupportedFlags`), `payload_alignment != 64` (`InvalidAlignment`), non-PHOTON `arch_tag` (`UnsupportedArchitecture`), invalid `spec_version` (`InvalidMetadata`).
   - Rejects section offset/size integer overflow (`IntegerOverflow`), non-contiguous sections (`InvalidHeader`), unaligned `payload_offset` / `payload_size` (`InvalidAlignment`), truncated or oversized files (`TruncatedFile` / `TrailingData`), and non-zero header-to-payload gap bytes (`NonZeroPadding`).
3. **Hierarchy & Vision Metadata Invariants**:
   - Validates `L`, `V`, `D_0_enc`, `D_0_dec`, `max_seq_len`, `rope_theta`, `norm_eps`, `start_latent_mode`, floating-point `dtype`, and every `LevelMeta` (`C_l`, `R_l`, `D_l`, `d_ff`, `n_heads`, `n_kv_heads`, `head_dim % 2 == 0`, `n_heads % n_kv_heads == 0`, `concat` dimension identity `D_l == C_l * prev_enc_dim`, checked cumulative strides and total parameter count).
   - Validates `meta_size == 40 + 40 * L + (96 if FLAG_HAS_VISION_TOWER else 0)` (`InvalidMetadataSize`); when vision is enabled, validates zeroed `VisionHeader.reserved` (`NonZeroPadding`) and all `VisionHeader` dimensions, divisibility, finite normalization parameters, token IDs, and `injection_level <= L` (`InvalidVisionConfig`).
4. **Tensor Table & Payload Geometry**:
   - Rejects truncated/overlong tables (`TruncatedTable` / `InvalidTableSize`), invalid names/dtypes/ranks, dimension or byte-size overflow (`IntegerOverflow`), `byte_size != shape.byteSize(dtype)` (`TensorByteSizeMismatch`), `payload_rel_offset % 64 != 0` (`UnalignedTensorOffset`), out-of-bounds payloads (`TensorOutOfBounds`), duplicate tensor names (`DuplicateTensor`), and overlapping payload byte ranges (`OverlappingTensorData`).
5. **Exact Canonical Manifest Equivalence**:
   - Rejects any `"vision.*"` tensor on a text-only checkpoint (`UnexpectedTensor`), any unexpected/extra tensor (`UnexpectedTensor`), any missing required tensor (`MissingTensor`), any shape mismatch including projector output dim vs. `targetInjectionDim(injection_level)` (`TensorShapeMismatch`), any dtype mismatch (`TensorDTypeMismatch`), and any total parameter count discrepancy across LM + vision (`ParameterCountMismatch`).
6. **Whole-File SHA-256 Digest & Runtime Capability Guard**:
   - Verifies `SHA-256(bytes[0 .. file_size - 32]) == trailer` in constant time (covering Section B2 `VisionHeader` and all vision payloads); any 1-bit flip fails with `error.ChecksumMismatch`.
   - `CheckpointReader.requireVision()` rejects text-only checkpoints with `error.ModelDoesNotSupportVision`.
