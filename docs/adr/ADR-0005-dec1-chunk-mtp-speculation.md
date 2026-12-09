# ADR-0005: `dec[1]` Parallel Chunk-Conditioned MTP Self-Speculation

- **Status:** Superseded / Pruned from runtime (see git history & `research/HILLCLIMB.md`; flag bit `1 << 4` retired as `FLAG_RETIRED_MTP_HEADS`; coalesced small-M Metal kernels retained)
- **Date:** 2026-12-08
- **Applies to:** Refract-v2 (`RFRT` v2, `dec[1]` generation runtime, frozen-backbone MTP trainer)

## Context

In `RecGen` mode with Rung 1–3 (`W = 128`, `kv_quant = i8`, `i8-nax16` weights), `dec[1]` executes one token per Metal CommandBuffer. Each `M = 1` token decode is strictly memory-bandwidth bound, reading all 7 `dec[1]` transformer layers plus the 49,152-row `lm_head` once per emitted token.

Because PHOTON already computes a coarse chunk plan `U_k^(1)` of length `R_1` for every chunk `k` of `C_1` tokens (`C_1 = 4` in `SmolPHOTON-135M`), `dec[1]` already has a lookahead semantic summary `U_k^(1)[0]` for the remaining tokens in the current chunk. Conditioning lightweight parallel multi-token prediction (MTP) heads on both `dec[1]`'s current hidden state `h_base` and `U_k^(1)[0]` enables 1-pass batched self-speculation inside a single chunk without crossing chunk rollover boundaries.

## Decision

### 1. Config-Gated Architecture (`mtp_num_heads`)

Add `mtp_num_heads: u32 = 0` (`0 <= mtp_num_heads <= 16`) to `PhotonConfig` and `HierarchyMeta`:

- `mtp_num_heads == 0`: disabled. Zero extra parameters, zero runtime overhead, 100% identical to canonical ACL 2026 PHOTON and Rung 1–3.
- `K = mtp_num_heads > 0` (default `K = 3` for `C_1 = 4`): adds `K` FP32 projection matrices in `core_decode_group` (`WeightGroup.decoder_and_head`, never released by `releaseLowerEncoders`):
  - `mtp.head.{i}.proj` of shape `[D, 2 * D]` for `i in 0 .. K - 1` (`D = dec_embed_dim`).
  - For `D = 576, K = 3`: `3 * 576 * 1152 = 1,990,656` parameters (`7.96 MB` FP32, `~2.00 MB` INT8 per-row). Zero duplicate vocabulary projection matrices.

### 2. Parallel Prefix-Conditioned Draft & 1-Pass Batched Verify

At decode position `p` inside chunk `k` (after the previous step produced `tok_curr`, `h_base = active_token_rec`, and `u_chunk = U_k^(1)[0]`):

1. **Draft Cap (`n_draft`):** Never cross the current chunk rollover boundary, `max_new_tokens`, or `max_context_tokens`:
   - When `local_swa_window > 0` (`W > 0`): `rem_chunk = C_1 - open_tokens_len`, `n_draft = min(K, rem_chunk - 1, rem_new_tokens - 1, rem_ctx - 1)`.
   - When `local_swa_window == 0` (canonical local decoder, capacity `R_1 + C_1 - 1`): `free_slots = (C_1 - 1) - open_tokens_len`, `n_draft = (free_slots >= 2) ? min(K, free_slots - 1, rem_new_tokens - 1, rem_ctx - 1) : 0`.
2. **1-Pass Batched Draft (`M = n_draft`):**
   - Form `z = concat(h_base, u_chunk)` (`[2 * D]`).
   - For each head `i in 0 .. n_draft - 1`:
     - `delta_i = mtp.head.{i}.proj @ z`
     - `h_draft_i = RMSNorm(h_base + delta_i, dec[1].final_norm, norm_eps)`
   - Run the shared `lm_head` **once** on `[h_draft_0 .. h_draft_{n_draft - 1}]` (`M = n_draft`) to obtain greedy draft tokens `[d_1 .. d_{n_draft}]` using exact lowest-ID tie-breaking.
3. **1-Pass Batched Verify (`M = 1 + n_draft <= C_1`):**
   - Run `[tok_curr, d_1, ..., d_{n_draft}]` through `dec[1]` + `lm_head` in a single batched pass, yielding verification hidden states `[H_0 .. H_{n_draft}]` and logits `[L_0 .. L_{n_draft}]`.
   - On Metal, Stage 2 (draft + GPU argmax) and Stage 3 (verify + GPU argmax) execute in a **single CommandBuffer** using bandwidth-optimal small-M linear kernels (`matvec_small_m_f32` / `matvec_i8_per_row_small_m_f32`) that read each weight row once and preserve exact `k`-summation order with `M = 1`.

### 3. 100% Lossless Acceptance & Exact KV / SWA Rollback

Speculation is strictly gated to greedy decoding (`sampling.mode == .greedy`) and produces bit-identical tokens to `--no-mtp`:

1. `tok_curr` is already emitted; verify draft tokens in order:
   - `t_1 = argmax(L_0)`. Emit `t_1` (unless EOS/budget stops). If `t_1 == d_1`, continue to `L_1` vs `d_2`, etc.
   - Stop at the first mismatch `t_{j+1} = argmax(L_j) != d_{j+1}` (having accepted `j` draft tokens plus the 1 corrected bonus token `t_{j+1}`), or after emitting bonus `t_{n_draft+1} = argmax(L_{n_draft})` if all `n_draft` drafts matched.
2. **Exact SWA Ring-Buffer Isolation (`W > 0`):**
   - When `mtp_num_heads > 0`, allocate `swa_kv` with `ring_cap = W + 1 + K` (keeping `ring_cap = W + 1` unchanged when `K == 0`).
   - Writing `M = 1 + n_draft <= 1 + K` speculative KV entries at positions `p .. p + n_draft` satisfies `(p + n_draft) - (p - W) = W + n_draft <= W + K < ring_cap`, guaranteeing that rejected draft slots **never** overwrite live window tokens `[p - W .. p]`.
   - On rollback after accepting `n_ingested = 1 + n_accepted` verified positions (`1 <= n_ingested <= M`), rewind `swa_tokens_written = p + n_ingested`, `swa_kv.len = min(swa_tokens_written, W + 1)`, `open_tokens_len`, and `active_token_rec = H_{n_ingested - 1}`. Rejected draft KV slots lie strictly ahead of the cursor and are overwritten on the next step.
3. **Exact Local-Decoder Rollback (`W == 0`):**
   - Rewind `dec_kv[0].len = prev_len + n_ingested` cleanly; no chunk rollover occurs inside the verify batch.
4. **Chunk Rollover:** If `open_tokens_len == C_1` after committing the accepted tokens, trigger standard `dec[2]` / `enc[2]` / `conv[1]` chunk rollover cleanly at the exact accepted boundary.

### 4. `RFRT` v2 Binary Format Extension

- Add `FLAG_HAS_MTP_HEADS: u32 = 1 << 4` to `KNOWN_FLAGS_MASK_V2` (`FORMAT_VERSION_V2` only; `V1` rejects it with `error.UnsupportedFlags`).
- Store `mtp_num_heads` as `u16` little-endian in the existing 2-byte aligned reserved slot `meta_bytes[30..32]` of Section B Base Metadata (keeping `META_BASE_SIZE == 40` and all existing offsets unchanged).
- Anti-spoofing:
  - `FLAG_HAS_MTP_HEADS` set iff `mtp_num_heads > 0` (`flag && K == 0` -> `error.UnsupportedFlags`; `!flag && K > 0` -> `error.InvalidMetadata`).
  - `mtp_num_heads <= 16` (`MAX_MTP_HEADS`).
  - Manifest requires exact `mtp.head.{0..K-1}.proj` tensors in `decoder_and_head` group.

### 5. Frozen-Backbone MTP Training

`refract-convert --train-mtp-heads <K>` resumes from any `RFRT` checkpoint, freezes 100% of base PHOTON parameters (`frozen_max_delta == 0.0`, preserving exact base validation PPL), and trains only `mtp.head.{0..K-1}.proj` via AdamW with cross-entropy + base-model self-distillation KL on intra-chunk offsets `+1 .. +K`.
