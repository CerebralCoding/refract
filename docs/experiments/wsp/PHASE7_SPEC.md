# REFRACT — Analytical PHOTON Conversion, Phase VII Specification

- **Branch / Worktree:** `exp/wsp-phase7` (`/Users/sebastian/Developer/refract-wsp-phase7`)
- **G0 Merge Commit:** `c962a68b3929dccee956aa1ead952cfc215f9310` (`HEAD^1 = 4121cc217ae6dc255d86a60b6c280e3888d6585c` `exp/wsp`, `HEAD^2 = b0c35c74cd80407a67392012586a0327f12ceb82` `main`, merge-base `2f31cc4dcbdaa2f35dd21bd0b2cd59f738a9aba8`)
- **Control Manifest:** [phase7_control_manifest.json](phase7_control_manifest.json)
- **Phase VI Audit:** [PHASE6_RETROSPECTIVE.md](PHASE6_RETROSPECTIVE.md)
- **Platform:** Apple M5 Max (`Mac17,14`, 18 CPU cores, 128 GiB UMA), macOS `27.3`, Zig `0.17.1`, Metal 4 (`Apple10`), Git `2.56.1` (attribution hooks active).
- **Hard Invariants:** Strictly gradient-free analytical inference (`gradient_status = NOT_WARRANTED`); strictly single-token batch-1 decode (`batch_size = 1`, `load_drafter = false`, `load_mtp = false`, `max_verify_tokens = 1`, `draft_mode = none`); zero hidden replay or eviction fallback; native Zig/Metal for all runtime/tests; all Phase I–VI artifacts byte-immutable; `phase6_holdout_manifest.json` (`0444`) strictly unopened during G1–G6 dev/ablation.

---

## 1. Executed Phase VI Semantics vs. Phase VI Spec

Phase VII corrects documentation and instrumentation to reflect the **actual executed runtime** before changing any numerical behavior:

1. **Stage-1 sub-block reduction (`photon_router_p6.zig:313-315`, `kernels/photon_ops.metal:6206-6221`):**
   - *Executed:* Sub-block log-sum-exp upper bound $\operatorname{logsumexp}_{s \in \{0,1\}}(\log B_{\mathrm{sub}} + U_{h,b,s})$ (not $\max_s U_{h,b,s}$ as written in `PHASE6_SPEC.md` §2.2).
2. **Sticky & forward cross-layer recurrence (`photon_router_p6.zig:770-788,882-921`, `kernels/photon_ops.metal:6935-6940,7057-7078`):**
   - *Executed:* Decayed max over head-max probabilities:
     $$u_b^{\mathrm{eff},(\ell)} = \max\!\bigl(u_b^{(\ell)},\;\operatorname{clamp}(\alpha_{\mathrm{xl}} u_b^{\mathrm{xl},(\ell-1)}, 0, 1)\bigr), \qquad u_b^{(\ell)} \leftarrow \max\!\bigl(\operatorname{clamp}(\gamma u_b^{(\ell)}, 0, 1),\;\operatorname{clamp}(\max_h p_{h,b}, 0, 1)\bigr),$$
     (not additive head-mean sum as written in `PHASE6_SPEC.md` §2.2).
3. **INT8 rounding & scale floors across representations:**
   - Generic KV append (`kv_cache_append_i8_f32`, `rope_qk_kv_append_i8_f32` in `kernels/photon_ops.metal`): `round()` (ties-away-from-zero) + `refract_safe_inv_scale_i8` (`precise::divide(127.0f, max(amax, 1e-20f))` + `isfinite` from `main`).
   - Historical compressed KV blocks (`quantize_kv_blocks_i8_f32` in `kernels/photon_ops.metal`): `rint()` (ties-to-even, matching `main`'s CPU `src/core/quant.zig` `roundToNearestEvenI8`) + `scale = max(absmax / 127, 1e-8f)`.
   - Certified source-key extrema (`buildCertifiedExtremaI8`, `build_kv_extrema_i8_f32`): `scale = max(absmax / 127, 1e-8f) * 1.000001f` + outward `floor`/`ceil`. Note: because historical compressed KV uses rounded INT8 tokens while extrema bound source FP32 keys, resident INT8 token log-mass can slightly exceed the source-key bound near quantization ties (~`0.00345` nats on adversarial 8-row sub-blocks); Phase VII labels this explicitly as a **source-key bound** and verifies it in G1 unit/Metal tests without mutating default runtime behavior.
   - GDN softplus (`kernels/qwen38_gdn.metal`): `main` uses a 5th-order Horner negative tail for `x < -3.0f` (`stable_softplus_f32`).
4. **Outside-cap dynamic allocations (`Qwen3.8-27B` at `128K`):**
   - Inside `recall_kv_cache_cap_mib = 1024` (`~2,016` blocks × `532,480 B` raw INT8 KV = `~1.00 GiB`), compressed KV slots are bounded.
   - Outside the `1 GiB` cap, dynamic runtime buffers total **`~1.63 GiB` at 128K** (`bg_summary_kv` L0–L3 FP32 tree `~1.067 GiB`, `p6_extrema_i8` `sb=2` `~0.504 GiB`, plus `p6_cache_dir`, `p5_cache_single_slot_buf`, `p6_router_scratch`, `p6_sticky_scores`, `p6_xlayer_*`, `bg_frontier_ids`, `bg_log_w_buf`, `p5_layer_bg_*`, and `64 MiB` SWA) → **`~2.63 GiB` total dynamic state**.
   - Additionally, the GPU background emitter (`p6_emit_disjoint_hier_bg`) sets `bg_out_cap = bg_cap` (`~8,229` at 128K) rather than honoring `bg_adaptive_top_m = 64` (CPU path only).
5. **Comparator dispatch gap:**
   - Phase VI conversion controls ran `Qwen38MetalSession`'s generic split-K SDPA (per-Q-head KV reload), whereas `main`'s `Qwen38HybridPhotonSession` (`.exact` mode, `recall_top_k >= 64`) dispatches specialized NAX FA2 prefill (`dense_sdpa_prefill_gqa32_nax_i8`) and GQA-6 KV-sharing single-`exp2` decode (`qwen38_dense_sdpa_decode_gqa6_splitk_i8`).

---

## 2. Primary Contract & Explicit Allocation Scope

Every Phase VII benchmark and ledger record must satisfy and explicitly log:

- **Primary Comparator Contract:** Direct batch-1, cold, no-drafter (`load_drafter = false`, `load_mtp = false`, `max_verify_tokens = 1`, `draft_mode = none`, no suffix speculation) evaluation on **both** `main`'s specialized exact hybrid (`Qwen38HybridPhotonSession`, `--recall exact --recall-top-k 64 --kv-quant i8|f32`) and legacy `Qwen38MetalSession` (bridge control to Phase VI).
- **Explicit Allocation Scope (eliminating the Phase VI `131,072` vs `131,584` silent override):**
  - `prompt_len`: prompt tokens ingested during prefill (e.g., `131,072`).
  - `scored_len`: total tokens scored (`prompt_len + cont_len`, e.g., `131,584`).
  - `last_pos_consumed`: maximum causal token index consumed (`scored_len - 1`).
  - `session_cap`: explicit runtime session allocation capacity (must satisfy `session_cap >= scored_len + alloc_padding`; fail closed if insufficient rather than silently overriding a smaller lock bound).
  - `rfrt_limit`: checkpoint `max_seq_len` / `max_position_embeddings` (`262,144` on both 27B RFRTs).
  - `alloc_padding`: explicit scratch headroom (e.g., `64` tokens), recorded separately from `prompt_len` and `scored_len`.

---

## 3. Phase VII Gate Roadmap (`G0` – `G7`)

| Gate | Objective | Key Deliverables & Exit Criteria |
|---|---|---|
| **G0** | Clean worktree merge (`exp/wsp` + `main`), immutable P1–P6 check, retrospective | **COMPLETE (`c962a68b`, verified #17):** `0` merge regressions (`527+6` pass, `4` documented pre-existing fails), P1–P6 SHA-256 unchanged, `PHASE6_RETROSPECTIVE.md`, `phase7_control_manifest.json`, `PHASE7_SPEC.md`. |
| **G1** | Measurement, counter, replay, comparator & allocation repair (zero default numerical drift) | (1) Post-merge dev drift check (`refract-convert-p6-active` vs G0 `refract-convert`) + `main` fast-native GQA-6/NAX comparator baseline; (2) fix `MetalSession.reset()` + `gpu_stats` checked per-window deltas (`diffChecked`), snapshot save/restore of `p6_router_scratch`/`gpu_stats`, and 9 additive `p6_*` eligibility/shortlist/residency/selection/delivery/overflow counters; (3) layer-aware `RecordedLayerBlockTrace` capture/replay across all 16 full-attn layers, live compressed recorder (`FC_closed_loop`, eliminating `FM` crash), `FD`/`BB` cell support, fail-closed `FI_INT8_ALLHIT`, per-layer timely recall in `phase6_needles.zig` & `phase5_recgen.zig`; (4) explicit allocation scope + `max_verify_tokens=1` clamp for `--draft-mode none`. |
| **G2** | Root-cause oracle & failure decomposition at `32K`–`128K` (dev only) | Run repaired causal cells (`DD`, `FD`, `FI_exact`, `FI_int8_allhit`, `FC_closed_loop`, `FC_open_loop`, `FBG_*`, `BB`) on dev `32K`/`64K`/`128K` to separate routing error, eviction/availability loss, INT8 KV compression error, and background summary error. |
| **G3** | Opt-in 2×2 eviction-routing ablation (`R00`/`R01`/`R10`/`R11`) & cache policy | Gate-controlled opt-in switches (`p6_router_shortlist_resident_only` = Axis A; `p6_router_exclude_evicted_from_norm_sticky` = Axis B) plus outward IEEE-754 extrema post-check and cache retention study under strict 1 GiB cap. |
| **G4** | Background summary tree, GPU `M`-cap enforcement & per-KV-head log-mass | Enforce `bg_adaptive_top_m` budget on GPU emitter (preventing unbudgeted hundreds-of-nodes blowup or silent drops) and evaluate per-KV-head log-mass / summary fidelity improvements on dev `32K`–`128K`. |
| **G5** | Kernel & runtime parity (GQA-6 single-`exp2` SDPA, budgeted snapshots, harnesses) | Port `main`'s GQA-6 KV-sharing + K/V load overlap + branchless single-`exp2` online softmax into WSP decode/prefill SDPA; tighten causal snapshot copy scope & metadata; recalibrate Capability/Needles/RecGen harnesses with full provenance and high-water memory fields. |
| **G6** | Immutable Lock v4 seal & pre-confirmation audit | Seal canonical Lock v4 binding exact G1–G5 operating point, explicit allocation scope, fast-native comparator, and provenance schema; verify zero holdout touches prior to lock. |
| **G7** | One-shot locked holdout confirmation & final report | Single locked run on `0444` holdout (`1K`–`128K` PPL, `16K`–`128K` needles, `16K` RecGen, calibrated Capability), full high-water telemetry, paired group/domain CIs, and `PHASE7_REPORT.md`. |

---

## 4. Oracle Cells & 2×2 Routing Ablation Definitions

### 4.1 Repaired Diagnostic Oracle Cells (G1 / G2)
- **`DD`**: Dense causal prefill + dense exact decode (upper bound).
- **`FD`**: Strict routed causal prefill → dense exact diagnostic decode carrying state (isolates prefill error).
- **`FC_closed_loop`**: Live `compressed_kv_int8` routed prefill & decode recording per-layer `RecordedLayerBlockTrace` without forcing `.exact_kv_oracle` (replaces crashing `FM` path).
- **`FC_open_loop`**: Fixed per-layer trace replay from `FC_closed_loop` under `compressed_kv_int8` (validates exact trace-replay parity).
- **`FI_exact`**: Replay `FC_closed_loop` per-layer trace against exact FP32 KV (isolates compressed KV representation error).
- **`FI_int8_allhit`**: Replay `FC_closed_loop` per-layer trace against unbounded all-hit INT8 KV with `fail_closed_on_compressed_miss = true` (zero misses, zero halo fallback; isolates eviction loss from INT8 quantization).
- **`FBG_*`**: Fixed exact trace with background-summary ablations (`none`, `mean`, `hier_adaptive` capped vs uncapped).
- **`BB`**: Bounded-cache baseline cell explicitly recognized by `parseP6CellKind`.

### 4.2 Opt-In 2×2 Eviction-Routing Ablation (G3)

| Cell | Axis A: `p6_router_shortlist_resident_only` | Axis B: `p6_router_exclude_evicted_from_norm_sticky` | Behavior Under Cache Eviction |
|---|---|---|---|
| **`R00`** (default) | `false` | `false` | Exact Phase VI baseline (evicted blocks consume Stage-1 shortlist, retain Stage-1 bound in Stage-2 softmax, and update sticky/xlayer scores). |
| **`R01`** | `false` | `true` | Evicted blocks excluded from Stage-2 softmax normalization and sticky/xlayer updates. |
| **`R10`** | `true` | `false` | Stage-1 shortlist (`L=128`) skips evicted blocks (`slot == 0xFFFFFFFF`). |
| **`R11`** | `true` | `true` | Resident-only Stage-1 shortlist + resident-only Stage-2 softmax and sticky/xlayer updates. |
