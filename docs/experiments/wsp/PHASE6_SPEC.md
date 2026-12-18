# REFRACT — Analytical PHOTON Conversion, Phase VI Specification

**Branch:** `exp/wsp`  
**Phase V Frozen Baseline:** `9d5c8d072f667158ac510cc5ba192cee0e69b4b1` (post-Phase-V `exp/wsp` start: `224afd607e985b10d8ce0f4a71380e63bfb16eef`; `main` ancestor `2f31cc4dcbdaa2f35dd21bd0b2cd59f738a9aba8`)  
**Frozen Phase VI Lock Build SHA (`build_git_sha`):** `685daf046a320209ba687918945663d5c9997e0d`  
**Frozen Phase VI Lock Commit (`HEAD` at G6 Seal):** `924629ef0351e6267049d74e3308fffb5e7d3cc2`  
**Date:** 2026-12-18  
**Platform:** Native Zig `0.17.1` + Metal 4 (`Apple10`, `MTL4CommandQueue`, `MTL4Compiler`, `MTLTensor`, `MTLTensorAttachments`, `bfloat16`), `Mac17,14` Apple M5 Max (`18` CPU cores, `128 GiB` UMA, `recommended_max_working_set = 115.45 GB`, `max_buffer_length = 86.59 GB`), macOS `27.3` (Build `26C62`, SDK `27.3`)  
**Hard Constraints:** Strictly gradient-free inference and conversion (`gradient_status = NOT_WARRANTED`; zero backpropagation, PyTorch, or MLX); strictly single-token decode (`batch_size = 1`, `load_drafter = false`, `load_mtp = false`, `max_verify_tokens = 1`); zero hidden replay or eviction fallback; all Phase I–V RFRTs, manifests, promotion locks, reports, and `phase2/3/4/5_ledger.jsonl` remain byte-immutable (`error.ProtectedHistoricalPath`).

---

## 1. Phase VI Architecture & Gate Dependency Contract (`P6-G0`–`P6-G7`)

Phase VI resolves the remaining Phase V deficits on `Qwen3.8-27B`—router-limited retrieval at `16K+` (`38.5%`–`58.3%` sealed needles despite `DD` upper bound), coupled prefill-router latency, bounded-cache degradation at `32K`–`128K`, non-monotonic/sampled-only memory reporting, capability floor/ceiling saturation, and short/packed long-context evaluation—under a strictly causal, zero-sync GPU runtime and a 49-field immutable Lock v3 confirmation contract.

| Gate | Objective & Contract | Primary Modules | Dependencies |
|---|---|---|---|
| **`P6-G0`** | Clean preflight audit (`phase6_control_manifest.json`), Darwin/Metal high-water memory telemetry (`memory_telemetry.zig`), strictly disjoint Schema v4 `fit`/`dev`/`holdout` corpus (`phase6_corpus.zig`), hard needle suite (`phase6_needles.zig`), calibrated capability suite (`phase6_capability.zig`), exact statistical engine (`phase6_stats.zig`), and 49-field Lock v3 (`phase6_lock.zig`) | [phase6_control_manifest.json](phase6_control_manifest.json), [memory_telemetry.zig](../../../src/metal/memory_telemetry.zig), [phase6_corpus.zig](../../../src/conversion/phase6_corpus.zig), [phase6_needles.zig](../../../src/conversion/phase6_needles.zig), [phase6_capability.zig](../../../src/conversion/phase6_capability.zig), [phase6_stats.zig](../../../src/conversion/phase6_stats.zig), [phase6_lock.zig](../../../src/conversion/phase6_lock.zig) | Phase V baseline `224afd60` |
| **`P6-G1`** | Strictly causal counterfactual oracle taxonomy (`DD`, `AD`, `FF`, `BB`, `BC`, `CA`, `CB`, `OB`), exact additive log-NLL decomposition, and attention-mass partition audits (`P_t / L_t / G_t / H_t`) | [phase6_oracle.zig](../../../src/conversion/phase6_oracle.zig), [photon_runtime.zig](../../../src/metal/photon_runtime.zig) | `P6-G0` |
| **`P6-G2`** | Option G2-B GPU-native two-stage exact-evidence router: certified outward-rounded INT8 sub-block extrema (`B=16`, `B_sub=8`), Stage-2 exact post-RoPE `logsumexp` over resident `compressed_kv_int8`, head-normalized capped-submodular selection $F_\tau^{\mathrm{sticky}}(S)$ with strictly causal forward cross-layer propagation (`xlayer_alpha`) and turn-boundary refresh triggers $\pi(x_{0:t}, t)$ | [photon_router_p6.zig](../../../src/metal/photon_router_p6.zig), [photon_runtime.zig](../../../src/metal/photon_runtime.zig), [photon_ops.metal](../../../kernels/photon_ops.metal) | `P6-G1` |
| **`P6-G3`** | Zero-copy two-tier bounded compressed INT8 KV cache (`causal_salience_hybrid`), `demote_to_bg_summary` miss policy (zero hidden replay), and shift-stabilized FP64 one-softmax disjoint `L3->L2->L1->L0` hierarchical background frontier (`hier_adaptive`, `M=64`) | [photon_cache_p6.zig](../../../src/metal/photon_cache_p6.zig), [photon_runtime.zig](../../../src/metal/photon_runtime.zig) | `P6-G2` |
| **`P6-G4`** | Strict causal streaming equivalence (`monolithic`, `chunk_512`, `chunk_1024`, `append_4turn`), decoupled `M_tile=64 × Q_route=16` zero-sync GPU prefill (`rt_sync = 0`), and `.storage_mode = .shared` zero-duplication weight upload (`-27.64 GiB` peak UMA) | [photon_runtime.zig](../../../src/metal/photon_runtime.zig), [photon_ops.metal](../../../kernels/photon_ops.metal), [cli.zig](../../../src/conversion/cli.zig) | `P6-G2`, `P6-G3` |
| **`P6-G5`** | Nested RecGen horizon stability (`H=64..2048` via contiguous repartitioning + snapshot-restored `sess_rec_fixed`), Native comparator chunk calibration (`--p4-native-prefill-chunk 1024`), and Capability v2.2 non-saturated `thinking_low` dev calibration | [phase5_recgen.zig](../../../src/conversion/phase5_recgen.zig), [phase6_capability.zig](../../../src/conversion/phase6_capability.zig) | `P6-G2`–`P6-G4` |
| **`P6-G6`** | Immutable 49-field `docs/experiments/wsp/phase6_promotion_lock.json` seal (`--phase6-mode lock_v3_generate`), independent `--phase6-mode lock_v3_verify --p6-strict-v3` audit, and fail-closed Lock v3 confirmation dispatch across `g2_eval`, `g6_recgen`, `g0_needles`, and `g5_capability` | [phase6_lock.zig](../../../src/conversion/phase6_lock.zig), [phase4_pipeline.zig](../../../src/conversion/phase4_pipeline.zig), [phase5_recgen.zig](../../../src/conversion/phase5_recgen.zig), [cli.zig](../../../src/conversion/cli.zig) | `P6-G0`–`P6-G5` |
| **`P6-G7`** | One-shot locked confirmation on sealed `0444` holdout (`1k`–`128k` PPL, `96`-trial `16K` hard needles, nested `H=64..2048` RecGen, `240`-task Capability v2.2) appended to `docs/experiments/wsp/phase6_ledger.jsonl` and reported in `PHASE6_REPORT.md` | [phase6_promotion_lock.json](phase6_promotion_lock.json) | `P6-G6` |

---

## 2. Implemented Mathematical & Systems Specifications

### 2.1 Strictly Causal Attention Partition (`P_t / L_t / G_t / H_t`)

For any target step $t$ (prefill anchor $a$ or decode step $t$) with sliding window $W = 512$, block size $B = 16$, and pinned sink block count $S_{\mathrm{pin}} = 1$, causal history $[0, t]$ is partitioned into four disjoint index sets:

$$P_t = [0, \min(t+1, S_{\mathrm{pin}} B)), \qquad L_t = [\max(0, t+1-W), t],$$
$$H_t = \bigl[0, \lfloor \max(0, t - W) / B \rfloor \cdot B\bigr), \qquad G_t = [H_t^{\mathrm{end}}, L_t^{\mathrm{start}}).$$

- Eligible recall blocks are strictly $b \in [0, \lfloor H_t^{\mathrm{end}} / B \rfloor)$ (`eligibleRecallBlockCount`). No token from $G_t$ or future index $> t$ can ever enter Stage-1 extrema, Stage-2 scoring, or background summaries.
- Every supporting evidence span in `phase6_needles.zig` and `phase6_capability.zig` (`long_grounded_qa`) is verified post-tokenization to lie strictly outside $P_t$, $L_t$, and $G_t$ (with $\ge 1$ block chat margin).

### 2.2 Option G2-B GPU-Native Two-Stage Router (`photon_router_p6.zig`, `photon_ops.metal`)

Option G2-B (`--router-mode p6_g2b_ckv_i8`) is implemented end-to-end on GPU with zero CPU readbacks (`rt_sync = 0`) across four Metal kernels (`p6_stage1_score_extrema_i8_f32`, `p6_stage1_select_shortlist_f32`, `p6_stage2_score_shortlist_ckv_i8_f32`, `p6_select_submodular_topk_f32`):

1. **Certified outward-rounded INT8 sub-block extrema (`CertifiedExtremaI8Store`, `B=16`, `subblock_count = 2` $\Rightarrow$ `B_sub = 8`):**
   For each sub-block $(b, s)$ and KV head $k_h$, let $m_{b,s,k_h,d} = \min_{j \in (b,s)} k_{j,k_h,d}$ and $M_{b,s,k_h,d} = \max_{j \in (b,s)} k_{j,k_h,d}$ over post-RoPE keys, with outward-padded scale:
   $$\sigma_{b,s,k_h} = \frac{\max_d \max(|m_{b,s,k_h,d}|, |M_{b,s,k_h,d}|)}{127} \cdot (1 + 10^{-6})$$
   (`OUTWARD_SCALE_SLACK = 1.000001`), quantizing $\underline{q} = \lfloor m / \sigma \rfloor \in [-127, 127]$ and $\overline{q} = \lceil M / \sigma \rceil \in [-127, 127]$. This guarantees $\underline{q}_d \sigma \le k_{j,d} \le \overline{q}_d \sigma$ for every token $j$ and coordinate $d$ under IEEE-754 FP32 arithmetic. Stage-1 computes the certified dot-product upper bound for query $q_h$:
   $$U_{h,b} = \frac{1}{\sqrt{d_h}} \max_{s \in \{0,1\}} \sigma_{b,s,k_h} \sum_{d=0}^{d_h-1} \max(q_{h,d}\underline{q}_{b,s,k_h,d},\; q_{h,d}\overline{q}_{b,s,k_h,d}),$$
   retaining a shortlist $\mathcal{L}$ of size $L = \min(N_{\mathrm{elig}}, \alpha K, 256)$ (locked $\alpha = 4, K = 32 \Rightarrow L = 128$).
2. **Stage-2 exact token post-RoPE `logsumexp` over resident `compressed_kv_int8` (`p6_stage2_score_shortlist_ckv_i8_f32`):**
   For each shortlisted block $b \in \mathcal{L}$ resident in the bounded INT8 KV cache (`slot != 0xFFFFFFFF`), Stage-2 dequantizes the exact per-token post-RoPE keys $k_j$ directly from its resident cache slot and computes per-head block log-evidence:
   $$z_{h,b} = \operatorname{logsumexp}_{j \in b} \left( \frac{\langle q_h, k_j \rangle}{\sqrt{d_h}} \right), \qquad p_{h,b} = \frac{\exp(\beta_{\mathrm{inv}} (z_{h,b} - \max_{b' \in \mathcal{L}} z_{h,b'}))}{\sum_{b' \in \mathcal{L}} \exp(\beta_{\mathrm{inv}} (z_{h,b'} - \max_{b'' \in \mathcal{L}} z_{h,b''}))},$$
   with locked inverse temperature $\beta_{\mathrm{inv}} = 1.0$. Evicted blocks (`slot == 0xFFFFFFFF`) are excluded from exact selection (`require_resident_for_exact = true`) and demoted cleanly to the hierarchical background frontier with zero hidden replay.
3. **Head-normalized capped-submodular selection with causal sticky & forward cross-layer prior (`p6_select_submodular_topk_f32`):**
   Maintaining per-layer decayed sticky score $u^{(\ell)}_b(t) = \gamma\,u^{(\ell)}_b(t-1) + \bar{p}^{(\ell)}_b(t)$ ($\bar{p}^{(\ell)}_b = \frac{1}{H_q}\sum_h p^{(\ell)}_{h,b}$) and strictly causal forward cross-layer prior $u^{\mathrm{xlay},(\ell)}_b(t) = u^{(\ell)}_b(t) + \alpha_{\mathrm{xl}} \cdot u^{(\ell-1)}_b(t)$ (propagating only $\ell - 1 \to \ell$ within the same causal step, never backward or across future steps), greedy selection maximizes:
   $$F_\tau^{\mathrm{sticky}}(S) = \frac{1}{H_q} \sum_{h=1}^{H_q} \min\!\left(\tau, \sum_{b \in S} p_{h,b}\right) + \beta_{\mathrm{sticky}} \sum_{b \in S} u^{\mathrm{xlay},(\ell)}_b(t), \qquad |S| \le K,$$
   with pinned sink block `0` always included. Locked `OP-P6-Bal` parameters: `sb = 2`, `alpha = 4`, `tau = 0.75`, `gamma = 0.85`, `beta = 0.25`, `xlayer_alpha = 0.50`, fixed `K = 32` (`adaptive_cov = 0.0`).
4. **Strictly causal turn-boundary refresh trigger $\pi(x_{0:t}, t)$ (`--p6-turn-trigger`):**
   Forces an immediate causal router refresh whenever the current causally observed token belongs to the resolved Qwen3.8 chat/thinking control set `{248045 (<|im_start|>), 248046 (<|im_end|>), 248068 (<think>), 248069 (</think>)}`, binding `p6_causal_turn_trigger_tokens_csv = "248045,248046,248068,248069"` in Lock v3.

### 2.3 Decoupled `M_tile=64 × Q_route=16` Zero-Sync Prefill & Streaming Equivalence (`photon_runtime.zig`)

- `OP-P6-Bal` decouples the matrix-multiply tile width `M_tile = 64` (`--p5-group-q 64`) from the causal router refresh stride `Q_route = 16` (`--p6-prefill-route-q 16`), splitting each tile into `M_tile / Q_route = 4` causal sub-groups (`CausalSubGroup`).
- Before the layer loop, `p6_xlayer_sticky` is snapshotted into `p6_xlayer_tile_base` and seeded into per-subgroup slots `p6_xlayer_sub[slot]` on GPU (`encodeCopyFloats`) with zero host stalls (`rt_sync = 0`).
- **Strict causal streaming invariance (`P6-G4`):** Prefill chunking (`chunk_512` vs `chunk_1024`) yields bit-identical routing and output distributions (`kl_vs_mono = 2.83e-4`, `top1_match = true`, `rt_sync = 0`).
- **Shared-storage weight upload (`cli.zig:loadPhotonWeightsP6`):** Uploading `MetalPhotonWeights` with `.storage_mode = .shared` eliminates unified-memory host/private duplication on Apple Silicon UMA (`-27.64 GiB` peak process footprint: `28.60–31.10 GiB` across `16K`–`128K`).

### 2.4 Bounded Two-Tier INT8 Cache & Disjoint Hierarchical Background Frontier (`photon_cache_p6.zig`)

- **Capacity sizing (`slotsForCapacityBytes`):** For `Qwen3.8-27B` ($L_a = 16$ full-attention layers, $H_{kv} = 4$, $d_h = 256$, $B = 16$), raw INT8 KV payload is $M_{\mathrm{i8}}(\text{1 blk}) = 2 L_a B H_{kv}(d_h + 4) = 532{,}480\text{ B} = 520\text{ KiB/block}$ (`QWEN38_27B_INT8_BYTES_PER_BLOCK`), plus host directory metadata (`DIRECTORY_BYTES_PER_SLOT = 56 B`). Under the locked `1024 MiB` cap (`--p4-kv-cap-mib 1024`), capacity is $C \approx 2{,}016$ blocks (`32,256` tokens resident).
- **Zero-copy two-tier policy (`--p5-cache-policy causal_salience_hybrid`):** Partitions slots into (a) protected slots: pinned sink `[0..1)`, protected recent ring, and logarithmic-age stratified coverage backbone (`[0,1), [1,4), [4,16), [16,64), [64,256), [256,1024), [1024, +\infty)`), plus (b) flexible salience slots governed by online causally decayed attention salience $u_b(t)$ (`SlotRole`: `.pinned`, `.recent`, `.coverage`, `.salience`). Eviction never moves or copies live GPU blocks.
- **Disjoint shift-stabilized FP64 one-softmax background frontier (`--one-softmax-bg hier_adaptive --p4-bg-top-m 64`):** Builds an exact disjoint cover of $H_t \setminus S_{\mathrm{exact}}$ over the 16-ary summary tree (`L3 -> L2 -> L1 -> L0`, `BG_TREE_FANOUT = 16`), verifying zero overlap with exact resident blocks, zero uncovered eligible blocks, and zero future tokens (`CacheP6Error`: `FutureTokenAdmitted`, `DuplicateCoverage`, `MissingCoverage`, `ResidentInBackground`, `DemotedInExact`, `DemotedMissingInBackground`). Evicted shortlisted blocks are strictly demoted (`--p5-miss-policy demote_to_bg_summary`).

### 2.5 High-Water Memory Telemetry (`memory_telemetry.zig`) & Exact Statistical Engine (`phase6_stats.zig`)

- **Memory telemetry:** Polls Darwin `task_vm_info` (`phys_footprint`, `ledger_phys_footprint_peak`), `getrusage` (`ru_maxrss`), Metal `MTLDevice.currentAllocatedSize`, and tracked allocator/cache/buffer ownership at `DEFAULT_POLL_CADENCE_MS = 20 ms`, recording `M_peak`, `M_prefill`, `M_steady`, `M_final`, `PeakBoundKind` (`.os_lifetime_watermark` vs `.sampled_lower_bound`), and `NSProcessInfoThermalState`.
- **Statistical inference (`phase6_stats.zig`):**
  - **Paired log-NLL cluster bootstrap:** `10,000` replicates (`DEFAULT_BOOTSTRAP_REPLICATES`, SplitMix64 seed `2026_1217_0601`), exact $G^G$ enumeration for $G \le 5$ groups, mapping to relative PPL only at reporting time via $100(\exp(\Delta_{\mathrm{nats}}) - 1)\%$. Non-inferiority margins: `+5%` ($\log 1.05$) and `+1%` ($\log 1.01$).
  - **Paired binary inference (needles & capability):** Exact two-sided Clopper-Pearson 95% CIs, exact two-sided McNemar test on discordant pairs $(n_{10}, n_{01})$, and Newcombe Method 10 paired-difference 95% CIs (two-sided and one-sided 95% lower bound).

### 2.6 Explicitly Rejected / Deferred Proposals

- **Gradient-based recovery / LoRA / QAT:** Rejected (`gradient_status = NOT_WARRANTED`); strictly zero backpropagation in Phase VI.
- **Speculative decoding (`drafter` / `MTP`):** Forbidden in all evaluation and confirmation modes (`load_drafter = false`, `load_mtp = false`, `max_verify_tokens = 1`).
- **Eviction fallback (`stateless_halo_fallback`) or hidden CPU KV reload:** Rejected in Lock v3; only `demote_to_bg_summary` is permitted.
- **Budgeted adaptive-$K$ early stopping (`--p6-adaptive-cov > 0`):** Implemented in `photon_router_p6.zig` and tested in `P6-G2`, but disabled (`acov = 0`, fixed `K = 32`) in locked `OP-P6-Bal` because fixed `K = 32` achieved `20/24` `DD`-identical hard needle parity and `15.89 tok/s` without early-stop variance.
- **Character-level lipograms (`forbidden_letter`) and `exact_word_count` in Capability IF:** Rejected after dev calibration showed Qwen3.8 `<think>` character-counting loops (`100%` truncation at `768` tokens); replaced in Capability v2.2 with whole-word `forbidden_word` + 6 structural checks at `1536` tokens.

---

## 3. Data Ownership, Disjoint Corpus Construction & Benchmark Specifications

### 3.1 Independent Schema v4 Contiguous Corpus (`phase6_corpus.zig`, `phase6_corpus_manifest.json`)

Built deterministically via `--phase6-mode g0_corpus_build` (`split_seed = "refract-phase6-split-v1-20261218"`, `chat_format_version = "qwen38_native_jinja_v2"`) into `zig-out/phase6-corpus` (`28,945,987` stored tokens; `tokens.bin` = `115,783,948` B, SHA-256 `af9df969ad32ee665891d6443f7b86068e33e2022bb746d22ae416f3b3a29058`; `role_masks.bin` = `28,945,987` B, SHA-256 `a3b41193931f033bde2221ec2aa44866604442b8b3bf978fade4c8e080315d5e`):

- **Prior P1–P5 exclusion (`prior_exclusion`):** Indexed all `6,760` Phase IV docs (`13,498,762` tokens) and `276` Phase V confirmation groups (`60,091,811` tokens) = **`73,590,573` total prior tokens**, extracting `3,431,910` winnowing fingerprints (`k = 13`, `w = 32`, guaranteed catch for any copied span $\ge 44$ tokens). Accepted Phase VI corpus has **`0` prior winnowing matches**, **`0` cross-partition doc/group overlap**, and **`0` packed windows** (`100%` contiguous single-document windows across all `fit`/`dev`/`holdout` suites).
- **Model-agnostic degeneracy filter (`degeneracy_filter_frozen`):** Applied uniformly before splitting: `min_unique_token_ratio_4k = 0.14`, `max_top_line_fraction = 0.08`, `max_repeated_8gram_fraction = 0.30`, `min_byte_entropy_bpb = 3.20`. Out of `1,487` candidates seen, `605` were accepted (`fit = 279`, `dev = 154`, `holdout = 172`; `140` rejected for prior winnowing, `114` within-batch dupes, `628` degeneracy).
- **Split-before-windowing & `0444` seal:** Documents are assigned to `fit`, `dev`, or `holdout` by SHA-256 group hash *before* window slicing; `phase6_holdout_manifest.json` (`fd3345464d9f7b37327c9c0091d8e2cca7eb9ebd4f82043859f99e5002b41ed9`) is sealed read-only (`0444`).
- **Fail-closed Darwin/POSIX disk guard (`checkAvailableDiskSpaceBytes`, `cleanupSafePhase6AcquisitionCache`):** Refuses acquisition if free space `< --min-free-disk-gib` (default `32 GiB`), enforces `MAX_ACQUISITION_CACHE_BYTES = 12 GiB`, and auto-deletes only dedicated verified acquisition subdirectories upon zero-leak completion (unless `--keep-acq-cache` is passed).

| Holdout Suite (`phase6_holdout_manifest.json`) | `prompt_len` | `cont_len` | Windows (100% Contiguous) | Domains Represented | Primary Native Comparator |
|---|---|---|---|---|---|
| `1k` | `1,024` | `512` | `42` | `7` (`fineweb_edu`:7, `dolma_books`:7, `scientific_papers`:7, `code`:5, `math`:6, `chat`:4, `multilingual`:6) | `f32` (`chunk=1024`) |
| `4k` | `4,096` | `512` | `42` | `5` (`fineweb_edu`:13, `dolma_books`:12, `scientific_papers`:12, `math`:4, `multilingual`:1) | `f32` (`chunk=1024`) |
| `16k` | `16,384` | `512` | `24` | `3` (`fineweb_edu`:11, `dolma_books`:10, `scientific_papers`:3) | `f32` (`chunk=1024`) |
| `32k` | `32,768` | `512` | `15` | `3` (`fineweb_edu`:7, `dolma_books`:6, `scientific_papers`:2) | `f32` (`chunk=1024`) |
| `64k` | `65,536` | `512` | `12` | `3` (`fineweb_edu`:3, `dolma_books`:7, `scientific_papers`:2) | `i8` (`chunk=1024`) |
| `128k` | `131,072` | `512` | `9` | `3` (`fineweb_edu`:1, `dolma_books`:7, `scientific_papers`:1) | `i8` (`chunk=1024`) |

### 3.2 Hard Disjoint Needle Suite (`phase6_needles.zig`, `phase6_hard_needles_v1`)

Generates `96` holdout trials at `16K` (`prompt_len = 15,360`; `8` hard categories × `3` distance strata × `4` reps, strictly disjoint from dev & P1–P5 seeds): opaque random nonces, exact post-tokenization key/value spans & `B=16` block-straddling coverage, near-duplicate distractors, paraphrase keys, multilingual entries, code namespaces, multi-hop chains, and aggregation queries, with every supporting span verified strictly outside $P_t$, $L_t$, and $G_t$. Locked holdout `suite_sha256 = 52f76e6e35ff60ad416ecde9d793a0137d68421e6d8da09783e81b78997d6c96`.

### 3.3 Calibrated Capability v2.2 Suite (`phase6_capability.zig`, `phase6_cap_verifier_v2`)

Generates `240` fresh holdout tasks (`60` per category × `4` categories) under `thinking_low` (`systemPrompt = "Reasoning effort is set to low. Keep your thinking brief and focused."`, `presence_penalty_milli = 0`, stop tokens `<|im_end|>,<|endoftext|>`):
- `math` (`max_new_tokens = 1536`): 6 multi-step subfamilies (`linear_system_3x3`, `crt_3mod_system`, `combinatorics_incl_excl`, `exact_rational_2stage`, `signed_recurrence_a8`, `fermat_mod_power`), exact rational verification.
- `code_reasoning` (`max_new_tokens = 896`): 6 subfamilies (`zig_loop_trace`, `c_bitwise_trace`, `python_list_trace`, `sql_having_sum`, `bug_line_off_by_one`, `complexity_nlogn`).
- `instruction_following` (`max_new_tokens = 1536`): 6 non-lipogram multi-constraint subfamilies (`forbidden_letter = 0`, `exact_word_count = 0`, whole-word case-insensitive `forbidden_word`, exact bullets `0/3/4`, exact sentences `2/3/4`, start/end tokens, verbatim ALL-CAPS keyword, `min_uppercase_words = 3..4`).
- `long_grounded_qa` (`max_new_tokens = 1536`, `long_qa_prompt_tokens = 4608`): 4 multi-fact synthesis subfamilies (percentage expansion + node deduction, 3-hop active chain, 4-value rank-order difference, weighted spend − rebate + 10% surcharge) with `3` supporting evidence spans verified strictly outside $P_t$, $L_t$, and $G_t$ amid near-duplicate, superseded, draft, and expired decoys.
- Locked holdout `task_set_sha256 = 2eb070d81006017d849f98212b61e722c10fca968bb94ab3286e74f552e00b21`.

---

## 4. Immutable 49-Field Lock v3 Schema & Exact Sealed Identities

`docs/experiments/wsp/phase6_promotion_lock.json` (`schema_version = 3`) is generated purely from metadata/hashes via `--phase6-mode lock_v3_generate` (zero holdout model evaluations) and enforced fail-closed at runtime across `g2_eval`, `g6_recgen`, `g0_needles`, and `g5_capability` via `phase6_lock.verifyPhase6ConfirmationRuntime` (rejecting any live oracle/diagnostic hook, subset limit, protected P1–P5 path, duplicate `run_id`, build/binary/checkpoint/tokenizer/corpus/suite hash mismatch, or operating-point drift). Historical Phase V Lock v1 (`docs/experiments/wsp/phase5_promotion_lock.json`, `canonical_sha256 = a63d783150054bca38df735e0aaf531ae12fe1bc765f983eb5090349d6bfb2ce`) remains untouched and readable under `--phase6-mode lock_v3_verify` without `--p6-strict-v3`.

| Bound Field | Exact Immutable Value |
|---|---|
| `phase6_promotion_lock.json` `canonical_sha256` | `26dba69729a83dc687ed34fe8dd5d6d6279e3cb219561c204e1f94784bc035bb` |
| `phase6_promotion_lock.json` `file_sha256` | `57c1aa0190771c846e6fbae6a57bbbd2a96e4d84e3747063c26fdb2f8b53b9ea` |
| `build_git_sha` / `build_flags` | `685daf046a320209ba687918945663d5c9997e0d` / `zig build convert -Doptimize=ReleaseFast` |
| Frozen `zig-out/bin/refract-convert-p6-active` `binary_sha256` | `4f0bfd19a93d95255b5e24f16e62ac96870a04d74eab5ede32f587908a35170f` |
| `native_rfrt_full_sha256` (`qwen38-27b-p3-256k-hint8.rfrt`) | `241408526471775de2623712fac47170254e2a317bd7b3c804d5efd5d7a10f46` |
| `native_rfrt_manifest_sha256` | `3f8a849bd53392d0027a2f116ff6b3b037776a3139fe06118c1879fba47a5551` |
| `candidate_rfrt_full_sha256` (`exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt`) | `c06c66ff0607b505f10a780135eda7dea528a8158fabc71fcdd6747fdcdc2ce5` |
| `candidate_rfrt_manifest_sha256` | `aaf6e0bbddfe1a041709f25c61d6b15fa4d7ff63f766cad1c1c5faa9673c3f01` |
| `tokenizer_sha256` / `tokenizer_config_sha256` | `0997f410c57a1f4e...` / `207c03c41a06a9c3...` |
| `chat_template_sha256` / `chat_format_version` | `af16f654968d47d0...` / `qwen38_native_jinja_v2` (`include_assistant_eos = false`) |
| `source_manifest_sha256` / `holdout_manifest_sha256` | `7dcda7b6caf96d90...` / `fd3345464d9f7b37...` |
| `native_f32` & `native_i8` comparators | `prefill_chunk = 1024`, `batch_size = 1`, `load_drafter = false`, `load_mtp = false`, `max_verify_tokens = 1`, `weight_quantization = "hint8"` |
| Locked `op` (49 fields, `OP-P6-Bal`) | `causal_group_frontier`, `p6_g2b_ckv_i8`, `p5_group_q = 64`, `p6_prefill_route_q = 16`, `turn_trigger = 248045,248046,248068,248069`, `sb=2,alpha=4,tau=750,kmin=16,acov=0,slack=0`, `gamma=850`, `beta=250`, `xl=500`, `compressed_kv_int8`, `1024 MiB`, `causal_salience_hybrid`, `demote_to_bg_summary`, `hier_adaptive` (`M=64`), `K=32`, `W=512`, `max_context = 131072`, `fused_hint8 = true`, `release_lower_enc_weights = true`, `strict_causal_invariance = true`, `measurement_mode = "isolated_gpu_lock"`, `seed = 42` |
| `expected_run_id` / `expected_ledger_path` | `p6_g7_confirm` / `docs/experiments/wsp/phase6_ledger.jsonl` |

---

## 5. Exact Reproducible Commands

Every command below uses verified CLI flags from [src/conversion/cli.zig](../../../src/conversion/cli.zig). Run one GPU workload at a time under exclusive GPU ownership.

### 5.1 Build Frozen Binary & Run All Verification Tests (`134/134`)

```sh
zig build convert -Doptimize=ReleaseFast -- --help
# `build.zig` runs `convert_exe` via `addRunArtifact` (emitted under `.zig-cache/o/<hash>/refract-convert`)
mkdir -p zig-out/bin
cp "$(ls -t .zig-cache/o/*/refract-convert | head -n 1)" zig-out/bin/refract-convert-p6-active
shasum -a 256 zig-out/bin/refract-convert-p6-active

zig build test -Dtest-filter="P6-" --summary all
zig build test -Dtest-filter="AWSP-P5" --summary all
```

### 5.2 Disjoint Corpus Build, Dev Oracle & Streaming Equivalence (`P6-G0` / `P6-G1` / `P6-G4`)

```sh
# Disjoint Schema v4 fit/dev/holdout corpus build (with 32 GiB disk guard & auto-cleanup)
zig-out/bin/refract-convert-p6-active --phase6-mode g0_corpus_build \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B \
  --p6-p4-base-dir zig-out/hf-cache/refract-phase4 \
  --p6-p5-confirm-dir zig-out/hf-cache/refract-phase5-confirm \
  --p6-acq-dir zig-out/phase6-acq \
  --p6-out-dir zig-out/phase6-corpus \
  --min-free-disk-gib 32

# P6-G1 strictly causal counterfactual oracle (dev partition only)
zig-out/bin/refract-convert-p6-active --phase6-mode g1_oracle \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B \
  --p4-manifest zig-out/phase6-corpus/phase6_dev_manifest.json \
  --p4-suite 16k --p4-eval-limit 4 \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p6-cells DD,FF,BB,BC --p5-swa-w 512 --sparse-recall-k 32 --p5-group-q 64

# P6-G4 streaming equivalence (monolithic vs chunk_512 vs chunk_1024 vs append_4turn)
zig-out/bin/refract-convert-p6-active --phase6-mode g4_stream_profile \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B \
  --p4-manifest zig-out/phase6-corpus/phase6_dev_manifest.json \
  --p4-suite 16k --p4-eval-limit 2 \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p5-prefill-mode causal_group_frontier --router-mode p6_g2b_ckv_i8 \
  --p5-group-q 64 --p6-prefill-route-q 16 --p6-turn-trigger \
  --p6-subblock-count 2 --p6-shortlist-alpha 4 --p6-submodular-tau 0.75 \
  --p6-sticky-gamma 0.85 --p6-sticky-beta 0.25 --p6-xlayer-alpha 0.50 \
  --p4-recall-repr compressed_kv_int8 --p4-kv-cap-mib 1024 \
  --p5-cache-policy causal_salience_hybrid --p5-miss-policy demote_to_bg_summary \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 64 --sparse-recall-k 32 \
  --p5-swa-w 512 --fused-hint8 --p5-release-lower-enc-weights \
  --ledger-out zig-out/phase6_g4_stream_verify_ledger.jsonl
```

### 5.3 Seal & Verify Immutable Lock v3 (`P6-G6`)

```sh
zig-out/bin/refract-convert-p6-active --phase6-mode lock_v3_generate \
  --p5-lock-out docs/experiments/wsp/phase6_promotion_lock.json \
  --p4-manifest zig-out/phase6-corpus/phase6_holdout_manifest.json \
  --p5-source-manifest zig-out/phase6-corpus/sources.json \
  --p5-required-suites 1k,4k,16k,32k,64k,128k \
  --p5-binary-path zig-out/bin/refract-convert-p6-active \
  --p5-build-git-sha 685daf046a320209ba687918945663d5c9997e0d \
  --p5-build-flags "zig build convert -Doptimize=ReleaseFast" \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B \
  --native-hint8-rfrt zig-out/models/qwen38-27b-p3-256k-hint8.rfrt \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p4-native-prefill-chunk 1024 --run-id p6_g7_confirm --max-context 131072 \
  --p5-prefill-mode causal_group_frontier --router-mode p6_g2b_ckv_i8 \
  --p5-group-q 64 --p6-prefill-route-q 16 --p6-turn-trigger \
  --p6-subblock-count 2 --p6-shortlist-alpha 4 --p6-submodular-tau 0.75 \
  --p6-sticky-gamma 0.85 --p6-sticky-beta 0.25 --p6-xlayer-alpha 0.50 \
  --p4-recall-repr compressed_kv_int8 --p4-kv-cap-mib 1024 \
  --p5-cache-policy causal_salience_hybrid --p5-miss-policy demote_to_bg_summary \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 64 --sparse-recall-k 32 \
  --p5-swa-w 512 --fused-hint8 --p5-release-lower-enc-weights \
  --p6-thinking-mode thinking_low --p6-cap-tasks 60 --p6-cap-long-qa-tokens 4608 \
  --p6-needle-prompt-len 15360 --p6-needle-trials 96 \
  --ledger-out docs/experiments/wsp/phase6_ledger.jsonl \
  --p5-dev-criterion "lexicographic_p6_g6_v1:strict_causal_invariance+20/24_16k_hard_needles_dd_parity+10.0309_16k_ppl_95.3pct_closure+15.89tps_16k_14.56tps_128k+H2048_recgen_pass+31.10GiB_128k_peak"

zig-out/bin/refract-convert-p6-active --phase6-mode lock_v3_verify \
  --p6-strict-v3 --p6-lock docs/experiments/wsp/phase6_promotion_lock.json
```

### 5.4 One-Shot Locked Confirmation Arms (`P6-G7`)

All confirmation runs bind the frozen binary, Lock v3, sealed `0444` holdout manifest, and append-only `docs/experiments/wsp/phase6_ledger.jsonl`:

```sh
# 1. Locked Holdout PPL (`g2_eval`; repeat for 1k/4k/16k/32k/64k/128k; Native f32 <=32k, Native i8 all suites, Candidate OP-P6-Bal)
zig-out/bin/refract-convert-p6-active --phase4-mode g2_eval --allow-confirmation \
  --p6-lock docs/experiments/wsp/phase6_promotion_lock.json \
  --p4-manifest zig-out/phase6-corpus/phase6_holdout_manifest.json \
  --p5-source-manifest zig-out/phase6-corpus/sources.json \
  --p5-binary-path zig-out/bin/refract-convert-p6-active \
  --p5-build-git-sha 685daf046a320209ba687918945663d5c9997e0d \
  --p5-build-flags "zig build convert -Doptimize=ReleaseFast" \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --p4-suite 16k --max-context 16896 \
  --run-id p6_g7_confirm:16k_cand --ledger-out docs/experiments/wsp/phase6_ledger.jsonl \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p5-prefill-mode causal_group_frontier --router-mode p6_g2b_ckv_i8 \
  --p5-group-q 64 --p6-prefill-route-q 16 --p6-turn-trigger \
  --p6-subblock-count 2 --p6-shortlist-alpha 4 --p6-submodular-tau 0.75 \
  --p6-sticky-gamma 0.85 --p6-sticky-beta 0.25 --p6-xlayer-alpha 0.50 \
  --p4-recall-repr compressed_kv_int8 --p4-kv-cap-mib 1024 \
  --p5-cache-policy causal_salience_hybrid --p5-miss-policy demote_to_bg_summary \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 64 --sparse-recall-k 32 \
  --p5-swa-w 512 --fused-hint8 --p5-release-lower-enc-weights

# 2. Locked 16K Hard Needles (96 holdout trials, paired Native i8 + Locked OP-P6-Bal)
zig-out/bin/refract-convert-p6-active --phase6-mode g0_needles --p6-partition holdout --allow-confirmation \
  --p6-lock docs/experiments/wsp/phase6_promotion_lock.json \
  --p4-manifest zig-out/phase6-corpus/phase6_holdout_manifest.json --p4-suite 16k \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B \
  --native-hint8-rfrt zig-out/models/qwen38-27b-p3-256k-hint8.rfrt --p4-native-kv-i8 --p4-native-prefill-chunk 1024 \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p6-needle-prompt-len 15360 --p6-needle-trials 96 --p6-needle-cells g2b \
  --p5-prefill-mode causal_group_frontier --router-mode p6_g2b_ckv_i8 \
  --p5-group-q 64 --p6-prefill-route-q 16 --p6-turn-trigger \
  --p6-subblock-count 2 --p6-shortlist-alpha 4 --p6-submodular-tau 0.75 \
  --p6-sticky-gamma 0.85 --p6-sticky-beta 0.25 --p6-xlayer-alpha 0.50 \
  --p4-recall-repr compressed_kv_int8 --p4-kv-cap-mib 1024 \
  --p5-cache-policy causal_salience_hybrid --p5-miss-policy demote_to_bg_summary \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 64 --sparse-recall-k 32 \
  --p5-swa-w 512 --fused-hint8 --p5-release-lower-enc-weights \
  --run-id p6_g7_confirm:16k_needles --ledger-out docs/experiments/wsp/phase6_ledger.jsonl

# 3. Locked Nested RecGen Stability (H=64,256,512,1024,2048)
zig-out/bin/refract-convert-p6-active --phase5-mode g6_recgen --allow-confirmation \
  --p6-lock docs/experiments/wsp/phase6_promotion_lock.json \
  --p4-manifest zig-out/phase6-corpus/phase6_holdout_manifest.json \
  --p5-source-manifest zig-out/phase6-corpus/sources.json \
  --p5-binary-path zig-out/bin/refract-convert-p6-active \
  --p5-build-git-sha 685daf046a320209ba687918945663d5c9997e0d \
  --p5-build-flags "zig build convert -Doptimize=ReleaseFast" \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --p4-suite 16k --max-context 16896 \
  --p5-recgen-horizons 64,256,512,1024,2048 \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p5-prefill-mode causal_group_frontier --router-mode p6_g2b_ckv_i8 \
  --p5-group-q 64 --p6-prefill-route-q 16 --p6-turn-trigger \
  --p6-subblock-count 2 --p6-shortlist-alpha 4 --p6-submodular-tau 0.75 \
  --p6-sticky-gamma 0.85 --p6-sticky-beta 0.25 --p6-xlayer-alpha 0.50 \
  --p4-recall-repr compressed_kv_int8 --p4-kv-cap-mib 1024 \
  --p5-cache-policy causal_salience_hybrid --p5-miss-policy demote_to_bg_summary \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 64 --sparse-recall-k 32 \
  --p5-swa-w 512 --fused-hint8 --p5-release-lower-enc-weights \
  --run-id p6_g7_confirm:16k_recgen --ledger-out docs/experiments/wsp/phase6_ledger.jsonl

# 4. Locked Capability v2.2 Holdout (240 tasks = 60/category, paired Native i8 + Locked OP-P6-Bal)
zig-out/bin/refract-convert-p6-active --phase6-mode g5_capability --p6-partition holdout --allow-confirmation \
  --p6-lock docs/experiments/wsp/phase6_promotion_lock.json \
  --p4-manifest zig-out/phase6-corpus/phase6_holdout_manifest.json \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B \
  --native-hint8-rfrt zig-out/models/qwen38-27b-p3-256k-hint8.rfrt --p4-native-kv-i8 --p4-native-prefill-chunk 1024 \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p6-thinking-mode thinking_low --p6-cap-tasks 60 --p6-cap-long-qa-tokens 4608 \
  --p5-prefill-mode causal_group_frontier --router-mode p6_g2b_ckv_i8 \
  --p5-group-q 64 --p6-prefill-route-q 16 --p6-turn-trigger \
  --p6-subblock-count 2 --p6-shortlist-alpha 4 --p6-submodular-tau 0.75 \
  --p6-sticky-gamma 0.85 --p6-sticky-beta 0.25 --p6-xlayer-alpha 0.50 \
  --p4-recall-repr compressed_kv_int8 --p4-kv-cap-mib 1024 \
  --p5-cache-policy causal_salience_hybrid --p5-miss-policy demote_to_bg_summary \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 64 --sparse-recall-k 32 \
  --p5-swa-w 512 --fused-hint8 --p5-release-lower-enc-weights \
  --run-id p6_g7_confirm:cap_v22 --ledger-out docs/experiments/wsp/phase6_ledger.jsonl
```

---

## 6. Complexity, Byte Footprints, Test Inventory & Known Limitations

### 6.1 Asymptotic Complexity & Exact `Qwen3.8-27B` Memory Footprints ($L_a=16, H_{kv}=4, d_h=256, B=16$)

- **Option G2-B decode step complexity:** Stage-1 extrema scan $O(L_a \cdot \text{sb} \cdot N_{\mathrm{elig}} H_q d_h)$ in INT8 (`sb = 2`); Stage-2 exact token scoring $O(L_a \cdot L B H_q d_h)$ with fixed shortlist $L = 128$; submodular top-$K$ $O(L_a \cdot K L H_q)$ (`K = 32`); attention $O(L_a (W + KB + M) H_q d_h)$ (`W = 512`, `KB = 512`, `M = 64`) — bounded exact attention work independent of $T$.
- **Decoupled prefill complexity:** Linear in $T$ for GDN layers + $O(T / Q_{\mathrm{route}})$ GPU router invocations (`Q_route = 16`) with zero host syncs (`rt_sync = 0`) and `M_tile = 64` matrix tiles.

| Context $T$ (Blocks $T/16$) | Native `f32` KV | Native `i8` KV | `OP-P6-Bal` Bounded INT8 KV (`1024 MiB` cap) | `OP-P6-Bal` Certified Extrema (`sb=2`) | `OP-P6-Bal` Hier BG Tree (`L0`–`L3`) | `OP-P6-Bal` Total Dynamic State (+`64 MiB` SWA) |
|---|---|---|---|---|---|---|
| `4K` (`256`) | `0.500 GiB` | `0.127 GiB` | `0.127 GiB` (`100%` res) | `0.016 GiB` | `0.033 GiB` | `0.239 GiB` |
| `16K` (`1,024`) | `2.000 GiB` | `0.508 GiB` | `0.508 GiB` (`100%` res) | `0.063 GiB` | `0.133 GiB` | `0.767 GiB` |
| `32K` (`2,048`) | `4.000 GiB` | `1.016 GiB` | `1.000 GiB` (`98.4%` res) | `0.126 GiB` | `0.267 GiB` | `1.455 GiB` |
| `64K` (`4,096`) | `8.000 GiB` | `2.031 GiB` | `1.000 GiB` (`49.2%` res) | `0.252 GiB` | `0.533 GiB` | `1.848 GiB` |
| `128K` (`8,192`) | `16.000 GiB` | `4.063 GiB` | `1.000 GiB` (`24.6%` res) | `0.504 GiB` | `1.067 GiB` | `2.633 GiB` |

### 6.2 Verified Unit & Live Metal Test Inventory (`134/134` Passing on Frozen Binary `4f0bfd19...`)

| Test File | Filter Prefix | Count | Verified Coverage |
|---|---|---|---|
| [tests/phase6_corpus_test.zig](../../../tests/phase6_corpus_test.zig) | `P6-CORPUS` | `10` | Winnowing exclusion, degeneracy filter, split-before-windowing, `0444` seal, hard needles, Capability v2.2 verifier & metadata-only ledger, Darwin `statvfs` disk guard |
| [tests/phase6_lock_test.zig](../../../tests/phase6_lock_test.zig) | `P6-LOCK-V3` | `7` | 49-field canonical Lock v3 round-trip, exhaustive negative mutation matrix, historical v1 audit compatibility, Schema v4 holdout seal, `g2_eval` & `g6_recgen` Lock v3 dispatch (`f32`/`i8` + fail-closed) |
| [tests/phase6_oracle_test.zig](../../../tests/phase6_oracle_test.zig) | `P6-G1` | `8` | Causal taxonomy (`DD`/`AD`/`FF`/`BB`/`BC`/`CA`/`CB`/`OB`), additive NLL identity, mass partition, locked-mode oracle rejection |
| [tests/phase6_router_test.zig](../../../tests/phase6_router_test.zig) | `P6-G2` | `10` | Certified outward INT8 extrema soundness, Stage-2 `logsumexp`, capped-submodular selection, sticky & forward cross-layer propagation, GPU/CPU parity |
| [tests/phase6_cache_bg_test.zig](../../../tests/phase6_cache_bg_test.zig) | `P6-G3` | `7` | Monotonic capacity sizing, `causal_salience_hybrid` zero-copy retention, disjoint `L3->L2->L1->L0` cover invariants, FP64 one-softmax stability |
| [tests/phase6_causal_stream_test.zig](../../../tests/phase6_causal_stream_test.zig) | `P6-G4` | `6` | Monolithic vs chunked vs multi-turn streaming invariance, decoupled `M_tile × Q_route` causality, zero host syncs |
| [tests/phase6_recgen_test.zig](../../../tests/phase6_recgen_test.zig) | `P6-G5-RECGEN` | `5` | Contiguous `H=64..2048` repartitioning, snapshot-restored `sess_rec_fixed`, router-isolation rejection in confirmation |
| [tests/phase6_memory_test.zig](../../../tests/phase6_memory_test.zig) | `P6-MEM` | `5` | Monotonic Darwin/Metal high-water marks, `PeakBoundKind`, thermal severity tracking |
| Phase V Regression Suites | `AWSP-P5` | `76` | Full backwards-compatibility across Phase V Lock v1, Schema v3, solver, oracle, router, cache, and stats |

### 6.3 Known Limitations & Scope Boundaries

- **Zero raw text or credentials in committed artifacts:** All manifests, locks, and JSONL ledgers under `docs/experiments/wsp/` store strictly metadata, aggregate statistics, and SHA-256 hashes; raw holdout text, responses, and HF tokens are never committed or printed.
- **Native comparator precision scope:** Native `f32` KV (`128 KiB/tok`) is bound as primary comparator on `1k`–`32K` (`<= 4.0 GiB` KV); on `64K` and `128K`, Native `i8` (`--p4-native-kv-i8`, `chunk = 1024`) is bound as primary comparator (`2.03` / `4.06 GiB` KV) while standalone Native `i8` is also locked as a secondary efficiency control on `1k`–`32K`.
- **Long-context domain coverage:** At `16K`–`128K`, strictly contiguous non-packed single documents are naturally concentrated in `dolma_books`, `fineweb_edu`, and `scientific_papers` (`3` domains at `16K`–`128K`, `5`–`7` domains at `1K`–`4K`; `0` packed windows anywhere).
- **Single-batch, single-token scope:** All timings and memory footprints measure `batch_size = 1`, greedy single-token decode (`max_verify_tokens = 1`), and strictly gradient-free analytical weights (`gradient_status = NOT_WARRANTED`). Final one-shot locked confirmation outcomes on sealed holdout are recorded exclusively in `docs/experiments/wsp/phase6_ledger.jsonl` and analyzed in `docs/experiments/wsp/PHASE6_REPORT.md`.
