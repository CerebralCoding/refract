REFRACT

> Hierarchical inference. Silicon native.
> 
> ZIG · METAL · APPLE SILICON

Project seed and standing mandate for autonomous engineering agents
Research snapshot: 2026-12-08
Status: Independent research and implementation; no claimed Fujitsu compatibility yet.

1. Mission

Build Refract, an independent, hardware-native implementation of the published Fujitsu PHOTON hierarchical autoregressive language-model architecture, optimized exclusively for Apple Silicon. Reproduce the mathematical architecture, establish correctness, then exploit Metal and unified memory to deliver efficient long-context and concurrent inference. Investigate conversion of existing open-weight Transformers as a separate research track.

This is not a wrapper around a conventional inference runtime, a fork of Mote, a port of an unofficial PHOTON reproduction, or a claim to have reproduced Fujitsu’s unpublished conversion process. Start a new repository and own its design, implementation, tests and provenance.

2. Non-negotiable engineering constraints

• Production engine: Zig and Metal only, macOS arm64 / Apple Silicon. Native system frameworks and the minimal ABI bridge required to access Metal are acceptable. No CUDA, Vulkan, x86 backend, MLX, PyTorch, llama.cpp or external inference runtime as production dependencies.
• Zig CPU reference implementations are required for correctness testing, not as a competing production backend. External research tooling may be used in isolated offline experiments if documented; it must not become a runtime dependency.
• Use custom Metal kernels and explicit control over memory residency, command submission, synchronization and scheduling. Prefer a small dependency surface.
• New Git history; no fork, vendored upstream tree, Git submodule or wholesale import from Mote or third-party PHOTON implementations.
• Do not silently substitute a conventional Transformer for the hierarchical architecture. Unsupported features must fail explicitly.
• No fabricated weights, benchmark results, citations, compatibility claims or successful test reports. Synthetic weights are valid only when explicitly identified as fixtures.
• Correctness precedes optimization. Do not equate aggregate throughput with single-request token rate.
• Preserve source provenance and licenses. No claim of patent clearance or official Fujitsu affiliation.

3. Mandatory research corpus

Primary sources (normative)

P1 — Final peer-reviewed paper: Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa and Akira Sakai. PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation. ACL 2026, pp. 38365–38383.

• Publication: https://aclanthology.org/2026.acl-long.1778/
• PDF: https://aclanthology.org/2026.acl-long.1778.pdf
• Read the complete paper including appendices A–D. Use the final ACL version as the normative baseline; resolve discrepancies explicitly rather than mixing revisions.

P2 — Preprint and historical revisions:

• https://arxiv.org/abs/2512.20687
• https://arxiv.org/abs/2512.20687v1 (2025-12-22)
• https://arxiv.org/abs/2512.20687v2 (2026-01-08)
• https://arxiv.org/pdf/2512.20687v2
• https://arxiv.org/html/2512.20687v2
• https://huggingface.co/papers/2512.20687
• https://yuma-ichikawa.github.io/

P3 — Fujitsu original announcement: https://global.fujitsu/en-global/technology/research/article/topics/202606-photon-architecture

P4 — Fujitsu Kozuchi PHOTON, 2026-12-04: https://global.fujitsu/en-global/pr/news/2026/12/04-02

P4 describes later conversion technology and a native 35B A3B model. It is evidence of reported results, not an implementation specification.

Engineering reference (mandatory)

E1 — Mote: https://github.com/ddalcu/mote

Independent PHOTON implementations (verification team only)

• V1: https://github.com/arumada-5u/verify-photon — research reproduction; https://github.com/arumada-5u/verify-photon/blob/main/docs/photon_framework_design.md
• V2: https://github.com/Chiytako/photon-experiment — implementation experiments and reported architectural corrections; examine failure cases, not just successful benchmarks.
• V3: https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver — experimental conversion/runtime; previously identified as restricted/noncommercial; verify exact license at pinned revision before any use. Do not incorporate its code or weights.
• V4: https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON — third-party artifact, not proof of official compatibility.

Adjacent research

• Block Transformer: https://arxiv.org/abs/2406.02657 ; https://github.com/itsnamgyu/block-transformer
• MEGABYTE: https://arxiv.org/abs/2305.07185 ; https://github.com/lucidrains/MEGABYTE-pytorch (third-party implementation)
• H-Net: https://arxiv.org/abs/2507.07955 ; https://github.com/goombalab/hnet

Block Transformer is a key baseline. MEGABYTE and H-Net are useful comparative designs, not permission to change the PHOTON architecture. Dynamic chunking is a future extension, not part of baseline acceptance.

Source acquisition protocol

Research agents must retrieve primary PDFs and source metadata, record access dates, revisions, hashes and repository commit SHAs in research/sources.lock.md, and inspect actual files rather than relying on summaries. Store permitted research material outside implementation-agent context where needed. Check current availability, licenses, supplementary material, author repositories, model hubs and patents; record unsuccessful searches as such. Do not assert that a source is absent globally simply because a search failed. The links above are a seed manifest; the independent repositories and historical June announcement have not all been freshly audited for this document.

4. Clean-room protocol and Mote boundary

Clean-room scope applies strictly to PHOTON-specific implementation. Split the swarm into specification/verification and implementation roles. Only the former may inspect unofficial PHOTON implementations. They produce independently written behavioural specifications, discrepancy reports and test vectors derived from permitted sources, without copied code, distinctive comments or translated implementation fragments. The implementation team receives the published papers, approved specifications and tests, not the unofficial source trees. Record exposures; do not claim a formal clean room if prior exposure compromises the separation.

Mote is explicitly permitted as an engineering reference/skeleton in the sense of an architectural blueprint, not a fork or imported codebase. Default to independently written code even for permissively licensed infrastructure. Any proposed literal reuse requires explicit approval, license review and attribution, and must be documented as reuse rather than clean-room work. Mote’s MIT license does not override its third-party notices or establish patent freedom. Consult LICENSE and NOTICE at the pinned revision.

5. Mote engineering investigation

Mote is a compact Zig/Metal engine for Qwen4-35B-A3B on Apple Silicon. Its README currently documents macOS 26+, a Zig 0.17.1 toolchain bootstrap, GGUF packs, memory-aware prefill, a native API and terminal agent, device-specific kernels, and reference tests. These are upstream facts, not automatically Refract requirements.

Assign a dedicated agent to inspect the repository at a pinned SHA, identify actual file paths and produce docs/MOTE_REFERENCE.md with a subsystem-by-subsystem mapping. Investigate:

|Mote area                      |Refract design question                                                                                                         |
|-------------------------------|--------------------------------------------------------------------------------------------------------------------------------|
|`build.sh`, build configuration|Reproducible Zig toolchain, Metal compilation, standalone arm64 packaging                                                       |
|`src/`                         |Engine lifecycle, ownership, model loading, tensor descriptors, tokenizer, sampling, request handling                           |
|`kernels/`                     |Metal dispatch, pipeline caching, shader organization, reductions, matmul/matvec, attention, quantized operations               |
|Memory strategy                |Unified-memory budgeting, mapping, storage modes, transient buffers, context capacity, prefill chunking, optional disk streaming|
|Hardware specialization        |Detect GPU family and capabilities; keep correct baseline path and measured specializations                                     |
|`tests/`                       |CPU/GPU numerical comparisons, model/logit parity, end-to-end testing and benchmark discipline                                  |
|`MOTE_PROFILE=1`               |Develop equivalent per-kernel observability under Refract’s own interface                                                       |
|API / agent / release flow     |Reference only; CLI and native inference first; no embedded coding agent required                                               |

Mote’s documented server serializes generation. Refract should instead research real concurrent scheduling after correctness, since concurrency is central to PHOTON’s reported strengths. Do not inherit its Qwen-specific assumptions, MTP, vision tower, disk-streamed n-gram table, quant formats or cache layout blindly. Distinguish general infrastructure from model-specific machinery. Pin Refract’s own supported Zig version after a reproducibility check; macOS 26+ is a proposed starting deployment target, subject to owner approval if compatibility matters.

Useful upstream test entry points documented by Mote: ./build.sh test, tests/api.sh, tests/model.sh, tests/bench.sh. Do not claim these run in Refract or copy their implementations.

6. PHOTON architecture: research-to-code contract

The model is hierarchical and autoregressive, with bottom-up compression and top-down local reconstruction. In a divisible sequence of length T with chunk lengths C_l, the number of level-l states is M_l = T / product(C_1 … C_l). This is sequence compression, not a direct prediction of GPU memory savings. Runtime handling of incomplete chunks must be specified separately from the divisible training case.

Implement four distinct operators: chunk aggregation, causal contextual encoding, conditioning conversion, and bounded local autoregressive decoding. The uppermost latent sequence carries long-range history; lower-level work is scoped to the appropriate local context. Parallelize only independent work; preserve causal dependencies within every chunk and across hierarchy boundaries.

The specification agent must transcribe the operational meaning of Section 2, Figure 1, Appendix A (index sets/masks), Appendix B (recursive consistency and generation) and Appendix D (implementation details) into an original engineering specification, with equation/section references and explicit tensor contracts. In particular establish:

• Exact index convention, chunk boundaries, input/target shifting, BOS/EOS/padding semantics and causal masks.
• Shapes, parameter layouts, converter prefix length and semantics, positional indexing, projection weights, embeddings, norm placement and output heads.
• Distinction between encoder inputs, aggregated summaries, contextual states and decoder reconstructions. Never conflate them.
• Training-time teacher forcing versus runtime scheduling; the exact dependencies between decoder levels and what is legally parallelizable.
• Incomplete prompts, incremental append, chunk rollover, EOS within a chunk, context limits, reset and cancellation.
• Which state persists at each level, lifetimes and cache invalidation; conditions for discarding encoder residency.

Generation modes

HierGen: Baseline hierarchical decoding with encoder-consistent updates from generated tokens. Derive the precise update schedule from P1; do not re-encode on every token by default.

RecGen: Reuse decoder-side reconstructions to advance coarse state rather than repeat full bottom-up encoding. Preserve the required coarse cache and local autoregressive state. Verify conditions for equivalence from Appendix B, including Theorem B.6. A learned model need not satisfy exact recursive consistency; measure divergence rather than promising identical output.

Implement both independently selectable modes, with instrumentation counting encoder invocations, cache updates, local decode steps and token emissions. RecGen after valid prefill must not accidentally call the bottom-up encoding path for ordinary recursive generation. Define any legitimate fallback explicitly.

Training objectives

Token negative log likelihood plus an optional weighted recursive-consistency loss. Extract the exact reconstruction targets, cosine-distance formulation, reduction, weighting and gradient behaviour from P1 rather than inventing a loss. The main published experiments used alpha=0; the paper separately studies nonzero coefficients. Perplexity must use token NLL alone. Teacher-forced HierGen likelihood is not evidence of equivalent RecGen likelihood; the paper explicitly identifies rigorous RecGen likelihood evaluation as unresolved.

7. Published configuration seeds

P1 Appendix D, Tables 16–18. Recheck every module against the paper before freezing a schema.

|Parameter                       |600M     |900M     |1.2B      |
|--------------------------------|--------:|--------:|---------:|
|Vocabulary                      |32000    |32000    |32000     |
|Encoder embedding               |416      |448      |480       |
|Core hidden dimension           |1664     |1792     |1920      |
|FFN dimension                   |4096     |4608     |5120      |
|Attention / KV heads            |32/32    |32/32    |32/32     |
|Head dimension                  |52       |56       |60        |
|Layers per encoder/decoder stack|4        |5        |6         |
|Hierarchy                       |2        |2        |2         |
|Chunk lengths                   |4,4      |4,4      |4,4       |
|Exact total parameters          |646399104|907162368|1229531520|

The first chunker concatenates smaller token embeddings; the second uses a learned projection. Token decoder embeddings use the core hidden dimension. Known paper ambiguity: Table 18 lists converter dimensions 9728/2432 and 2432/2432 despite a 1920-wide stack; listed parameter counts suggest a different interpretation. Do not silently fix the paper. Create a discrepancy issue, compare preprint and appendices, derive candidate shape/count checks and document the chosen interpretation before implementing the 1.2B configuration. A tiny configurable model is the first target; do not assume any official weights are available.

Training reproduction reference: Pile-uncopyrighted (134,217,728,000 tokens, 177,008,913 documents), LLaMA tokenizer, batch 256, context 2048, one epoch, Adam, LR 3e-4, warmup 3000 steps, main alpha=0, DGX H200. This is a published reference, not a compute budget authorized for Refract. P1 also reports a Qwen3-based 2.4B PHOTON experiment trained on RefinedWeb with context 4096. Investigate separately after the small model is correct.

8. Proposed repository structure

Refract/
  build.zig
  build.zig.zon
  README.md
  src/
    main.zig
    core/          # tensor, shape, dtype, ownership, errors
    metal/         # device, buffers, pipelines, dispatch, profiling
    model/         # configuration, tokenizer, weights, architecture
    photon/        # chunker, encoder, converter, decoder, hierarchy
    generation/    # prefill, HierGen, RecGen, session state
    scheduler/     # concurrent scheduling and memory budgets
    reference/     # small independent Zig CPU oracle
  kernels/         # independently authored Metal shaders
  tests/           # deterministic fixtures, integration, numerical parity
  benchmarks/      # reproducible workload drivers and raw measurements
  research/        # source manifest, paper discrepancies, conversion studies
  docs/            # architecture, ADRs, tensor contracts, Mote mapping

This is a proposed skeleton, not a command to create empty modules. The coordinator may refine it through recorded architecture decisions. Keep experimental training/conversion tools separate from the runtime. Use a simple versioned checkpoint manifest with explicit hierarchy and tensor metadata initially; investigate GGUF compatibility or a custom format only after schemas are stable. Never label an ordinary Transformer GGUF as PHOTON merely by changing metadata.

9. Agent swarm workstreams

|Agent / role               |Primary deliverable                                                         |Dependencies                       |
|---------------------------|----------------------------------------------------------------------------|-----------------------------------|
|Coordinator                |`docs/PLAN.md`, task DAG, ownership, decisions, merge gates                 |All agents report here             |
|Paper/specification        |`docs/PHOTON_SPEC.md`, equation map, exact shapes/masks, discrepancy ledger |P1/P2                              |
|Mote reference             |`docs/MOTE_REFERENCE.md`, pinned revision, subsystem mapping, license audit |E1                                 |
|Independent verification   |`research/VERIFICATION.md`, sanitized behavioural tests, failure analysis   |V1–V4; isolated from implementation|
|CPU oracle                 |Tiny deterministic Zig forward pass, independent trace fixtures             |Approved spec                      |
|Metal infrastructure       |Device/buffer/pipeline layer, tests, reproducible build                     |Mote mapping + tensor ABI          |
|Architecture implementation|Chunker/encoder/converter/decoder, config and shape checks                  |Spec, CPU oracle, kernel contracts |
|Generation                 |Prefill, HierGen, RecGen, cache lifecycle, trace tests                      |Architecture + oracle              |
|Model IO                   |Versioned schema, strict tensor validation, tokenizer, fixture serialization|Spec and tensor ABI                |
|GPU kernels                |Numerical primitives, local attention, hierarchy-specific dispatch          |Metal infra + oracle               |
|Training research          |Tiny trainable checkpoint, matched baseline, quality and consistency report |Spec + model IO                    |
|Performance                |Workload driver, memory/latency/throughput measurements, profiling          |Correct runtime                    |
|Conversion research        |Evidence matrix, experiments, falsifiable hypotheses                        |P4; independent track              |
|Reviewer                   |Code provenance, numerical correctness, memory safety and acceptance audit  |Independent from authors           |

Agents may run in parallel only where contracts are stable. Give each task a unique ID, owner, allowed inputs, owned files, dependencies and acceptance tests. Work on isolated branches/worktrees. No two agents edit the same shared interface without coordination. Interface changes require an ADR and notification to dependents. Do not block core work on conversion research. Agents should challenge the specification with evidence rather than defer to a mistaken consensus.

Each handoff reports: task ID; source IDs/revisions; changed files; decisions and assumptions; exact commands executed; test outcomes and raw artifact paths; unresolved issues; downstream impact. A claim of completion without reproducible evidence is not completion. Do not spin indefinitely on missing hardware, weights or external access: record blocker, finish independent work and escalate to coordinator.

10. Implementation phases and gates

G0 — Research and contracts. Acquire papers, pin Mote, complete clean-room exposure register, reconcile masks/shapes, establish tensor ABI, checkpoint schema, toolchain and task DAG. Independent review of causal schedule. Infrastructure can proceed in parallel; no architecture implementation based on unresolved assumptions.

G1 — Mathematical baseline. Tiny deterministic FP32 Zig model, arbitrary hierarchy depth, scalar/reference operations, golden traces, causal tests and parameter counts. No GPU optimizations. Fixtures must be reproducible and explicitly synthetic.

G2 — HierGen. CPU reference generation, partial chunk handling, cached/uncached parity, EOS, reset, deterministic sampling. Establish precise state transitions and trace contract.

G3 — RecGen. Implement independently, test exact-consistency synthetic case, quantify mismatch on learned weights, ensure no unintended encoder calls after prefill. Validate long-horizon behaviour and cache lifetimes.

G4 — Metal parity. Implement custom kernels and hardware-aware dispatch. Compare intermediate tensors and logits against the reference; verify bounded local caches and persistent coarse state. Both modes run on actual Apple Silicon. Build must not require external model runtime.

G5 — Learned model. Obtain a legitimately available compatible checkpoint or train a tiny one, measure NLL/PPL against matched baseline and verify coherent generation. Overfit a small dataset first to catch indexing and target bugs. A random-weight demonstration is not a successful language model.

G6 — Performance. Profile before optimizing, reduce command overhead, fuse justified operations, experiment with batching, quantization and unified-memory residency. Measure each change against frozen correctness and performance baselines. No performance target is promised before measured.

G7 — Packaging. Reproducible arm64 build, standalone refract CLI, documented model schema, license notices, test results and limitations. Optional native API after core completion; no unrelated agent framework required.

Conversion research runs in parallel as C0–C3 (evidence, hypotheses, small-model experiments, quality/throughput evaluation). Never let an unvalidated conversion contaminate the native architecture baseline.

11. Metal and memory priorities

• Inspect device capabilities rather than assuming a specific Apple GPU generation. Test on available Apple Silicon hardware; no fabricated cross-device results.
• Maintain clear ownership of shared/private buffers, mapped weights, scratch arenas and per-session caches. Track alignment, byte counts, lifetimes and in-flight command dependencies.
• Optimize SIMD-group reductions, tiled matrix operations, local attention, gather/scatter and converter projections as justified by profiling. Select precision only after numerical error analysis.
• Avoid CPU/GPU synchronization per primitive; batch commands and reuse pipeline state. Measure submission latency separately from GPU execution.
• Derive cache budget from actual per-level layer/head dimensions, dtype, prefix/local state, batch and context. Track allocated, resident and logical bytes separately where supported. Unified memory does not make residency management irrelevant.
• RecGen encoder release is a measurable design objective; do not claim model-residency savings unless actual references/resources are released and observed.
• Keep long-context multi-session scheduling a first-class concern: per-request ownership, backpressure, fairness, cancellation, admission budget, deterministic isolation and bounded memory. Do not sacrifice single-stream latency without measuring tradeoffs.

12. Required test matrix

|Test                          |Acceptance criterion                                                                            |
|------------------------------|------------------------------------------------------------------------------------------------|
|Shape and parameter accounting|All tensors match approved schema; parameter counts independently verified                      |
|Causality                     |Perturb future tokens; earlier logits unchanged within stated tolerance                         |
|Local isolation               |Unrelated local chunk cannot influence local result except through allowed higher-level context |
|Hierarchical boundaries       |Test length 0/1 and boundary-1/boundary/boundary+1 for each level; empty-input policy explicit  |
|Arbitrary depth               |Tiny L=1,2,3 and nonuniform chunk configurations if spec permits                                |
|Cache parity                  |Cached vs uncached same-mode logits and traces agree within dtype-specific tolerance            |
|Recursive consistency         |Exact-consistency fixture agrees; learned mismatch quantified, not hidden                       |
|Encoder-free RecGen           |Instrumented no unintended encoder invocation during normal recursive decode                    |
|CPU/Metal parity              |Per-op and end-to-end numerical agreement; tolerances justified per dtype                       |
|Model IO                      |Missing/malformed weights, overflow, wrong dimensions and unsupported formats rejected          |
|Session isolation             |Interleaving/cancellation/reset cannot contaminate another session                              |
|Memory scaling                |Per-level logical bytes and measured allocation growth reported separately                      |
|Quality                       |Token-only NLL/PPL, matched baseline and generation samples; RecGen drift reported independently|
|Reproducibility               |Seed, model hash, build SHA, command, hardware and raw output recorded                          |

Use deterministic synthetic tensors with known outputs, randomized small fixtures with fixed seeds, then real trained weights. Do not generate golden fixtures from the implementation under test alone. Test failures must be triaged as spec ambiguity, implementation defect, precision issue or environment blocker. Never loosen tolerances just to get green tests.

13. Benchmark reference and methodology

The paper’s reported results are comparison context, not expected Apple Silicon performance. P1 Table 2 uses separate prefill-oriented (2048 input/128 output) and decoding-oriented (128 input/2048 output) workloads. Verify exact batch selection and memory methodology before reproducing. Compare against vanilla Transformer and Block Transformer at matched parameter/training budgets where feasible.

Historical DE seed values from the original dossier (verify against P1 Tables 2 and 4 before use):

|Model size|Transformer K tok/s|Block K tok/s|PHOTON K tok/s|PHOTON memory GiB/sample|
|----------|------------------:|------------:|-------------:|-----------------------:|
|600M      |1.69               |47.39        |70.43         |0.023                   |
|900M      |2.34               |52.67        |75.52         |0.027                   |
|1.2B      |1.00               |27.55        |43.80         |0.036                   |

Historical 600M RecGen seed: 163.71 K tok/s vs 70.43 HierGen; 0.012 vs 0.023 GiB/sample. These are paper-workload aggregate values, not interactive token rates. The paper’s headline ~1000x throughput per memory is a different metric from speedup. The June announcement’s reported 475x aggregate result must be evaluated under its original conditions, not treated as a target.

Measure Refract with prompt lengths 128, 512, 2048, 8192, 32768 and longer only where supported, output lengths 128/512/2048 where valid, concurrency 1/2/4/8 and capacity sweep. Record prompt/decode throughput separately, aggregate and per-request rates, TTFT, inter-token latency p50/p95, peak/resident memory, cache bytes by level, kernel timings, prefill/decode resource residency, quality and recursive drift. Distinguish cold/warm runs, prefix-cache hits, model precision and sampling modes. Use fixed seeds, repeated trials and raw machine-readable output. Record OS, SoC, GPU cores, RAM, thermal state, toolchain, commit and model hash. Serialize sensitive performance measurements to avoid interference from other agents. Do not compare unlike quantizations or speculative decoding settings without disclosure.

14. Separate research track: Transformer conversion

Fujitsu’s December 4 announcement reports conversion of Laguna S 2.1 (11.4x) and Inkling 2 Small (9.3x), plus native 35B A3B PHOTON versus Gemma 4 26B A4B (up to 8.3x). For converted models the footnote specifies four NVIDIA B300 GPUs, concurrent execution, 15:1 input/output ratio and 90% KV cache hit rate. The native model reportedly scored 56.5% vs 37.6% geometric mean across 26 benchmarks, winning 21. These are vendor measurements, not independently reproduced.

No public official conversion algorithm, native 35B A3B tensor specification or official weights were located in the seed research. Do not infer the unpublished method from marketing figures. Search for new papers, patents, author releases and official repositories; distinguish absence of evidence from proof of unavailability.

Research hypotheses (not established Fujitsu methods): layer partitioning into hierarchy stacks, learned chunk/converter adapters, initialization from pretrained weights, latent/logit distillation, selective freezing and continued pretraining. Evaluate dense models before MoE routing. Investigate positional encoding, token embeddings, global attention loss, expert routing and instruction preservation. Start with an affordable tiny open-weight baseline and a documented license. Compare zero-training initialization against calibrated/distilled and trained variants at matched quality and compute. A renamed or mechanically reshaped checkpoint is not a valid conversion. Report negative results and training requirements.

15. Immediate startup orders for the coordinator

1. Initialize the independent Refract repository and record this seed unchanged as the initial mandate.
2. Launch paper/specification, Mote reference, independent verification and conversion evidence agents in separate contexts. Enforce source-access boundaries before handing out tasks.
3. Establish toolchain and Metal capability probe, tensor ABI and test harness in parallel with research. Do not import Mote.
4. Require the paper agent to resolve or explicitly isolate the Table 18 ambiguity and produce exact causal/indexing and generation-state contracts.
5. Create the task DAG and ownership matrix; assign the tiny FP32 oracle and Metal infrastructure once their interfaces are approved.
6. Run acceptance gates in order and maintain docs/STATUS.md with completed evidence, outstanding tasks and blockers. Stop only for material owner decisions (licensing, budget, scope changes, irreconcilable specification ambiguity); otherwise continue independent unblocked work.
7. Deliver the first milestone as a reproducible tiny hierarchical model with traceable correctness, not a polished CLI with placeholder inference.

16. Definition of done

Refract’s first credible release is a new, standalone Zig/Metal arm64 engine with a verified PHOTON-derived hierarchy, correct HierGen and RecGen, reference/Metal parity, documented checkpoint format, at least one valid learned model demonstration, measured memory and performance results, and reproducible tests and provenance. If compatible weights or training resources are unavailable, release status must explicitly remain a research prototype. Official conversion compatibility is not a release prerequisite and may only be claimed with sufficient evidence.

The core goal is not to imitate Fujitsu’s marketing benchmarks. It is to establish a correct, independently owned hierarchical inference engine and discover how far the architecture can be pushed on Apple Silicon.
