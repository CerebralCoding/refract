# Phase VIII · Development contract

**BLOCKED_BEFORE_CONFIRMATION**. Native remains the default. Only the conversion tool opts into these experiments. This is a development screen of one text request at a time. See [identities](phase8_control_manifest.json), [measurements](phase8_dev_ledger.jsonl), [diagnosis](PHASE8_DIAGNOSIS.md) and [decision](PHASE8_REPORT.md).

## Integration

Fetched both SSH heads at the reviewed tips. No descendant delta. The sides had 69 and 37 commits from b0c35c74, with 39 main-side paths. Created exp/wsp-phase8 from dee52d0, verified the P7 lock using a scratch ledger, recomputed all 39 metadata links and independently checked the full file digest, binary, target hashes and 144 × 512 paired targets. The P7 metadata chain stops before the measurements. The file hash covers them.

Merge 3d5b8fa has those heads as its two parents in WSP, main order. Git resolved the overlap cleanly. The CLI retained direct verification and disabled drafting controls. The bridge retained both resource counters and main's IMP dispatch, buffer ownership and autorelease pools. GDN retained tracking with the main kernels. Inspected both parent deltas. The cached whitespace check flagged the inherited Markdown hard break at docs/PROVENANCE.md line 3. Left it intact. No other-family source resolutions. The experiment implements the supplied equations directly in Zig and Metal. No Nefon source or assets were ported.

## G0 test receipts

Separate worktrees and local caches on Apple M5 Max. Times in seconds are runner wall times including cached work. Each cell gives passed/total and elapsed seconds. Full-suite skips were four per checkout. A dash means a filter ran only the 1/1 harness, with no corresponding suite.

| Command or test filter | WSP parent | main parent | clean merge |
|---|---:|---:|---:|
| ReleaseFast build | 82.35 | <0.01 | 73.98 |
| ReleaseFast convert help | 122.58 | 45.33 | 120.90 |
| Full suite | 560/568 · 393.80 | 400/407 · 399.06 | 577/586 · 435.85 |
| QWEN38-PREFILL | 3/4 · 5.73 | 3/4 · 5.62 | 3/4 · 5.72 |
| QWEN38-WAVE1 | — · 1.26 | 2/2 · 2.14 | 2/2 · 2.12 |
| QWEN38-WAVE2 | — · 1.27 | 2/2 · 2.05 | 2/2 · 2.08 |
| VERIFY-M8-FAST | 2/2 · 3.79 | 2/2 · 3.78 | 2/2 · 3.80 |
| P6- | 59/59 · 12.37 | — · 1.26 | 59/59 · 12.59 |
| P7- | 28/28 · 6.11 | — · 1.25 | 28/28 · 6.14 |
| AWSP-P5 | 77/77 · 18.96 | — · 1.26 | 77/77 · 18.94 |
| P8- | — · 1.28 | — · 1.25 | — · 1.27 |

QWEN38-PREFILL skipped one case throughout. Both parents failed gptq_hint8_test and model_families_test. WSP also failed rung6_test and rung10_test (lightning vs lightning_indexer). Main also failed SERVE-MUSE-1 (48 expected, 0 returned). The merge reproduced that union. See local log hashes in the manifest. Existing failures stay open. Any new numerical or lifecycle failure blocks scaling.

Experimental screen build deca43e passed P8- 25/25 (1 integration, 24 module), QWEN38-PREFILL 3/4 with one skip, WAVE1, WAVE2 and VERIFY-M8-FAST 2/2 each, P6- 59/59, P7- 28/28, AWSP-P5 77/77. SERVE- passed 30/31 with the inherited Muse failure. Five tokenizer fixtures on both parents and the merge gave identical IDs and supplied role masks and decoded correctly at each token split. These included multilingual, invalid bytes, code, chat and tool text. This does not certify production template masks, service isolation, or other-family model startup and rollback.

### Shared-kernel regression

The first experimental full suite at 8e0eea1 had 604/614 passes, 4 skips and 6 failures in 434.21 s. The additional failure was photon_hint8_pc_kernels_test.zig line 554, FullQPrep index 2081. The reference was 0.844496 and the GPU returned 0.082008 (limit 1e−5). The generic GDN wrapper still sent 56 and 64 byte parameter records while the new query and KV shaders needed 64 and 72 bytes. The Qwen3.8 direct dispatcher already supplied the new fields. Commit 347e37b makes both callers use one definition with explicit unit step and zero half-phase defaults and checked offsets. The shader is unchanged by the fix. The GdnKernelLib filter then passed 2/2 and P8- passed 29/29 with the original tolerances.

The full rerun on 347e37b passed 605/614 in 428.23 s with four skips and the same five failures as the clean merge. ReleaseFast build and convert help passed. No failure threshold was changed.

## Runtime and evidence boundaries

The final P8- filter passed 29/29 (2 integration and 27 module tests). This includes the actual dispatch predicate with M = 1, 2, 8, 15, 16, 17, 19, 31, 32, 47, 48, 49, 63, 64, 65, 127, 128, 255, 256 and 1024, N on both sides of the limit and invalid K. The Wave tests exercise kernels independently. Eligibility alone does not count as a kernel invocation. Additional standalone collector tests passed 2/2 and split-audit tests passed 1/1.

Use [the job schema](../../../src/conversion/phase8_contract.zig) and the resolved per-row config. The loaded Qwen3.8 header and runtime use 16 GDN/GDN/GDN/attention groups. D = 3 after the residual update, no early KV. Dense N8 and NF use exact recall, K = 64, sufficient limit and no pruning. NV is the vanilla 1024 continuity control. MTP tensors in the file remain inactive. A1 and A share the direct session. C = 1 bypasses pooling, gates and mass. A1 must match the paired first-logit digest, all losses and argmax decisions exactly. Lowest ID wins ties. A top-two gap ≤ 0.0001 is flagged. FP32 operator tolerance is 1e-5 + 1e-4 × absolute reference. Mixed precision WY is tested separately.

Each N8-family cell starts a fresh session with 512 reserved outputs and 64 padding positions. Weights and pipeline initialization are shared within a job. Decode scores target zero from the final prompt logit, then performs one model step per preceding target. Durations exclude CPU scoring. Report synchronized direct prefill and forced decode as instrumented observations only. Session initialization, diagnostic capture, thermal state, physical footprint, process lifetime peak, driver allocation and tracked bytes have separate fields where supported. Sampled bytes are lower bounds and lifetime peaks can include prior cells. Allocation traffic is not bandwidth. No Latch or simultaneous GPU jobs. No tuned comparator was frozen.

P7 uses the WSP checkpoint and its hierarchy, R11, normalized all-layer retention, one sink, B = 16, two sub-blocks, 512 local, shortlist 128, K = 32, background 120, resident backfill and normalization, no resident-only sticky, SDPA 3, fast prefill, group 256, routing 16, refresh 1 and recurrence cadence 4. Sticky γ = 0.85, β = 0.25, cross-layer α = 0.5. The 1024 MiB budget is a ceiling for historical INT8 payload. Retention experiments explicitly override this budget. The first 16-target retention pilot reserved 16 outputs, giving 4176 total positions. Only compare within that block.

The verified dev and calibration split uses entire families. Separate PRNG seeds 8101, 8102 and 8201 identify telemetry, catalog and timetable. All copy variants count as a single generator family. AstGen.zig is one Zig 0.17.1 repository with a common continuation starting at token 132000. The legacy FineWeb-Edu window is debug only. No chat claim. The local split receipt includes exact source revisions, terms, offsets and SHA-256 values for LE u32 IDs and u8 masks. Reject cross-role family, exact and ≥50% shingle containment overlaps, and hold ≥10% for review. Checks cover the active windows. Historical sealed sources were never loaded or certified for future reuse.

## Runbook

Run from /Users/sebastian/Developer/refract-wsp-phase8 with the sibling RFRT and tokenizer paths in the manifest. Use an empty output namespace for a new run. Job files are read once and hashed. Raw outputs use exclusive creation. Reusing an output path fails. A local trace or sidecar is never a tracked artifact. To check the published ledger alone, copy it with `cp -n docs/experiments/wsp/phase8_dev_ledger.jsonl zig-out/phase8/collected.jsonl` if absent.

```
mkdir -p zig-out/phase8
zig version
zig build -Doptimize=ReleaseFast
zig build convert -Doptimize=ReleaseFast -- --help
zig build test --summary all
zig build test -Dtest-filter=P8- --summary all
zig run src/phase8_split.zig -O ReleaseFast
zig build convert -Doptimize=ReleaseFast -- --p8-mode validate --p8-job jobs/p8/control.json
zig build convert -Doptimize=ReleaseFast -- --p8-mode eval --p8-job jobs/p8/a4-dev.json
zig build convert -Doptimize=ReleaseFast -- --p8-mode eval --p8-job jobs/p8/b-repair-dev.json
zig build convert -Doptimize=ReleaseFast -- --p8-mode trace --p8-job jobs/p8/c-fit.json
zig build convert -Doptimize=ReleaseFast -- --p8-mode trace --p8-job jobs/p8/c-fit2.json
zig build convert -Doptimize=ReleaseFast -- --p8-mode trace --p8-job jobs/p8/c-val.json
zig build convert -Doptimize=ReleaseFast -- --p8-mode fit --p8-job jobs/p8/c-ridge.json
zig build convert -Doptimize=ReleaseFast -- --p8-mode verify --p8-job jobs/p8/verify.json
```

Repeat the test command with the other filters in the table. Use eval for all direct jobs, trace for the three shards, fit for each solver job. Run c-zero, c-interp and c-ridge fits before c-val-loop and c-dev. The c-wide jobs require the c-r128-1 fit. Build all shards and sidecars for a run with the same executable. The frozen deca43e screen binary served 106 rows. The preliminary three-row pilot used an unfrozen executable. Build b7cf7bd served the 12 boundary, greedy and visibility rows. It corrected dry-run KV head counts from eight to four and trace width from 2048 to 1024 and made P7 output reservation independent of a dev limit. Estimates from the older validation mode should be discarded. Actual loaded dimensions and measured counts were correct.

Verify checks the pinned published chain, so a new timed run needs its own digest. Each inner job row is preserved verbatim inside a full-payload outer chain. The source object holds the job path, raw job hash, raw output hash, row count and chain head. All 116 inference and trace rows matched exactly one local split record on job, source group, prompt, scored targets and mask. All 105 available post-prefill thermal samples read nominal. The remaining 13 fit rows have no inference targets. Never use a partial job for a claim. Confirmation is disabled in this build.

The final eight rows are regression checks after sharing the RoPE parameter layout. On the 2049 copy fixture, Native, A1, A4, append, replacement, NF and NV matched their prior first-logit hashes, all 16 NLLs and available counters. P7 matched the first-logit hash, NLLs, routing trajectory and directory boundaries. These short checks do not replace the original timings. The original 121 rows remain the byte-identical prefix of the 129-row ledger.

To recheck local raw outputs without writing over the published files, run the following command after reproducing the jobs. The collector defaults to exclusive file creation without `--check`.

```
zig run src/phase8_collect.zig -- --check jobs/p8/pilot.json jobs/p8/control.json jobs/p8/short.json jobs/p8/a4-dev.json jobs/p8/web-debug.json jobs/p8/b-repair-dev.json jobs/p8/b-retention.json jobs/p8/b-paraphrase.json jobs/p8/b-distractor.json jobs/p8/b-small.json jobs/p8/b-switch.json jobs/p8/c-fit.json jobs/p8/c-fit2.json jobs/p8/c-val.json jobs/p8/c-zero.json jobs/p8/c-interp.json jobs/p8/c-ridge.json jobs/p8/c-shuffle.json jobs/p8/c-val-loop.json jobs/p8/c-dev.json jobs/p8/natural.json jobs/p8/sentinel.json jobs/p8/c-r32-0.0001.json jobs/p8/c-r32-1.json jobs/p8/c-r64-0.0001.json jobs/p8/c-r64-0.01.json jobs/p8/c-r64-1.json jobs/p8/c-r128-0.0001.json jobs/p8/c-r128-0.01.json jobs/p8/c-r128-1.json jobs/p8/c-history.json jobs/p8/boundary.json jobs/p8/greedy.json jobs/p8/b-evict.json jobs/p8/c-wide-val.json jobs/p8/c-wide-dev.json jobs/p8/abi-direct.json jobs/p8/abi-p7.json
```
