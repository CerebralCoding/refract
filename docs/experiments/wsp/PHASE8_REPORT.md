# Phase VIII · Can deep rows be skipped?

**Yes for prefill work. Evidence recovery remains unreliable. Keep Native at every length.** On one nested Zig source, C = 4 removed 58% of prefill layer-rows at 4K and 68% at 16K. The corresponding relative perplexity increases were 14.31% and 19.16%. Lexical repair recovered much of the first-token probability on a copy fixture but still failed the full answer. No automatic dispatch change, prefill-only claim, trainable adapter or release is justified.

**BLOCKED_BEFORE_CONFIRMATION · INVESTIGATE_ANALYTICAL**. No eligible arm, promotion lock, confirmation corpus or confirmation ledger. The historical ledger and RFRT files are unchanged. See [spec and runbook](PHASE8_SPEC.md), [arm diagnostics](PHASE8_DIAGNOSIS.md), [calibration](phase8_calibration_report.md), [identities](phase8_control_manifest.json) and [development measurements](phase8_dev_ledger.jsonl).

## Length decisions

All comparisons below are batch-one final_prompt against N8 with 1024-token chunks. The comparator was checked on a short fixture. It was never selected and frozen per workload. Numbers are diagnostic observations from one fresh session per arm, shared model load and fixed order. 512 targets use 511 forced decode steps. The first target comes from the final prompt logit. Seconds include synchronized prefill. Rates exclude scoring. The session wall includes initialization, scoring and teardown with shared weights loaded.

| Prompt | Matched sample | N8 → A4 mean NLL | Relative PPL | Prefill s (ratio) | Forced tok/s (ratio) | Session s | Decision |
|---|---|---|---:|---|---|---|---|
| 1K | 1 synthetic, 16 targets |1.05715 → 1.05715|0%|0.708 → 0.544|20.09 → 20.14|1.479 → 1.313|Native. Exact short fallback, no compression credit.|
| 4K | 1 Zig, 512 |.29415 → .42788|+14.31%|2.464 → .991 (2.487×)|19.78 → 20.06 (1.014×)|28.992 → 27.144|Native. Quality FAIL.|
| 16K | same Zig, 512 |.27702 → .45234|+19.16%|12.481 → 3.154 (3.957×)|18.99 → 19.62 (1.033×)|40.321 → 30.292|Native. Quality FAIL.|
| 32K | 0 |—|—|—|—|—|Native. BLOCKED before 1.2× screen.|
| 64K | 0 |—|—|—|—|—|Native. BLOCKED. No inference from 32K or 128K.|
| 128K | 0 |—|—|—|—|—|Native. BLOCKED before both 2× screens.|

The 4K N8 and A4 PPLs were 1.34199 and 1.53400. At 16K they were 1.31919 and 1.57199. The same 512 targets had identical hashes. The 4K first top-1 change was at index 5 with 479/512 agreements. At 16K it was at 4 with 480/512 agreements. Both first NLLs changed at index zero. One repository is one independent cluster. Each length has one window, making its micro and domain estimates, median, quartiles and worst value identical. One of one exceeds both 1% and 5% at each length. Leaving it out gives no estimate. An informative confidence interval, power calculation or domain generalization is impossible. The collector uses 10,000 paired whole-group draws with Xoshiro256 seed 8 when multiple groups exist and suppresses singleton intervals. No claim family was opened.

On the same 4K input, 320-token append had NLL .41030 (+12.32%), prefill 1.388 s and 19.93 tok/s. Whole-group replacement had .40725 (+11.97%), 2.120 s and 19.90 tok/s. Both missed quality. Relative to A4, replacement recovered 0.02063 nats for 1.129 extra prefill seconds. The 8K timetable example belongs exclusively to calibration validation. The older 4K web probe is debug only. No independent new web, books, scientific, multilingual, math, chat, other-language code or cross-file panel supports claims.

## Cost and feasibility

| Zig pair | Layer-rows | Decode p50 / p95 ms | Slowest step ms | Post-prefill physical GB | Driver GB | Final physical GB | Process peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K N8 |262144|50.42 / 51.44|64.24|29.606|29.253|29.628|29.773*|
| 4K A4 |109888|49.76 / 50.52|52.17|29.608|29.253|29.608|29.773*|
| 16K N8 |1048576|52.42 / 54.12|63.99|30.043|29.689|30.065|30.644*|
| 16K A4 |334144|50.63 / 52.39|53.38|29.755|29.400|29.755|30.644*|

\* Process lifetime peaks sampled after decode include earlier cells. GB uses 10⁹ bytes. Final means after scoring, before session disposal. These are not isolated high-water marks. The sample reports nominal thermal state. A4 retained full logical capacity. The 4K replacement arm reached 29.776 GB physical after prefill. All six sessions returned to 28.293 GB of driver allocation after draining with shared weights still loaded. No memory win is established.

The sum of prefill and forced step times went from 28.295 to 26.462 s at 4K and 39.396 to 29.202 s at 16K. Both measured components were faster on these samples, so the linear model has no positive crossover. This cannot predict natural stopping or 2048-step wall time. Historical P7 at 128K instead saved 10.299 s in prefill and fell from 15.882 to 13.082 tok/s, a linear crossover near 764 decode steps. Actual historical wall improvement for 512 targets was only 0.71%. There was no matched 128K NV control. No comparison across different confirmation inputs is used.

Eliminating 1.95 GB over a fixed 28.32 GB stream would imply only 1.069× under the historical equal-bandwidth assumption, about 0.131× short of 1.2×. This is a conditional calculation. No validated byte-traffic trace or sustained bandwidth calibration exists here. The row reduction cannot be counted as a decode speedup.

## Gate review

| Dimension | Verdict | Basis |
|---|---|---|
| Exact plumbing | PASS on tested fixtures | A1 and short fallback parity. |
| Quality preservation | FAIL | 4K and 16K code point estimates exceed 5%. Domain bounds UNDERPOWERED. |
| Evidence recovery | FAIL | Native copied at 2049. Both repairs missed the full answer. No powered ≥90% recall or ≥80% timely and answer lower bounds. |
| Prefill reduction | PARTIAL | Rows and synchronized times fell. Quality and repeated timing gates failed to qualify. |
| Direct decode | UNDERPOWERED | No balanced launches, tuned comparator or matched 32K/128K rows. |
| Recurrence | BLOCKED | No full nested horizon certification. Changed free stopping. |
| Capability and service | BLOCKED | No fresh paired task bands, 1×/2× budgets or deployment isolation certification. |
| End-to-end | BLOCKED | No paired upper bounds at both 512 and 2048 steps and unequal free stopping. |
| Memory | BLOCKED | Isolated steady and physical peak pair missing. |

Short screening failures stopped expensive scaling. Stream and multi-turn rollback were exercised only in the CPU reference. GPU measurements used final prompts. No fully resumable compressed prefix, lazy repair, selector escalation or combined candidate was promoted. Existing Native, P7 and vanilla paths remain available.

There was one causal rescue on P7. The 2049-token copy answer was correct twice with both exact mappings visible, wrong with them hidden and correct again when reinstated. Restoration matched the original logits, routes and NLL. Physical payload remained resident. On this same fixture A4 stopped after 21 free tokens, both repairs after 25 and Native reached the 64-token budget. The repaired answers diverged at the seventh token. No attribution extends to 64K. See the [matched fixtures](PHASE8_DIAGNOSIS.md).

## Gradient decision

Do not start optimizer work. The >1.25% diagnostic trigger fired on a single code source. There are no independent fully resident 16K and 32K clusters, matched long-context restoration or evidence of a plateau. The analytical baseline already reaches the prefill research speed point in two short samples, but restoring quality and matching generation behavior are necessary for that speed to be useful.

Next test the first deep recurrent layer on several independent, fully resident 16K and 32K groups. Keep D = 3, C = 4 and absolute end coordinates fixed. Compare untouched F, a last-group checkpoint replay, teacher convolution only, teacher SSM only and both at the tail boundary. Require improvement on paired NLL and exact copy across domains and charge replay. If teacher state helps and replay does not, measure the earliest boundary where the gap appears before proposing any learned module.

## Operator summary

On exp/wsp-phase8, 3d5b8fa integrates main, deca43e implements A/B/C, 81048db and 228f042 cover data and evaluation, b7cf7bd adds greedy and matched visibility probes, 8e0eea1 tests dispatch, and 347e37b fixes a shared Metal argument layout. Both parents and the merge were tested. The corrected build passed 605/614 with four skips and the five inherited failures listed in the [spec](PHASE8_SPEC.md). All 29 P8 tests passed. Eight post-fix checks reproduced the original short results. The verifier accepted 129 rows from 38 jobs. Long-context scaling, deployment and confirmation remain blocked. Keep Native everywhere.
