# Phase VIII · Where information is lost

All numbers below are development observations. The [full ledger](phase8_dev_ledger.jsonl) retains repeats, exact fallbacks, teacher substitutions and negative controls. The preliminary five-target 2049 pilot preceded the frozen screen build. Do not combine output counts across pilots, repetitions, roles or sources. Reproduce from [the runbook](PHASE8_SPEC.md).

## A · Row counts and numerical controls

At 2049, prompt head 256, middle 1280 and tail 513 produced 320 groups and 1089 deep rows. The pilot compared mean NLL 0.044082 for Native and A1 with 6.779134 for A4. On 16 scored targets of this fixture N8, repeat, A1 and chunks 256/512/1024/2048 all gave the same first logits and loss trajectory, mean 1.084361. The chunk prefill times in that order were 1.2104/1.1455/1.3230/1.1600 s, and the 1024 repeat took 1.1422 s. NF and NV changed NLL at target zero, with means 1.073449 and 1.045095, respectively. All reproduced the answer. N8 recorded no sparse or short FP32 rows. NF recorded 32,768 short FP32 rows. No vanilla extrapolation.

On 4K Zig, all 64 scored losses and the first logit vector repeated for A4. The table uses an untuned N8 and shows the first differing greedy decision under teacher forcing, indexed from zero. All compressed rows differed in NLL at zero.

| Arm | Deep rows/layer | NLL | ΔPPL % | Prefill s | Forced tok/s | First change |
|---|---:|---:|---:|---:|---:|---:|
| N8 |4096|0.337483|0|2.462|19.626|—|
| A1 |4096|0.337483|0|2.297|19.769|—|
| A2 |2432|0.485436|15.95|1.404|19.909|9|
| A4 |1600|0.451699|12.10|1.003|20.034|5|
| A4 repeat |1600|0.451699|12.10|1.013|19.689|5|
| A8 |1184|0.567848|25.91|0.862|19.756|5|
| Mean |1600|0.460726|13.12|0.992|20.055|5|
| Last |1600|0.556705|24.51|0.990|20.040|5|
| Energy |1600|0.474880|14.73|1.003|19.822|5|
| No jump |1600|0.488721|16.33|1.009|19.573|9|
| No mass |1600|0.510101|18.84|1.013|20.043|5|
| End |1600|0.497504|17.35|1.004|19.727|5|
| Center |1600|0.474794|14.72|1.000|19.785|5|
| Tail 2048 |2752|0.431894|9.90|1.584|19.777|61|

A4 recorded 59,136 fine and 50,752 pooled prefill layer-rows (109,888 vs 262,144). Its coarse chunks had 256/256/256/64 rows. It logged 16 stacked and 77 other single-read calls, 37,440 jumped rows, minimum cancellation ratio 0.9477, largest gain 1.0551, no zero or clipped groups, no sparse dispatch and 4,032 decode layer-rows. The single-read condition is 17–64 rows, M ≤ 47 or N ≤ 16384, K divisible by 128, per-channel eligible bank and hardware support. Main's disabled fused alternatives remain disabled. The 64K/128K row formulas are projections only. The P6 debug web window gave 2.411557 vs 2.415167 mean NLL over 64 targets. It is excluded from new estimates.

The scalar [oracle and planning tests](../../../src/qwen38/phase8_plan.zig) cover affine recurrence composition, repeated keys, cancellation, fractional phases, causality, split, rollback and append. Observed maximum absolute errors were 6.79e−8 for FP32 recurrence, 5.45e−7 for Metal pooling, 3.72e−6 for jumped gates and 6.69e−8 for equal-score INT8 attention. Pool diagnostics had maximum absolute error 0.14226 at large magnitude, maximum relative error 2.65e−7. Sequential and mixed-precision WY state errors were 5.79e−8 and 3.00e−4 (WY limit 0.005). The isolated gate lifecycle probe reported one live buffer and driver bytes 1,572,864 before and 1,835,008 after drains. It does not certify full-session lifetime stability.

## B · Retention, selection and consumption

[Retention](../../../src/metal/photon_retention_p8.zig) uses an exact prior token frequency table, eight past summaries, prior variance floor 1e−6, weight 0.25, four regions and earlier-index ties. A protected neighbor uses another slot. For the 4K copy input the required range [1355,1374) spans two blocks. Below, R/S/C counts refer to exact residency, selection and consumption by at least one active layer at prefill end. The primary diagnostic event is the first answer decision. Summary-only delivery does not count.

| P7 setting | Slots | Cache bytes | Evictions | R/S/C | Vetoes | Mean NLL, 16 targets | First wrong | Prefill s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 MiB |263|140077123|0|2/2/2|0|0.26149|6|7.258|
| 64 MiB |125|66581619|131|1/1/1|0|0.43091|0|7.166|
| Matched 0% |123|66611890|133|2/2/2|0|0.27731|6|7.405|
| Rarity 5% |123|66611890|133|2/2/2|2|0.28091|6|7.115|
| All 5% |123|66611890|133|2/2/2|12|0.20574|6|7.504|
| All 10% |123|66611890|133|2/2/2|41|0.22750|6|7.159|

At matched bytes, all four arms had both blocks throughout scoring. Each active policy read 6,291,456 bytes. All 5% spent 18.59 ms indexing and 1.05 ms in lookups. The 125-slot plain cache had worse coverage than the 123-slot matched control. This comparison alone cannot establish eviction causality.

[Lexical selection](../../../src/conversion/phase8_evidence.zig) sees only the observed prompt. Append repeats the selected tokens before the tail and increases physical length and mass. Replacement restores the head checkpoint and recomputes all intervening middle dependencies with whole intersected groups expanded at absolute positions. Only the new supports are active. A failed session is discarded. Other groups still have compressed state. No query-conditioned prefix is shared.

| 4K copy, 32 targets | Selected tokens | Final cursor | Layer 3 rows charged | First-logit KL | NLL | Prefill s |
|---|---:|---:|---:|---:|---:|---:|
| N8 |0|4096|4096|—|1.0486|2.460|
| A4 |0|1600|1600|8.7825|2.5630|0.990|
| Append one |96|1696|1696|0.1586|1.2719|1.101|
| Append four |320|1920|1920|0.1491|1.2406|1.308|
| Random |320|1920|1920|0.1572|1.2653|1.305|
| Last |320|1920|1920|8.7459|2.6005|1.184|
| A4 end |0|1600|1600|8.7070|2.5763|0.990|
| Replace |320|1840|2672|0.0797|1.3182|1.896|
| Replace random |320|1846|2678|0.0824|1.2758|1.950|
| Oracle location |19|1618|2450|0.0937|1.4198|1.706|

The lexical window [1328,1424) and random window [1297,1393) both covered the evidence. The last 320 tokens did not. No arm including Native exactly copied the full target answer. The scored suffix includes tokens after the inserted answer, so NLL is a fixture diagnostic. At 2049 Native succeeded, A4 failed immediately and both lexical repairs and the oracle-location repair first differed at index 6. One-span append lowered mean NLL from 3.46931 to 1.16885, random and last yielded 3.45717 and 3.54893. Replacement yielded 1.16230, versus 1.08436 Native.

On 16-target 4K variants, Native/A4/append/replacement means were 0.83177/3.22845/3.18262/3.21453 on paraphrase, 0.36769/3.03901/0.65708/0.69293 on misleading identifiers, and 1.46244/1.58785/1.60570/1.68774 on a topic switch. The switch is a negative control without a scored copy answer. These variants share a family. No statistical ranking or DSA escalation follows.

### Matched visibility intervention

On the 2049 copy fixture, P7 received 2625 session positions in each of four cold sessions. All had zero physical evictions. At position 1792 all four had the same directory and mapping digests. The development intervention hides exact router mappings for blocks 40 and 41 while leaving the underlying payload and summary path present. The reinstatement arm hides and restores the mappings before the next tile reads them. First differences are zero-based. The answer has seven tokens.

| Arm | Physical / visible / selected / consumed at decision | First NLL | Mean NLL, 16 targets | First wrong | Exact answer |
|---|---|---:|---:|---:|---|
| P7 |2/2/2/2|.228611|1.128855|7|yes|
| Repeat |2/2/2/2|.228611|1.128855|7|yes|
| Hidden |2/0/0/0|4.943149|3.207954|0|no|
| Restored |2/2/2/2|.228611|1.128855|7|yes|

The hidden run first differed at the logged 2048 prefill boundary, then at answer step zero for route, logits, argmax and NLL. Repeat and restoration matched the original hashes and all decisions and losses. This isolates loss of exact visibility in one case. It does not show that physical eviction caused the earlier 64K copy failures. The short repeat did not reproduce historical drift. Concurrent shortlist insertion and downstream reduction order remain untested explanations. No P7 router defaults changed.

### Frozen prompt with greedy feedback

The 2047 A4 path used the explicit short fallback and produced Native's 0.399420 NLL. At 2049, independent greedy sessions used only their own output. A 64-token budget includes the first decision from prefill. End-of-text is tested before emission. Measured wall below starts at prefill and includes sampling, with no cross-arm speed comparison for unequal lengths.

| Arm | Emitted / decode steps | Stop | First change | Repeated 4-grams | Prefill s | Wall s |
|---|---|---|---:|---:|---:|---:|
| Native |64/63|budget|—|4|1.157|4.347|
| A1 |64/63|budget|—|4|1.142|4.314|
| A4 |21/21|end of text|0|1|.694|1.762|
| Last group |21/21|end of text|0|1|.810|1.863|
| Append |25/25|end of text|6|3|.806|2.059|
| Replacement |25/25|end of text|6|3|1.093|2.347|

Last-group replay restored the checkpoint immediately before the final coarse group, removed its superseded contribution and replayed all four original tokens. It charged 1093 deep rows, reproduced A4's free-output digest and worsened forced mean NLL from 3.46931 to 3.50615. Append and replacement produced identical greedy digests despite different loss trajectories. They both failed on the last answer token.

## C · Attribution

See [paired calibration](phase8_calibration_report.md). The first measured disagreement after the exact split is already present in the first deep raw K/V. Neither a favorable local metric nor an oracle substitution qualifies as generation evidence.
