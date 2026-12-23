# Phase VIII · Paired calibration

**PARTIAL · INVESTIGATE_ANALYTICAL**. Only the first attention layer was fitted. Two synthetic fit families and one synthetic validation family are insufficient to establish a learning plateau. The unseen Zig repository supplies a transfer check. No gradients or exported weights.

## Trace and split checks

[Trace identities](phase8_trace_manifest.json) bind three local FP32 shards to HINT8-PC model inference with INT8 KV. Prompt head 256 and tail 512, D = 3 and C = 4 throughout. Same completed groups and forced suffixes of 512 targets in T and F. T processes every token. F uses coarse convolution, jumped gates and its own KV. All three post-split residual banks matched elementwise. K and V are raw projections, before key normalization and rotation. For local zero-correction error a group projection is compared to each of its teacher tokens. The attention and final residual snapshots compare the last row of the middle, convolution covers the pool, and SSM samples the first deep recurrent layer (index 4).

| Family | Fine rows | T NLL | F NLL | K error | V error | Attention | Conv | SSM | Residual | First KL | First top-1 change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Telemetry fit |1280|1.136144|1.140572|.3066|.4482|.1460|.4467|.2943|.5179|.00842|4|
| Catalog fit |3328|1.038353|1.047393|.2940|.4598|.1803|.3529|.3380|1.3950|.00059|6|
| Timetable validation |7424|.211759|.255579|.2979|.4612|.2645|.4374|.4437|2.3139|.32486|1|

Errors are squared Frobenius residuals divided by teacher squared norm plus 1e−12. Cosine and maximum absolute errors remain in each ledger row. No individual row is an independent document. The split audit rejected zero pairs, with no shared 13-token shingles across the active roles. There was no reuse of prior fit or confirmation data. The diagnostic sources cannot support broad domain claims.

## Fit

Document-equal, then row-equal weighting. Phase-specific scalar interpolation clips to [0,1] and defaults to the current group at zero denominator. Centered FP64 tiled sufficient statistics feed a condition-checked Cholesky solve with augmented QR fallback. Normalization uses fit data only. The intercept is unpenalized. The 32-dimensional projection of each of three features plus phase gives 100 columns. At η = 0.01, λ = 0.01, reciprocal condition estimate 0.000323, no QR fallback. This required 1,718,400 bytes of normal equations, 655,360 basis bytes and 1,483,584 total parameter bytes including the basis. Three loaded shard payloads totaled 369,623,040 bytes before solver scratch. The shuffled diagnostic wrote no model.

| Method | Train K / V | Validation K / V |
|---|---|---|
| Current group |.30028 / .45399|.29793 / .46116|
| Interpolation |.29718 / .45213|.29657 / .45995|
| Ridge 32 |.12435 / .17589|.39202 / .67155|
| Shuffled targets |.29414 / .44900|.30167 / .47654|
| History only, 32 |.15404 / .22294|.39875 / .66988|

The expanded ridge grid below shows validation K / V error. Each fit used the same two sources and the same unseen template. The smallest reciprocal condition estimate was 9.55e−7. The 128-dimensional projection with η = 1 reduced both validation errors, so it received an additional closed-loop check. This exploratory choice used only validation tensor errors.

| Projection width | Feature count | Parameter bytes | η = .0001 | η = .01 | η = 1 |
|---|---:|---:|---|---|---|
|32|100|1483584|.40781 / .69310|.39202 / .67155|.29020 / .49293|
|64|196|2926144|.43798 / .66443|.41147 / .63276|.28559 / .46543|
|128|388|5811264|.43729 / .67688|.39388 / .62449|.27312 / .44460|

## Closed loop

The predictor consumes the actual post-D rows and F projections. At the middle/tail boundary the first attention layer replaces its grouped KV with children at absolute positions. Normalize and rotate once, quantize to INT8, then run tail and decode. The upper layers keep their own compressed states. Zero residual still expands the cache, so it differs from A4. No fine feature bank can be discarded before expansion. At 8K the logged staging estimate for expansion was 228,089,856 bytes. The predictor uses CPU FP32 operations and GPU cache installation. Timings include this work. No inference-time T handle is accepted in this path.

| Method | Timetable NLL, 512 | Prefill s | Zig NLL, 64 | Prefill s |
|---|---:|---:|---:|---:|
| Native |.211759|5.261|.337483|2.457|
| A4 |.255579|1.674|.451699|.988|
| Full expansion, zero |.255151|1.702|.465763|1.012|
| Interpolation |.254845|1.712|.464980|1.031|
| Ridge 32 |.253000|1.808|.459473|1.055|
| Ridge 128, η = 1 |.253188|1.873|.464583|1.139|
| Write exponent 0.55 C |.254998|1.682|.489657|.995|
| Write exponent 0.75 C |.256007|1.685|.474535|1.000|

C2 varies a global write exponent only on grouped steps. Neither smaller exponent transferred. The 32-dimensional fit is consistent with overfitting. Its small closed-loop gain on timetable disappeared on Zig. A smaller first-logit KL (0.00056 vs A4 0.00220) on Zig was insufficient to improve continuation loss. The stronger 128-dimensional fit also failed to transfer. In its own paired jobs, A4 repeated both NLLs exactly with prefill of 1.676 s and 1.008 s. The wider model raised Zig degradation from +12.10% to +13.55% and required 7,561,344 bytes of FP64 normal equations.

The development-only O pass installs teacher KV in layer 3 with visibility limited to each completed group. Its Zig mean NLL was 0.496542, **0.044844 worse** than F. Last-middle attention error rose from 0.25239 to 0.34217. This intervention also changes the position relationship between the compact query and absolute teacher keys. It cannot isolate the effect of replacing raw projections alone. The separate convolution restore left SSM untouched and yielded 0.442102 NLL, still above Native. Neither observation establishes a nonlinear correction target.

No selective C expansion, long-state fitting, learned per-head calibration or joint A+B+C arm qualified. To test the remaining hypothesis, match query phases before substituting teacher KV and separately restore the first deep GDN convolution and recurrent matrix on the same groups. Require an improvement in both answer outcome and closed-loop loss on independent material before expanding the search.
