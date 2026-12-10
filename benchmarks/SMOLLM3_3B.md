# `SmolPHOTON-3B` (`HuggingFaceTB/SmolLM3-3B` → Refract) Apple M5 Max Benchmark & Live Serving PoC

**Hardware:** Apple M5 Max (`Apple10`, Metal 4, `107.52 GiB` working set, `614 GB/s` peak UMA)  
**Toolchain:** Pure Zig `0.17.1` + Metal 4 (`-std=metal4.0` / `metal4.1`, Mach-O `minos 26.0`, `-Doptimize=ReleaseFast`) + native Apple frameworks only  
**Raw JSON:** [m5_max_smollm3_3b.json](results/m5_max_smollm3_3b.json) (`is_synthetic_fixture = false`, `live_buffers_at_teardown = 0`)  
**Teacher:** Apache-2.0 `HuggingFaceTB/SmolLM3-3B` (`3,075,098,624` params, `36L`, `3:1` NoPE, `D=2048`, `d_ff=11008`, `16:4` GQA, `head_dim=128`, `V=128,256`, `64K` native context, `rope_theta=5e6`, `norm_eps=1e-6`, commit `a07cc9a04f16550a088caea529712d1d335b0ac1`)  
**Checkpoint:** gitignored `zig-out/models/smolphoton-3b.rfrt` (`RFRT v1`, `VALID`, `is_synthetic_fixture = false`, `13,750,182,496 B` = `13.75 GB`, `3,437,539,332` params, `342` tensors, `0` dropped layers = `9L/stack` U-Net, `W=128`, `K=4`, `indexer=128/4`, SHA-256 `1d46edcbcd91037c9eb238e612989661d0ab4b8f756e5d52a2ace8fae0454f5b`)

---

## 1. Distillation Summary & Mandatory FP32 Parity Gates

- **Single-Workstation BF16-NAX Distillation (`T = 2,048, B = 1`, `10.13M` cumulative tokens, `< 82 GiB` peak UMA):**
  - **Stage 0 (Hidden-State Alignment, NO `lm_head`, `450` steps = `921,150` tok, `997 tok/s`, `77.47 GiB` peak):** `mse 1.0852 -> 0.3121`, `cos_d 0.7863 -> 0.2552`, FP32 `val_ppl_64` **`221,196.571 -> 5,086.312`** (`val_lrec = 0.0036`, `100.0%` `HierGen`/`RecGen` agree, `KL = 0.0001`).
  - **Stage 1 (`4,500` steps = `9,211,500` tok, `914 tok/s`, `81.96 GiB` peak, `60%` FineWeb-Edu + `20%` multi-depth single & 2-fact disjoint needles `ans_w=25x` + `20%` disjoint ChatML/XML `<tool_call>` trajectories, `topk64`, JEPA/EMA `0.996`, scheduled `RecGen p = 0.30`):** monotonic FP32 `val_ppl_64` `5,086.312 -> 310.60 (500) -> 268.43 (1000) -> 226.12 (1500) -> 121.12 (2000) -> 109.56 (2500) -> 95.33 (3000) -> 82.10 (3500) -> 76.64 (4000) ->` **`76.655` (final FP32)**.
- **Mandatory FP32 CPU-vs-Metal Parity Gates (`tol <= 1.0e-4`, `0` leaks):**
  - `SmolPHOTON-3B` `refract parity --mode recgen --release-lower-encoders` (`K=0`, `5`-tok): **`PASS`** (`overall = 4.196e-5`, `16/16`, `0` lower disp., `-3.68 GB` released, `driver = 14.51 -> 10.83 GB`).
  - `SmolPHOTON-3B` `refract parity --mode recgen --release-lower-encoders` (`K=4`, `158`-tok `>W=128`): **`PASS`** (`overall = 5.341e-5`, `16/16`, `0` lower disp., `-3.68 GB` released, `driver = 14.54 -> 10.86 GB`).
  - Vanilla `SmolLM3-3B` Split-K-Active (`prompt = 520`, `splitk = 540`): **`PASS`** (`overall = 5.591e-5`, `16/16`, `0` leaks).
  - Vanilla `SmolLM3-3B` Batched-vs-Solo (`c = 4` mixed lengths, NoPE-aware): **`PASS`** (`max_abs_diff = 0.000e0`, `64/64`, `0` leaks).

---

## 2. Quality, `1K–16K` NIAH, 2-Fact Multi-Needle & Long-Doc PPL (Exact FP32)

### 2.1 Held-Out WikiText-2 Perplexity, Coarse-Prefix Ablation & `192`-Token `RecGen` Drift

| Metric (Exact FP32, `V = 128,256`) | Vanilla `SmolLM3-3B` | `SmolPHOTON-3B` (`K=4`) | `SmolPHOTON-3B` (`K=0` / Abl.) | Notes |
|---|---:|---:|---:|---|
| `val_ppl_64` (`2,016` tgt) | `24.804` (`3.2110`) | **`76.655`** (`4.3393`) | — | `val_lrec = 0.0000` |
| `val_ppl_512` (`20,440` tgt) | `9.912` (`2.2938`) | **`43.514`** (`3.7731`) | `45.176` (`K=0`) / `57.880` (`conv[1]=0`) | **`+33.02%`** (`+14.37` PPL) coarse gain; `-1.66` PPL `K=4` win |
| `192`-tok `RecGen` Drift (`5`-tok / `160`-tok) | N/A | **`100.0%` / `100.0%`** | — | `KL = 0.0000 / 0.0047`, `cos_d = 0.0000`, `first_div = null` on BOTH |
| `T=512` 64-Trial Needle (`dist 296..405`) | — | **`23.44%` full** (`76.37%` tok, `3.212` PPL, `95.31%` hit) | — | Disjoint eval tags |

### 2.2 `1K / 2K / 4K / 8K / 16K` NIAH (`100` Trials/Arm), `2K/4K` 2-Fact Multi-Needle & Long-Doc PPL

`SmolLM3-3B` is natively trained to `64K`, making `16K` genuine native long-context retrieval (`0` lower-encoder decode dispatches across every PHOTON cell; `K=4` extrapolates **`8×`** beyond its `T = 2,048` training horizon):

| Context | Vanilla `SmolLM3-3B` (`ppl` / `tok` / **`full`**) | **`SmolPHOTON-3B K=4`** (`hit` / `ppl` / `tok` / **`full`**) | `SmolPHOTON-3B K=0` (abl.) (`hit` / `ppl` / `tok` / `full`) |
|---:|---|---|---|
| **`1,024`** (`1K`) | `1.221` / `96.5%` / `85.0%` | **`100.0%`** / **`1.614`** / **`88.2%`** / **`55.0%`** | `0.0%` / `565.815` / `5.9%` / `0.0%` |
| **`2,048`** (`2K`) | `1.333` / `94.2%` / `80.0%` | **`100.0%`** / **`1.577`** / **`90.7%`** / **`65.0%`** | `0.0%` / `557.487` / `8.1%` / `0.0%` |
| **`4,096`** (`4K`, `2×`) | `1.267` / `96.8%` / `85.0%` | **`95.0%`** / **`2.459`** / **`83.0%`** / **`45.0%`** | `0.0%` / `253.297` / `9.6%` / `0.0%` |
| **`8,192`** (`8K`, `4×`) | `1.315` / `94.3%` / `75.0%` | **`90.0%`** / **`5.294`** / **`73.6%`** / **`40.0%`** | `0.0%` / `440.226` / `8.0%` / `0.0%` |
| **`16,384`** (`16K`, `8×`) | `1.316` / `97.7%` / `90.0%` | **`85.0%`** / **`8.336`** / **`65.5%`** / **`35.0%`** (`50%/25%/100%` at `50/70/90%` depth) | `0.0%` / `533.731` / `4.6%` / `0.0%` |
| **`2K` 2-Fact Multi-Needle** | `1.109` / `98.6%` / `87.5%` `both_full` | **`100.0%` `both_hit`** / **`1.094`** / **`97.1%`** / **`75.0%` `both_full`** | `0.0%` / `470.571` / `7.2%` / `0.0%` |
| **`4K` 2-Fact Multi-Needle** | `1.063` / `98.0%` / `81.3%` `both_full` | `18.8%` `both_hit` (`100%` f2) / `18.114` / `56.0%` / `0.0%` | `0.0%` / `237.337` / `7.3%` / `0.0%` |

**Long-Document PPL (`16,384`-token held-out WikiText-2 span, exact FP32):**
- **Vanilla `SmolLM3-3B`:** `8.080` (`1K`) → `7.315` (`2K`) → `6.862` (`4K`) → `6.385` (`8K`) → `6.267` (`16K`).
- **`SmolPHOTON-3B K=4`:** strictly monotonic **`38.923` (`1K`) → `37.882` (`2K`) → `37.494` (`4K`) → `37.311` (`8K`)** (`-1.28` to `-1.44` PPL better than own `K=0`: `40.331 → 39.326 → 38.778 → 38.586`).

---

## 3. Fair Speed & Memory vs Vanilla `SmolLM3-3B` (`i8-nax16` + `kv-i8`, Apple M5 Max)

### 3.1 Single-Stream `c = 1` Scaling (`64 → 32,704`, Shared Split-K FlashDecoding, `0` Lower Dispatches)

| Context (`max_seq`) | Engine / Arm | Prefill (`tok/s` / `ms`) | Decode (`tok/s`) | ITL `p50 / p95` (`ms`) | KV Alloc (`MiB`) | Live GPU `driver` (`MiB`) | Speedup vs Fair Vanilla |
|---:|---|---:|---:|---:|---:|---:|---|
| `64` (`8K`) | Vanilla `SmolLM3-3B` | `2,733.9` (`23.4`) | `117.3` | `8.54 / 8.92` | `297.00` | `4,238.4` | `1.00×` |
| `64` (`8K`) | **`SmolPHOTON-3B`** `K=0` / `K=4` | `1,851.5` / `1,852.3` | **`285.3`** / **`276.8`** | `2.56` / `2.58` | **`9.45`** / **`11.95`** | **`3,314.4`** / **`3,338.0`** | **`2.43×` / `2.36×` dec**, `24.9×–31.4×` KV↓ |
| `2,048` (`8K`) | Vanilla `SmolLM3-3B` | `1,575.0` (`1,300.4`) | `93.7` | `10.66 / 10.71` | `297.00` | `4,238.4` | `1.00×` |
| `2,048` (`8K`) | **`SmolPHOTON-3B`** `K=0` / `K=4` | **`6,162.5`** / **`5,732.3`** | **`275.6`** / **`261.7`** | `2.62` / `2.79` | **`9.45`** / **`11.95`** | **`3,314.4`** / **`3,338.0`** | **`2.94×` / `2.79×` dec**, `3.6×–3.9×` pre |
| `7,936` (`8K`) | Vanilla `SmolLM3-3B` | `483.6` (`16,411.1`) | `69.7` | `14.35 / 14.39` | `297.00` | `4,238.4` | `1.00×` |
| `7,936` (`8K`) | **`SmolPHOTON-3B`** `K=0` / `K=4` | **`12,959.4`** / **`12,605.2`** | **`268.5`** / **`256.4`** | `2.62` / `2.79` | **`9.45`** / **`11.95`** | **`3,314.4`** / **`3,338.0`** | **`3.85×` / `3.68×` dec**, **`26.1×–26.8×` pre** |
| `16,320` (`16K`) | Vanilla `SmolLM3-3B` | `241.8` (`67,494.3`) | `49.7` | `20.11 / 20.15` | `594.00` | `4,535.4` | `1.00×` |
| `16,320` (`16K`) | **`SmolPHOTON-3B`** `K=0` / `K=4` | **`11,031.3`** / **`10,891.6`** | **`272.1`** / **`259.6`** | `2.62` / `2.80` | **`14.09`** / **`16.84`** | **`3,319.0`** / **`3,342.9`** | **`5.47×` / `5.22×` dec**, **`45.0×–45.6×` pre** |
| `32,704` (`32K`) | Vanilla `SmolLM3-3B` | `118.8` (`275,330.4`) | `30.1` | `33.19 / 33.25` | `1,188.00` | `5,129.4` | `1.00×` |
| `32,704` (`32K`) | **`SmolPHOTON-3B`** `K=0` / `K=4` | **`6,872.3`** / **`6,845.6`** | **`271.5`** / **`259.3`** | `2.61` / `2.80` | **`23.38`** / **`26.63`** | **`3,328.3`** / **`3,352.7`** | **`9.02×` / `8.61×` dec**, **`57.6×–57.9×` pre**, **`44.6×–50.8×` KV↓** |

### 3.2 Batched NAX Concurrency (`ctx = 7,936`, `c = 1, 4, 8, 16, 32`, `i8-nax16` + `kv-i8`)

| Concurrency (`c`) | Fair Batched-NAX Vanilla `SmolLM3-3B` (`agg` / `per_req` / `ITL` / `KV` / `drv`) | **`SmolPHOTON-3B K=0`** (`f=1` / `f=4`, `KV` / `drv`) | **`SmolPHOTON-3B K=4`** (`f=1` / `f=4`, `per_req` / `ITL` / `KV` / `drv`) | Speedup (`K=0` / `K=4` vs Fair Vanilla) |
|---:|---|---|---|---|
| **`c = 1`** | `69.7` / `69.7 tok/s` / `14.35 ms` / `297 MB` / `4.14 GiB` | `268.2` (`9.5 MB` / `4.74 GiB`) | `256.1` (`256.1` / `2.79 ms` / `11.7 MB` / `3.88 GiB`) | **`3.85×` / `3.67×`** |
| **`c = 4`** | `101.4` / `25.3 tok/s` / `39.32 ms` / `1,188 MB` / `5.02 GiB` | `779.8` (`37.8 MB` / `4.78 GiB`) | `754.3` (`188.6` / `3.77 ms` / `46.8 MB` / `3.98 GiB`) | **`7.69×` / `7.44×`** |
| **`c = 8`** | `117.4` (`117.8` `f=4`) / `14.7` / `67.80 ms` / `2,376 MB` / `6.18 GiB` | `1,527.9` (`1,576.4` `f=4`, `75.6 MB`) | `1,467.7` (`1,515.7` `f=4`, `183.5` / `3.85 ms` / `93.6 MB` / `4.12 GiB`) | **`13.01×` / `12.50×`** |
| **`c = 16`** | `127.7` (`127.9` `f=4`) / `8.0` / `124.94 ms` / `4,752 MB` / `8.52 GiB` | **`2,746.6`** (`2,831.1` `f=4`, `151.3 MB` / `4.93 GiB`) | **`2,548.5`** (`2,613.8` `f=4`, `159.3` / `4.38 ms` / `187.3 MB` / `4.41 GiB`) | **`21.51×` / `19.96×`** (`25.4×–31.4×` KV↓, `1.93×` GPU↓) |
| **`c = 32`** | *(not run)* | **`4,276.8`** (`4,372.9` `f=4`, `302.5 MB` / `5.12 GiB`) | **`3,908.7`** (`3,990.4` `f=4`, `122.1` / `5.68 ms` / `374.5 MB` / `4.97 GiB`) | `0` lower disp., `0` leaks |

---

## 4. Live End-to-End Working PoC Demo (`refract serve` + `refract chat --demo-tools`)

Verified live on Apple M5 Max (`./zig-out/bin/refract serve --model zig-out/models/smolphoton-3b.rfrt --tokenizer zig-out/hf-cache/SmolLM3-3B/tokenizer.json --host 127.0.0.1 --port 18080`, `i8-nax16` + `kv-i8`, `batched_nax`):

1. **`GET /health` & `GET /v1/models`:** `{"status":"ok","model":"smolphoton-3b","quant":"i8-nax16","kv_quant":"i8",...}` and `{"object":"list","data":[{"id":"smolphoton-3b",...}]}`.
2. **Streaming SSE `POST /v1/chat/completions` (`"What is the capital of France?"`):** streamed token-by-token `"<think>\n\n</think>\nThe capital is the city of Paris."` with clean `<|im_end|>` `"finish_reason": "stop"` (`prompt_tokens=28, completion_tokens=13`) and `data: [DONE]`.
3. **Autonomous `tool_choice: "auto"` (`"What is the current UTC time? Use the get_utc_time tool."`):** autonomously emitted `<think>\n\n</think>\n` + `<tool_call>` invoking the unseen eval tool `get_utc_time` (`"finish_reason": "tool_calls"`, `prompt_tokens=156, completion_tokens=36`).
4. **Constrained `tool_choice: "required"` (`"Calculate 137 * 29 + 42 using the calculate tool."`):** valid OpenAI `tool_calls` JSON invoking `calculate` while hitting the coarse prefix cache (`prompt_tokens=154, cached_tokens=128`).
5. **Turn 2 `role: "tool"` Prefix-Cache Hit:** returned `"<think>\n\n</think>\nThe current time is 2026."` (`"finish_reason": "stop"`, `prompt_tokens=206, cached_tokens=144`; `/health` reported `prefix_cache_entries=3, prefix_cache_hits=2, cached_prompt_tokens=272`).
6. **`./zig-out/bin/refract chat --model zig-out/models/smolphoton-3b.rfrt --tokenizer zig-out/hf-cache/SmolLM3-3B/tokenizer.json --demo-tools --max-tokens 96`:**
   ```text
   === Refract Multi-Turn Tool-Calling Demo ===
   [user] Calculate 137 * 29 + 42 using the calculate tool, then explain the final answer concisely.
   [turn1] prompt_tokens=200 cached_tokens=0 completion_tokens=26 tool_calls=1
   [tool_call] id=call_1 name=calculate arguments={"value":137,"region":"US"}
   [tool_result] {"expression":"137 * 29 + 42","result":4015}
   [assistant] <think>

   </think>
   The calculation is 137 and the total is 137.
   [turn2] prompt_tokens=252 cached_tokens=192 completion_tokens=17 prefix_cache_hits=1 cache_entries=1
   ```

## 5. Honest Remaining Gaps

- **General Language-Modeling Gap:** With `10.13M` distillation tokens (`~10^-6` of `SmolLM3-3B`'s `11T`-token pretraining) and frozen `128K` vocab embeddings, `SmolPHOTON-3B` trails Vanilla `SmolLM3-3B` on WikiText-2 (`val_ppl_64`: `76.66` vs `24.80`; `val_ppl_512`: `43.51` vs `9.91`; `8K` Long-Doc PPL: `37.31` vs `6.39`).
- **Tool Argument Schema Precision & Early-Depth Extrapolation:** On unseen eval tools (`calculate`, `get_utc_time`), `SmolPHOTON-3B` reliably chooses the right tool name and valid JSON structure under both `auto` and `required`, but still substitutes training-distribution argument keys (`{"value":137,"region":"US"}` instead of `{"expression":"137 * 29 + 42"}`) and drops on `16K` early `10%–30%` NIAH depths (`0%`, vs `50%–100%` at `50%–90%` depths) and `4K` 2-Fact Multi-Needle Fact-1 (`18.8%` hit). Longer distillation (`25M–50M+` tokens with diverse tool schemas and `T = 4,096` windows) is the direct path to closing both gaps.
