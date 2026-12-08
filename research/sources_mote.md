# Source Provenance — Mote Engineering Reference (`E1`)

> Partial source lock for `G0-MOTE`, to be consolidated into `research/sources.lock.md` by `gate-reviewer`.

## Source Record: `E1`

| Field | Value |
|---|---|
| Source ID | `E1` |
| Name | Mote (`ddalcu/mote`) |
| Role in Refract | Engineering blueprint / architectural reference ONLY (Mandate Sections 3, 4, 5). Zero code, shaders, scripts, tables, or fixtures copied or imported into Refract. |
| Canonical URL | `https://github.com/ddalcu/mote` |
| Acquisition Transport | Read-only SSH shallow clone: `git clone --depth 1 git@github.com:ddalcu/mote.git <isolated-scratch-outside-refract>` |
| Access Date | `2026-12-08` |
| Branch / Ref | `main` (`HEAD`) |
| Pinned Commit SHA | `2495ed5729c65e553203e9fd2a26523a4d11a739` |
| Commit Date | `2026-12-07T23:33:35-05:00` |
| Commit Author | `ddalcu <david.dalcu@gmail.com>` |
| Commit Subject | `Faster decode: shared-KV attn_decode with split-K combine, 3-pass radix qsa_select, coalesced qsa_score and logit_stats, MTP head hoist, copy-draft hybrid, adaptive slots and wide attention by GPU core count` |
| Availability | Publicly reachable and inspected in full (120 tracked files) |

## Verified File Hashes (SHA-256 at Pinned SHA)

| File in `ddalcu/mote` | SHA-256 |
|---|---|
| `LICENSE` | `c82be9c0c612502d6f1b887d8f11d70fe86bd168a8416e6bf16ceb381a8c45f6` |
| `NOTICE` | `5f5518bb3f398f96584440ba345fc0f9bcfc365df4689edd229c2f9db469215a` |
| `build.sh` | `9ff72b06b31386ee7943ea2b208fd197daa658f0a6856676d49ddad67f2c18a` |
| Pinned Zig tarball declared in `build.sh` (`zig-aarch64-macos-0.17.1.tar.xz`) | `75f1bc7a1e9852f17ec9a0c1895f767c4ec56d46bc8a834920eece1d0359dd8d` *(upstream declared hash; not downloaded during G0-MOTE)* |

## `LICENSE` and `NOTICE` Summary

- **Primary License (`LICENSE`):** MIT License, `Copyright (c) 2026 David Dalcu`, covering Mote's own code only.
- **Third-Party Components (`NOTICE`):**
  1. `mlx-serve` (`https://github.com/ddalcu/mlx-serve`) — MIT License, `Copyright (c) 2026 David Dalcu`: GGUF reader (`src/gguf.zig`), block decoders (`kernels/blocks/*.h`), matvec kernels (`kernels/matvec.h`), `quants.zig`, and `moe_gather` heritage.
  2. `llama.cpp` (`https://github.com/ggml-org/llama.cpp`) — MIT License, `Copyright (c) 2023-2026 The ggml authors`: IQ tables (`src/iq_tables.zig`, `kernels/tables/*.h`), CPU reference dequant (`src/quants.zig`), binary test fixtures (`tests/fixtures/*.bin`), and `simd_mm.h` design heritage.
  3. `oMLX` (`https://github.com/jundot/omlx`) + Apple MLX `steel/attn/nax.h` — Apache License 2.0 (`Copyright oMLX contributors`, `qsa_nax.py @ d6b2b92`) + MIT License (`Copyright (c) 2025 Apple Inc.`): `kernels/attn_tile.metal` (`SPDX-License-Identifier: Apache-2.0`).
  4. `pi` (`https://github.com/badlogic/pi-mono`) — MIT License: coding-agent tool schemas/descriptions/replies and adapted system prompt in `src/agent.zig`.
  5. `ds4.c` (`https://github.com/antirez/ds4`) + `mrab-regex` (`https://github.com/mrabarnett/mrab-regex`) — MIT License (`ds4.c`) + Apache License 2.0 (`regex 2026.9.3`): `src/unicode_tables.zig`.
- **Refract Reuse Policy:** Default is 100% independently authored code in Refract. No literal code from Mote or its upstream dependencies is incorporated into Refract.

## Unavailable / Missing Artifacts Observed at Pinned SHA

1. **`LICENSE-APACHE-2.0` (missing upstream):** Referenced by `LICENSE` (line 29), `NOTICE` (line 7), and `README.md` (line 154) as shipping with the distribution, but absent from the repository tree at `2495ed5729c65e553203e9fd2a26523a4d11a739` and omitted from `.github/workflows/release.yml` and `Formula/mote.rb`.
2. **`PLAN.md` (absent from repo):** Referenced in a source comment (`src/model.zig:605`), not present in the tracked tree at the pinned commit.
3. **`tests/ref.py` (absent from repo):** Referenced in source comments (`src/main.zig:277,305`, `src/model.zig:4`), not present in the tracked tree at the pinned commit.
4. **Intentionally unacquired external dependencies:** External tools referenced by Mote's test/bench scripts (`mlx-serve`, `llmprobe`) and Qwen4-35B-A3B GGUF model weights (`unsloth/Qwen4-35B-A3B-GGUF`, `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`) were intentionally not fetched, as they are out of scope for Refract G0-MOTE.

## Clean-Room & Provenance Attestation (`mote-ref`)

- **Permitted source accessed:** `E1` (`https://github.com/ddalcu/mote` @ `2495ed5729c65e553203e9fd2a26523a4d11a739`) ONLY.
- **Forbidden sources avoided:** Zero access to `V1`, `V2`, `V3`, `V4` unofficial PHOTON repositories or checkpoints.
- **Repository cleanliness:** Clone was placed strictly in isolated agent scratch storage outside `/Users/sebastian/Developer/refract`. Zero Mote code, shaders, scripts, submodules, or fixtures were added to `/Users/sebastian/Developer/refract`.
