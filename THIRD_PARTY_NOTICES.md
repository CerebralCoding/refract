# Third-Party Notices & Acknowledgements

Refract (`Copyright 2026 Sebastian Christiansen`, licensed under the Apache License, Version 2.0) is an independently authored Zig and Metal 4 inference engine. All source code, Metal shaders, tests, and documentation in this repository were written from scratch, and no code, shaders, or binaries from the projects listed below are copied or vendored into Refract.

Even where no source code is incorporated, we gratefully acknowledge the following open-source projects and their authors for architectural inspiration, engineering references, and Apple Silicon systems insights that helped shape Refract:

---

## Mote

- **Repository:** https://github.com/ddalcu/mote
- **Author:** David Dalcu (`@ddalcu`)
- **License:** MIT License (`Copyright (c) 2026 David Dalcu`)
- **Inspiration & Role:** Consulted as an architectural reference for compact Zig + Metal Apple Silicon inference engine structure, build/test discipline, and unified-memory engineering (`E1`, pinned at `2495ed5729c65e553203e9fd2a26523a4d11a739`).

## MLX-Serve

- **Repository:** https://github.com/ddalcu/mlx-serve
- **Author:** David Dalcu (`@ddalcu`)
- **License:** MIT License (`Copyright (c) 2026 David Dalcu`)
- **Inspiration & Role:** Architectural inspiration for Apple Silicon serving practices in `refract serve`, including SSE keepalives and EOF draining, O(N) `<think>` reasoning separation, multi-family tool-call parsing and repetition-loop guards, JSON Schema constrained decoding design, bounded backpressure, authentication, and Prometheus observability (`E3`, pinned at `7d20315d643e38a030dd3917e994fd018f710091`).

## Sushi

- **Repository:** https://github.com/beamivalice/sushi
- **Authors:** Theinruj Toranavikrai (`@beamivalice`) and David Dalcu (`@ddalcu`)
- **License:** MIT License (`Copyright (c) 2026 Theinruj Toranavikrai`; `Copyright (c) 2026 David Dalcu`)
- **Inspiration & Role:** Architectural inspiration for pure-Zig HuggingFace Jinja2 chat-template engine design, `transformers` whitespace parity, byte-origin special-token provenance (prompt-injection protection), static AST capability extraction, and anti-DoS metering (`E2`, pinned at `e573e4fe5af2124b27fb752f9dd45f6e56a301ec`).

## TurboNAX

- **Repository:** https://github.com/davidtai/turbonax
- **Author:** David Tai (`@davidtai`)
- **License:** MIT License (`Copyright (c) 2026 David Tai`; Apache License 2.0 on PR #4)
- **Inspiration & Role:** Architectural inspiration for Apple M5 (`MTLGPUFamilyApple10`) NAX and Metal 4 kernel optimization techniques, including rectangular `64×128` output tiling, 2D L2 cache tile swizzling, Split-K scheduling, 128-bit coalesced decode loads, and W8A8 block-Hadamard integer matrix multiplication (`E4`, PR #4 head `5371f3fa963e8d691b32105b286622264515108d`, base `563004adaa37cd5307a124eb4b93157444e9e668`; re-audited at `main` `5e3ed82`).

## Nefon

- **Repository:** https://github.com/catonooka/nefon
- **Author:** `@catonooka`
- **License:** MIT License
- **Inspiration & Role:** Architectural inspiration for local long-context inference and serving resilience, including Gated DeltaNet chunked prefill design, agent-loop session isolation (`GuestScope`), OpenAI `context_length_exceeded` auto-compaction metadata, tool-calling KV-prefix preservation, `ThinkBudget` handling, and adaptive speculative decoding (`V5`, pinned at `19af3c85d5f08f947cd199f681b07b8c4fd79408`; re-audited at `main` `9aab642`).

---

## Special Thanks

- **Samuel Reed (`@STRML`, https://github.com/STRML):** Special thanks for extensive contributions and engineering work across the Apple Silicon inference ecosystem — including Mote, MLX-Serve, Sushi, and TurboNAX — that indirectly informed and inspired many of the ideas explored in Refract.
- **Ivan Fioravanti (`@ivanfioravanti`, https://github.com/ivanfioravanti):** Special thanks for his open-source work, benchmarks, and contributions across the Apple Silicon local inference ecosystem that helped inform and inspire Refract.

---

## Clean-Room & Provenance Reference

Full pinned commit SHAs, license verification digests, and clean-room boundary logs are maintained in [docs/PROVENANCE.md](docs/PROVENANCE.md), [research/sources.lock.md](research/sources.lock.md), and [research/EXPOSURE_LOG.md](research/EXPOSURE_LOG.md).
