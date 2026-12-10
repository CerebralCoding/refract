# Refract Authoritative Source Provenance Lock

- **Lock Version:** Gate G0 Final (`2026-12-08`)
- **Maintainer:** `gate-reviewer` (Task `G0-GATE`)
- **Scope:** Authoritative consolidated source provenance lock covering primary papers (`G0-SPEC`), engineering reference (`G0-MOTE`), quarantined verification audit (`G0-VERIFY`), and conversion research (`C0-CONV`), plus subsequent model/reference additions.
- **Clean-Room & Exposure Register:** [EXPOSURE_LOG.md](EXPOSURE_LOG.md)
- **Storage Policy:** All fetched PDFs, HTML snapshots, and read-only external repository clones were inspected strictly in isolated scratch storage outside the repository root. Zero third-party code, shaders, scripts, or model weights were imported into the Refract repository.

---

## 1. Primary Normative & Historical PHOTON Sources (P1–P4)

| Source ID | Title / Artifact | Canonical URL | Access Date | Pinned Revision / Version | Local Artifact SHA-256 (Outside Git) | License | Clean-Room Role & Status |
|---|---|---|---|---|---|---|---|
| **P1-PDF** | *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* (ACL 2026 Final PDF, pp. 38365–38383, App. A–D) | `https://aclanthology.org/2026.acl-long.1778.pdf` | 2026-12-08 | ACL 2026 Long Papers, DOI `10.18653/v1/2026.acl-long.1778` (July 2026) | `e70b896dbb1f68c45387cb0b93c5d5acc395b25e36c8e55c555cabc61ebcc715` | CC BY 4.0 | **Normative baseline**; retrieved & fully inspected (text, Tables 1–18, App. A–D, 300 DPI renders of Figs. 1–2) |
| **P1-META** | ACL Anthology Landing Page & BibTeX | `https://aclanthology.org/2026.acl-long.1778/` | 2026-12-08 | Site build 2026-12-07 (`5c25b5e`) | `f04b61e3986062032bcbc021209a1139113adfcfb251ee6146250195b50b87fd` | CC BY 4.0 | Retrieved & inspected (no official code repo linked) |
| **P1-CHK** | ACL 2026 Responsible NLP Checklist | `https://aclanthology.org/attachments/2026.acl-long.1778.checklist.pdf` | 2026-12-08 | ACL 2026 attachment | `1af118dcf78d1beabab10d40cbf9e5a883a75d733d00ed0fcef94a6c06110721` | CC BY 4.0 | Retrieved & inspected (confirms no code/weights URL, single-seed point estimates) |
| **P2-ABS** | arXiv Abstract & History (`2512.20687`) | `https://arxiv.org/abs/2512.20687` | 2026-12-08 | v1 (2025-12-22), v2 (2026-01-08) | `c1631695cd6db6760f3563af919b92f0203684abd8a659bf8cac34a73b551f3d` | CC BY-NC-ND 4.0 | Retrieved & inspected |
| **P2-V1** | arXiv Preprint v1 PDF | `https://arxiv.org/pdf/2512.20687v1` | 2026-12-08 | `2512.20687v1` (`2025-12-22T19:26:59Z`) | `91004bb9bfe7e885c477d01ddec11336f33e52c4abf12650955df3e8702506fb` | CC BY-NC-ND 4.0 | Retrieved & diffed against v2 and P1 |
| **P2-V2-PDF** | arXiv Preprint v2 PDF | `https://arxiv.org/pdf/2512.20687v2` | 2026-12-08 | `2512.20687v2` (`2026-01-08T01:32:26Z`) | `855474ed8dd831b87551522ba15900b909e36702d516aa79093ed02846dfb46a` | CC BY-NC-ND 4.0 | Retrieved & diffed against v1 and P1 |
| **P2-V2-HTML** | arXiv Preprint v2 LaTeXML HTML | `https://arxiv.org/html/2512.20687v2` | 2026-12-08 | `2512.20687v2` | `a239fe75decc1a9dc0acddc928c7a5ed9e469d9876b90caf8bd9f939320497db` | CC BY-NC-ND 4.0 | Retrieved & inspected (LaTeX formula verification) |
| **P2-HF** | Hugging Face Papers Entry | `https://huggingface.co/papers/2512.20687` | 2026-12-08 | Snapshot 2026-12-08 | `3b87aeaa79cd5d297b119678db06e44a7593f8d0367ffbd7ac6325e638069ce4` | Platform metadata | Retrieved & inspected (no official code/weights linked) |
| **P2-AUTH** | Yuma Ichikawa Homepage + Software Page | `https://yuma-ichikawa.github.io/` & `.../software.html` | 2026-12-08 | Snapshot 2026-12-08 | `index`: `e86c5c4545ffd73c43beca24cc77cdecffa988eb3a25cfde13afbd9f60142bd9`<br>`software`: `c130d1bbea31dd509e600b5f2eeeb3216555f0f6f2e73a84b6162c720713af18` | Personal website | Retrieved & inspected (ACL 2026 Oral listed; no PHOTON code link) |
| **P3** | Fujitsu Original PHOTON Article (June 2026) | `https://global.fujitsu/en-global/technology/research/article/topics/202606-photon-architecture` | 2026-12-08 | June 2026 | *(not downloaded — blocked)* | Fujitsu copyright | **Blocked by anti-bot / WAF** (`HTTP 429` / Vercel Security Checkpoint; **not bypassed**); non-normative |
| **P4-EN / P4-JA** | Fujitsu Kozuchi PHOTON Press Release (2026-12-04) | `https://global.fujitsu/en-global/pr/news/2026/12/04-02` & `.../ja-jp/pr/news/2026/12/04-02` | 2026-12-08 | 2026-12-04 | *(not downloaded — blocked)* | Fujitsu copyright | **Blocked by anti-bot / WAF** (`HTTP 429` / Vercel Security Checkpoint; **not bypassed**); vendor-reported unverified claims audited via Mandate §14 + public search-indexed press coverage |

---

## 2. Engineering References (E1–E3 — Blueprint Only)

| Source ID | Repository | Canonical URL | Access Date | Pinned Commit SHA | Artifact SHA-256 (Outside Git) | Verified License | Clean-Room Boundary |
|---|---|---|---|---|---|---|---|
| **E1** | Mote (`ddalcu/mote`) | `https://github.com/ddalcu/mote` (SSH clone `git@github.com:ddalcu/mote.git` to isolated scratch) | 2026-12-08 | `2495ed5729c65e553203e9fd2a26523a4d11a739` (`main`, `2026-12-07T23:33:35-05:00`) | `LICENSE`: `c82be9c0c612502d6f1b887d8f11d70fe86bd168a8416e6bf16ceb381a8c45f6`<br>`NOTICE`: `5f5518bb3f398f96584440ba345fc0f9bcfc365df4689edd229c2f9db469215a`<br>`build.sh`: `9ff72b06b31386ee7943ea2b208fd197daa658f0a6856676d49ddad67f2c18a` | **MIT** (Mote own code) + third-party **MIT** (`mlx-serve`, `llama.cpp`, `pi`, `ds4.c`, Apple MLX) & **Apache-2.0** (`oMLX`, `mrab-regex`). **Upstream defect:** `LICENSE-APACHE-2.0` referenced but missing at pinned SHA. | **Architectural blueprint ONLY** (`mote-ref` inspected; zero code/shaders/scripts copied into Refract; confirmed by `gate-reviewer` audit) |
| **E2** | Sushi (`beamivalice/sushi`) | `https://github.com/beamivalice/sushi` (read-only API/raw fetch to isolated scratch; no clone into repo) | 2026-12-10 | `e573e4fe5af2124b27fb752f9dd45f6e56a301ec` (`main`, `2026-12-10T12:27:20Z`) | `LICENSE`: `cc36db77e37befda5a489f2f9e56df94f673406d2ea5f4232211d06e32271a02`<br>`NOTICE`: `6eaec83c9120ab0ae4a8bd91079fb76e5ba24d7d443c914c66e32180c0c775b4`<br>`README.md`: `089a5d0740fbb33dec5b55d375b5052344c3b8abca290ba51de2ed69f7cd9aa8` | **MIT** (own code + inherited `mlx-serve` code) + third-party **MIT**, **Apache-2.0**, **BSD-3-Clause** in `NOTICE` (`LICENSE-APACHE-2.0` present; GitHub `NOASSERTION` due to multi-license addendum). Model-specific `.jinja` fixtures (Tencent Hy / StepFun licenses) excluded. | **Architectural blueprint ONLY** (`ref-scout` audited `src/template/`, `src/chat.zig`, template lints, `README.md` in isolated scratch; zero code copied/imported into Refract) |
| **E3** | MLX-Serve (`ddalcu/mlx-serve`) | `https://github.com/ddalcu/mlx-serve` (read-only API/raw fetch to isolated scratch; no clone into repo) | 2026-12-10 | `7d20315d643e38a030dd3917e994fd018f710091` (`main`, `2026-12-09T15:22:30Z`) | `LICENSE`: `dfe22e0f100fe7f2c2808f1af6f488e7339cf8deb7504153602b4169ed7d90b4`<br>`NOTICE`: `6cf20e5a116597feab84289da2c1b0009c6b3e948c996821329d8f8e8d277476`<br>`README.md`: `eb1fa01c799246b0b31cf0be5eb23bcbd03690e6873f47f564e3b09ad0c6c29f` | **MIT** (own code) + third-party **MIT**, **Apache-2.0**, **BSD-3-Clause** in `NOTICE` (`LICENSE-APACHE-2.0` present; GitHub `NOASSERTION` due to multi-license addendum). Unrelated media/diffusion/3D components with third-party/GPL references excluded. | **Architectural blueprint ONLY** (`ref-scout` audited MIT serving docs/gotchas, HTTP/SSE/auth/metrics/scheduler/chat design in isolated scratch; zero code copied/imported into Refract) |

---

## 3. Unofficial PHOTON Implementations (V1–V5 — Quarantined to Verifiers ONLY)

> **STRICT ISOLATION:** Only `photon-verify` (V1–V4) and `nefon-verify` (V5 / V5-HF) accessed metadata/permitted docs below. No other agent accessed V1–V5 source trees. Zero code, comments, identifiers, or weights from V1–V5 exist in Refract.

| Source ID | Repository / Hub | Canonical URL | Access Date | Pinned SHA / Revision | Verified License | Inspection Scope & Enforcement |
|---|---|---|---|---|---|---|
| **V1** | `arumada-5u/verify-photon` | `https://github.com/arumada-5u/verify-photon` | 2026-12-08 | `fdcd225a98d04b58d7f2802f790c1b44d7c84417` (`main`, `2026-08-26T13:59:47Z`) | **MIT** (`LICENSE` blob `c2f318ae...`, repo code only; excludes paper rights) | `photon-verify` inspected metadata, `LICENSE`, `README.md`, `docs/photon_framework_design.md`, 1.2B manifest, quality summary, param/causality test specs; distilled strictly into sanitized [VERIFICATION.md](VERIFICATION.md). **No code reuse.** |
| **V2** | `Chiytako/photon-experiment` | `https://github.com/Chiytako/photon-experiment` | 2026-12-08 | `971d080ac8f8fd6ec1ce27a79db28644a7e3e889` (`main`, `2026-07-10T04:04:40Z`) | **None / Unspecified** (`license: null`, no `LICENSE` file → **All Rights Reserved**) | **HARD STOP before source code.** Metadata, tree listing, `README.md`, commit messages ONLY; **zero source code inspected**. |
| **V3** | `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver` | `https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver` | 2026-12-08 | `efd1df053737df94b5e3160e5e486eada078c938` (`main`, pushed `2026-12-08T07:43:10Z`) | **PHOTON Rebuilt Noncommercial No-Fee License 1.2** (`NOASSERTION`; prohibits commercial/commercially-oriented use; sticky noncommercial derivative restriction; no patent grant) | **HARD STOP at `LICENSE` & `README.md`.** Zero source code, converter, or runtime files inspected; **strictly prohibited** in Refract. |
| **V4** | `Kiyo1130/Inkling2-mini-unlock-PHOTON` | `https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON` | 2026-12-08 | `c305031e8c39d60571055dec1a78128ebb2d6533` (`2026-12-07T06:44:51Z`) | **None / Unspecified** on HF card (couples third-party GGUF base model + V3 noncommercial runtime; ~35.29 GB) | **Metadata / card / `SHA256SUMS` ONLY** (upstream recorded `.photon` digest `c22cad7d2218b2842ac0fda60468b59d281d0527fe50f9e3ffcd63bec9eef2f3`, unverified). **Zero weights downloaded.** |
| **V5** | `catonooka/nefon` | `https://github.com/catonooka/nefon` | 2026-12-09 | `19af3c85d5f08f947cd199f681b07b8c4fd79408` (`main`, `2026-12-07T17:39:03Z`) | **MIT** (`LICENSE` SHA-256 `27324cd12aa2f28cca8455d57ec532a855c7a7d7709aeff7fa4183ed1c5fc92b`; no `NOTICE` file; credits MIT vendored HTTP/JSON headers, PCRE2, ExLlamaV3) | `nefon-verify` inspected metadata, tree, `LICENSE`, root & subproject `README.md`, and high-level adapter/engine contracts in isolated scratch only. C++20/CUDA single-GPU EXL3 Qwen4 serving engine with prefill-only `8×` sidecar adapter (not native hierarchical `RecGen`). **No code reuse.** |
| **V5-HF** | `catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold` | `https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold` | 2026-12-09 | `a5a555ec71afb17b0f0f57f43500e401bb113672` (`2026-12-07T17:13:02Z`) | **Apache-2.0** (declared on HF card; card SHA-256 `7b47b23e12885412049a9e1822f26e3b47b59ff3cc5234c352938b3d827c5863`) | **Metadata / card ONLY** (pre-distilled Qwen4 sidecar adapters). **Zero weights downloaded.** |

---

## 4. Adjacent Research & Architecture-Conversion Literature

| Source ID | Title / Repo | Canonical URL | Access Date | Revision / Commit SHA | Local Artifact SHA-256 | License | Role |
|---|---|---|---|---|---|---|---|
| **ADJ-BT** | *Block Transformer* (`arXiv:2406.02657v2` abs & HTML) + `itsnamgyu/block-transformer` | `https://arxiv.org/abs/2406.02657`, `https://arxiv.org/html/2406.02657v2`, `https://github.com/itsnamgyu/block-transformer` | 2026-12-08 | `2406.02657v2` (2024-11-01); repo `17842dd3248657591a15e3daa72eee50ea7cf131` | abs: `2c517177...`<br>HTML: `8764a72b6c2634aff76923b66634025ab3c856cb3d356bd6705ef3b8a5ee3631`<br>`base.py`: `511722c5...`<br>`block_transformer.py`: `41bb2f86...`<br>`LICENSE`: `8db70f86...` | CC BY 4.0 (paper) / MIT (repo) | Primary baseline; verified `Conv1d(D, R*D, k=1, bias=True)` with `R=2` and App. P uptraining precedent (zero code copied) |
| **ADJ-MB** | *MEGABYTE* (`arXiv:2305.07185v2`) + `lucidrains/MEGABYTE-pytorch` | `https://arxiv.org/abs/2305.07185`, `https://github.com/lucidrains/MEGABYTE-pytorch` | 2026-12-08 | `2305.07185v2` (2023-05-19); repo `21eec73ae6e9268ad5b77be3c5dd5cbd7daeaa4d` | abs: `8f5cd432...` | CC BY 4.0 / MIT | Comparative multiscale baseline (metadata pinned) |
| **ADJ-HNET** | *H-Net* (`arXiv:2507.07955v2`) + `goombalab/hnet` | `https://arxiv.org/abs/2507.07955`, `https://github.com/goombalab/hnet` | 2026-12-08 | `2507.07955v2` (2025-07-15); repo `3673fe1217ebeb0d1438c7c71d58d32bdd190ec2` | abs: `afabdc44...` | CC BY 4.0 / MIT | Comparative dynamic-chunking baseline (out of baseline scope) |
| **CONV-1..4** | *MOHAWK* (`2408.10189`), *Mamba in the Llama* (`2408.15237`), *LoLCATs* (`2410.10254`), *SUPRA* (`2405.06640`) | `https://arxiv.org/abs/{2408.10189,2408.15237,2410.10254,2405.06640}` | 2026-12-08 | arXiv metadata | Abstract metadata verified | arXiv / CC | Comparative conversion literature for Track C0–C3 |

---

## 5. Audited Public Model Metadata (Conversion Track C0 — Zero Weights Downloaded)

### P4-Referenced Open-Weight Base Models (`config.json` & HF API Metadata Only)
| Model ID | Canonical URL | Pinned HF Commit SHA (2026-12-08) | Verified License | Exact `safetensors.total` |
|---|---|---|---|---:|
| `poolside/Laguna-S-2.1` | `https://huggingface.co/poolside/Laguna-S-2.1` | `0f573140834b11cfac0c2af97a101a7a69a13e22` | `openmdw-1.1` | `117,561,977,600` |
| `thinkingmachines/Inkling-2-Small` | `https://huggingface.co/thinkingmachines/Inkling-2-Small` | `885d78bfca61a7e9a498e33cfa7ad35850533b8c` | `apache-2.0` | `594,050,672,720` |
| `google/gemma-4-26B-A4B` | `https://huggingface.co/google/gemma-4-26B-A4B` | `24548b62aa021d562695c04aaf7758a1ea47990b` | `apache-2.0` | `25,805,936,206` |

### Candidate Tiny Dense Baselines for Track C1–C3 (Ungated, Apache-2.0, Metadata Only)
| Model ID | Pinned HF Commit SHA (2026-12-08) | Verified License | Exact `safetensors.total` | Proposed Role |
|---|---|---|---:|---|
| `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | `apache-2.0` | `134,515,008` | Primary dense base |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | `apache-2.0` | `134,515,008` | Primary instruct pair |
| `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | `apache-2.0` | `361,821,120` | Secondary 32-layer scale check |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | `a10cc1512eabd3dde888204e902eca88bddb4951` | `apache-2.0` | `361,821,120` | Secondary instruct pair |
| `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12921b4cc83e3312b6feb579f70f9c71` | `apache-2.0` | `1,711,376,384` | Rung 10 24-layer `1.7B` (`D=2048, 32:32` MHA) scale-up (local cache SHA-256: `model.safetensors` `1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0`, `config.json` `33397f6a...`) |
| `HuggingFaceTB/SmolLM3-3B` | `a07cc9a04f16550a088caea529712d1d335b0ac1` | `apache-2.0` | `3,075,098,624` | Flagship 36-layer `3.0B` (`D=2048, d_ff=11008, 16:4` GQA, `head_dim=128`, `V=128256`, `rope_theta=5M`, 3:1 RoPE/NoPE) zero-drop `9L/stack` U-Net teacher (local cache SHA-256: `config.json` `c72b1031274ff4626e434d0019e88e95a767460135db9ee492eb80652b786af1`, `tokenizer.json` `7b6a500b662a34eb3f0374db856ba4ad7de4c81040571d78dc0d357238930005`, `model.safetensors.index.json` `e3a7254c086c4a78f95ad5864f435d165ffed1ed8998326ce5107b4423c15b76`, `model-00001-of-00002.safetensors` `e5eed4113a925264c33e3cdf76cd9f547c06a207ef2270914a7274a2bf685ffd`, `model-00002-of-00002.safetensors` `6c3ad90646457295723e4da5ee8afac47006e20407b122df5174693dd8d68a43`) |
| `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | `apache-2.0` | `494,032,768` | Evaluated alternative |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | `apache-2.0` (`LICENSE` SHA-256 `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e`) | `494,032,768` | Verified QKV-bias (`FLAG_HAS_QKV_BIAS`) 24L `D=896`, `14:2` GQA, `V=151936` teacher (local cache SHA-256: `config.json` `18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45`, `tokenizer.json` `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`, `tokenizer_config.json` `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583`, `model.safetensors` `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`) |
| `Qwen/Qwen3-0.6B` / `-Base` | `c1899de289a04d12100db370d81485cdf75e47ca` / `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | `apache-2.0` (`LICENSE` SHA-256 `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e`) | `596,049,920` (tied active) / `751,632,384` (untied) | Verified pre-RoPE QK-RMSNorm (`FLAG_HAS_QK_NORM`) + explicit `head_dim=128 != D/H` (`d_q=2048`) 28L `D=1024`, `16:8` GQA, `V=151936` teacher (local cache SHA-256: `config.json` `660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd`, `tokenizer.json` `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`, `tokenizer_config.json` `d5d09f07b48c3086c508b3d1c9114bd1189145b74e982a265350c923acd8101`, `model.safetensors` `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`) |
| `EleutherAI/pythia-160m` | `50f5173d932e8e61f858120bcb800b97af589f46` | `apache-2.0` | `212,654,688` | Control (untied emb, partial RoPE) |

---

## 6. Unsuccessful Fetches, Restricted Actions & Negative Search Ledger

All unsuccessful queries and negative results on `2026-12-08` are recorded honestly without asserting global non-existence or patent clearance:

1. **`global.fujitsu` P3 & P4 direct HTTP fetches**: Blocked by WAF / Vercel Security Checkpoint (`HTTP 429` / anti-bot challenge). **Not bypassed** per operational guidelines. Non-normative announcement figures corroborated via Mandate §14 and public search-indexed press coverage only.
2. **Official Fujitsu / author PHOTON code repositories**: Audited `yuma-ichikawa.github.io` (+ `software.html`), all 20 repos of `Yuma-Ichikawa`, all 112 public repos of `FujitsuResearch`, and branches of `FujitsuResearch/{vllm,llama.cpp}` → **0 official PHOTON repos/branches located** (absence of public evidence).
3. **Official Fujitsu PHOTON checkpoints (Hugging Face)**: Audited `author=Fujitsu`, `author=FujitsuResearch`, `search=Fujitsu`, `search=Kozuchi`, `search=PHOTON`, and `huggingface.co/papers/2512.20687` → **0 official Fujitsu PHOTON weights located**.
4. **Follow-up conversion papers & patents**: `export.arxiv.org` API returned **HTTP 503** (transient error; compensated via `site:arxiv.org` web search). Searches across arXiv, ACL Anthology, co-authors, Google Patents, WIPO PATENTSCOPE, USPTO, and Japanese patent terms returned **0 follow-up conversion papers and 0 published Fujitsu PHOTON patents** (note: 18-month patent publication lag means **zero patent clearance is claimed**).
5. **Upstream Mote missing artifacts (`E1` @ `2495ed57...`)**: `LICENSE-APACHE-2.0` (referenced by `LICENSE`/`NOTICE`/`README.md`), `PLAN.md`, and `tests/ref.py` are absent from the upstream repo tree.
6. **Intentionally skipped / blocked inspections**: V2 source code (no license / All Rights Reserved), V3 source code (restrictive `PHOTON Rebuilt Noncommercial No-Fee License 1.2`), V4 `.photon` binary (~35.29 GB unlicensed container), and Mote external weights/tools (`mlx-serve`, `llmprobe`, Qwen4 GGUFs) were intentionally NOT fetched or incorporated.
