# Conversion Research Source Provenance (`C0-CONV`)

**Task ID:** `C0-CONV`  
**Owner:** `conv-research`  
**Access Date:** `2026-12-08`  
**Consolidation Target:** [research/sources.lock.md](sources.lock.md) (maintained by `gate-reviewer`)

> **Clean-Room & Exclusion Attestation:** During `C0-CONV`, unofficial PHOTON implementation `V3` (`https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`) and unofficial artifact `V4` (`https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON`) were **NOT** inspected, cloned, fetched, or incorporated. `V4` appeared only as an uninspected repository ID string in a generic Hugging Face API search result (`search=PHOTON`). No third-party code or model weights were imported into `/Users/sebastian/Developer/refract`.

---

## 1. Primary PHOTON Sources (P1–P4 & Author Pages)

| Source ID | Resource | URL | Access Date | Status | Revision / Hash (Local Scratch Artifact Outside Git) | License / Terms | Notes |
|---|---|---|---|---|---|---|---|
| **P1** | ACL 2026 Final Paper (PDF) — *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* | `https://aclanthology.org/2026.acl-long.1778.pdf` | 2026-12-08 | **Fetched & Inspected** | ACL 2026 Long Papers, pp. 38365–38383, DOI `10.18653/v1/2026.acl-long.1778`; SHA-256 `e70b896dbb1f68c45387cb0b93c5d5acc395b25e36c8e55c555cabc61ebcc715` | CC BY 4.0 (ACL Anthology standard) | Verified: **zero Transformer conversion algorithm**; Appendix C.6 Qwen3-based 2.4B trained from scratch on 664B RefinedWeb tokens; Appendix C.4 YaRN applied only to encoder-side stacks. |
| **P1-meta** | ACL Anthology Landing Page | `https://aclanthology.org/2026.acl-long.1778/` | 2026-12-08 | **Fetched & Inspected** | HTML metadata | CC BY 4.0 | Confirms July 2026 San Diego publication, no linked code repo. |
| **P1-chk** | ACL 2026 Responsible NLP Checklist (PDF) | `https://aclanthology.org/attachments/2026.acl-long.1778.checklist.pdf` | 2026-12-08 | **Fetched & Inspected** | SHA-256 `1af118dcf78d1beabab10d40cbf9e5a883a75d733d00ed0fcef94a6c06110721` | ACL Anthology attachment | Confirms no public code repo or model checkpoint URL declared; single-seed point estimates noted. |
| **P2-v2** | arXiv Preprint v2 (HTML) | `https://arxiv.org/html/2512.20687v2` | 2026-12-08 | **Fetched & Inspected** | `arXiv:2512.20687v2` (2026-01-08); SHA-256 `a239fe75decc1a9dc0acddc928c7a5ed9e469d9876b90caf8bd9f939320497db` | arXiv non-exclusive license | Verified: no mention of Qwen3 2.4B or Transformer conversion. |
| **P2-author** | Yuma Ichikawa Personal Website + Software Page | `https://yuma-ichikawa.github.io/` and `https://yuma-ichikawa.github.io/software.html` | 2026-12-08 | **Fetched & Inspected** | `index.html` SHA-256 `e86c5c4545ffd73c43beca24cc77cdecffa988eb3a25cfde13afbd9f60142bd9`; `software.html` SHA-256 `c130d1bbea31dd509e600b5f2eeeb3216555f0f6f2e73a84b6162c720713af18` | Public website | Lists PHOTON (ACL 2026 Oral) with **no Code link**; lists `OneComp`, `QQA4CO`, `StatPhys-ML` under software; no conversion paper listed. |
| **P3** | Fujitsu Original PHOTON Research Article (June 2026) | `https://global.fujitsu/en-global/technology/research/article/topics/202606-photon-architecture` | 2026-12-08 | **Blocked (Anti-Bot Gate)** | Direct `curl` returned **Vercel Security Checkpoint** HTML (not bypassed) | Corporate webpage | Not bypassed per anti-bot policy. |
| **P4-en** | Fujitsu Kozuchi PHOTON Press Release (English, 2026-12-04) | `https://global.fujitsu/en-global/pr/news/2026/12/04-02` | 2026-12-08 | **Blocked (Anti-Bot Gate)**; Audited via Mandate §14 + Public Web Search | Direct `curl` returned **Vercel Security Checkpoint** HTML (not bypassed) | Corporate press release | All claims explicitly tagged **vendor-reported, unverified**. See §6 for secondary press coverage indexed via web search. |
| **P4-ja** | Fujitsu Kozuchi PHOTON Press Release (Japanese, 2026-12-04) | `https://global.fujitsu/ja-jp/pr/news/2026/12/04-02` | 2026-12-08 | **Blocked (Anti-Bot Gate)**; Audited via Public Web Search | Direct `curl` returned **Vercel Security Checkpoint** HTML (not bypassed) | Corporate press release | Corroborates Dec 4, 2026 announcement date, Laguna S 2.1 (11.4×), Inkling 2 Small (9.3×), PHOTON 35B A3B vs. Gemma 4 26B A4B (56.5% vs. 37.6%, 21/26 wins, up to 8.3×), customer PoC start. |

---

## 2. Official Repository, Model Hub, Preprint & Patent Search Log (Including Negative Results)

| Check ID | Platform / Database | Exact Query or Endpoint | Date | Result | Availability Verdict |
|---|---|---|---|---|---|
| **Q-GH-1** | GitHub REST API (`FujitsuResearch` org, page 1) | `https://api.github.com/orgs/FujitsuResearch/repos?per_page=100` | 2026-12-08 | HTTP 200; 100 repos inspected | **Negative:** No PHOTON or PHOTON-conversion repo. (`OneCompression` updated 2026-12-07 is quantization only.) |
| **Q-GH-2** | GitHub REST API (`FujitsuResearch` org, page 2) | `https://api.github.com/orgs/FujitsuResearch/repos?per_page=100&page=2` | 2026-12-08 | HTTP 200; 12 repos inspected (112 total) | **Negative:** No PHOTON repo. |
| **Q-GH-3** | GitHub REST API (`FujitsuResearch/vllm` & `llama.cpp` branches) | `https://api.github.com/repos/FujitsuResearch/vllm/branches` and `.../llama.cpp/branches` | 2026-12-08 | HTTP 200; `vllm`: `[main]`; `llama.cpp`: `[feature/fix-one-chunk-mem-access, master, perf/q5sve]` | **Negative:** No public PHOTON inference/conversion branches observed. |
| **Q-GH-4** | GitHub REST API (`Yuma-Ichikawa` personal repos) | `https://api.github.com/users/Yuma-Ichikawa/repos?per_page=100` | 2026-12-08 | HTTP 200; 20 repos inspected | **Negative:** No PHOTON implementation or conversion repo. |
| **Q-HF-1** | Hugging Face Hub API (`author=Fujitsu`) | `https://huggingface.co/api/models?author=Fujitsu&limit=50` | 2026-12-08 | HTTP 200; 3 models (`AugCode`, `pytorrent`, `QViC-MF-7B`) | **Negative:** No PHOTON or Kozuchi models. |
| **Q-HF-2** | Hugging Face Hub API (`author=FujitsuResearch`) | `https://huggingface.co/api/models?author=FujitsuResearch&limit=50` | 2026-12-08 | HTTP 200; `[]` (0 models) | **Negative:** No models under `FujitsuResearch`. |
| **Q-HF-3** | Hugging Face Hub API (`search=Fujitsu`) | `https://huggingface.co/api/models?search=Fujitsu&limit=50` | 2026-12-08 | HTTP 200; 32 models (mostly `Fujitsu-LLM-KG`, community fine-tunes) | **Negative:** No PHOTON models. |
| **Q-HF-4** | Hugging Face Hub API (`search=Kozuchi`) | `https://huggingface.co/api/models?search=Kozuchi&limit=50` | 2026-12-08 | HTTP 200; `[]` (0 models) | **Negative:** No Kozuchi models on public Hub. |
| **Q-HF-5** | Hugging Face Hub API (`search=PHOTON`) | `https://huggingface.co/api/models?search=PHOTON&limit=50` | 2026-12-08 | HTTP 200; 50 results (unrelated diffusion/NLP + third-party `Kiyo1130/Inkling2-mini-unlock-PHOTON` [V4, **not inspected**]) | **Negative for official checkpoints:** Zero official Fujitsu PHOTON weights located. |
| **Q-ARX-1** | arXiv Export API | `https://export.arxiv.org/api/query?search_query=all:PHOTON+AND+all:Fujitsu&max_results=20` | 2026-12-08 | **HTTP 503** (service unavailable / rate-limited) | **Unsuccessful API query** (recorded honestly; compensated via web search `Q-ARX-2`). |
| **Q-ARX-2** | Web Search (`site:arxiv.org`) | `site:arxiv.org ("Yuma Ichikawa" OR "Naoya Takagi" OR "Takumi Nakagawa" OR "Yuzi Kanazawa" OR "Akira Sakai") "PHOTON" OR "hierarchical autoregressive"` | 2026-12-08 | Returned only `arXiv:2512.20687` (P2) | **Negative for follow-up conversion paper.** |
| **Q-COAUTH-1** | Web Search (Co-author artifacts) | `"PHOTON" ("Naoya Takagi" OR "Takumi Nakagawa" OR "Yuzi Kanazawa" OR "Akira Sakai") (github OR arxiv OR huggingface OR patent)` | 2026-12-08 | Returned only P1 (`2026.acl-long.1778`) and P2 (`2512.20687`) | **Negative:** No co-author conversion code/preprint/patent located. |
| **Q-PAT-1** | Web Search (Google Patents) | `site:patents.google.com "Fujitsu" ("PHOTON" OR "hierarchical autoregressive" OR "Yuma Ichikawa" OR "Naoya Takagi")` | 2026-12-08 | **0 matching patents** | **Negative** (subject to 18-month patent publication lag; not proof of non-filing). |
| **Q-PAT-2** | Web Search (Google Patents — broader author/LLM terms) | `site:patents.google.com "Fujitsu" ("Ichikawa" OR "Takagi" OR "Nakagawa" OR "Kanazawa" OR "Sakai") ("language model" OR "transformer" OR "autoregressive" OR "KV cache")` | 2026-12-08 | Search tool returned empty summary | **Unsuccessful / Negative.** |
| **Q-PAT-3** | Web Search (Google Patents — architecture terms 2025/2026) | `"patents.google.com" "Fujitsu" "hierarchical" "autoregressive" OR "KV cache" "chunk" 2025 OR 2026` | 2026-12-08 | Returned only P1/P2 academic pages; **0 patents** | **Negative.** |
| **Q-PAT-4** | Web Search (WIPO PATENTSCOPE) | `site:patentscope.wipo.int "Fujitsu" ("PHOTON" OR "hierarchical autoregressive" OR "Ichikawa")` | 2026-12-08 | **0 matching patent records** | **Negative.** |
| **Q-PAT-5** | Web Search (Multi-office: WIPO/USPTO/J-PlatPat/Google Patents) | `("WIPO" OR "PATENTSCOPE" OR "USPTO" OR "J-PlatPat" OR "Google Patents") "Fujitsu" ("PHOTON" OR "hierarchical autoregressive" OR "chunk" "KV cache" "top-down")` | 2026-12-08 | Returned only P1/P2/P4 academic & press references; **0 patents** | **Negative.** |
| **Q-PAT-6** | Web Search (Japanese Patent Terminology) | `("富士通" AND ("PHOTON" OR "階層型自己回帰" OR "階層的自己回帰") AND ("特許" OR "公開特許" OR "特開" OR "WO2025" OR "WO2026"))` | 2026-12-08 | Returned only Japanese press/blog coverage of P3/P4; **0 published patent numbers** | **Negative.** |

---

## 3. P4-Referenced Public Open-Weight Base Models (Metadata & `config.json` Audited)

Inspected strictly via read-only Hugging Face API JSON and `config.json` (no weights downloaded):

| Model ID | URL | Pinned Commit SHA (2026-12-08) | Verified License | Gated? | Exact `safetensors.total` Params | Architectural Notes Verified from `config.json` |
|---|---|---|---|---|---:|---|
| `poolside/Laguna-S-2.1` | `https://huggingface.co/poolside/Laguna-S-2.1` | `0f573140834b11cfac0c2af97a101a7a69a13e22` | `openmdw-1.1` | No | `117,561,977,600` | `LagunaForCausalLM`, 48 layers (36 `sliding_attention` [512] + 12 `full_attention`), 256 experts (`top-10`), `hidden_size=3072`, 48 Q / 8 KV heads, 1M context (`yarn` factor 128 on full attn) |
| `thinkingmachines/Inkling-2-Small` | `https://huggingface.co/thinkingmachines/Inkling-2-Small` | `885d78bfca61a7e9a498e33cfa7ad35850533b8c` | `apache-2.0` | No | `594,050,672,720` | `Inkling2ForConditionalGeneration`, 48 text layers (40 local sliding-window [1024] + 8 global), 384 routed experts (`top-8`, 0 shared), `hidden_size=4608`, 48 Q / 8 KV heads, 1M context |
| `google/gemma-4-26B-A4B` | `https://huggingface.co/google/gemma-4-26B-A4B` | `24548b62aa021d562695c04aaf7758a1ea47990b` | `apache-2.0` | No | `25,805,936,206` | `Gemma4ForConditionalGeneration`, 30 text layers, 128 experts (`top-8`), `hidden_size=2816`, 16 Q / 8 KV heads, `sliding_window=1024`, 262,144 context |

---

## 4. Candidate Tiny Open-Weight Dense Baselines (Metadata & `config.json` Audited)

Inspected via Hugging Face API and `raw/main/config.json` on `2026-12-08` (no weights downloaded yet):

| Model ID | URL | Pinned Commit SHA (2026-12-08) | Verified License | Gated? | Exact `safetensors.total` Params | Role in C1–C3 |
|---|---|---|---|---|---:|---|
| `HuggingFaceTB/SmolLM2-135M` | `https://huggingface.co/HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | `apache-2.0` | No | `134,515,008` | **Recommended Primary Dense Base** |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct` | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | `apache-2.0` | No | `134,515,008` (paired) | **Recommended Primary Instruct-Preservation Pair** |
| `HuggingFaceTB/SmolLM2-360M` | `https://huggingface.co/HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | `apache-2.0` | No | `361,821,120` | Secondary 32-layer scale-up check |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | `https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct` | `a10cc1512eabd3dde888204e902eca88bddb4951` | `apache-2.0` | No | `361,821,120` (paired) | Secondary Instruct pair |
| `Qwen/Qwen2.5-0.5B` | `https://huggingface.co/Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | `apache-2.0` | No | `494,032,768` | Evaluated alternative (24 layers, 152K vocab) |
| `Qwen/Qwen3-0.6B` | `https://huggingface.co/Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | `apache-2.0` | No | `751,632,384` | Secondary Qwen3 post-trained check |
| `Qwen/Qwen3-0.6B-Base` | `https://huggingface.co/Qwen/Qwen3-0.6B-Base` | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | `apache-2.0` | No | `751,632,384` (paired) | Secondary Qwen3 base check (matches P1 App. C.6 backbone family) |
| `EleutherAI/pythia-160m` | `https://huggingface.co/EleutherAI/pythia-160m` | `50f5173d932e8e61f858120bcb800b97af589f46` | `apache-2.0` | No | `212,654,688` | Evaluated control (untied emb, partial RoPE 0.25) |

---

## 5. Adjacent & Architecture-Conversion Literature (Verified Directly from arXiv)

| Ref ID | Title | Verified Authors | Date | arXiv ID / URL | Inspected Artifact |
|---|---|---|---|---|---|
| **ADJ-1** | *Block Transformer: Global-to-Local Language Modeling for Fast Inference* | Namgyu Ho, Sangmin Bae, Taehyeon Kim, Hyunjik Jo, Yireun Kim, Tal Schuster, Adam Fisch, James Thorne, Se-Young Yun | 2024-06-04 | `https://arxiv.org/abs/2406.02657` (`v2` HTML) | `abs` + full `2406.02657v2` HTML (SHA-256 `8764a72b6c2634aff76923b66634025ab3c856cb3d356bd6705ef3b8a5ee3631`); verified §3.7, §B.4, Appendix P uptraining |
| **ADJ-2** | *MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers* | Lili Yu, Dániel Simig, Colin Flaherty, Armen Aghajanyan, Luke Zettlemoyer, Mike Lewis | 2023-05-12 | `https://arxiv.org/abs/2305.07185` | Abstract metadata verified |
| **ADJ-3** | *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (H-Net) | Sukjun Hwang, Brandon Wang, Albert Gu | 2025-07-10 | `https://arxiv.org/abs/2507.07955` | Abstract metadata verified |
| **CONV-1** | *Transformers to SSMs: Distilling Quadratic Knowledge to Subquadratic Models* (MOHAWK) | Aviv Bick, Kevin Y. Li, Eric P. Xing, J. Zico Kolter, Albert Gu | 2024-08-19 | `https://arxiv.org/abs/2408.10189` | Abstract metadata verified |
| **CONV-2** | *The Mamba in the Llama: Distilling and Accelerating Hybrid Models* | Junxiong Wang, Daniele Paliotta, Avner May, Alexander M. Rush, Tri Dao | 2024-08-27 | `https://arxiv.org/abs/2408.15237` | Abstract metadata verified |
| **CONV-3** | *LoLCATs: On Low-Rank Linearizing of Large Language Models* | Michael Zhang, Simran Arora, Rahul Chalamala, Alan Wu, Benjamin Spector, Aaryan Singhal, Krithik Ramesh, Christopher Ré | 2024-10-14 | `https://arxiv.org/abs/2410.10254` | Abstract metadata verified |
| **CONV-4** | *Linearizing Large Language Models* (SUPRA) | Jean Mercat, Igor Vasiljevic, Sedrick Keh, Kushal Arora, Achal Dave, Adrien Gaidon, Thomas Kollar | 2024-05-10 | `https://arxiv.org/abs/2405.06640` | Abstract metadata verified |

---

## 6. Secondary Press Coverage Indexed for P4 Audit (Non-Normative)

Because direct HTTP retrieval of `global.fujitsu` returned Vercel Security Checkpoint, the following public search-indexed articles were cross-checked solely to confirm consistency with Mandate §14's P4 summary. All figures remain **vendor-reported and unverified**:

- Public search queries executed on `2026-12-08`:
  1. `"https://global.fujitsu/en-global/pr/news/2026/12/04-02" OR "Kozuchi" "PHOTON" "Laguna" "Inkling" Fujitsu 2026`
  2. `"Fujitsu" "PHOTON" "35B" "A3B" OR "Laguna S 2.1" OR "Inkling 2 Small" OR "Gemma 4 26B"`
  3. `"global.fujitsu/en-global/pr/news/2026/12/04-02" "B300" OR "15:1" OR "90%" OR "56.5%" OR "37.6%"`
  4. `"Fujitsu" "Kozuchi PHOTON" "Laguna S 2.1" "Inkling 2 Small" "11.4" "9.3" "8.3" "56.5%" "37.6%"`
  5. `"富士通" "Kozuchi PHOTON" OR "PHOTON 35B" "Laguna" OR "Inkling" OR "Gemma 4" 2026年12月4日`
  6. `"Fujitsu" "Kozuchi PHOTON" "15:1" OR "B300" OR "concurrent" OR "KV cache" OR "footnote" OR "注"`
- Corroborated vendor-reported details across English/Japanese reporting (PR Times, Impress, BigGo, CryptoBriefing, AIChatDaily): PRIMERGY GX2580 M8s node with 4 of 8 NVIDIA B300 GPUs, concurrent execution, ~1M-token context, 15:1 input/output ratio, 90% KV cache hit rate, Laguna S 2.1 (11.4×), Inkling 2 Small (9.3×), native PHOTON 35B A3B vs. Gemma 4 26B A4B (56.5% vs. 37.6% geometric mean across 26 benchmarks, winning 21/26, up to 8.3× throughput), customer PoC trials starting 2026-12-04.
