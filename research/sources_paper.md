# Paper & Specification Source Acquisition Log (`G0-SPEC`)

- **Access date**: `2026-12-08`
- **Owner**: `paper-spec` (Task `G0-SPEC`)
- **Clean-room attestation**: ONLY primary published sources (`P1`–`P4`) and explicitly permitted adjacent research baselines (`Block Transformer`, `MEGABYTE`, `H-Net`) were accessed or inspected. **Zero** inspection of unofficial PHOTON repositories (`V1`–`V4`), Mote (`E1`), or `research/VERIFICATION.md`.
- **Storage note**: Downloaded primary PDFs, HTML snapshots, and adjacent reference excerpts were inspected outside the Git repository in the agent scratch directory; SHA-256 hashes of every locally inspected artifact are recorded below.

---

## 1. Primary Sources (Normative & Historical)

| Source ID | Title / Artifact | Exact URL | Access Date | Revision / Version / Commit | Local Artifact SHA-256 | License | Availability / Status |
|---|---|---|---|---|---|---|---|
| **P1-PDF** | PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation (ACL 2026 Final PDF, pp. 38365–38383, App. A–D) | `https://aclanthology.org/2026.acl-long.1778.pdf` | 2026-12-08 | ACL 2026 Long Papers (`10.18653/v1/2026.acl-long.1778`, July 2026) | `e70b896dbb1f68c45387cb0b93c5d5acc395b25e36c8e55c555cabc61ebcc715` | CC BY 4.0 (ACL Anthology post-2016) | **Retrieved & fully inspected** (text + 300 DPI renders of Figs. 1–2 + PDF pages 1–19) |
| **P1-META** | ACL Anthology Landing Page & BibTeX Metadata | `https://aclanthology.org/2026.acl-long.1778/` | 2026-12-08 | Site build 2026-12-07 (`5c25b5e`) | `f04b61e3986062032bcbc021209a1139113adfcfb251ee6146250195b50b87fd` | CC BY 4.0 | **Retrieved & inspected** |
| **P1-CHK** | ACL 2026 Responsible NLP Checklist (supplementary attachment) | `https://aclanthology.org/attachments/2026.acl-long.1778.checklist.pdf` | 2026-12-08 | ACL 2026 attachment | `1af118dcf78d1beabab10d40cbf9e5a883a75d733d00ed0fcef94a6c06110721` | CC BY 4.0 | **Retrieved & inspected** (confirms single-seed point estimates, no human subjects) |
| **P2-ABS** | arXiv Abstract & Submission History (`2512.20687`) | `https://arxiv.org/abs/2512.20687` | 2026-12-08 | v1 (2025-12-22) & v2 (2026-01-08); latest is v2 | `c1631695cd6db6760f3563af919b92f0203684abd8a659bf8cac34a73b551f3d` | CC BY-NC-ND 4.0 | **Retrieved & inspected** |
| **P2-V1** | arXiv Preprint v1 PDF | `https://arxiv.org/pdf/2512.20687v1` | 2026-12-08 | `2512.20687v1` (2025-12-22 19:26:59 UTC) | `91004bb9bfe7e885c477d01ddec11336f33e52c4abf12650955df3e8702506fb` | CC BY-NC-ND 4.0 | **Retrieved & inspected** (full diff against v2 and P1) |
| **P2-V2-PDF** | arXiv Preprint v2 PDF | `https://arxiv.org/pdf/2512.20687v2` | 2026-12-08 | `2512.20687v2` (2026-01-08 01:32:26 UTC) | `855474ed8dd831b87551522ba15900b909e36702d516aa79093ed02846dfb46a` | CC BY-NC-ND 4.0 | **Retrieved & inspected** (full diff against v1 and P1) |
| **P2-V2-HTML** | arXiv Preprint v2 LaTeXML HTML | `https://arxiv.org/html/2512.20687v2` | 2026-12-08 | `2512.20687v2` | `a239fe75decc1a9dc0acddc928c7a5ed9e469d9876b90caf8bd9f939320497db` | CC BY-NC-ND 4.0 | **Retrieved & inspected** (exact LaTeX equation verification) |
| **P2-HF** | Hugging Face Papers Entry | `https://huggingface.co/papers/2512.20687` | 2026-12-08 | Snapshot 2026-12-08 | `3b87aeaa79cd5d297b119678db06e44a7593f8d0367ffbd7ac6325e638069ce4` | Platform / arXiv metadata | **Retrieved & inspected** (no official code or weights linked on page) |
| **P2-AUTH** | First Author Homepage (Yuma Ichikawa) | `https://yuma-ichikawa.github.io/` | 2026-12-08 | Snapshot 2026-12-08 | `e86c5c4545ffd73c43beca24cc77cdecffa988eb3a25cfde13afbd9f60142bd9` | Personal site | **Retrieved & inspected** (lists PHOTON as ACL 2026 Oral, links ACL Anthology & arXiv only; no official PHOTON repo link) |
| **P3** | Fujitsu June 2026 PHOTON Architecture Announcement | `https://global.fujitsu/en-global/technology/research/article/topics/202606-photon-architecture` | 2026-12-08 | June 2026 | *(not downloaded — HTTP 429)* | Fujitsu corporate copyright | **Direct HTTP fetch blocked (`curl` exit 56, HTTP 429)**; corroborated via web-search metadata only (no anti-bot bypass attempted). Not normative for specification. |
| **P4** | Fujitsu Kozuchi PHOTON Press Release (2026-12-04) | `https://global.fujitsu/en-global/pr/news/2026/12/04-02` | 2026-12-08 | 2026-12-04 | *(not downloaded — HTTP 429)* | Fujitsu corporate copyright | **Direct HTTP fetch blocked (`curl` exit 56, HTTP 429)**; corroborated via web-search metadata only (no anti-bot bypass attempted). Not normative for specification. |

---

## 2. Adjacent Research Baselines (Permitted Comparative Sources)

| Source ID | Title / Repository | Exact URL | Access Date | Revision / Commit SHA | Local Artifact SHA-256 | License | Role in Specification |
|---|---|---|---|---|---|---|---|
| **ADJ-BT-ABS** | Block Transformer: Global-to-Local Language Modeling for Fast Inference (arXiv abs) | `https://arxiv.org/abs/2406.02657` | 2026-12-08 | v2 (2024-11-01) | `2c5171771aa3571162a3be5bea80650a4566b10ebe97babd0f65b1ae35b80c71` | CC BY 4.0 | Primary baseline cited by P1 |
| **ADJ-BT-HTML** | Block Transformer v2 LaTeXML HTML | `https://arxiv.org/html/2406.02657v2` | 2026-12-08 | `2406.02657v2` | `8764a72b6c2634aff76923b66634025ab3c856cb3d356bd6705ef3b8a5ee3631` | CC BY 4.0 | Verified prefix length $R=2$, local attention length $2+4-1=5$ (Fig. 24, Table 3) |
| **ADJ-BT-REPO** | `itsnamgyu/block-transformer` (metadata + `BaseTokenDecoder` & `BlockTransformer` inspection + `LICENSE`) | `https://github.com/itsnamgyu/block-transformer` | 2026-12-08 | `17842dd3248657591a15e3daa72eee50ea7cf131` (2025-04-13) | `token_decoder/base.py`: `511722c56764a53bf270f959ff42a4e79211ea74573b9ef2c93f5e33680ff272`<br>`block_transformer.py`: `41bb2f86df61601a6be5791a02cc7e42ec52aee38c2c3942a7370f4866b4860c`<br>`LICENSE`: `8db70f86fcdc96f6f97cbe1429ec4887fd265eeafa1ddd835310ce7ab1f485d4` | MIT | Verified `Conv1d(D, R*D, k=1, bias=True)` = $2D^2+2D$ exact parameter match to P1 Tables 13–18 (zero code copied) |
| **ADJ-MB-ABS** | MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers | `https://arxiv.org/abs/2305.07185` | 2026-12-08 | v2 (2023-05-19) | `8f5cd43281d1a7a8a274a627e2ef4f37f122f60046c90df2825523c56fcce057` | CC BY 4.0 | Comparative multi-scale baseline |
| **ADJ-MB-REPO** | `lucidrains/MEGABYTE-pytorch` (metadata only) | `https://github.com/lucidrains/MEGABYTE-pytorch` | 2026-12-08 | `21eec73ae6e9268ad5b77be3c5dd5cbd7daeaa4d` (pushed 2024-12-27) | *(API metadata only)* | MIT | Metadata pinned only |
| **ADJ-HNET-ABS** | H-Net: Dynamic Chunking for End-to-End Hierarchical Sequence Modeling | `https://arxiv.org/abs/2507.07955` | 2026-12-08 | v2 (2025-07-15) | `afabdc446be5262a76f112af6b2d27f4b0d0cd68e0924cf265346ee8db296b2c` | CC BY 4.0 | Comparative dynamic-chunking baseline (explicitly out of baseline scope) |
| **ADJ-HNET-REPO** | `goombalab/hnet` (metadata only) | `https://github.com/goombalab/hnet` | 2026-12-08 | `3673fe1217ebeb0d1438c7c71d58d32bdd190ec2` (pushed 2025-11-20) | *(API metadata only)* | MIT | Metadata pinned only |

---

## 3. Unsuccessful Fetches & Negative Search Records (Recorded Honestly)

Per Mandate Section 3, failed fetches and searches returning no matches are logged explicitly without asserting global non-existence:

1. **Direct HTTP fetch of P3 (`global.fujitsu/.../202606-photon-architecture`) and P4 (`global.fujitsu/.../2026/12/04-02`)**:
   - Both returned `curl: (56) The requested URL returned error: 429` on 2026-12-08 (rate-limiting / WAF response). No anti-bot bypass was attempted. High-level announcement metadata was verified via web search only; neither P3 nor P4 is a normative architectural specification.
2. **Official PHOTON code repository search**:
   - Inspected `https://yuma-ichikawa.github.io/` (PHOTON entry links only ACL Anthology & arXiv; other projects like OneComp and QQA4CO link GitHub repos).
   - Queried GitHub REST API for `https://api.github.com/users/Yuma-Ichikawa/repos?per_page=100` and `https://api.github.com/orgs/FujitsuResearch/repos?per_page=100` and grepped case-insensitively for `photon`: **0 matching public repositories located** on 2026-12-08.
3. **Official Fujitsu PHOTON model weights search (Hugging Face)**:
   - Inspected `https://huggingface.co/papers/2512.20687`: no official model checkpoint linked.
   - Web search `site:huggingface.co ("Fujitsu" "PHOTON" OR "Kozuchi-PHOTON") -Kiyo1130` returned no summary/matches. No official Fujitsu PHOTON weights were located on 2026-12-08.
4. **Patent search**:
   - Web search `"Fujitsu" "PHOTON" ("patent" OR "US2026" OR "WO2026" OR "JP2026" OR "Parallel Hierarchical Operation")` returned academic/press summaries only; no specific published patent application numbers were located in this search. This does **not** establish patent clearance or absence of unpublished/unindexed filings.
