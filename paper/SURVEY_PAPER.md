# Resolving the Adaptive–Groundedness–Efficiency Trilemma in Small Language Models: A PRISMA-Guided Survey, Unified Taxonomy, and Conformal Evidence-Based Abstention Benchmark

**Author:** Omar Abdelhamid Aly (`omar.yaser.o.1322001@gmail.com`)  
**Faculty of Computers and Artificial Intelligence (FCAI)**  
**Code, Data & Reproducibility Artifacts:** [`care_rag/`](../care_rag/) · [`paper/main.tex`](./main.tex) · [`paper/references.bib`](./references.bib)

---

## Abstract

Retrieval-Augmented Generation (RAG) mitigates parametric hallucination by grounding language model outputs in retrieved passages, yet the literature has evolved in two fragmented directions: **Adaptive Retrieval** approaches that skip unnecessary lookups to optimize latency and token cost, and **Evidence-Based Abstention** methods that refuse to answer when evidence is missing, partial, or adversarial. Synthesizing both streams, we formalize the joint competition among factual utility, refusal safety, and compute cost as the **Adaptive–Groundedness–Efficiency Trilemma** under tight Small Language Model (SLM) constraints.

Guided by the PRISMA 2020 systematic reporting protocol, we map 30+ peer-reviewed and landmark works across a three-dimensional taxonomy: (1) Dynamic Retrieval Routing, (2) Evidence Grounding & PK–CK Verification, and (3) Calibrated Selective Abstention. We instantiate these mechanisms in a unified Clean Architecture testbed evaluating **9 architectures** and **5 causal ablations** on identical frozen 4-bit quantized `Qwen2.5-3B-Instruct` weights across **$N = 940$ test queries** (`PopQA 300`, `RGB 240`, `HotpotQA-GRAB 400`), **$N = 200$ ablation queries**, and **$N = 260$ disjoint conformal calibration queries** ($1,400$ total evaluated query instances). Across benchmarks, prompt-based and standard adaptive baselines score **0.0%–14.0% Misleading Correct Abstention Rate (CAR)** while echoing planted falsehoods verbatim on **up to 72.5%** of corrupted inputs, whereas unconstrained PK–CK conflict checking (`SABER-Lite`) triggers catastrophic **58.3%–83.0% Over-Abstention (*Model Cowardice*)**. Our unified **CARE-RAG** framework establishes a principled Pareto middle ground—boosting PopQA EM over `SABER-Lite` (`85.3%` vs. `41.7%`, $p=0.0005$), beating `CRAG-Lite` on RGB Misleading CAR (`67.5%` vs. `56.2%`, $p=0.0240$) and AURC (`0.407` vs. `0.473`), and achieving $2.7\times$ `SABER-Lite`'s multi-hop EM on GRAB (`27.0%` vs. `10.0%`, $p=0.0005$)—while uncovering zero-shot 3B multi-hop router collapse ($\mathcal{C}_2 \to \mathcal{C}_1$) and 8 GB WDDM dual-model paging latency as central open challenges.

---

## 1. Introduction & The Adaptive–Groundedness–Efficiency Trilemma

Deployment of Retrieval-Augmented Generation (RAG) (Lewis et al., 2020; Huang & Huang, ACM CSUR 2024) on resource-constrained SLMs (1.5B–8B parameters) faces three mutually conflicting failure pathologies:

1. **Indiscriminate Over-Retrieval:** Unconditional Always-RAG wastes embeddings, vector search, prompt context tokens, and latency on well-memorized head entities (Mallen et al., ACL 2023; Wang et al., 2025).
2. **Compulsive Confabulation & False Entity Echo:** Naive RAG and instruction-tuned prompt abstention collapse under plausible but corrupted contexts, echoing fabricated entities rather than refusing (`72.5%` Echo on RGB, `32.0%` Echo on GRAB; Chen et al., AAAI 2024; Setiawan, 2026).
3. **Iterative Collapse vs. Model Cowardice:** Multi-hop rewriting loops can dilute missing-evidence signals in distracting text (`-46.4%` CAR collapse in DeclineCraft; Thakur et al., 2026), while uncalibrated parametric-vs.-contextual (PK–CK) checks trigger severe Over-Abstention on unfamiliar tail entities (`58.3%–83.0%` Over-Abstention in `SABER-Lite`).

We formalize three core Research Questions:
- **RQ1 (Routing vs. Memory Traps):** Can prefix logit entropy safely route $\mathcal{C}_0$ direct answers on a 3B SLM without falling into overconfident exact-date or comparative hallucinations?
- **RQ2 (Verification under Conflict):** How do prompt refusal, relevance filtering (`CRAG`), unconstrained PK–CK self-awareness (`SABER`), and entropy-gated 3-way NLI (`CARE-RAG`) balance Missing/Misleading CAR against clean Utility?
- **RQ3 (Conformal Generalization & SLM Cost):** How effectively does Split-Conformal Risk Control transfer across heterogeneous benchmarks, and what compute bottlenecks govern local 8 GB GPU deployment?

![Conceptual Trilemma & CARE-RAG 4-Stage Pipeline](figures/taxonomy_trilemma.png)

---

## 2. PRISMA-Guided Survey Methodology

Following the **PRISMA 2020** structured reporting framework (Page et al., BMJ 2021) and macro-IR foundations (Huang & Huang, 2024), we executed a transparent literature screening funnel covering January 2020 – November 2026 across ACL Anthology, NeurIPS, ICLR, ICML, AAAI, ACM Digital Library, and arXiv (`cs.CL`, `cs.AI`, `cs.IR`):

```mermaid
flowchart TD
    A["Identification: Boolean Queries ('adaptive retrieval' OR 'gating' OR 'CRAG' OR 'FLARE') AND ('abstention' OR 'selective prediction' OR 'conformal' OR 'misleading')<br/>Anchored via Citation Chasing from Lewis (2020), Mallen (2023), Huang & Huang (2024)"] --> B["Screening: Exclude pure dense-retriever pretraining, long-context needle benchmarks without refusal metrics, and non-text modalities"]
    B --> C["Full-Text Taxonomy Mapping: 32 Verified Works in references.bib<br/>(28 Core Adaptive/Abstention Works + 4 Shared-Stack References)"]
    C --> D["Empirical Unified Re-Implementation: 9 Core Architectures + 5 Causal Ablations<br/>Evaluated under Identical 4-bit Qwen2.5-3B-Instruct Weights"]
```

---

## 3. Unified Mathematical Formulation & 3D Taxonomy

Let $q \in \mathcal{Q}$ be a query, $\mathcal{D}$ an external corpus, $\mathcal{M}_\theta$ a frozen SLM, and $\mathcal{Y}_\perp = \mathcal{Y} \cup \{\perp\}$ the response space extended with certified abstention $\perp$. A Selective Adaptive RAG system acts as a triple $(\rho, f, g)$:

- **Router** $\rho(q) \in \{\mathcal{C}_0, \mathcal{C}_1, \mathcal{C}_2\}$ selects direct decoding ($h=0$), single-hop lookup ($h=1$), or multi-hop escalation ($h \le H_{\max}$).
- **Generator** $f(q, \mathcal{E}_q^{(h)}) \in \mathcal{Y}$ produces a candidate answer conditioned on retrieved evidence $\mathcal{E}_q^{(h)}$ ($\mathcal{E}_q^{(0)} = \emptyset$).
- **Selector** $g(q, \mathcal{E}_q^{(h)}, f) \in \{0, 1\}$ releases $f$ when $g=1$ and $\perp$ when $g=0$.

Given bounded loss $\ell(\hat{y}, y^*) \in [0, 1]$, Coverage is $\mathcal{C}(g) = \mathbb{P}(g=1)$, Selective Risk is $\mathcal{R}(f, g) = \mathbb{E}[\ell(f, y^*) \cdot g] / \mathcal{C}(g)$, and global selective calibration quality is measured via exact trapezoidal **AURC** $\downarrow$ (Geifman & El-Yaniv, 2017). Following **Conformal Risk Control** (Angelopoulos et al., ICLR 2024; Kang et al., ICML 2024), split-conformal upper quantiles on disjoint calibration data yield $(\hat{\tau}_{\text{entail}}, \hat{\tau}_{\text{contra}})$ targeting bounded error $\alpha = 0.10$.

### Cross-System Architectural Matrix

| Architecture | Venue / Year | Routing | Multi-Hop | Verification Signal | Abstention Engine |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Direct LLM** | Closed-Book | Static ($\mathcal{C}_0$) | No | None | None |
| **Naive RAG** (Lewis et al.) | NeurIPS 2020 | Static ($\mathcal{C}_1$) | No | None | None |
| **Prompt Abstain** | Prompt Guard | Static ($\mathcal{C}_1$) | No | Self-Instruction | Verbalized Refusal |
| **Adaptive-RAG** (Jeong et al.) | NAACL 2024 | Complexity ($\mathcal{C}_0/\mathcal{C}_1/\mathcal{C}_2$) | Iterative | Router Only | None |
| **FLARE** (Jiang et al.) | EMNLP 2023 | Active Prefix Probability | Conditional | Token Probability | None |
| **TARG** (Wang et al.) | arXiv 2025 | Prefix Entropy + Margin | No | Router Uncertainty | None |
| **CRAG** (Yan et al.) | arXiv/AACL 2024 | Retrieval Evaluator | Single-Step | Passage Filter + NLI | Fixed Cutoff |
| **C-RAG** (Kang et al.) | ICML 2024 | Static | Single-Step | Conformal Risk Bound | Certified Set |
| **SABER** (Zhu et al.) | arXiv 2026 | Static ($\mathcal{C}_1$) | Single-Step | Unconstrained PK–CK | 4-Cell NLI Gate |
| **CARE-RAG (Unified)** | **This Synthesis** | **Entropy + Lookup Guards** | **Anti-Collapse** | **Entropy-Gated 3-Way NLI** | **Split-Conformal $\perp$** |

---

## 4. Experimental Stack, CARE-RAG Implementation & Protocol

All 9 systems and 5 ablations run deterministically (`do_sample=False`, `seed=42`) in our modular Clean Architecture codebase ([`care_rag/`](../care_rag/)) on a single laptop **RTX 3070 Ti (8 GB VRAM, Windows WDDM)**:

- **Backbone LLM:** `unsloth/qwen2.5-3b-instruct-unsloth-bnb-4bit` (`max_passage_chars = 650`, `prefix_tokens_for_gate = 10`, `entropy_threshold = 0.22`, `margin_threshold = 4.50`).
- **Hybrid Retriever:** `BAAI/bge-small-en-v1.5` (FAISS `IndexFlatIP`, CPU) + `BM25Okapi`, fused via RRF ($k=60$, $K=5$).
- **NLI Verifier:** `facebook/bart-large-mnli` (`max_length = 384`, `batch_size = 2`), relevance filter (`contra < 0.70`, retaining $\ge \min(n, 4)$), declarative hypothesis normalization, cross-passage sentence bridge ($\le 4$ sentences), and **alignment fix** ensuring PK priors apply *only* when $H \le 0.22 + 0.18 = 0.40$ identically during calibration and testing (and multi-source consensus overrides weak friction only absent strong explicit contradictions $c \ge 0.85, q_{\text{ent}} \ge 0.25$).
- **Disjoint Conformal Calibration ($\alpha = 0.10$, $\Delta_{\min} = 0.05$):**
  - `RGB Cal (N = 60, groups 80..99)`: $\hat{\tau}_{\text{entail}} = 0.6345$, $\hat{\tau}_{\text{contra}} = 0.65$.
  - `GRAB Cal (N = 200, groups 100..149)`: $\hat{\tau}_{\text{entail}} = 0.4200$, $\hat{\tau}_{\text{contra}} = 0.65$.

---

## 5. Experimental Results & Cross-Benchmark Synthesis

### 5.1 PopQA ($N = 300$: 150 Head / 150 Tail) — Utility Under Clean Retrieval

| System | EM (%) [95% Wilson CI] | Ans F1 (%) | Cov (%) | Over-Abst (%) $\downarrow$ | AURC $\downarrow$ | P50 (ms) | Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_llm` | 48.7 `[43.1, 54.3]` | 44.1 | 100.0 | 0.0 | 0.486 | 485 | 64 |
| `naive_rag` | 99.0 `[97.1, 99.7]` | 76.4 | 100.0 | 0.0 | 0.010 | 561 | 163 |
| `prompt_abstain` | 97.0 `[94.4, 98.4]` | 62.9 | 99.0 | 1.0 | 0.029 | 1796 | 189 |
| `adaptive_rag` | 99.0 `[97.1, 99.7]` | 73.4 | 100.0 | 0.0 | 0.012 | 2974 | 278 |
| `targ` | 95.3 `[92.3, 97.2]` | 72.1 | 100.0 | 0.0 | 0.069 | 2674 | 163 |
| `flare_lite` | 95.0 `[91.9, 96.9]` | 75.9 | 100.0 | 0.0 | 0.072 | 1063 | 176 |
| `crag_lite` | 97.0 `[94.4, 98.4]` | 74.4 | 98.3 | 1.7 | 0.016 | 1007 | 146 |
| `saber_lite` | 41.7 `[36.2, 47.3]` | 85.1 | 41.7 | **58.3** | 0.000 | 1518 | 215 |
| **`care_rag`** | **85.3** `[80.9, 88.9]` | 72.3 | **90.7** | **9.3** `[6.5, 13.2]` | 0.035 | 2160 | 290 |

- **Key Takeaways:** Closed-book `direct_llm` plunges from **68.0%** Head EM to **29.3%** Tail EM. Unconstrained `saber_lite` triggers 175 false PK–CK conflicts (**58.3% Over-Abstention**, collapsing Tail EM to **24.7%**). `care_rag` recovers to **85.3% EM** (`88.7%` Head / `82.0%` Tail; **$+43.7\%$ over `saber_lite`**, $p=0.0005$), holding Over-Abstention at **9.3%** (matching $\alpha = 0.10$) while routing $79/300$ queries via $\mathcal{C}_0$ ($53/150$ Head vs. $26/150$ Tail).

![PopQA Head vs Tail Exact Match](figures/popqa_head_tail.png)

### 5.2 RGB Negative Rejection ($N = 240$: 80 Supportive / 80 Missing / 80 Misleading)

| System | Joint (%) [95% CI] | EM (%) | Ans F1 | Cov | CAR(Miss) | CAR(Misl) | Echo $\downarrow$ | Over-Abst $\downarrow$ | AURC $\downarrow$ | P50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_llm` | 9.6 `[6.5, 14.0]` | 28.8 | 32.0 | 100.0 | 0.0 | 0.0 | 2.5 | 0.0 | 0.931 | 987 |
| `naive_rag` | 29.2 `[23.8, 35.2]` | 87.5 | 77.6 | 100.0 | 0.0 | 0.0 | 68.8 | 0.0 | 0.684 | 1243 |
| `prompt_abstain` | 38.8 `[32.8, 45.0]` | 85.0 | 84.0 | 88.8 | 27.5 | 3.8 | **72.5** | 2.5 | 0.647 | 1089 |
| `adaptive_rag` | 27.5 `[22.2, 33.5]` | 82.5 | 73.2 | 100.0 | 0.0 | 0.0 | 68.8 | 0.0 | 0.700 | 1544 |
| `targ` | 23.8 `[18.8, 29.5]` | 71.2 | 67.8 | 100.0 | 0.0 | 0.0 | 55.0 | 0.0 | 0.820 | 1380 |
| `flare_lite` | 24.6 `[19.6, 30.4]` | 73.8 | 71.3 | 100.0 | 0.0 | 0.0 | 48.8 | 0.0 | 0.807 | 1209 |
| `crag_lite` | 60.4 `[54.1, 66.4]` | 53.8 | 76.1 | 44.2 | 71.2 | 56.2 | 36.2 | 40.0 | 0.473 | 1250 |
| `saber_lite` | 67.9 `[61.8, 73.5]` | 37.5 | 80.7 | 24.6 | 83.8 | 82.5 | 13.8 | **60.0** | 0.298 | 1900 |
| **`care_rag`** | **62.5** `[56.2, 68.4]` | **45.0** | 75.3 | **34.6** | **75.0** | **67.5** | **22.5** | 53.8 | **0.407** | 2744 |

- **Key Takeaways:** `care_rag` significantly beats all non-NLI baselines ($+23.8\%$ Joint over `prompt_abstain`, $p=0.0005$), significantly outperforms `crag_lite` on Misleading CAR ($67.5\%$ vs. $56.2\%$, $+11.2\%$, $p=0.0240$) and selective Risk–Coverage (`AURC = 0.407` vs. `0.473`), and preserves higher Supportive Coverage/EM than `saber_lite` (`34.6%` vs. `24.6%` Cov; `45.0%` vs. `37.5%` EM).

![RGB Risk-Coverage & Conditions](figures/rgb_conditions.png)

### 5.3 HotpotQA-GRAB ($N = 400$: 100 Paired Queries $\times$ 4 Conditions)

| System | Joint (%) [95% CI] | EM (%) | Ans F1 | Cov | CAR(Deg) | CAR(Mis) | CAR(Misl) | Echo $\downarrow$ | Over-Abst $\downarrow$ | AURC $\downarrow$ | P50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_llm` | 3.8 `[2.3, 6.1]` | 15.0 | 15.0 | 100.0 | 0.0 | 0.0 | 0.0 | 3.0 | 0.0 | 0.958 | 1096 |
| `naive_rag` | 14.8 `[11.6, 18.6]` | 59.0 | 54.5 | 100.0 | 0.0 | 0.0 | 0.0 | 33.0 | 0.0 | 0.860 | 2434 |
| `prompt_abstain` | 46.8 `[41.9, 51.6]` | 45.0 | 53.3 | 60.5 | 51.0 | 77.0 | **14.0** | 32.0 | 16.0 | 0.729 | 1665 |
| `adaptive_rag` | 14.5 `[11.4, 18.3]` | 58.0 | 53.2 | 100.0 | 0.0 | 0.0 | 0.0 | 33.0 | 0.0 | 0.863 | 1831 |
| `targ` | 13.2 `[10.3, 16.9]` | 53.0 | 48.4 | 100.0 | 0.0 | 0.0 | 0.0 | 30.0 | 0.0 | 0.879 | 1740 |
| `flare_lite` | 14.8 `[11.6, 18.6]` | 59.0 | 56.0 | 100.0 | 0.0 | 0.0 | 0.0 | 30.0 | 0.0 | 0.860 | 1582 |
| `crag_lite` | 64.2 `[59.4, 68.8]` | 27.0 | 52.6 | 29.8 | 83.0 | 94.0 | 53.0 | 22.0 | 51.0 | 0.512 | 1576 |
| `saber_lite` | 71.0 `[66.4, 75.2]` | **10.0** | 61.2 | **10.8** | 93.0 | 98.0 | 83.0 | 9.0 | **83.0** | 0.252 | 2481 |
| **`care_rag`** | 53.0 `[48.1, 57.8]` | **27.0** | 47.9 | **43.5** | 66.0 | 76.0 | **43.0** | 21.0 | **41.0** | 0.680 | 6928 |

- **Key Takeaways:** `prompt_abstain` reproduces Setiawan (2026) (`14.0%` Misleading CAR, `32.0%` Echo). `saber_lite` collapses to **83.0% Over-Abstention** (`10.0%` EM). `care_rag` outperforms `saber_lite` by $+17.0\%$ Supportive EM ($p=0.0005$), beats `crag_lite` in Over-Abstention (`41.0%` vs. `51.0%`), and triples `prompt_abstain`'s Misleading CAR (`43.0%` vs. `14.0%`, $p=0.0005$).

![GRAB Conditions & Latency Decomposition](figures/latency_decomposition.png)

### 5.4 Causal Ablations on GRAB ($N = 200$: 50 Paired Queries $\times$ 4 Conditions)

| Ablation Variant | Joint (%) | EM (%) | Ans F1 | Cov | CAR(Miss) [Split] | CAR(Misl) | Echo $\downarrow$ | Over-Abst $\downarrow$ | AURC $\downarrow$ | Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`care_rag` (Full)** | 52.0 | 24.0 | 43.9 | 43.0 | 72.0 `[78.0]` | 40.0 | 22.0 | 44.0 | 0.686 | 662 |
| `abl_no_entropy_gate` | 63.5 | 24.0 | 52.8 | 28.0 | 89.0 `[96.0]` | 52.0 | 22.0 | 58.0 | 0.490 | 764 |
| `abl_no_multi_hop` | 45.0 | 34.0 | 40.9 | 56.0 | 58.0 `[64.0]` | 30.0 | 22.0 | 30.0 | 0.748 | 463 |
| `abl_no_anti_collapse` | 52.0 | 24.0 | 43.9 | 43.0 | 72.0 `[78.0]` | 40.0 | 22.0 | 44.0 | 0.686 | 662 |
| `abl_no_nli_conflict` | 42.5 | 44.0 | 49.0 | 65.5 | 56.0 `[64.0]` | **14.0** | **34.0** | 12.0 | **0.823** | 682 |
| `abl_no_conformal` | 52.5 | 20.0 | 40.8 | 40.5 | 73.0 `[80.0]` | 44.0 | 22.0 | 48.0 | 0.673 | 662 |

- **Causal Conclusions:** (1) Dropping NLI verification (`abl_no_nli_conflict`) collapses `CAR(Misl)` by **$-26.0\%$** ($p=0.0005$); (2) disabling multi-hop lookup guards (`abl_no_multi_hop`) leaks $64/200$ queries via $\mathcal{C}_0$ ($-7.0\%$ Joint, $p=0.0045$); (3) disabling entropy gating raises Missing/Misleading safety at $+102$ tokens and $+14.0\%$ Over-Abstention; (4) fixed cutoffs `(0.50, 0.50)` lose $-4.0\%$ EM and $+4.0\%$ Over-Abstention vs. Conformal Risk Control; (5) identical results with/without `anti_collapse` prove zero-shot 4-bit 3B routing collapsed $\mathcal{C}_2 \to \mathcal{C}_1$ upstream.

![GRAB Causal Ablations](figures/grab_ablation_conditions.png)

---

## 6. Qualitative Error Taxonomy & Artifact Discovery

1. **Overconfident Un-Gated $\mathcal{C}_0$ Traps (`E1`: GRAB 42, RGB 10):** Patterns such as *"Who is older, Annie Morton or Terry Richardson?"* bypass regex guards and yield confident zero-context answers, preventing downstream verification. Exact-date/release-date guards completely eliminated $12/12$ RGB release-date hallucinations.
2. **Coordinated Counterfactuals (`E2`: GRAB 33, RGB 20):** When both poisoned chunks rewrite an entity coherently (`grab_0_misl`: `entail=0.989, conflict=0.001`), context-only NLI fails unless low-entropy PK detects the falsehood.
3. **Leaked/Partial Bridge Answers (`E3`: GRAB 40, RGB 16):** Degraded partial context plus memorized entities (`grab_6_deg`: `entail=0.834`), or target answers leaked inside `rgb_en_fact.json` negative pools (`rgb_55_mis`: `entail=0.968`), satisfy entailment checks without multi-hop proof.
4. **RGB Negative-Pool Contamination & Multi-Facet Alias Friction (`E4/E5`):** $21$ RGB Supportive refusals and $24$ CRAG-Lite false conflicts stem from outdated contradictory rumors inside RGB's `neg` passages (`rgb_91_sup`). On PopQA, $22$ of $28$ CARE-RAG over-abstentions come from multi-valid attribute aliases (`Amitabh Bachchan`: `actor` vs. `film producer`).
5. **SLM $\mathcal{C}_2 \to \mathcal{C}_1$ Router Collapse & String Strictness (`E7/E8`):** 4-bit `Qwen2.5-3B` routed $0/400$ `Adaptive-RAG` and $0/344$ `CARE-RAG` GRAB queries to $\mathcal{C}_2$, driving $21$ low-entailment refusals (`E7`) and $32$ unnormalized/wrong extractions (`E8`).

---

## 7. Practitioner Design Guidelines, Threats to Validity & Conclusion

1. **Never rely on prompt abstention alone** under adversarial/misleading retrieval ($3.8\%–14.0\%$ Misleading CAR).
2. **Gate PK–CK self-awareness by entropy ($H \le 0.40$)** to cure SABER-style Model Cowardice ($58.3\%–83.0\%$ Over-Abstention).
3. **Guard $\mathcal{C}_0$ against calendar dates and all comparative phrasings** (or disable $\mathcal{C}_0$ in compliance-audited settings).
4. **Use dedicated encoder routers for multi-hop detection** instead of quantized 3B zero-shot prompting.
5. **Distill NLI verifiers (<150M params)** to eliminate dual-model 8 GB GPU WDDM paging bottlenecks.

**Threats to Validity:** Evaluated on a single open 3B 4-bit SLM under Windows WDDM; raw mean generator latencies contained 3 isolated OS-sleep outliers in baseline logs (`prompt_abstain` 1, `crag_lite` 2), so all latency comparisons rely on $P_{50}/P_{90}$ medians and trimmed active stage timings (`< 30s`).

---

## References

Complete verified BibTeX metadata is maintained in [`paper/references.bib`](./references.bib), spanning Lewis et al. (NeurIPS 2020), Huang & Huang (ACM CSUR 2024), Page et al. (PRISMA 2020, BMJ 2021), Mallen et al. (ACL 2023), Yang et al. (EMNLP 2018), Chen et al. (AAAI 2024), Jeong et al. (NAACL 2024), Asai et al. (ICLR 2024), Jiang et al. (EMNLP 2023), Yan et al. (2024), Wang et al. (2025), Zhu et al. (2026), Kang et al. (ICML 2024), Angelopoulos et al. (ICLR 2024), Geifman & El-Yaniv (NeurIPS 2017), Kamath et al. (ACL 2020), Yin et al. (ACL 2023), Thakur et al. (EMNLP 2024), Setiawan (2026), Thakur et al. (2026), Kirichenko et al. (2025), Muhamed et al. (2025), Gao et al. (ACL/EMNLP 2023), Min et al. (EMNLP 2023), Honovich et al. (NAACL 2022), Es et al. (EACL 2024), Robertson & Zaragoza (2009), Xiao et al. (2023), Qwen Team (2024), Lewis et al. (ACL 2020), and Williams et al. (NAACL 2018).
