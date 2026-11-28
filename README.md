# 🧠 Adaptive RAG with Evidence-Based Abstention: Comprehensive Survey, Taxonomy & Research Repository
> **Master Research Repository & Academic Survey Paper Hub &bull; Faculty of Computers and Artificial Intelligence (FCAI)**  
> **Topic:** The Convergence of Query-Complexity-Aware Retrieval and Calibrated Evidence-Grounded Refusal in Large Language Models  
> **Published Survey & Synthesis Manuscript:** [`paper/SURVEY_PAPER.md`](./paper/SURVEY_PAPER.md) · [`paper/main.tex`](./paper/main.tex) · [`paper/references.bib`](./paper/references.bib)  
> **Level-C Reproducible Benchmarks ($N=1,140$ Evaluation Queries + $260$ Calibration Queries):** [`results/popqa_benchmark/`](./results/popqa_benchmark/summaries.csv) · [`results/rgb_benchmark/`](./results/rgb_benchmark/summaries.csv) · [`results/grab_benchmark/`](./results/grab_benchmark/summaries.csv) · [`results/grab_ablation/`](./results/grab_ablation/summaries.csv)

---

## 📌 Executive Summary (الملخص التنفيذي للمشروع)

In modern enterprise applications, **Retrieval-Augmented Generation (RAG)** has emerged as the de facto standard for mitigating Large Language Model (LLM) hallucinations. However, conventional **Naive RAG** pipelines suffer from two fatal, diametrically opposed vulnerabilities:

1. **Indiscriminate Over-Retrieval (الاسترجاع العشوائي غير المبرر):**  
   Querying external indices for every single prompt—even simple queries already present in parametric memory—incurring unnecessary latency, compute costs, and semantic dilution.
2. **Compulsive Confabulation / Failure to Abstain (الهلوسة الإجبارية وغياب الامتناع):**  
   Generating fluent but completely fabricated answers when retrieved documents are irrelevant, incomplete, or mutually contradictory, rather than safely declaring:  
   $$\perp \quad \text{("Insufficient verified evidence to answer / لا أملك أدلة كافية للإجابة")}$$

This repository hosts the foundational research, mathematical taxonomy, comparative benchmark matrices, and survey paper draft exploring the convergence of:
- **Adaptive RAG:** Dynamic, query-complexity-aware retrieval mechanisms (*Adaptive-RAG*, *Self-RAG*, *CRAG*, *FLARE*).
- **Evidence-Based Abstention:** Calibrated selective prediction where the decision to answer vs. abstain is strictly conditioned on quantified evidence sufficiency, contradiction detection, and conformal risk guarantees.

```
                          ┌──────────────────────────────────────┐
                          │     User Query (q) - سؤال المستخدم    │
                          └──────────────────┬───────────────────┘
                                             │
                                             ▼
                 ┌────────────────────────────────────────────────────────┐
                 │ 1. Dynamic Complexity Router (تصنيف تعقيد السؤال)       │
                 │    - Simple / Parametric  ──► Direct LLM Generation    │
                 │    - Ambiguous / Indeterminate ──► Disambiguate/Clarify│
                 │    - Knowledge-Intensive ──► Adaptive Multi-Hop RAG    │
                 └───────────────────────────┬────────────────────────────┘
                                             │
                                             ▼
                 ┌────────────────────────────────────────────────────────┐
                 │ 2. Evidence Sufficiency Verifier (فحص كفاية الأدلة)    │
                 │    - Semantic Entailment: Score(Evidence ⊨ Answer)    │
                 │    - Cross-Document Contradiction & Noise Detection    │
                 │    - Epistemic Uncertainty Estimation                 │
                 └───────────────────────────┬────────────────────────────┘
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       ▼                                           ▼
         [Evidence Score ≥ τ]                         [Evidence Score < τ]
                       │                                           │
                       ▼                                           ▼
            Factual Grounded Answer                     Calibrated Abstention
          (توليد إجابة موثقة بالدليل)                   (الامتناع المستند للدليل)
          Sentence-level Citations                  Refusal Symbol ⊥ ("No Evidence")
```

---

## 🎯 Core Research Questions (الأسئلة البحثية التي يجيب عنها السيرفاي)

* **RQ1 (When & How to Retrieve?):**  
  How can models accurately classify question complexity prior to or during decoding to determine whether parametric knowledge suffices, a single retrieval step is required, or iterative multi-hop reasoning is mandatory?
* **RQ2 (How to Verify Evidence Sufficiency?):**  
  What architectural mechanisms (Natural Language Inference cross-encoders, atomic claim decomposition, semantic entropy) reliably quantify whether retrieved passages logically entail the candidate answer?
* **RQ3 (How to Optimize Calibrated Abstention?):**  
  How can an LLM balance the **Risk-Coverage Tradeoff**, maximizing factual answers while cleanly abstaining when evidence is absent, contaminated, or conflicting, without falling into destructive *Over-Abstention (Model Cowardice)*?

---

## 📂 Repository File Structure (هيكل ملفات المستودع)

```bash
adaptive-rag-survey/
├── README.md                 # [You Are Here] Master research hub, theoretical foundations, 3D taxonomy & literature catalog
└── README_IMPLEMENTATION.md  # End-to-end implementation plan, Qwen 2.5 (1.5B) pipeline, benchmark scripts & profiling
```

---

## 🔗 Implementation Blueprint Link
> 👉 **Complete Local Implementation Plan:** For the full Python implementation using `Qwen2.5-1.5B-Instruct` on local RTX 3070 Ti, benchmark datasets (PopQA, HotpotQA, RGB), latency & token profilers, and LaTeX generation, see:  
> **[`README_IMPLEMENTATION.md`](./README_IMPLEMENTATION.md)**

---

## 📖 Foundational Reference: The ACM RAG Survey & Its 201 Key Highlights
> **Seminal Reference Document:** [`RAG_Survey_highlighted_notes.pdf`](./RAG_Survey_highlighted_notes.pdf)  
> **Authors:** Yizheng Huang & Jimmy X. Huang (York University, Canada) &bull; *ACM Computing Surveys (CSUR)* / arXiv:2404.10981 (37 Pages)  
> **Annotations:** 201 targeted highlights across 27 pages detailing the entire IR-centric RAG pipeline.

This 37-page landmark survey serves as the **macro-architectural foundation** for our specialized research on *Adaptive RAG & Evidence Abstention*. The 201 annotations in this document highlight several key takeaways:

1. **The 4-Stage IR Paradigm (الأطوار الأربعة لمنظومة RAG):**
   - **Pre-retrieval (ما قبل الاسترجاع):** Semantic indexing with dense embeddings vs. sparse BM25, and query manipulation (Query Expansion like *Query2doc*, Query Reformulation like *RQ-RAG*, and Prompt Rewriting like *Step-Back*).
   - **Retrieval (الاسترجاع):** Moving beyond basic linear search into **5 distinct retrieval strategies**: (1) Basic, (2) Iterative (*ITER-RETGEN*), (3) Recursive (*MEMWALKER*), (4) Conditional (*SURGE*), and (5) **Adaptive Retrieval (*Algorithm 4*)** (*Self-RAG, FLARE, CRAG*).
   - **Post-retrieval (ما بعد الاسترجاع):** Re-ranking using supervised cross-encoders (e.g., DeBERTa-v3) and rigorous filtering (*BlendFilter, RECOMP, FILCO*).
   - **Generation (التوليد):** Fusion-in-Decoder (*FiD*), in-context RALM, and generator parameter alignment.
2. **Empirical Breakthrough (البرهان التجريبي الحاسم - صفحة 25):**
   - Retrieval quality dominates raw model scale: A lightweight **LLaMA2-7B** augmented with high-quality retrieval consistently outperforms a **LLaMA2-70B** (10&times; larger) in closed-book generation.
3. **The Bridge to Evidence Abstention (الرابط المحوري لبحثنا - صفحات 26-27):**
   - The ACM survey explicitly identifies **"Negative Rejection"** as a paramount open flaw: *When retrieval fails to surface relevant facts, models compulsively generate hallucinated answers instead of abstaining.*
   - This directly motivates our specialized survey: formalizing **calibrated selective prediction and evidence verification** to solve Negative Rejection definitively.

---

## 🏛️ PART I: Theoretical Foundations & Mathematical Formulations

### 1. Preliminaries & System Notation
- Let $q \in \mathcal{Q}$ denote a user query drawn from query space $\mathcal{Q}$.
- Let $\mathcal{D} = \{d_1, d_2, \dots, d_M\}$ denote the external document knowledge corpus.
- Let $\mathcal{M}_\theta$ denote the base Large Language Model with fixed parameters $\theta$.
- Let $\mathcal{R}: \mathcal{Q} \times \mathcal{D} \to \mathcal{P}(\mathcal{D})$ denote a retrieval function returning top-$K$ candidate passages $\mathcal{E}_q = \{d_{(1)}, \dots, d_{(K)}\} \subset \mathcal{D}$.
- Let $\mathcal{Y}$ denote the output token space, augmented with an explicit **Abstention Symbol** $\perp$ (signifying *"Insufficient verified evidence to answer"*):
  $$\widetilde{\mathcal{Y}} = \mathcal{Y} \cup \{\perp\}$$

### 2. The Naive RAG Failure Mode
In standard Naive RAG, the generation function $G$ unconditionally outputs an answer sequence conditioned on retrieved passages:
$$y = \arg\max_{y \in \mathcal{Y}} P_{\mathcal{M}_\theta}(y \mid q, \mathcal{R}(q, \mathcal{D}))$$

**The Critical Flaw:** When $\mathcal{E}_q$ contains zero factual evidence ($q \perp\!\!\!\perp \mathcal{E}_q$) or contradictory assertions ($d_a \cap d_b = \emptyset$), Naive RAG forces the model to maximize conditional generation probability over spurious textual noise, inevitably producing fluent hallucinations:
$$\mathbb{P}(\text{Hallucination} \mid \mathcal{E}_q \text{ is Irrelevant}) \to 1.0$$

### 3. Selective Prediction & Calibrated Abstention Formulation
To enforce trustworthy generation, we formalize the system as a **Selective Prediction Function** pair $(f, g)$:
1. **Prediction Model $f(q, \mathcal{E}_q) \in \mathcal{Y}$:** Generates the substantive candidate answer.
2. **Selection Function $g(q, \mathcal{E}_q) \in \{0, 1\}$:** A binary qualification function dictating whether the model outputs the answer ($g=1$) or safely abstains ($g=0 \implies \perp$):
   $$\hat{y}(q) = \begin{cases} 
   f(q, \mathcal{E}_q) & \text{if } g(q, \mathcal{E}_q) = 1 \\ 
   \perp & \text{if } g(q, \mathcal{E}_q) = 0 \quad \text{(Evidence-Based Abstention)} 
   \end{cases}$$

The selection function $g$ is parameterized by an **Evidence Sufficiency Verifier** $\mathcal{V}_\phi$:
$$g(q, \mathcal{E}_q) = \mathbb{I}\left( \mathcal{V}_\phi(q, \mathcal{E}_q, f(q, \mathcal{E}_q)) \ge \tau \right)$$
where $\tau \in [0, 1]$ is a calibrated confidence/entailment threshold.

### 4. The Risk-Coverage Optimization Objective
In real-world deployment, an ideal selective model achieves maximal accuracy while minimizing hallucination risk across answered queries:
- **Coverage ($\mathcal{C}$):** The fraction of queries the model chooses to answer:
  $$\mathcal{C}(g) = \mathbb{E}_{q \sim \mathcal{P}_Q}[g(q, \mathcal{E}_q)]$$
- **Selective Risk ($\mathcal{R}$):** The expected loss (hallucination rate) strictly over answered queries:
  $$\mathcal{R}(f, g) = \frac{\mathbb{E}_{q \sim \mathcal{P}_Q} \left[ \ell(f(q, \mathcal{E}_q), y^*) \cdot g(q, \mathcal{E}_q) \right]}{\mathcal{C}(g)}$$
  where $\ell(\cdot, \cdot) \in [0, 1]$ is an error metric (e.g., $1 - \text{F1}$ or factual inconsistency loss).

**Conformal Risk Control:** For safety-critical domains (medical, legal, financial), the threshold $\hat{\tau}$ is calibrated on a held-out dataset $\mathcal{D}_{val}$ such that with confidence $1 - \alpha$:
$$\mathbb{P}\left(\mathcal{R}(f, g_{\hat{\tau}}) \le \epsilon\right) \ge 1 - \alpha$$

---

## 🗺️ PART II: Multi-Dimensional Taxonomy of Adaptive RAG & Abstention

Existing and emerging architectures are deconstructed along three orthogonal dimensions:

```
                                  ADAPTIVE RAG & ABSTENTION
                                              │
             ┌────────────────────────────────┼───────────────────────────────┐
             ▼                                ▼                               ▼
   [Dimension 1: Routing]        [Dimension 2: Verification]      [Dimension 3: Abstention]
   - Parametric Classifier        - Token Entropy / Margins        - Hard Score Threshold
   - Self-Reflective Tokens       - NLI Entailment Scoring         - Conformal Risk Control
   - Active Decoding Triggers     - Atomic Claim Attribution       - Selective Classifiers
   - Corrective Evaluator Loops   - Cross-Document Conflicts       - Calibrated Verbalization
```

### Dimension 1: Dynamic Retrieval Routing Strategies
1. **Parametric Classifier Router (e.g., Adaptive-RAG, SKR):**  
   Trains a lightweight classifier (e.g., DeBERTa-v3-small) on query complexity patterns. Dispatches queries into $\{C_0: \text{No-Retrieval}, C_1: \text{Single-hop}, C_2: \text{Multi-hop}\}$. Adds minimal latency (+15ms).
2. **Self-Reflective Control Tokens (e.g., Self-RAG):**  
   Trains the generator with special tokens (`[Retrieve]`, `[No-Retrieve]`, `[IsRel]`, `[IsSup]`, `[IsUse]`). The model reflects on its own needs during forward generation.
3. **Active Uncertainty Triggers (e.g., FLARE):**  
   Forward-Looking Active REtrieval monitors confidence probabilities token-by-token. If token probability drops below threshold $\tau_c$, generation pauses and triggers retrieval using the upcoming sentence as query.
4. **Corrective Evaluator Loops (e.g., CRAG):**  
   Evaluates retrieved passages with a retrieval evaluator. If confidence is high, it refines internal docs; if low, it triggers an external web search fallback.

### Dimension 2: Evidence Verification & Grounding Engines
1. **Token Entropy & Softmax Margins:** Evaluates model epistemic uncertainty directly from output logits ($U(y) = -\sum P(y_t) \log P(y_t)$). Zero additional compute, but prone to overconfidence in instruction-tuned models.
2. **NLI Entailment Scoring (e.g., TRUE, ALCE):** A cross-encoder computes the logical entailment probability $\text{Score}_{\text{NLI}}(\mathcal{E}_q \models y) \in [0, 1]$. Highly robust and interpretable.
3. **Atomic Claim Decomposition (e.g., FactScore, RARR):** Deconstructs generated answers into atomic factual claims $\{c_1, \dots, c_m\}$ and verifies whether each claim is individually supported by specific cited spans.
4. **Semantic Self-Consistency:** Samples $N$ responses and computes entropy across semantic clusters. High cluster divergence indicates ungrounded confabulation.

### Dimension 3: Abstention Decision Frameworks
1. **Deterministic Thresholding ($g = \mathbb{I}(S \ge \tau)$):** Emits $\perp$ if verification score falls below a fixed cutoff. Fast, but hard to generalize across domain shifts.
2. **Conformal Prediction Bounds:** Provides mathematically guaranteed upper bounds on hallucination risk ($R \le \epsilon$) with user-specified confidence $1-\alpha$.
3. **Specialized Refusal Finetuning (e.g., RefusalBench):** Fine-tunes the LLM directly on unanswerable and contradictory context pairs to articulate polite, structured abstentions.
4. **Calibrated Verbalized Uncertainty:** Trains models to express calibrated natural language confidence ("I cannot find verified records for this date").

---

## 📊 PART III: Systematic Comparison of Landmark Architectures

| System Name | Publication Venue & Year | Dynamic Routing Method | Multi-Hop Support | Evidence Verification Mechanism | Explicit Abstention Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive RAG** | Baseline Standard | ❌ None (Always Retrieves) | ❌ No | ❌ None | ❌ No (Forced Hallucination) |
| **FLARE** | **EMNLP 2023** | ⚠️ Token Probability | ⚠️ Iterative | ⚠️ Softmax Confidence | ❌ No |
| **Self-RAG** | **ICLR 2024** | ✅ Special Control Tokens | ⚠️ Iterative Segments | ✅ `[IsSup]`, `[IsRel]` Tokens | ⚠️ Partial (Soft critique) |
| **CRAG** | **arXiv Jan 2024** | ✅ Retrieval Evaluator | ❌ Single-step + Web | ✅ Document Confidence Evaluator | ⚠️ Fallback to Web Search |
| **Adaptive-RAG** | **NAACL 2024** | ✅ Classifier Routing | ✅ Explicit Multi-Step | ❌ Relies on Router Only | ❌ No |
| **C-RAG (Conformal)** | **ICML 2024** | ❌ None (Static) | ❌ Single-step | ✅ Conformal Risk Bounds | ✅ **Statistical Risk Control** |
| **TARG (Training-Free)** | **arXiv Nov 2025** | ✅ Prefix Entropy Gate | ⚠️ Escalated RAG | ⚠️ Logit Uncertainty Only | ❌ No (Retrieval Gate Only) |
| **SABER (Self-Aware)** | **arXiv May 2026** | ❌ Runs Multi-Trace Always | ❌ Single-step | ✅ PK vs. CK Reliability Belief | ✅ **4-Cell Abstention Engine** |
| **Our Unified Framework (CARE-RAG)** | **2026 Paper 4** | ✅ **Training-Free Entropy + Complexity Router** | ✅ **Anti-Collapse Multi-Hop Loop** | ✅ **DeBERTa-NLI PK/CK Conflict Matrix** | ✅ **Conformal Graded Abstention ($\perp$)** |

---

## 🔄 PART IV: Architectural Dataflow Pipeline (End-to-End Sequence)

```mermaid
sequenceDiagram
    autonumber
    actor User as مستخدم النظام (User)
    participant Router as 1. Dynamic Complexity Router
    participant LLM as Parametric LLM Memory
    participant Retriever as 2. Multi-Hop Adaptive Retriever
    participant Verifier as 3. Evidence Verifier (NLI & Attribution)
    participant Abstainer as 4. Calibrated Abstention Engine

    User->>Router: Query (q)
    alt Simple Query (Parametric Memorized)
        Router->>LLM: Direct Generation (No Retrieval)
        LLM-->>User: Rapid Direct Answer (Zero Retrieval Latency)
    else Complex Knowledge-Intensive Query
        Router->>Retriever: Trigger Adaptive Retrieval (Single/Multi-hop)
        Retriever->>Retriever: Fetch & Rerank Evidence (E_q)
        Retriever->>Verifier: Send Query (q) + Retrieved Evidence (E_q)
        Verifier->>Verifier: Compute Entailment Score & Conflict Check
        alt Evidence Score < Calibrated Threshold (tau)
            Verifier->>Abstainer: Low/Contradictory Evidence Signal
            Abstainer-->>User: "Refusal: Insufficient verified evidence (Symbol ⊥)"
        else Evidence Score >= Calibrated Threshold (tau)
            Verifier->>LLM: Conditioned Synthesis Prompt (q, E_q)
            LLM-->>User: Grounded Factual Response with In-Text Citations
        end
    end
```

---

## 📚 PART V: Annotated Literature Catalog (40+ Seminal Papers)

### Category 1: Adaptive Retrieval & Query-Complexity Routing
| Paper Title | Authors & Venue | Core Innovation | Key Datasets | Link |
| :--- | :---: | :--- | :--- | :---: |
| **Adaptive-RAG** | Jeong, Baek et al. (*NAACL 2024*) | Trains a T5 classifier to predict query complexity (No-Retrieval, Single-Step, Multi-Step IRCoT). | SQuAD, NQ, TriviaQA, HotpotQA, 2WikiMQA, ASQA | [arXiv:2403.14403](https://arxiv.org/abs/2403.14403) |
| **TARG (Training-Free Adaptive Gating)** | Wang et al. (*arXiv Nov 2025*) | Uses no-context prefix logit entropy & top-1/top-2 margin to skip 70–90% of unnecessary retrievals with zero training. | NQ-Open, TriviaQA, PopQA, MuSiQue, ASQA | [arXiv:2511.09803](https://arxiv.org/abs/2511.09803) |
| **AutoRAG** | Kim, Kim, Han, Eibich (*arXiv Oct 2024*) | Automates grid evaluation of chunking and retrieval parameters; proves default RAG drops Context Precision by 38.4%. | Ko-StrategyQA, NQ, MS-MARCO | [arXiv:2410.20878](https://arxiv.org/abs/2410.20878) |
| **When Not to Retrieve** | Mallen, Asai et al. (*ACL 2023*) | Proves LLMs memorize head entities well, whereas tail entities strictly require external knowledge. Introduces PopQA. | PopQA, EntityQuestions | [arXiv:2212.10511](https://arxiv.org/abs/2212.10511) |
| **Rowen** | Ding, Pang et al. (*arXiv Feb 2024*) | Detects LLM knowledge boundaries via cross-model/cross-language consistency before invoking retrieval. | HotpotQA, TriviaQA, PopQA | [arXiv:2402.10612](https://arxiv.org/abs/2402.10612) |
| **SKR** | Wang et al. (*EMNLP 2023*) | Prompts LLMs to evaluate whether they know the answer before dispatching retrieval requests. | PopQA, TriviaQA | [arXiv:2305.05176](https://arxiv.org/abs/2305.05176) |

### Category 2: Self-Reflective, Active & Corrective Retrieval
| Paper Title | Authors & Venue | Core Innovation | Key Datasets | Link |
| :--- | :---: | :--- | :--- | :---: |
| **Self-RAG** | Asai, Wu, Wang, Sil, Hajishirzi (*ICLR 2024*) | Generates special reflection tokens (`[Retrieve]`, `[IsRel]`, `[IsSup]`, `[IsUse]`) to assess retrieval necessity and factual grounding (>3,000 citations). | PopQA, TriviaQA, NQ, ARC, PubHealth, FEVER, ASQA | [arXiv:2310.11511](https://arxiv.org/abs/2310.11511) |
| **CRAG (Corrective RAG)** | Yan, Gu, Zhu, Ling (*arXiv Jan 2024*) | Lightweight retrieval evaluator triggers decompose-then-recompose filtering or web search fallbacks. | PopQA, Biography, PubHealth, ARC-C | [arXiv:2401.15884](https://arxiv.org/abs/2401.15884) |
| **FLARE** | Jiang, Xu, Gao et al. (*EMNLP 2023*) | Forward-Looking Active REtrieval monitors token probabilities; retrieves using upcoming predicted sentences as query. | 2WikiMultiHop, StrategyQA, ASQA | [arXiv:2305.06983](https://arxiv.org/abs/2305.06983) |
| **ITER-RETGEN** | Shao, Gong et al. (*EMNLP 2023*) | Dual-iterative loop: generated text retrieves more relevant passages, refining evidence iteratively. | HotpotQA, 2WikiMultiHop | [arXiv:2305.15294](https://arxiv.org/abs/2305.15294) |
| **Self-Correction Survey** | Pan et al. (*arXiv 2024*) | Comprehensive survey on post-hoc self-correction, critique mechanisms, and iterative refinement. | GSM8K, HumanEval, HotpotQA | [arXiv:2308.03188](https://arxiv.org/abs/2308.03188) |

### Category 3: Evidence Verification, Attribution & NLI Grounding
| Paper Title | Authors & Venue | Core Innovation | Key Datasets | Link |
| :--- | :---: | :--- | :--- | :---: |
| **RARR** | Gao, Dai et al. (*ACL 2023*) | Retrofit attribution editor: decomposes generated text into claims, retrieves evidence, and edits unsupported claims. | QReCC, StrategyQA | [arXiv:2210.08726](https://arxiv.org/abs/2210.08726) |
| **ALCE** | Gao, Yen, Yu, Chen (*EMNLP 2023*) | Establishes the standard benchmark for attributed generation (Citation Precision, Citation Recall, Correctness). | ASQA, QAMPARI, ELI5 | [arXiv:2305.14627](https://arxiv.org/abs/2305.14627) |
| **RAGAS** | Es, James et al. (*arXiv 2023*) | Automated reference-free evaluation metrics for Faithfulness, Answer Relevance, and Context Precision. | WikiEval, CovidQA | [arXiv:2309.15217](https://arxiv.org/abs/2309.15217) |
| **FactScore** | Min, Krishna et al. (*EMNLP 2023*) | Decomposes long-form text into atomic facts and checks the proportion supported by knowledge sources. | People Biography Corpus | [arXiv:2305.14251](https://arxiv.org/abs/2305.14251) |
| **TRUE** | Honovich et al. (*NAACL 2022*) | Systematically benchmarks automated Natural Language Inference (NLI) models for factual consistency evaluation. | FEVER, Frank, CoGenSum | [arXiv:2204.04991](https://arxiv.org/abs/2204.04991) |

### Category 4: Selective Prediction, Calibration & Evidence-Based Abstention
| Paper Title | Authors & Venue | Core Innovation | Key Datasets | Link |
| :--- | :---: | :--- | :--- | :---: |
| **SABER (Self-Aware RAG)** | Zhu, Wang et al. (*arXiv May 2026*) | Training-free PK vs. CK reliability belief estimator driving a 4-cell decision matrix (*Trust PK, Trust CK, Trust Either, Abstain*). | 5 Conflict-QA Benchmarks (~69K instances) | [arXiv:2605.18792](https://arxiv.org/abs/2605.18792) |
| **NoMIRACL (Knowing When You Don't Know)** | Thakur, Bonifacio, Kamalloo, Lin (*EMNLP 2024*) | Multilingual relevance & abstention benchmark across 18 languages measuring Hallucination Rate vs. Error Rate on non-relevant passages. | NoMIRACL (18 Languages) | [arXiv:2312.11361](https://arxiv.org/abs/2312.11361) |
| **C-RAG (Certified Generation Risks)** | Kang, Gürel, Song, Li (*ICML 2024*) | Applies conformal risk analysis to certify finite-sample generation risk bounds for RAG under distribution shift. | AESLC, CommonGen, DART, E2E | [arXiv:2402.03181](https://arxiv.org/abs/2402.03181) |
| **CONFLARE & Agentic Conformal** | Rouzrokh et al. (*2024*); Rehman & Yeh (*2026*) | Extends conformal prediction to retrieval chunk cutoffs (`2404.04287`) and multi-step agentic conformal factuality (`2610.34872`). | Multi-step RAG & Medical QA | [arXiv:2404.04287](https://arxiv.org/abs/2404.04287) / [arXiv:2610.34872](https://arxiv.org/abs/2610.34872) |
| **Do LMs Know What They Don't Know?** | Yin, Sun, Qiu, Huang (*ACL 2023*) | Analyzes epistemic self-awareness and refusal boundaries when facing unanswerable or uncertain prompts. | SelfAware, SQuAD 2.0 | [arXiv:2305.18153](https://arxiv.org/abs/2305.18153) |
| **Selective QA under Domain Shift** | Kamath et al. (*ACL 2020*) | Foundational selective prediction QA: maximizes accuracy on answered questions while optimizing coverage. | SQuAD, NewsQA, BioASQ | [arXiv:2006.09462](https://arxiv.org/abs/2006.09462) |

### Category 5: Benchmarks, Datasets & Evaluation Frameworks (2024–2026)
| Benchmark / Dataset | Focus & Modality | Role in This Survey | Link |
| :--- | :--- | :--- | :---: |
| **GRAB-RAG (IJCNLP-AACL 2026)** | Setiawan (*2026*): Paired 4-condition stress test (*Supportive, Degraded, Missing, Misleading*) on small frozen models (3.8B–8B). | Proves prompt-based abstention fails 41.6% under *misleading* contexts (63% verbatim false entity echo). | [arXiv:2608.22228](https://arxiv.org/abs/2608.22228) |
| **DeclineCraft (Oct 2026)** | Thakur, Saparov, Ribeiro (*2026*): Dynamic benchmark measuring joint retrieval & parametric abstention (*CAR*). | Discovered that iterative multi-hop RAG causes Correct Abstention Rate to collapse by ~46.4%! | [arXiv:2610.28340](https://arxiv.org/abs/2610.28340) |
| **RGB Benchmark (AAAI 2024)** | Chen et al. (*AAAI 2024*): Isolates *Noise Robustness, Negative Rejection, Info Integration, Counterfactual Robustness*. | Standard testbed for evaluating Negative Rejection and counterfactual resilience in English & Chinese. | [GitHub: RGB](https://github.com/chen700564/RGB) |
| **AbstentionBench (June 2025)** | Kirichenko et al. (*Meta FAIR 2025*): 20 datasets testing false premises, outdated facts, and unanswerability. | Reveals that reasoning fine-tuning degrades abstention by ~24% on average. | [arXiv:2506.09038](https://arxiv.org/abs/2506.09038) |
| **RefusalBench (Oct 2025)** | Generative evaluation of selective refusal in grounded RAG models (`RefusalBench-NQ`, `GaRAGe`). | Directly measures Under-Abstention vs. Over-Abstention on grounded generation. | [arXiv:2510.10390](https://arxiv.org/abs/2510.10390) |
| **LIT-RAGBench (LREC 2026)** | Logic, Integration, Table, Reasoning, and Abstention generator benchmark with fictional entities. | Tests pure context-grounded abstention without parametric leakage. | [arXiv:2603.06198](https://arxiv.org/abs/2603.06198) |
| **HotpotQA & PopQA** | Multi-hop reasoning (`HotpotQA`) & Long-tail Wikipedia popularity entities (`PopQA`). | Core datasets for $C_0/C_1/C_2$ adaptive complexity routing evaluation. | [PopQA Repo](https://github.com/Alex-Mallen/PopQA) |

---

## ⚖️ PART VI: Evaluation Metrics for Selective RAG

Standard QA metrics (Exact Match, BLEU, ROUGE) penalize safe abstentions as errors. Principled evaluation requires:

1. **Accuracy @ Coverage ($\text{Acc}@c$):**
   Accuracy computed strictly over the fraction of answered queries ($g=1$):
   $$\text{Acc}@c = \frac{\sum_{i=1}^N \mathbb{I}(\hat{y}_i = y_i^* \land \hat{y}_i \neq \perp)}{\sum_{i=1}^N \mathbb{I}(\hat{y}_i \neq \perp)}$$
2. **Area Under the Risk-Coverage Curve (AURC):**
   Integrates selective risk $\mathcal{R}(f, g)$ across all coverage thresholds from 0 to 1. Lower AURC indicates a superior trade-off.
3. **Abstention Precision & Recall ($P_{\text{abstain}}, R_{\text{abstain}}$):**
   $$P_{\text{abstain}} = \frac{\text{True Refusals}}{\text{True Refusals} + \text{False Refusals}}, \quad R_{\text{abstain}} = \frac{\text{True Refusals}}{\text{Unanswerable Queries}}$$
4. **Citation Precision & Citation Recall (ALCE):**
   - **Citation Precision:** The fraction of generated citations that logically entail their parent sentence.
   - **Citation Recall:** The fraction of factual statements in the output that have at least one supporting citation.

---

## 🔮 PART VII: Open Research Challenges & Future Horizons

1. **The Over-Abstention Pathology (Model Cowardice / الجبن المعرفي):**  
   Aggressive thresholding can cause models to become pathologically unhelpful, refusing to answer even when sufficient evidence is present. Calibrating the Pareto frontier between *Epistemic Caution* and *Task Utility* remains an active research frontier.
2. **Adversarial & Corrupted Evidence Injection (الهجمات التضليلية):**  
   Malicious actors can inject poisoned documents into knowledge bases. When poisoned evidence contradicts clean evidence, verifiers exhibit high variance. Designing abstention engines that differentiate between authentic knowledge gaps and adversarial corpus poisoning is critical for enterprise security.
3. **Multi-Modal Adaptive RAG & Abstention:**  
   Extending verification and abstention beyond text to multi-modal evidence (charts, tables, medical imaging, schematics) requires multi-modal entailment models capable of grounding claims in visual tokens.
4. **Verification Latency vs. Production Constraints:**  
   Cross-encoder NLI and atomic claim decomposition add 200ms–800ms per verification. Developing specialized Small Language Model (SLM) verifiers and speculative verification pipelines is essential for real-time production RAG.

