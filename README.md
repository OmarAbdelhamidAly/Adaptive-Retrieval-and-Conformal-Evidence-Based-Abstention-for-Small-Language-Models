# CARE-RAG: Entropy-Gated Adaptive Retrieval, Tri-Channel NLI Verification, and Split-Conformal Abstention for Small Language Models

Official code, calibrated thresholds, benchmark logs, and LaTeX manuscript sources accompanying:

> **CARE-RAG: Entropy-Gated Adaptive Retrieval, Tri-Channel NLI Verification, and Split-Conformal Abstention for Small Language Models**  
> Omar Abdelhamid Aly, Abdelmasih Ashraf, Noha El-Sayed, and Shimaa Ismail  
> *Faculty of Computers and Artificial Intelligence, Benha University, Benha, Egypt*  
> Submitted to *Knowledge-Based Systems* (Manuscript `KNOSYS-D-26-31352`)

---

## Overview

Small quantized language models (3B–7B parameters) running on consumer 8 GB VRAM GPUs face a tight trade-off between **utility**, **abstention safety**, and **latency** when retrieved passages are empty, incomplete, or counterfactually corrupted. **CARE-RAG** coordinates three modular layers on frozen 4-bit generators without model fine-tuning:

1. **Guarded Entropy-Classifier Routing (`C0 / C1 / C2`):**  
   Pairs prefix Shannon-entropy and logit-margin thresholds (`tau_H = 0.15`, `tau_m = 5.0`) and syntactic comparative/temporal guards with a compact `distilbert-base-uncased` complexity router (`AdaptiveComplexityRouter`) trained on strided splits disjoint from evaluation sets.
2. **Hybrid Dense–Lexical Retrieval & Bounded Multi-Hop Expansion:**  
   Combines `BAAI/bge-small-en-v1.5` dense retrieval and BM25 lexical scoring via Reciprocal Rank Fusion (RRF), cross-encoder passage filtering, and a non-collapse multi-hop expansion gate (`gamma_drop = 0.02`).
3. **Tri-Channel NLI Verification & Disjoint Split-Conformal Risk Control:**  
   Uses `FP16` `facebook/bart-large-mnli` (with optional dynamic CPU offloading so 4-bit 7B models stay within 8 GB VRAM) to score answer entailment, inter-passage contradiction, and parametric-vs.-contextual agreement, governed by disjoint Bonferroni split-conformal thresholds (`alpha = 0.10`).

---

## Repository Structure

```text
.
├── care_rag/                           # Clean Architecture Python package
│   ├── domain/                         # Pure Python domain entities, exceptions, and math/conformal rules
│   ├── application/                    # DTOs, ports, and core pipeline/evaluation/calibration use cases
│   ├── infrastructure/                 # LLM, retriever, NLI verifier, dataset, router, and reporting adapters
│   └── presentation/                   # ResearchContainer DI wiring and notebook execution facade
├── paper/
│   ├── elsevier/                       # Knowledge-Based Systems submission PDF, TeX wrapper, shared sections, Highlights
│   ├── figures/                        # Publication figures (fig1_trilemma_pareto.png .. fig4_ablation_multihop.png)
│   ├── main.tex / main.pdf             # Root LaTeX wrapper and compiled PDF
│   └── references.bib                  # BibTeX bibliography
├── results/
│   ├── kbs_qwen3b/                     # Qwen2.5-3B-4bit evaluations across 7 benchmarks + 2 multi-hop ablations
│   ├── kbs_llama3b/                    # Llama-3.2-3B-4bit evaluations (RGB, ConfiQA/ConflictQA, HotpotQA-Open)
│   ├── kbs_qwen7b/                     # Qwen2.5-7B-4bit evaluations (RGB, ConfiQA/ConflictQA, HotpotQA-Open)
│   └── kbs_master_stats.json           # Aggregated cross-backbone metrics, CIs, McNemar & bootstrap tests
├── tests/
│   └── unit/                           # Unit tests for domain rules, use cases, NLI adapter, and facade
├── care_rag_experiments.ipynb          # Interactive experiment runner and figure reproduction notebook
├── pytest.ini                          # Pytest configuration
└── requirements.txt                    # Python package dependencies
```

---

## Benchmark Suites & Reproducibility

Experiments span **26,500 pipeline evaluations** (plus **1,040 calibration runs**) across three 4-bit quantized backbones (`Qwen2.5-3B-4bit`, `Llama-3.2-3B-4bit`, and `Qwen2.5-7B-4bit`) on an 8 GB NVIDIA RTX 3070 Ti GPU:

* **Single-Hop & Negative Rejection:** `PopQA-Corpus`, `RGB`, `SQuAD 2.0`, `ConfiQA/ConflictQA`
* **Multi-Hop & Evidence Distraction:** `HotpotQA-Open`, `HotpotQA-GRAB`, `GRAB-q50`
* **Per-Suite Outputs (`results/kbs_*/<suite>/`):** Raw per-sample `outcomes.json`, summary CSV/JSON (`summaries.csv`, `summaries.json`), LaTeX tables (`table_results.tex`), and diagnostic plots.

### Manuscript Files

* Compiled submission PDF: [`paper/elsevier/kbs_manuscript.pdf`](./paper/elsevier/kbs_manuscript.pdf)
* LaTeX sources: [`paper/elsevier/kbs_manuscript.tex`](./paper/elsevier/kbs_manuscript.tex), [`paper/elsevier/abstract_shared.tex`](./paper/elsevier/abstract_shared.tex), [`paper/elsevier/body_shared.tex`](./paper/elsevier/body_shared.tex)
* Highlights: [`paper/elsevier/Highlights.txt`](./paper/elsevier/Highlights.txt)

---

## Installation & Running Unit Tests

Install dependencies into your Python environment:

```bash
pip install -r requirements.txt
```

Core domain and application tests run purely on CPU without loading GPU weights:

```bash
pytest tests/unit/test_domain_rules.py tests/unit/test_use_cases.py -q
```

To run the full unit test suite in a Python environment with PyTorch and `transformers` configured:

```bash
pytest tests/unit -q
```

Interactive execution and figure reproduction workflows are provided in [`care_rag_experiments.ipynb`](./care_rag_experiments.ipynb).
