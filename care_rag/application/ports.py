"""Abstract Port interfaces decoupling Application orchestration from Infrastructure."""

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Tuple

from care_rag.application.dto import AnswerGenerationDTO, PrefixGenerationDTO, TrilemmaSummaryDTO
from care_rag.domain.models import (
    EvidencePassage,
    PipelineOutcome,
    QuerySample,
    RouteClass,
    VerificationResult,
)


class GeneratorPort(ABC):
    """Port for LLM text generation, prefix uncertainty extraction, and tokenization."""

    @abstractmethod
    def generate_prefix_with_uncertainty(
        self, question: str, max_new_tokens: int
    ) -> PrefixGenerationDTO:
        """Generates a short zero-context prefix and returns token entropy & margin."""

    @abstractmethod
    def classify_complexity(self, question: str) -> Tuple[RouteClass, int, float]:
        """Classifies query complexity into C0/C1/C2, returning (route, tokens, ms)."""

    @abstractmethod
    def generate_answer(
        self,
        question: str,
        passages: Sequence[str],
        allow_prompt_abstention: bool = False,
    ) -> AnswerGenerationDTO:
        """Generates an answer grounded in passages (or parametric if passages empty)."""

    @abstractmethod
    def generate_followup_query(
        self, question: str, partial_passages: Sequence[str]
    ) -> Tuple[str, int, float]:
        """Generates a sub-query for C2 multi-hop escalation."""

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Returns exact token count using the underlying model tokenizer."""

    def generate_with_token_probs(
        self,
        question: str,
        passages: Sequence[str],
        max_new_tokens: int = 32,
    ) -> Tuple[AnswerGenerationDTO, List[Tuple[str, float]]]:
        """Generates text along with per-token softmax probabilities (for FLARE lookahead)."""
        raise NotImplementedError("generate_with_token_probs not implemented by this adapter.")

    def extract_hidden_states(
        self,
        question: str,
        passages: Sequence[str] = (),
    ) -> List[float]:
        """Extracts mid-layer last-token hidden representation (for SABER probes)."""
        raise NotImplementedError("extract_hidden_states not implemented by this adapter.")

    def predict_saber_beliefs(
        self,
        question: str,
        passages: Sequence[str],
    ) -> Optional[Tuple[float, float]]:
        """Predicts (P(pk_correct), P(ck_correct)) via trained SABER 4-cell probes."""
        return None


class RetrieverPort(ABC):
    """Port for hybrid evidence retrieval over either global corpus or sample passages."""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int,
        candidate_pool: Optional[Sequence[str]] = None,
    ) -> Tuple[List[EvidencePassage], float]:
        """Returns top-k fused passages and retrieval latency in milliseconds."""


class NLIVerifierPort(ABC):
    """Port for Cross-Encoder NLI verification and passage filtering."""

    @abstractmethod
    def verify(
        self,
        question: str,
        passages: Sequence[str],
        candidate_answer: str,
        pk_prior_draft: str = "",
    ) -> VerificationResult:
        """Computes 3-way entailment and contradiction probabilities."""

    @abstractmethod
    def score_passage_relevance(
        self, question: str, passages: Sequence[str]
    ) -> Tuple[List[EvidencePassage], float]:
        """Scores and filters passages using lightweight relevance check."""


class DatasetRepositoryPort(ABC):
    """Port for loading standardized benchmark and calibration suites."""

    @abstractmethod
    def load_popqa(self, n_samples: int, seed: int) -> List[QuerySample]:
        """Loads stratified Head vs. Tail PopQA samples."""

    @abstractmethod
    def load_grab_4_condition_suite(self, n_base: int, seed: int) -> List[QuerySample]:
        """Loads paired Supportive/Degraded/Missing/Misleading HotpotQA stress tests."""

    @abstractmethod
    def load_rgb_negative_rejection(self, n_samples: int, seed: int) -> List[QuerySample]:
        """Loads RGB Negative Rejection & Counterfactual test samples."""


class MetricsSinkPort(ABC):
    """Port for persisting experimental outcomes, summaries, and LaTeX/plot artifacts."""

    @abstractmethod
    def save_run_results(
        self,
        suite_name: str,
        summaries: Sequence[TrilemmaSummaryDTO],
        outcomes: Sequence[PipelineOutcome],
    ) -> None:
        """Persists JSON summaries and detailed per-query traces."""
