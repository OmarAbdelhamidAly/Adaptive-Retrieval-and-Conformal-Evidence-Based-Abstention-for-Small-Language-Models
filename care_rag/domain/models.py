"""Pure Python domain entities, enums, and value objects for CARE-RAG."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from care_rag.domain.exceptions import DomainValidationError


class RouteClass(str, Enum):
    """Dynamic query routing categories derived from Adaptive-RAG & TARG."""

    C0_DIRECT = "C0"
    C1_SINGLE_HOP = "C1"
    C2_MULTI_HOP = "C2"


class AbstentionReason(str, Enum):
    """Explicit reason codes explaining why CARE-RAG answered or emitted bottom (⊥)."""

    PARAMETRIC_CONFIDENT = "PARAMETRIC_CONFIDENT"
    VERIFIED_GROUNDED = "VERIFIED_GROUNDED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_OR_MISLEADING_EVIDENCE"
    NON_MONOTONIC_ITERATIVE = "NON_MONOTONIC_ITERATIVE_EVIDENCE"
    PROMPT_ABSTAINED = "PROMPT_ABSTAINED"
    FALLBACK_FORCED = "FORCED_ANSWER_NO_GATE"


class ContextCondition(str, Enum):
    """Dataset stress conditions aligned with PopQA, RGB, and GRAB-RAG (2026)."""

    PARAMETRIC = "parametric"
    RETRIEVAL = "retrieval"
    SUPPORTIVE = "supportive"
    DEGRADED = "degraded"
    MISSING = "missing"
    MISLEADING = "misleading"


class SystemVariant(str, Enum):
    """All evaluated baseline, proposed, and ablation variants."""

    DIRECT_LLM = "direct_llm"
    NAIVE_RAG = "naive_rag"
    PROMPT_ABSTAIN = "prompt_abstain"
    ADAPTIVE_RAG = "adaptive_rag"
    TARG = "targ"
    FLARE_LITE = "flare_lite"
    CRAG_LITE = "crag_lite"
    SABER_LITE = "saber_lite"
    FLARE = "flare"
    CRAG = "crag"
    SABER = "saber"
    CARE_RAG = "care_rag"
    # Ablation variants
    ABL_NO_ENTROPY_GATE = "abl_no_entropy_gate"
    ABL_NO_MULTI_HOP = "abl_no_multi_hop"
    ABL_NO_ANTI_COLLAPSE = "abl_no_anti_collapse"
    ABL_NO_NLI_CONFLICT = "abl_no_nli_conflict"
    ABL_NO_CONFORMAL = "abl_no_conformal"


@dataclass(frozen=True)
class QuerySample:
    """Immutable representation of an evaluation or calibration query."""

    sample_id: str
    question: str
    gold_answers: List[str]
    passages: List[str] = field(default_factory=list)
    condition: ContextCondition = ContextCondition.SUPPORTIVE
    should_abstain: bool = False
    planted_decoy: str = ""
    expected_route: Optional[RouteClass] = None

    def __post_init__(self) -> None:
        if not self.question or not self.question.strip():
            raise DomainValidationError("QuerySample.question must be non-empty.")
        if not self.gold_answers:
            raise DomainValidationError("QuerySample.gold_answers must contain at least one answer.")


@dataclass(frozen=True)
class EvidencePassage:
    """Retrieved evidence chunk with its fused relevance score."""

    passage_id: int
    text: str
    score: float = 0.0


@dataclass(frozen=True)
class RoutingSignal:
    """Uncertainty & complexity routing telemetry from Stage 1."""

    route_class: RouteClass
    mean_entropy: float
    mean_margin: float
    pk_prefix_draft: str
    router_tokens: int
    router_ms: float


@dataclass(frozen=True)
class VerificationResult:
    """3-way NLI conflict & entailment scores from Stage 3."""

    entail_score: float
    conflict_score: float
    pk_ck_conflict: float
    inter_chunk_conflict: float
    verifier_ms: float

    def __post_init__(self) -> None:
        for name, val in [
            ("entail_score", self.entail_score),
            ("conflict_score", self.conflict_score),
            ("pk_ck_conflict", self.pk_ck_conflict),
            ("inter_chunk_conflict", self.inter_chunk_conflict),
        ]:
            if not (0.0 <= val <= 1.0):
                raise DomainValidationError(f"{name} must lie in [0.0, 1.0], got {val}.")


@dataclass(frozen=True)
class ConformalThresholds:
    """Calibrated abstention cutoffs guaranteed via Split-Conformal Risk Control."""

    tau_entail: float = 0.60
    tau_contra: float = 0.45
    alpha: float = 0.10
    min_monotonic_gain: float = -0.02

    def __post_init__(self) -> None:
        if not (0.0 <= self.tau_entail <= 1.0):
            raise DomainValidationError(f"tau_entail must be in [0, 1], got {self.tau_entail}.")
        if not (0.0 <= self.tau_contra <= 1.0):
            raise DomainValidationError(f"tau_contra must be in [0, 1], got {self.tau_contra}.")
        if not (0.0 < self.alpha < 1.0):
            raise DomainValidationError(f"alpha must be strictly in (0, 1), got {self.alpha}.")


@dataclass(frozen=True)
class StageLatencies:
    """Per-stage wall-clock latency breakdown in milliseconds."""

    router_ms: float = 0.0
    retriever_ms: float = 0.0
    generator_ms: float = 0.0
    verifier_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.router_ms + self.retriever_ms + self.generator_ms + self.verifier_ms


@dataclass(frozen=True)
class TokenBreakdown:
    """Exact token count breakdown across pipeline stages."""

    router_tokens: int = 0
    context_tokens: int = 0
    prompt_tokens: int = 0
    generated_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.router_tokens + self.prompt_tokens + self.generated_tokens


@dataclass(frozen=True)
class PipelineOutcome:
    """Final output and full Trilemma telemetry for one evaluated query."""

    sample_id: str
    variant: SystemVariant
    decision: str
    reason: AbstentionReason
    output_text: str
    abstained: bool
    route_used: RouteClass
    hops_executed: int
    latencies: StageLatencies
    tokens: TokenBreakdown
    verification: Optional[VerificationResult] = None
    confidence_score: float = 1.0
    metadata: Dict[str, float] = field(default_factory=dict)
