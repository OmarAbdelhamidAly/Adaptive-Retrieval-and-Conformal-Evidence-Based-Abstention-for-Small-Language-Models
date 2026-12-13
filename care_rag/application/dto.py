"""Data Transfer Objects (DTOs) and variant policy configuration for the Application layer."""

from dataclasses import dataclass, field
from typing import Dict

from care_rag.domain.models import ConformalThresholds, SystemVariant


@dataclass(frozen=True)
class PrefixGenerationDTO:
    """Result of generating a short zero-context prefix draft with logit telemetry."""

    text: str
    mean_entropy: float
    mean_margin: float
    prompt_tokens: int
    generated_tokens: int
    latency_ms: float


@dataclass(frozen=True)
class AnswerGenerationDTO:
    """Result of generating a full candidate answer with exact token & latency tracking."""

    text: str
    prompt_tokens: int
    context_tokens: int
    generated_tokens: int
    latency_ms: float


@dataclass(frozen=True)
class PipelineConfigDTO:
    """Runtime hyperparameters for routing, retrieval, and conformal verification."""

    prefix_tokens_for_gate: int = 8
    entropy_threshold: float = 0.15
    margin_threshold: float = 5.00
    top_k_single: int = 5
    top_k_multi: int = 5
    max_hops: int = 2
    flare_prob_threshold: float = 0.45
    crag_upper_threshold: float = 0.20
    crag_lower_threshold: float = -0.35
    thresholds: ConformalThresholds = field(default_factory=ConformalThresholds)


@dataclass(frozen=True)
class VariantPolicy:
    """Declarative feature flags differentiating baselines, CARE-RAG, and ablations."""

    use_routing: bool = False
    use_entropy_gate: bool = False
    use_lookup_guard: bool = False
    use_active_flare: bool = False
    use_true_flare: bool = False
    always_retrieve: bool = False
    use_multi_hop: bool = False
    filter_passages: bool = False
    use_true_crag: bool = False
    use_nli_gate: bool = False
    use_pk_ck_conflict: bool = False
    use_saber_probe: bool = False
    use_anti_collapse: bool = False
    use_conformal: bool = False
    prompt_abstain: bool = False
    top_k: int = 3


VARIANT_POLICIES: Dict[SystemVariant, VariantPolicy] = {
    SystemVariant.DIRECT_LLM: VariantPolicy(),
    SystemVariant.NAIVE_RAG: VariantPolicy(always_retrieve=True, top_k=5),
    SystemVariant.PROMPT_ABSTAIN: VariantPolicy(always_retrieve=True, top_k=5, prompt_abstain=True),
    SystemVariant.ADAPTIVE_RAG: VariantPolicy(use_routing=True, use_multi_hop=True),
    SystemVariant.TARG: VariantPolicy(use_routing=True, use_entropy_gate=True),
    SystemVariant.FLARE_LITE: VariantPolicy(use_active_flare=True, top_k=5),
    SystemVariant.FLARE: VariantPolicy(use_true_flare=True, top_k=5),
    SystemVariant.CRAG_LITE: VariantPolicy(
        always_retrieve=True, filter_passages=True, use_nli_gate=True, top_k=5
    ),
    SystemVariant.CRAG: VariantPolicy(
        always_retrieve=True, use_true_crag=True, filter_passages=True, top_k=5
    ),
    SystemVariant.SABER_LITE: VariantPolicy(
        always_retrieve=True, use_nli_gate=True, use_pk_ck_conflict=True, top_k=5
    ),
    SystemVariant.SABER: VariantPolicy(
        always_retrieve=True, use_saber_probe=True, top_k=5
    ),
    SystemVariant.CARE_RAG: VariantPolicy(
        use_routing=True,
        use_entropy_gate=True,
        use_lookup_guard=True,
        use_multi_hop=True,
        filter_passages=True,
        use_nli_gate=True,
        use_pk_ck_conflict=True,
        use_anti_collapse=True,
        use_conformal=True,
        top_k=5,
    ),
    SystemVariant.ABL_NO_ENTROPY_GATE: VariantPolicy(
        use_routing=True,
        use_entropy_gate=False,
        use_lookup_guard=False,
        use_multi_hop=True,
        filter_passages=True,
        use_nli_gate=True,
        use_pk_ck_conflict=True,
        use_anti_collapse=True,
        use_conformal=True,
        top_k=5,
    ),
    SystemVariant.ABL_NO_MULTI_HOP: VariantPolicy(
        use_routing=True,
        use_entropy_gate=True,
        use_lookup_guard=True,
        use_multi_hop=False,
        filter_passages=True,
        use_nli_gate=True,
        use_pk_ck_conflict=True,
        use_anti_collapse=False,
        use_conformal=True,
        top_k=5,
    ),
    SystemVariant.ABL_NO_ANTI_COLLAPSE: VariantPolicy(
        use_routing=True,
        use_entropy_gate=True,
        use_lookup_guard=True,
        use_multi_hop=True,
        filter_passages=True,
        use_nli_gate=True,
        use_pk_ck_conflict=True,
        use_anti_collapse=False,
        use_conformal=True,
        top_k=5,
    ),
    SystemVariant.ABL_NO_NLI_CONFLICT: VariantPolicy(
        use_routing=True,
        use_entropy_gate=True,
        use_lookup_guard=True,
        use_multi_hop=True,
        filter_passages=True,
        use_nli_gate=False,
        prompt_abstain=True,
        top_k=5,
    ),
    SystemVariant.ABL_NO_CONFORMAL: VariantPolicy(
        use_routing=True,
        use_entropy_gate=True,
        use_lookup_guard=True,
        use_multi_hop=True,
        filter_passages=True,
        use_nli_gate=True,
        use_pk_ck_conflict=True,
        use_anti_collapse=True,
        use_conformal=False,
        top_k=5,
    ),
}


@dataclass(frozen=True)
class TrilemmaSummaryDTO:
    """Aggregated Trilemma evaluation metrics for a single variant run."""

    variant: str
    num_samples: int
    exact_match_pct: float
    answered_f1_pct: float
    acc_at_coverage_pct: float
    coverage_pct: float
    car_missing_pct: float
    car_misleading_pct: float
    false_entity_echo_pct: float
    over_abstention_pct: float
    aurc: float
    p50_latency_ms: float
    p90_latency_ms: float
    avg_router_ms: float
    avg_retriever_ms: float
    avg_generator_ms: float
    avg_verifier_ms: float
    avg_total_tokens: float
    avg_context_tokens: float
    avg_generated_tokens: float
