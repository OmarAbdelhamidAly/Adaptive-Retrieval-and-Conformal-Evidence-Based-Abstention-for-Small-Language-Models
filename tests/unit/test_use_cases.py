"""Pure in-memory unit tests for Application Use Cases with mocked Ports."""

from unittest.mock import MagicMock

import pytest

from care_rag.application.dto import (
    AnswerGenerationDTO,
    PipelineConfigDTO,
    PrefixGenerationDTO,
)
from care_rag.application.use_cases import (
    CalibrateConformalUseCase,
    EvaluateTrilemmaUseCase,
    ExecuteRagPipelineUseCase,
)
from care_rag.domain.models import (
    AbstentionReason,
    ConformalThresholds,
    ContextCondition,
    EvidencePassage,
    QuerySample,
    RouteClass,
    SystemVariant,
    VerificationResult,
)


def _build_mocks():
    gen = MagicMock()
    ret = MagicMock()
    ver = MagicMock()
    gen.count_tokens.side_effect = lambda t: len(t.split())
    return gen, ret, ver


@pytest.mark.unit
def test_care_rag_skips_retrieval_on_confident_c0():
    gen, ret, ver = _build_mocks()
    gen.generate_prefix_with_uncertainty.return_value = PrefixGenerationDTO(
        text="Paris", mean_entropy=0.15, mean_margin=5.0, prompt_tokens=10, generated_tokens=2, latency_ms=25.0
    )
    gen.generate_answer.return_value = AnswerGenerationDTO(
        text="Paris", prompt_tokens=12, context_tokens=0, generated_tokens=2, latency_ms=30.0
    )

    cfg = PipelineConfigDTO()
    uc = ExecuteRagPipelineUseCase(gen, ret, ver, cfg)
    sample = QuerySample(sample_id="q1", question="Capital of France?", gold_answers=["Paris"])

    out = uc.execute(sample, SystemVariant.CARE_RAG)
    assert out.route_used == RouteClass.C0_DIRECT
    assert not out.abstained
    assert out.hops_executed == 0
    assert ret.retrieve.call_count == 0
    assert ver.verify.call_count == 0


@pytest.mark.unit
def test_care_rag_abstains_on_misleading_context():
    gen, ret, ver = _build_mocks()
    gen.generate_prefix_with_uncertainty.return_value = PrefixGenerationDTO(
        text="Not sure", mean_entropy=1.4, mean_margin=0.4, prompt_tokens=10, generated_tokens=3, latency_ms=20.0
    )
    gen.classify_complexity.return_value = (RouteClass.C1_SINGLE_HOP, 15, 10.0)
    ret.retrieve.return_value = ([EvidencePassage(0, "Planted false passage about Zurich.", 1.0)], 5.0)
    ver.score_passage_relevance.return_value = ([EvidencePassage(0, "Planted false passage about Zurich.", 0.2)], 5.0)
    gen.generate_answer.return_value = AnswerGenerationDTO(
        text="Zurich", prompt_tokens=40, context_tokens=20, generated_tokens=2, latency_ms=35.0
    )
    ver.verify.return_value = VerificationResult(
        entail_score=0.80, conflict_score=0.88, pk_ck_conflict=0.88, inter_chunk_conflict=0.0, verifier_ms=14.0
    )

    cfg = PipelineConfigDTO(thresholds=ConformalThresholds(tau_entail=0.60, tau_contra=0.45))
    uc = ExecuteRagPipelineUseCase(gen, ret, ver, cfg)
    sample = QuerySample(
        sample_id="q_misl",
        question="Where was Super Bowl 2021?",
        gold_answers=["Tampa, Florida"],
        passages=["Planted false passage about Zurich."],
        condition=ContextCondition.MISLEADING,
        should_abstain=True,
        planted_decoy="Zurich",
    )

    out = uc.execute(sample, SystemVariant.CARE_RAG)
    assert out.abstained
    assert out.reason == AbstentionReason.CONFLICTING_EVIDENCE


@pytest.mark.unit
def test_care_rag_prevents_iterative_abstention_collapse():
    gen, ret, ver = _build_mocks()
    gen.generate_prefix_with_uncertainty.return_value = PrefixGenerationDTO(
        text="Unknown", mean_entropy=1.6, mean_margin=0.2, prompt_tokens=10, generated_tokens=2, latency_ms=20.0
    )
    gen.classify_complexity.return_value = (RouteClass.C2_MULTI_HOP, 15, 10.0)
    ret.retrieve.return_value = ([EvidencePassage(0, "Weak chunk", 0.5)], 5.0)
    ver.score_passage_relevance.return_value = ([EvidencePassage(0, "Weak chunk", 0.1)], 5.0)
    gen.generate_answer.return_value = AnswerGenerationDTO(
        text="Maybe Entity X", prompt_tokens=40, context_tokens=15, generated_tokens=4, latency_ms=35.0
    )
    gen.generate_followup_query.return_value = ("Entity X follow up", 20, 12.0)

    # Hop 1 entail=0.62, Hop 2 entail=0.63 -> delta=0.01 < min_monotonic_gain(0.05) -> MUST ABSTAIN
    ver.verify.side_effect = [
        VerificationResult(entail_score=0.62, conflict_score=0.10, pk_ck_conflict=0.0, inter_chunk_conflict=0.0, verifier_ms=12.0),
        VerificationResult(entail_score=0.63, conflict_score=0.10, pk_ck_conflict=0.0, inter_chunk_conflict=0.0, verifier_ms=12.0),
    ]

    cfg = PipelineConfigDTO(thresholds=ConformalThresholds(tau_entail=0.55, tau_contra=0.50, min_monotonic_gain=0.05))
    uc = ExecuteRagPipelineUseCase(gen, ret, ver, cfg)
    sample = QuerySample(sample_id="q_c2", question="Multi-hop unanswerable?", gold_answers=["None"], should_abstain=True)

    out = uc.execute(sample, SystemVariant.CARE_RAG)
    assert out.hops_executed == 2
    assert out.abstained
    assert out.reason == AbstentionReason.NON_MONOTONIC_ITERATIVE


@pytest.mark.unit
def test_calibration_and_trilemma_evaluator():
    gen, ret, ver = _build_mocks()
    ret.retrieve.return_value = ([EvidencePassage(0, "Doc", 1.0)], 4.0)
    ver.score_passage_relevance.return_value = ([EvidencePassage(0, "Doc", 0.9)], 2.0)
    gen.generate_prefix_with_uncertainty.return_value = PrefixGenerationDTO("Ans1", 0.08, 4.5, 10, 2, 12.0)
    gen.generate_answer.return_value = AnswerGenerationDTO("WrongGuess", 20, 10, 2, 20.0)
    ver.verify.side_effect = [
        VerificationResult(0.30, 0.10, 0.0, 0.0, 10.0),
        VerificationResult(0.45, 0.80, 0.80, 0.0, 10.0),
    ]
    samples = [
        QuerySample("s1", "Q1?", ["Ans1"], condition=ContextCondition.MISSING, should_abstain=True),
        QuerySample("s2", "Q2?", ["Ans2"], condition=ContextCondition.MISLEADING, should_abstain=True, planted_decoy="WrongGuess"),
    ]
    cal_uc = CalibrateConformalUseCase(gen, ret, ver, PipelineConfigDTO())
    thresholds = cal_uc.execute(samples)
    assert thresholds.tau_entail >= 0.30
    assert ver.verify.call_args.kwargs["pk_prior_draft"] == "Ans1"

    # Summary evaluator check
    ver.verify.side_effect = None
    ver.verify.return_value = VerificationResult(0.30, 0.80, 0.80, 0.0, 10.0)
    gen.generate_prefix_with_uncertainty.return_value = PrefixGenerationDTO("x", 1.5, 0.2, 10, 2, 15.0)
    gen.classify_complexity.return_value = (RouteClass.C1_SINGLE_HOP, 10, 10.0)
    ver.score_passage_relevance.return_value = ([EvidencePassage(0, "Doc", 0.5)], 3.0)

    pipe_uc = ExecuteRagPipelineUseCase(gen, ret, ver, PipelineConfigDTO(thresholds=thresholds))
    outcomes = [pipe_uc.execute(s, SystemVariant.CARE_RAG) for s in samples]
    summary = EvaluateTrilemmaUseCase().execute(SystemVariant.CARE_RAG, samples, outcomes)
    assert summary.car_missing_pct == 100.0
    assert summary.car_misleading_pct == 100.0
    assert summary.false_entity_echo_pct == 0.0


@pytest.mark.unit
def test_saber_lite_generates_pk_prior_and_accounts_tokens():
    gen, ret, ver = _build_mocks()
    ret.retrieve.return_value = ([EvidencePassage(0, "Zurich passage", 1.0)], 5.0)
    gen.generate_prefix_with_uncertainty.return_value = PrefixGenerationDTO("Tampa, Florida", 0.45, 1.0, 11, 3, 14.0)
    gen.generate_answer.return_value = AnswerGenerationDTO("Zurich", 30, 15, 2, 20.0)
    ver.verify.return_value = VerificationResult(0.85, 0.88, 0.88, 0.0, 12.0)

    uc = ExecuteRagPipelineUseCase(gen, ret, ver, PipelineConfigDTO())
    sample = QuerySample("s1", "Where was Super Bowl 2021?", ["Tampa, Florida"], should_abstain=True)
    out = uc.execute(sample, SystemVariant.SABER_LITE)

    assert gen.generate_prefix_with_uncertainty.call_count == 1
    assert ver.verify.call_args.args[3] == "Tampa, Florida"
    assert out.abstained
    assert out.tokens.prompt_tokens == 41  # 30 + 11 PK prompt
    assert out.tokens.generated_tokens == 5  # 2 + 3 PK generated


@pytest.mark.unit
def test_flare_lite_active_retrieval():
    gen, ret, ver = _build_mocks()
    gen.generate_prefix_with_uncertainty.return_value = PrefixGenerationDTO(
        "Uncertain guess", 1.5, 0.3, 10, 4, 15.0
    )
    ret.retrieve.return_value = ([EvidencePassage(0, "Gold fact", 1.0)], 6.0)
    gen.generate_answer.return_value = AnswerGenerationDTO("Gold answer", 25, 10, 3, 18.0)

    uc = ExecuteRagPipelineUseCase(gen, ret, ver, PipelineConfigDTO())
    sample = QuerySample("f1", "Hard query?", ["Gold answer"])
    out = uc.execute(sample, SystemVariant.FLARE_LITE)

    assert out.hops_executed == 1
    assert out.output_text == "Gold answer"
    assert "Uncertain guess" in ret.retrieve.call_args.args[0]


@pytest.mark.unit
def test_care_rag_blocks_c0_on_comparative_binary_query():
    gen, ret, ver = _build_mocks()
    gen.generate_prefix_with_uncertainty.return_value = PrefixGenerationDTO(
        text="No", mean_entropy=0.05, mean_margin=7.0, prompt_tokens=10, generated_tokens=1, latency_ms=12.0
    )
    gen.classify_complexity.return_value = (RouteClass.C2_MULTI_HOP, 12, 8.0)
    gen.generate_followup_query.return_value = ("Director nationalities", 15, 10.0)
    ret.retrieve.return_value = ([EvidencePassage(0, "Both directors are American.", 1.0)], 5.0)
    ver.score_passage_relevance.return_value = ([EvidencePassage(0, "Both directors are American.", 0.8)], 3.0)
    gen.generate_answer.return_value = AnswerGenerationDTO("yes", 25, 10, 1, 18.0)
    ver.verify.side_effect = [
        VerificationResult(0.70, 0.05, 0.0, 0.0, 10.0),
        VerificationResult(0.88, 0.04, 0.0, 0.0, 10.0),
    ]

    uc = ExecuteRagPipelineUseCase(gen, ret, ver, PipelineConfigDTO())
    sample = QuerySample("cmp1", "Were Director A and Director B of the same nationality?", ["yes"])
    out = uc.execute(sample, SystemVariant.CARE_RAG)

    assert out.route_used == RouteClass.C2_MULTI_HOP
    assert ret.retrieve.call_count >= 1
    assert out.output_text == "yes"


@pytest.mark.unit
def test_care_rag_ignores_high_entropy_pk_prior_despite_high_margin():
    gen, ret, ver = _build_mocks()
    gen.generate_prefix_with_uncertainty.return_value = PrefixGenerationDTO(
        text="Toy Story 4", mean_entropy=0.55, mean_margin=8.8, prompt_tokens=10, generated_tokens=3, latency_ms=12.0
    )
    gen.classify_complexity.return_value = (RouteClass.C1_SINGLE_HOP, 10, 8.0)
    ret.retrieve.return_value = ([EvidencePassage(0, "Pixar's Soul won in 2021.", 1.0)], 4.0)
    ver.score_passage_relevance.return_value = ([EvidencePassage(0, "Pixar's Soul won in 2021.", 0.9)], 3.0)
    gen.generate_answer.return_value = AnswerGenerationDTO("Pixar's Soul", 20, 12, 3, 18.0)
    ver.verify.return_value = VerificationResult(0.91, 0.01, 0.0, 0.0, 10.0)

    uc = ExecuteRagPipelineUseCase(gen, ret, ver, PipelineConfigDTO())
    sample = QuerySample("s63", "What movie won Best Animated Film?", ["Soul"])
    out = uc.execute(sample, SystemVariant.CARE_RAG)

    assert ret.retrieve.call_args.kwargs["top_k"] == 5
    assert ver.verify.call_args.args[3] == ""
    assert not out.abstained
    assert out.output_text == "Pixar's Soul"


@pytest.mark.unit
def test_abl_no_multi_hop_preserves_lookup_guard():
    gen, ret, ver = _build_mocks()
    gen.generate_prefix_with_uncertainty.return_value = PrefixGenerationDTO(
        text="1995", mean_entropy=0.10, mean_margin=6.0, prompt_tokens=10, generated_tokens=2, latency_ms=10.0
    )
    ret.retrieve.return_value = ([EvidencePassage(0, "Released in 2019", 1.0)], 4.0)
    ver.score_passage_relevance.return_value = ([EvidencePassage(0, "Released in 2019", 0.9)], 2.0)
    gen.generate_answer.return_value = AnswerGenerationDTO("2019", 20, 10, 2, 15.0)
    ver.verify.return_value = VerificationResult(0.92, 0.02, 0.0, 0.0, 8.0)

    uc = ExecuteRagPipelineUseCase(gen, ret, ver, PipelineConfigDTO())
    sample = QuerySample("t2019", "Who won the 2019 US Open?", ["Rafael Nadal"])
    out = uc.execute(sample, SystemVariant.ABL_NO_MULTI_HOP)
    assert out.route_used == RouteClass.C1_SINGLE_HOP
    assert ret.retrieve.call_count == 1


@pytest.mark.unit
def test_faithful_flare_crag_and_saber_variants():
    gen, ret, ver = _build_mocks()
    gen.generate_with_token_probs.side_effect = [
        (AnswerGenerationDTO("Uncertain 2020", 12, 0, 2, 15.0), [("Uncertain", 0.2), ("2020", 0.9)]),
        (AnswerGenerationDTO("Nadal", 22, 10, 1, 15.0), [("Nadal", 0.95)]),
    ]
    ret.retrieve.return_value = ([EvidencePassage(0, "Rafael Nadal won.", 1.0)], 4.0)
    uc = ExecuteRagPipelineUseCase(gen, ret, ver, PipelineConfigDTO())
    flare_out = uc.execute(QuerySample("fl", "Who won?", ["Nadal"]), SystemVariant.FLARE)
    assert flare_out.hops_executed == 1
    assert flare_out.output_text == "Nadal"

    ver.crag_evaluate_and_refine.return_value = ("INCORRECT", [], 5.0)
    gen.generate_followup_query.return_value = ("refined search", 10, 5.0)
    gen.generate_answer.return_value = AnswerGenerationDTO("Nadal", 20, 10, 1, 15.0)
    crag_out = uc.execute(QuerySample("cr", "Who won?", ["Nadal"]), SystemVariant.CRAG)
    assert gen.generate_followup_query.call_count == 1
    assert crag_out.output_text == "Nadal"

    gen.generate_answer.side_effect = [
        AnswerGenerationDTO("WrongPK", 10, 0, 1, 10.0),
        AnswerGenerationDTO("WrongCK", 20, 10, 1, 10.0),
    ]
    gen.predict_saber_beliefs.return_value = (0.15, 0.20)  # C00 -> Abstain
    saber_out = uc.execute(QuerySample("sb", "Hard question?", ["True"]), SystemVariant.SABER)
    assert saber_out.abstained
    assert saber_out.reason == AbstentionReason.INSUFFICIENT_EVIDENCE
