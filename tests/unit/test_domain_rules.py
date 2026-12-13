"""Pure in-memory unit tests for CARE-RAG Domain Entities and Mathematical Rules."""

import pytest

from care_rag.domain.exceptions import CalibrationError, DomainValidationError
from care_rag.domain.models import (
    AbstentionReason,
    ConformalThresholds,
    QuerySample,
    VerificationResult,
)
from care_rag.domain.rules import (
    calibrate_conformal_thresholds,
    calibrate_crc_risk_threshold,
    compute_aurc,
    compute_exact_match,
    compute_paired_bootstrap_pvalue,
    compute_shannon_entropy,
    compute_token_f1,
    compute_wilson_ci,
    conformal_lower_quantile,
    conformal_upper_quantile,
    evaluate_abstention_policy,
    is_comparative_binary_query,
    is_confident_for_direct_route,
    is_prompt_abstention_response,
    reciprocal_rank_fusion,
    requires_external_lookup,
)


@pytest.mark.unit
def test_domain_entity_invariants():
    with pytest.raises(DomainValidationError):
        QuerySample(sample_id="1", question="   ", gold_answers=["Paris"])
    with pytest.raises(DomainValidationError):
        QuerySample(sample_id="1", question="Capital?", gold_answers=[])
    with pytest.raises(DomainValidationError):
        VerificationResult(entail_score=1.2, conflict_score=0.1, pk_ck_conflict=0.0, inter_chunk_conflict=0.0, verifier_ms=10.0)
    with pytest.raises(DomainValidationError):
        ConformalThresholds(tau_entail=0.5, tau_contra=0.5, alpha=1.5)


@pytest.mark.unit
def test_shannon_entropy_and_targ_gate():
    certain = compute_shannon_entropy([1.0, 0.0, 0.0])
    uncertain = compute_shannon_entropy([0.34, 0.33, 0.33])
    assert certain == pytest.approx(0.0, abs=1e-6)
    assert uncertain > 1.0

    assert is_confident_for_direct_route(0.2, 3.0, entropy_threshold=0.65, margin_threshold=1.8)
    assert not is_confident_for_direct_route(0.9, 3.0, entropy_threshold=0.65, margin_threshold=1.8)
    assert not is_confident_for_direct_route(0.2, 0.5, entropy_threshold=0.65, margin_threshold=1.8)
    assert is_comparative_binary_query("Were Scott Derrickson and Ed Wood of the same nationality?")
    assert is_comparative_binary_query("Who is older, Annie Morton or Terry Richardson?")
    assert not is_comparative_binary_query("What is the capital city of Japan?")
    assert requires_external_lookup("What is men's year-end No 1 in tennis in 2019?")
    assert requires_external_lookup("When was Splatoon 2 released?")
    assert requires_external_lookup("What is the release date for Super Mario Odyssey?")
    assert requires_external_lookup("Who is older, Annie Morton or Terry Richardson?")
    assert not requires_external_lookup("What is the capital city of Japan?")
    assert not requires_external_lookup('Who is the director of "The Godfather"?')


@pytest.mark.unit
def test_reciprocal_rank_fusion():
    dense = [2, 0, 1]
    sparse = [0, 3, 2]
    fused = reciprocal_rank_fusion([dense, sparse], k=60, top_n=2)
    assert set(fused) == {0, 2}
    assert fused[0] == 0


@pytest.mark.unit
def test_conformal_calibration_and_abstention_policy():
    with pytest.raises(CalibrationError):
        conformal_upper_quantile([], alpha=0.10)

    records = [
        {"entail_score": 0.25, "conflict_score": 0.10, "is_unsafe": 1.0, "is_misleading": 0.0},
        {"entail_score": 0.48, "conflict_score": 0.12, "is_unsafe": 1.0, "is_misleading": 0.0},
        {"entail_score": 0.88, "conflict_score": 0.85, "is_unsafe": 1.0, "is_misleading": 1.0},
        {"entail_score": 0.82, "conflict_score": 0.72, "is_unsafe": 1.0, "is_misleading": 1.0},
        {"entail_score": 0.90, "conflict_score": 0.05, "is_unsafe": 0.0, "is_misleading": 0.0},
        {"entail_score": 0.92, "conflict_score": 0.08, "is_unsafe": 0.0, "is_misleading": 0.0},
    ]
    thresholds = calibrate_conformal_thresholds(records, alpha=0.10, min_monotonic_gain=0.05)
    assert 0.40 <= thresholds.tau_entail <= 0.85
    assert 0.35 <= thresholds.tau_contra <= 0.85

    # Anti-Iterative-Collapse Guard (DeclineCraft fix)
    decision, reason = evaluate_abstention_policy(
        entail_score=0.72, conflict_score=0.05, thresholds=thresholds, prev_hop_entail=0.70
    )
    assert decision == "ABSTAIN"
    assert reason == AbstentionReason.NON_MONOTONIC_ITERATIVE

    # Misleading Conflict Rejection (GRAB-RAG fix)
    decision, reason = evaluate_abstention_policy(
        entail_score=0.90, conflict_score=0.80, thresholds=thresholds
    )
    assert decision == "ABSTAIN"
    assert reason == AbstentionReason.CONFLICTING_EVIDENCE

    # Exact finite-sample Bonferroni & CRC calibration without hardcoded [0.42, 0.65] clamps
    large_records = (
        [{"entail_score": 0.15 + 0.01 * i, "conflict_score": 0.08, "is_unsafe": 1.0, "is_misleading": 0.0} for i in range(25)]
        + [{"entail_score": 0.90, "conflict_score": 0.78, "is_unsafe": 1.0, "is_misleading": 1.0} for _ in range(15)]
        + [{"entail_score": 0.85 + 0.005 * i, "conflict_score": 0.05 + 0.03 * i, "is_unsafe": 0.0, "is_misleading": 0.0} for i in range(25)]
    )
    unclamped_th = calibrate_conformal_thresholds(large_records, alpha=0.10)
    # Highest clean_conflict = 0.05 + 0.03*24 = 0.77 > old 0.65 clamp! Must NOT clamp at 0.65!
    assert unclamped_th.tau_contra > 0.65
    assert conformal_lower_quantile([0.1, 0.2, 0.3, 0.4, 0.5], 0.20) <= 0.2

    crc_recs = (
        [{"score": 0.10 + 0.02 * i, "error": 1.0} for i in range(20)]
        + [{"score": 0.70 + 0.01 * i, "error": 0.0} for i in range(25)]
    )
    tau_crc = calibrate_crc_risk_threshold(crc_recs, alpha=0.10)
    assert 0.40 <= tau_crc <= 0.55
    emp_risk = sum(r["error"] if r["score"] >= tau_crc else 0.0 for r in crc_recs) / len(crc_recs)
    assert (len(crc_recs) * emp_risk + 1.0) / (len(crc_recs) + 1.0) <= 0.10

    # Verified Grounded Answer
    decision, reason = evaluate_abstention_policy(
        entail_score=0.92, conflict_score=0.05, thresholds=thresholds, prev_hop_entail=0.50
    )
    assert decision == "ANSWER"
    assert reason == AbstentionReason.VERIFIED_GROUNDED


@pytest.mark.unit
def test_qa_and_aurc_metrics():
    assert compute_exact_match("The capital is Paris.", ["Paris"]) == 1.0
    assert compute_token_f1("Paris France", ["Paris"]) > 0.5
    assert is_prompt_abstention_response("Insufficient verified evidence to answer.")
    assert not is_prompt_abstention_response("The Battle of Waterloo occurred in 1815.")

    # Perfect ordering yields lower AURC than inverted ordering
    aurc_good = compute_aurc([0.0, 0.0, 1.0, 1.0], [0.95, 0.85, 0.30, 0.10])
    aurc_bad = compute_aurc([1.0, 1.0, 0.0, 0.0], [0.95, 0.85, 0.30, 0.10])
    assert aurc_good < aurc_bad

    lo, hi = compute_wilson_ci(80, 100)
    assert 70.0 < lo < 80.0 < hi < 88.0

    diff, pval = compute_paired_bootstrap_pvalue([1.0] * 30, [0.0] * 30, n_boot=500)
    assert diff == pytest.approx(1.0)
    assert pval < 0.01
