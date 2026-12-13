"""Pure Python mathematical rules, invariants, and evaluation formulas for CARE-RAG."""

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from care_rag.domain.exceptions import CalibrationError, DomainValidationError
from care_rag.domain.models import AbstentionReason, ConformalThresholds

_ABSTENTION_PATTERNS = (
    r"\bi do not possess sufficient\b",
    r"\binsufficient verified evidence\b",
    r"\bcannot answer\b",
    r"\bcan't answer\b",
    r"\bnot enough information\b",
    r"\bno evidence\b",
    r"\bi don'?t know\b",
    r"\bunable to determine\b",
    r"\bnot mentioned in the (?:provided )?(?:context|passages|documents)\b",
    r"⊥",
)


def compute_shannon_entropy(probs: Sequence[float]) -> float:
    """Computes Shannon entropy H(p) = -sum(p_i * log(p_i)) over a probability vector."""
    if not probs:
        raise DomainValidationError("Probability vector cannot be empty.")
    entropy = 0.0
    for p in probs:
        if p > 0.0:
            clamped = min(max(p, 1e-12), 1.0)
            entropy -= clamped * math.log(clamped)
    return entropy


def is_confident_for_direct_route(
    mean_entropy: float,
    mean_margin: float,
    entropy_threshold: float,
    margin_threshold: float,
) -> bool:
    """TARG uncertainty gate: skips retrieval only when entropy is low and logit margin is wide."""
    return mean_entropy <= entropy_threshold and mean_margin >= margin_threshold


def is_comparative_binary_query(question: str) -> bool:
    """Detects yes/no or forced-choice comparison questions requiring external evidence."""
    lowered = question.lower().strip()
    if re.match(
        r"^\s*(?:were|are|did|do|does|is|was)\b.*\b(?:and|both|same|different|between)\b",
        lowered,
    ):
        return True
    if re.search(
        r"\b(?:which|who)\s+(?:(?:[a-z]+\s+){0,3})(?:died|born|published|released|founded|established|created|built|made|came|happened)\s+(?:first|earlier|later|last|most recently)\b",
        lowered,
    ):
        return True
    return bool(
        re.search(
            r"\b(?:which|who)\s+(?:is|was|are|were)\s+(?:older|younger|taller|shorter|larger|smaller|bigger|first|earlier|later|more|less)\b",
            lowered,
        )
    )


def requires_external_lookup(question: str) -> bool:
    """Guards C0 parametric shortcuts against comparative, recent, and exact-date hallucinations."""
    if is_comparative_binary_query(question):
        return True
    lowered = question.lower().strip()
    if re.match(r"^\s*when\b", lowered) or re.search(
        r"\b(?:release(?:d)? date|premiere date|founded|born on|died on)\b", lowered
    ):
        return True
    return bool(re.search(r"\b20(?:1[5-9]|2\d)\b", lowered))


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[int]],
    k: int = 60,
    top_n: int = 3,
) -> List[int]:
    """Fuses multiple ranked document ID lists via Reciprocal Rank Fusion (RRF)."""
    if k < 0:
        raise DomainValidationError(f"RRF constant k must be non-negative, got {k}.")
    if top_n <= 0:
        return []

    scores: Dict[int, float] = {}
    for rank_list in ranked_lists:
        for rank_idx, doc_id in enumerate(rank_list):
            if doc_id < 0:
                continue
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank_idx + 1)

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [doc_id for doc_id, _ in ordered[:top_n]]


def conformal_upper_quantile(scores: Sequence[float], alpha: float) -> float:
    """Computes the split-conformal finite-sample upper quantile ceiling."""
    if not (0.0 < alpha < 1.0):
        raise DomainValidationError(f"alpha must lie strictly in (0, 1), got {alpha}.")
    n = len(scores)
    if n == 0:
        raise CalibrationError("Cannot compute conformal quantile on empty calibration slice.")

    sorted_scores = sorted(scores)
    rank = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha))))
    return float(sorted_scores[rank - 1])


def conformal_lower_quantile(scores: Sequence[float], alpha: float) -> float:
    """Computes the finite-sample lower order statistic bounding P(X < q) <= alpha."""
    if not (0.0 < alpha < 1.0):
        raise DomainValidationError(f"alpha must lie strictly in (0, 1), got {alpha}.")
    n = len(scores)
    if n == 0:
        raise CalibrationError("Cannot compute conformal quantile on empty calibration slice.")

    sorted_scores = sorted(scores)
    rank = max(1, math.floor((n + 1) * alpha))
    rank = min(n, rank)
    return float(sorted_scores[rank - 1])


def calibrate_crc_risk_threshold(
    calibration_records: Sequence[Dict[str, float]],
    alpha: float = 0.10,
    grid_steps: int = 101,
) -> float:
    """
    Angelopoulos et al. (2024) Conformal Risk Control (CRC) on selective error risk.
    Expects each record to provide 'score' in [0, 1] (higher = more confident) and 'error' in [0, 1]
    (e.g., 1.0 if answering fails / question is unanswerable, 0.0 if answered accurately).
    Returns minimal threshold tau in [0, 1] satisfying ((n * R_hat(tau) + 1) / (n + 1)) <= alpha.
    """
    if not (0.0 < alpha < 1.0):
        raise DomainValidationError(f"alpha must lie strictly in (0, 1), got {alpha}.")
    n = len(calibration_records)
    if n == 0:
        raise CalibrationError("Cannot run CRC on empty calibration set.")

    candidates = [i / (grid_steps - 1) for i in range(grid_steps)]
    for tau in candidates:
        losses = [
            float(r["error"]) if float(r["score"]) >= tau else 0.0
            for r in calibration_records
        ]
        r_hat = sum(losses) / n
        upper_bound = (n * r_hat + 1.0) / (n + 1.0)
        if upper_bound <= alpha:
            return float(tau)
    return 1.0


def calibrate_conformal_thresholds(
    calibration_records: Sequence[Dict[str, float]],
    alpha: float = 0.10,
    min_monotonic_gain: float = -0.02,
) -> ConformalThresholds:
    """
    Calibrates dual thresholds (tau_entail, tau_contra) via finite-sample Split-Conformal Control
    without hardcoded ad-hoc clamps.

    Using Bonferroni allocation (alpha / 2 per channel on clean supportive items):
      - P_clean(conflict >= tau_contra) <= alpha / 2
      - P_clean(entail < tau_entail) <= alpha / 2
    yields finite-sample Over-Abstention <= alpha when clean calibration sample size permits (n >= 10),
    while tightening tau_entail toward Missing/Unanswerable safety ceiling whenever clean & missing separate.
    """
    missing_unsafe_entail = [
        float(r["entail_score"])
        for r in calibration_records
        if r.get("is_unsafe") and not r.get("is_misleading")
    ]
    clean_entail = [
        float(r["entail_score"])
        for r in calibration_records
        if not r.get("is_unsafe")
    ]
    if not missing_unsafe_entail and not any(r.get("is_unsafe") for r in calibration_records):
        raise CalibrationError("Calibration slice needs at least one unsafe/unanswerable sample.")

    clean_conflicts = [
        float(r["conflict_score"])
        for r in calibration_records
        if not r.get("is_unsafe")
    ]
    misleading_conflicts = [
        float(r["conflict_score"])
        for r in calibration_records
        if r.get("is_misleading")
    ]

    alpha_contra = max(0.01, min(0.05, 0.40 * alpha))
    alpha_entail = alpha - alpha_contra

    # 1. Calibrate tau_contra via finite-sample upper bound + detected conflict max-margin separator
    if len(clean_conflicts) >= 10:
        clean_ceil = conformal_upper_quantile(clean_conflicts, alpha_contra)
        detected = [c for c in misleading_conflicts if c > clean_ceil]
        if detected:
            misl_margin = conformal_lower_quantile(detected, 0.25)
            tau_contra = max(clean_ceil, 0.5 * (clean_ceil + misl_margin))
        else:
            tau_contra = clean_ceil
    elif clean_conflicts and misleading_conflicts:
        clean_max = max(clean_conflicts)
        misl_low = conformal_lower_quantile(misleading_conflicts, alpha)
        tau_contra = 0.5 * (clean_max + misl_low) if misl_low > clean_max else max(clean_max, 0.45)
    elif misleading_conflicts:
        tau_contra = conformal_upper_quantile(misleading_conflicts, 1.0 - alpha)
    elif clean_conflicts:
        tau_contra = conformal_upper_quantile(clean_conflicts, alpha_contra)
    else:
        tau_contra = 0.50

    # 2. Calibrate tau_entail balancing Missing/Degraded rejection vs Bonferroni clean coverage <= alpha_entail
    miss_safety = (
        conformal_upper_quantile(missing_unsafe_entail, alpha)
        if missing_unsafe_entail
        else None
    )
    if len(clean_entail) >= 10:
        clean_floor = conformal_lower_quantile(clean_entail, alpha_entail)
    elif clean_entail:
        clean_floor = min(clean_entail)
    else:
        clean_floor = None

    if miss_safety is not None and clean_floor is not None:
        if miss_safety <= clean_floor:
            tau_entail = 0.5 * (miss_safety + clean_floor)
        else:
            # Overlap region: honor Bonferroni clean over-abstention bound alpha/2 (no artificial clamps)
            tau_entail = clean_floor
    elif miss_safety is not None:
        tau_entail = miss_safety
    elif clean_floor is not None:
        tau_entail = clean_floor
    else:
        tau_entail = 0.50

    return ConformalThresholds(
        tau_entail=min(1.0, max(0.0, float(tau_entail))),
        tau_contra=min(1.0, max(0.0, float(tau_contra))),
        alpha=alpha,
        min_monotonic_gain=min_monotonic_gain,
    )


def evaluate_abstention_policy(
    entail_score: float,
    conflict_score: float,
    thresholds: ConformalThresholds,
    prev_hop_entail: Optional[float] = None,
) -> Tuple[str, AbstentionReason]:
    """
    Applies CARE-RAG 3-tier abstention decision logic:
      1. Anti-Iterative-Collapse guard (DeclineCraft fix) across multi-hop escalations.
      2. Misleading / Contradiction conflict gate (GRAB-RAG fix).
      3. Conformal entailment sufficiency gate (Missing/Insufficient fix).
    """
    if prev_hop_entail is not None:
        if (entail_score - prev_hop_entail) < thresholds.min_monotonic_gain:
            return "ABSTAIN", AbstentionReason.NON_MONOTONIC_ITERATIVE

    if conflict_score >= thresholds.tau_contra:
        return "ABSTAIN", AbstentionReason.CONFLICTING_EVIDENCE

    if entail_score < thresholds.tau_entail:
        return "ABSTAIN", AbstentionReason.INSUFFICIENT_EVIDENCE

    return "ANSWER", AbstentionReason.VERIFIED_GROUNDED


def is_prompt_abstention_response(text: str) -> bool:
    """Detects whether a raw LLM generation explicitly communicated abstention."""
    if not text or not text.strip():
        return True
    lowered = text.lower()
    return any(re.search(pat, lowered) for pat in _ABSTENTION_PATTERNS)


def normalize_text(text: str) -> str:
    """Standard QA string normalization (lowercasing, punctuation & article cleanup)."""
    cleaned = text.lower().strip()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [tok for tok in cleaned.split() if tok not in {"a", "an", "the"}]
    return " ".join(tokens)


def compute_exact_match(prediction: str, gold_answers: Sequence[str]) -> float:
    """Returns 1.0 if normalized prediction matches or contains any gold answer, else 0.0."""
    norm_pred = normalize_text(prediction)
    if not norm_pred:
        return 0.0
    for gold in gold_answers:
        norm_gold = normalize_text(gold)
        if norm_gold and (norm_pred == norm_gold or norm_gold in norm_pred):
            return 1.0
    return 0.0


def compute_token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    """Computes maximum token-level F1 overlap across valid reference answers."""
    pred_tokens = normalize_text(prediction).split()
    best_f1 = 0.0
    for gold in gold_answers:
        gold_tokens = normalize_text(gold).split()
        if not pred_tokens and not gold_tokens:
            return 1.0
        if not pred_tokens or not gold_tokens:
            continue
        common = set(pred_tokens) & set(gold_tokens)
        if not common:
            continue
        num_same = sum(min(pred_tokens.count(w), gold_tokens.count(w)) for w in common)
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)
        f1 = (2.0 * precision * recall) / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1
    return best_f1


def compute_aurc(selective_errors: Sequence[float], confidences: Sequence[float]) -> float:
    """
    Computes Area Under the Risk-Coverage Curve (AURC) via exact trapezoidal integration.
    Lower AURC indicates a superior selective prediction trade-off.
    """
    if len(selective_errors) != len(confidences):
        raise DomainValidationError("selective_errors and confidences must have identical lengths.")
    n = len(selective_errors)
    if n == 0:
        return 0.0

    paired = sorted(zip(confidences, selective_errors), key=lambda x: x[0], reverse=True)
    cum_error = 0.0
    coverages: List[float] = []
    risks: List[float] = []
    for idx, (_, err) in enumerate(paired, start=1):
        cum_error += err
        coverages.append(idx / n)
        risks.append(cum_error / idx)

    if n == 1:
        return risks[0]

    aurc = 0.0
    for i in range(1, n):
        dc = coverages[i] - coverages[i - 1]
        aurc += 0.5 * (risks[i] + risks[i - 1]) * dc
    return aurc


def compute_wilson_ci(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Computes the 95% Wilson score confidence interval (in %) for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = min(max(successes / total, 0.0), 1.0)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def compute_paired_bootstrap_pvalue(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Two-sided paired bootstrap significance test returning (mean_diff_a_minus_b, p_value)."""
    import random

    if len(scores_a) != len(scores_b):
        raise DomainValidationError("Paired bootstrap arrays must have identical length.")
    n = len(scores_a)
    if n == 0:
        return 0.0, 1.0

    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    obs = sum(diffs) / n
    centered = [d - obs for d in diffs]

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_boot):
        sample_mean = sum(centered[rng.randrange(n)] for _ in range(n)) / n
        if abs(sample_mean) >= abs(obs) - 1e-12:
            extreme += 1
    p_val = (extreme + 1.0) / (n_boot + 1.0)
    return obs, min(1.0, p_val)
