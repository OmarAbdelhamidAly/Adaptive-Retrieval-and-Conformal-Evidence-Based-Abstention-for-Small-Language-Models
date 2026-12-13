"""Unit tests for predicate-preserving claim builder, PK==CK skip, and comparative lookup rules."""

from contextlib import nullcontext
from typing import List, Sequence, Tuple

import pytest

from care_rag.domain.rules import is_comparative_binary_query, requires_external_lookup
from care_rag.infrastructure.nli_adapter import DebertaNLIVerifierAdapter


class _FakeNLIAdapter(DebertaNLIVerifierAdapter):
    """Lightweight test double stubbing GPU calls for pure logic tests."""

    def __init__(self, fixed_scores: List[Tuple[float, float]]) -> None:
        self._fixed_scores = list(fixed_scores)
        self.scored_pairs: List[Tuple[str, str]] = []

    def _gpu_context(self):  # type: ignore[override]
        return nullcontext()

    def _score_batch(self, pairs: Sequence[Tuple[str, str]]) -> List[Tuple[float, float]]:
        self.scored_pairs.extend(pairs)
        n = len(pairs)
        if len(self._fixed_scores) >= n:
            out = self._fixed_scores[:n]
            self._fixed_scores = self._fixed_scores[n:]
            return out
        return [(0.85, 0.02)] * n


@pytest.mark.unit
def test_comparative_temporal_lookup_guards() -> None:
    """Temporal/birth/death comparative questions require external verification."""
    assert is_comparative_binary_query("Who died first, George Archainbaud or Henry King?")
    assert is_comparative_binary_query("Which novel was published most recently, Dune or Foundation?")
    assert requires_external_lookup("Who died first, George Archainbaud or Henry King?")
    assert not is_comparative_binary_query("Who wrote Hamlet?")


@pytest.mark.unit
def test_to_claim_preserves_question_predicate_without_noun_drop() -> None:
    """Predicate-preserving declarative conversion keeps question context intact."""
    c1 = DebertaNLIVerifierAdapter._to_claim(
        "Who is the CEO of Google in 2021?",
        "Sundar Pichai",
    )
    assert c1 == "Sundar Pichai is the CEO of Google in 2021."

    c2 = DebertaNLIVerifierAdapter._to_claim(
        "Which dynasty came after the Yuan?",
        "Ming dynasty",
    )
    assert c2 == "Ming dynasty came after the Yuan."

    # Already-complete sentence should not duplicate the verb
    c3 = DebertaNLIVerifierAdapter._to_claim(
        "Who died first, George Archainbaud or Henry King?",
        "George Archainbaud died first.",
    )
    assert c3 == "George Archainbaud died first."

    # Dangling prepositions fall back safely to the template
    c4 = DebertaNLIVerifierAdapter._to_claim(
        "What country was Mozart born in?",
        "Austria",
    )
    assert c4 == 'The answer to the question "What country was Mozart born in?" is Austria.'


@pytest.mark.unit
def test_verify_skips_pk_conflict_when_pk_matches_candidate_answer() -> None:
    """When parametric draft equals contextual answer, PK-vs-CK conflict must be zero."""
    # Single passage => scores: 1 passage + joint + four + bridge = 4 pairs
    adapter = _FakeNLIAdapter([(0.82, 0.05), (0.82, 0.05), (0.82, 0.05), (0.82, 0.05)])

    res_same = adapter.verify(
        question="Which board game was released in 1995?",
        candidate_answer="Catan",
        passages=["Catan is a multiplayer board game designed by Klaus Teuber and released in 1995."],
        pk_prior_draft="Catan",
    )
    assert res_same.pk_ck_conflict == 0.0
    assert len(adapter.scored_pairs) == 4  # No extra PK pair scored

    # Contained full-sentence answer matching PK entity also skips PK conflict
    adapter_sub = _FakeNLIAdapter([(0.80, 0.04)] * 4)
    res_sub = adapter_sub.verify(
        question="Who died first, George Archainbaud or Henry King?",
        candidate_answer="George Archainbaud died first.",
        passages=["George Archainbaud died in 1959. Henry King died in 1982."],
        pk_prior_draft="George Archainbaud",
    )
    assert res_sub.pk_ck_conflict == 0.0

    # Genuine disagreement / negation mismatch still runs PK-vs-CK scoring
    adapter_diff = _FakeNLIAdapter([(0.85, 0.03), (0.85, 0.03), (0.85, 0.03), (0.85, 0.03), (0.04, 0.91)])
    res_diff = adapter_diff.verify(
        question="Who is the CEO of Acme Corp?",
        candidate_answer="Jane Doe",
        passages=["Acme Corp appointed Jane Doe as CEO in 2024."],
        pk_prior_draft="John Smith",
    )
    assert res_diff.pk_ck_conflict == pytest.approx(0.91)


@pytest.mark.unit
def test_offload_to_cpu_context_moves_model_roundtrip() -> None:
    """When _offload_to_cpu is enabled, _gpu_context transfers weights cuda -> cpu cleanly."""
    class _StubModel:
        def __init__(self) -> None:
            self.moves: List[str] = []

        def to(self, dev: str) -> "_StubModel":
            self.moves.append(dev)
            return self

    adapter = DebertaNLIVerifierAdapter.__new__(DebertaNLIVerifierAdapter)
    adapter.device = "cuda"
    adapter._offload_to_cpu = True
    adapter.model = _StubModel()

    with DebertaNLIVerifierAdapter._gpu_context(adapter):
        assert adapter.model.moves == ["cuda"]
    assert adapter.model.moves == ["cuda", "cpu"]

