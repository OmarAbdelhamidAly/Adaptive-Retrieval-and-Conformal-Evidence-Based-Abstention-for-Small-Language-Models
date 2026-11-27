"""In-memory unit tests for Presentation Layer NotebookExperimentFacade."""

from unittest.mock import MagicMock

import pytest

from care_rag.application.dto import AnswerGenerationDTO, PrefixGenerationDTO
from care_rag.domain.models import (
    ContextCondition,
    EvidencePassage,
    QuerySample,
    RouteClass,
    SystemVariant,
    VerificationResult,
)
from care_rag.presentation.container import ResearchContainer
from care_rag.presentation.notebook_facade import (
    ABLATION_VARIANTS,
    BENCHMARK_VARIANTS,
    NotebookExperimentFacade,
)


@pytest.mark.unit
def test_notebook_facade_benchmark_and_inspector(tmp_path):
    container = ResearchContainer(
        thresholds_path=str(tmp_path / "thresholds.json"),
        output_dir=str(tmp_path / "results"),
    )
    mock_gen = MagicMock()
    mock_gen.count_tokens.side_effect = lambda t: len(t.split())
    mock_gen.generate_prefix_with_uncertainty.return_value = PrefixGenerationDTO(
        "Guess", 1.3, 0.4, 10, 2, 15.0
    )
    mock_gen.classify_complexity.return_value = (RouteClass.C1_SINGLE_HOP, 10, 8.0)
    mock_gen.generate_answer.return_value = AnswerGenerationDTO("Zurich", 25, 10, 2, 22.0)

    mock_ret = MagicMock()
    mock_ret.retrieve.return_value = ([EvidencePassage(0, "Planted false passage about Zurich.", 1.0)], 4.0)

    mock_ver = MagicMock()
    mock_ver.score_passage_relevance.return_value = ([EvidencePassage(0, "Planted false passage about Zurich.", 0.3)], 3.0)
    mock_ver.verify.return_value = VerificationResult(0.75, 0.85, 0.85, 0.0, 11.0)

    container._generator = mock_gen
    container._retriever = mock_ret
    container._verifier = mock_ver

    facade = NotebookExperimentFacade(container)
    samples = [
        QuerySample(
            sample_id="s1",
            question="Where was Super Bowl 2021?",
            gold_answers=["Tampa, Florida"],
            passages=["Planted false passage about Zurich."],
            condition=ContextCondition.MISLEADING,
            should_abstain=True,
            planted_decoy="Zurich",
        )
    ]

    preview = facade.preview_samples(samples, n=1)
    assert len(preview) == 1

    df, outcomes_map, summaries = facade.run_variants(
        samples, [SystemVariant.NAIVE_RAG, SystemVariant.CARE_RAG], run_label="unit_smoke"
    )
    assert len(df) == 2
    assert (tmp_path / "results" / "unit_smoke" / "table_results.tex").exists()

    assets = facade.generate_plots_and_latex("unit_smoke", samples, outcomes_map, summaries)
    assert assets["pareto_fig"] is not None
    assert assets["risk_coverage_fig"] is not None
    assert (tmp_path / "results" / "unit_smoke" / "risk_coverage_curve.png").exists()
    assert (tmp_path / "results" / "unit_smoke" / "condition_breakdown.png").exists()
    assert "\\begin{table*}" in assets["latex_table"]

    # Verify per-variant checkpoint resume avoids re-running generator/verifier
    calls_before = mock_gen.generate_answer.call_count
    df_resumed, _, _ = facade.run_variants(
        samples, [SystemVariant.NAIVE_RAG, SystemVariant.CARE_RAG], run_label="unit_smoke", resume=True
    )
    assert len(df_resumed) == 2
    assert mock_gen.generate_answer.call_count == calls_before

    inspected = facade.inspect_single_query(
        question="Where was Super Bowl 2021?",
        passages=["Planted false passage about Zurich."],
        condition=ContextCondition.MISLEADING,
    )
    assert inspected["Abstained"] is True
    assert len(BENCHMARK_VARIANTS) == 9
    assert len(ABLATION_VARIANTS) == 6
