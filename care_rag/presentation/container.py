"""Dependency Injection container wiring concrete Infrastructure adapters to Ports."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from care_rag.application.dto import PipelineConfigDTO
from care_rag.application.ports import NLIVerifierPort
from care_rag.application.use_cases import (
    CalibrateConformalUseCase,
    EvaluateTrilemmaUseCase,
    ExecuteRagPipelineUseCase,
)
from care_rag.domain.models import ConformalThresholds, EvidencePassage, VerificationResult


class _LazyNLIVerifierProxy(NLIVerifierPort):
    """Defers loading heavy NLI weights until a variant actually invokes verification."""

    def __init__(self, container: "ResearchContainer") -> None:
        self._container = container

    def verify(self, question, passages, candidate_answer, pk_prior_draft: str = "") -> VerificationResult:
        return self._container.verifier.verify(question, passages, candidate_answer, pk_prior_draft)

    def score_passage_relevance(self, question, passages):
        return self._container.verifier.score_passage_relevance(question, passages)


class ResearchContainer:
    """Lazy-loading composition root for CARE-RAG experiments."""

    def __init__(
        self,
        generator_id: str = "unsloth/qwen2.5-3b-instruct-unsloth-bnb-4bit",
        embedder_id: str = "BAAI/bge-small-en-v1.5",
        nli_id: str = "facebook/bart-large-mnli",
        thresholds_path: str = "results/calibrated_thresholds.json",
        output_dir: str = "results",
        alpha: float = 0.10,
    ) -> None:
        self.generator_id = generator_id
        self.embedder_id = embedder_id
        self.nli_id = nli_id
        self.thresholds_path = Path(thresholds_path)
        self.output_dir = output_dir
        self.alpha = alpha
        self._generator: Optional[Any] = None
        self._retriever: Optional[Any] = None
        self._verifier: Optional[Any] = None

    def load_config(self) -> PipelineConfigDTO:
        thresholds = ConformalThresholds(alpha=self.alpha)
        if self.thresholds_path.exists():
            data = json.loads(self.thresholds_path.read_text(encoding="utf-8"))
            thresholds = ConformalThresholds(**data)
        return PipelineConfigDTO(thresholds=thresholds)

    def save_thresholds(self, thresholds: ConformalThresholds) -> None:
        self.thresholds_path.parent.mkdir(parents=True, exist_ok=True)
        self.thresholds_path.write_text(
            json.dumps(asdict(thresholds), indent=2), encoding="utf-8"
        )

    @property
    def generator(self) -> Any:
        if self._generator is None:
            from care_rag.infrastructure.llm_adapter import QwenGeneratorAdapter

            self._generator = QwenGeneratorAdapter(model_id=self.generator_id)
        return self._generator

    @property
    def retriever(self) -> Any:
        if self._retriever is None:
            from care_rag.infrastructure.retriever_adapter import HybridFAISSBM25RetrieverAdapter

            self._retriever = HybridFAISSBM25RetrieverAdapter(embedder_id=self.embedder_id)
        return self._retriever

    @property
    def verifier(self) -> Any:
        if self._verifier is None:
            from care_rag.infrastructure.nli_adapter import DebertaNLIVerifierAdapter

            self._verifier = DebertaNLIVerifierAdapter(model_id=self.nli_id)
        return self._verifier

    def dataset_repo(self) -> Any:
        from care_rag.infrastructure.dataset_adapter import HuggingFaceDatasetRepository

        return HuggingFaceDatasetRepository()

    def metrics_sink(self) -> Any:
        from care_rag.infrastructure.reporting_adapter import FileMetricsSinkAdapter

        return FileMetricsSinkAdapter(output_dir=self.output_dir)

    def calibration_use_case(self) -> CalibrateConformalUseCase:
        return CalibrateConformalUseCase(
            self.generator, self.retriever, self.verifier, self.load_config()
        )

    def pipeline_use_case(self) -> ExecuteRagPipelineUseCase:
        verifier_port = self._verifier if self._verifier is not None else _LazyNLIVerifierProxy(self)
        return ExecuteRagPipelineUseCase(
            self.generator, self.retriever, verifier_port, self.load_config()
        )

    def release_verifier(self) -> None:
        """Unloads real HuggingFace NLI verifier during non-NLI baselines to minimize RAM/VRAM footprint."""
        if self._verifier is not None and type(self._verifier).__name__ == "DebertaNLIVerifierAdapter":
            self._verifier = None
            import gc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def evaluator_use_case(self) -> EvaluateTrilemmaUseCase:
        return EvaluateTrilemmaUseCase()
