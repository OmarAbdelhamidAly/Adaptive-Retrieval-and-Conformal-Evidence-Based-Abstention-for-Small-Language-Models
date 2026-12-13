"""Dependency Injection container wiring concrete Infrastructure adapters to Ports."""

import json
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, Sequence

from care_rag.application.dto import PipelineConfigDTO
from care_rag.application.ports import NLIVerifierPort
from care_rag.application.use_cases import (
    CalibrateConformalUseCase,
    EvaluateTrilemmaUseCase,
    ExecuteRagPipelineUseCase,
)
from care_rag.domain.models import ConformalThresholds, EvidencePassage, VerificationResult


class _LazyNLIVerifierProxy(NLIVerifierPort):
    """Defers loading NLI weights until a variant actually invokes verification."""

    def __init__(self, container: "ResearchContainer") -> None:
        self._container = container

    def verify(self, question, passages, candidate_answer, pk_prior_draft: str = "") -> VerificationResult:
        return self._container.verifier.verify(question, passages, candidate_answer, pk_prior_draft)

    def score_passage_relevance(self, question, passages, min_keep: Optional[int] = None):
        return self._container.verifier.score_passage_relevance(question, passages, min_keep=min_keep)

    def crag_evaluate_and_refine(self, question, passages, upper_threshold=0.20, lower_threshold=-0.35):
        return self._container.verifier.crag_evaluate_and_refine(
            question, passages, upper_threshold=upper_threshold, lower_threshold=lower_threshold
        )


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
        offload_verifier: bool = False,
    ) -> None:
        self.generator_id = generator_id
        self.embedder_id = embedder_id
        self.nli_id = nli_id
        self.thresholds_path = Path(thresholds_path)
        self.output_dir = output_dir
        self.alpha = alpha
        self.offload_verifier = offload_verifier
        self._generator: Optional[Any] = None
        self._retriever: Optional[Any] = None
        self._verifier: Optional[Any] = None

    def _saber_probe_path(self) -> Path:
        safe_model = self.generator_id.replace("/", "__").replace("\\", "__")
        return self.thresholds_path.with_name(
            f"{self.thresholds_path.stem}.{safe_model}.saber.pkl"
        )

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
        saber_probe = getattr(self._generator, "saber_probe", None)
        if saber_probe is not None and getattr(saber_probe, "is_fitted", False):
            with open(self._saber_probe_path(), "wb") as f:
                pickle.dump(saber_probe, f)

    def set_global_corpus(self, passages: Sequence[str]) -> None:
        """Configures global Hybrid FAISS+BM25 corpus on the retriever adapter."""
        if hasattr(self.retriever, "set_global_corpus"):
            self.retriever.set_global_corpus(passages)

    def ensure_adaptive_router(self, n_per_class: int = 400, force: bool = False) -> Optional[float]:
        """Trains compact DistilBERT C0/C1/C2 classifier before loading heavy LLM weights."""
        from care_rag.infrastructure.complexity_router import AdaptiveComplexityRouter

        router_dir = ".data_cache/adaptive_router_distilbert"
        router = AdaptiveComplexityRouter(model_dir=router_dir)
        if router.is_ready and not force:
            if self._generator is not None:
                self._generator.complexity_router = router
            return None
        qs, labels = self.dataset_repo().load_router_training_split(n_per_class=n_per_class)
        acc = router.train_and_save(qs, labels)
        if self._generator is not None:
            self._generator.complexity_router = router
        return acc

    @property
    def generator(self) -> Any:
        if self._generator is None:
            from care_rag.infrastructure.llm_adapter import QwenGeneratorAdapter

            self._generator = QwenGeneratorAdapter(model_id=self.generator_id)
            probe_path = self._saber_probe_path()
            if probe_path.exists():
                with open(probe_path, "rb") as f:
                    self._generator.saber_probe = pickle.load(f)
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

            self._verifier = DebertaNLIVerifierAdapter(
                model_id=self.nli_id,
                offload_to_cpu=self.offload_verifier,
            )
        return self._verifier

    def dataset_repo(self) -> Any:
        from care_rag.infrastructure.dataset_adapter import HuggingFaceDatasetRepository

        return HuggingFaceDatasetRepository()

    def metrics_sink(self) -> Any:
        from care_rag.infrastructure.reporting_adapter import FileMetricsSinkAdapter

        return FileMetricsSinkAdapter(output_dir=self.output_dir)

    def evaluator_use_case(self) -> EvaluateTrilemmaUseCase:
        return EvaluateTrilemmaUseCase()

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
        """Unloads real NLI verifier during non-NLI baselines to minimize RAM/VRAM footprint."""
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
