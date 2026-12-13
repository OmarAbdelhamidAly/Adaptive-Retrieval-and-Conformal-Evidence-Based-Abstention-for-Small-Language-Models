"""High-level Notebook Experiment Facade keeping Jupyter cells clean and thin."""

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from tqdm.auto import tqdm

from care_rag.application.dto import TrilemmaSummaryDTO, VARIANT_POLICIES
from care_rag.domain.models import (
    AbstentionReason,
    ConformalThresholds,
    ContextCondition,
    PipelineOutcome,
    QuerySample,
    RouteClass,
    StageLatencies,
    SystemVariant,
    TokenBreakdown,
    VerificationResult,
)
from care_rag.presentation.container import ResearchContainer

BENCHMARK_VARIANTS: List[SystemVariant] = [
    SystemVariant.DIRECT_LLM,
    SystemVariant.NAIVE_RAG,
    SystemVariant.PROMPT_ABSTAIN,
    SystemVariant.ADAPTIVE_RAG,
    SystemVariant.TARG,
    SystemVariant.FLARE_LITE,
    SystemVariant.CRAG_LITE,
    SystemVariant.SABER_LITE,
    SystemVariant.CARE_RAG,
]

FULL_BENCHMARK_VARIANTS: List[SystemVariant] = [
    SystemVariant.DIRECT_LLM,
    SystemVariant.NAIVE_RAG,
    SystemVariant.PROMPT_ABSTAIN,
    SystemVariant.ADAPTIVE_RAG,
    SystemVariant.TARG,
    SystemVariant.FLARE,
    SystemVariant.CRAG,
    SystemVariant.SABER,
    SystemVariant.CRAG_LITE,
    SystemVariant.SABER_LITE,
    SystemVariant.CARE_RAG,
]

ABLATION_VARIANTS: List[SystemVariant] = [
    SystemVariant.CARE_RAG,
    SystemVariant.ABL_NO_ENTROPY_GATE,
    SystemVariant.ABL_NO_MULTI_HOP,
    SystemVariant.ABL_NO_ANTI_COLLAPSE,
    SystemVariant.ABL_NO_NLI_CONFLICT,
    SystemVariant.ABL_NO_CONFORMAL,
]


class NotebookExperimentFacade:
    """Interactive experiment controller exposed to Jupyter Notebook cells."""

    def __init__(self, container: ResearchContainer) -> None:
        self.container = container

    def load_suite(
        self, suite: str, limit: int = 60, seed: int = 42, start_group: int = 0
    ) -> List[QuerySample]:
        """Loads benchmark suite; sets global corpus automatically on open-corpus suites."""
        repo = self.container.dataset_repo()
        if suite == "popqa":
            return repo.load_popqa(n_samples=limit, seed=seed)
        if suite == "popqa_corpus":
            samples, corpus = repo.load_popqa_corpus_suite(n_samples=limit, seed=seed)
            self.container.set_global_corpus(corpus)
            return samples
        if suite == "grab":
            return repo.load_grab_4_condition_suite(
                n_base=max(1, limit // 4), seed=seed, start_group=start_group, degraded_mode="drop_hop"
            )
        if suite == "grab_q50":
            return repo.load_grab_4_condition_suite(
                n_base=max(1, limit // 4), seed=seed, start_group=start_group, degraded_mode="q50"
            )
        if suite == "hotpot_open":
            samples, corpus = repo.load_hotpot_open_corpus(
                n_samples=limit, seed=seed, start_group=start_group
            )
            self.container.set_global_corpus(corpus)
            return samples
        if suite == "rgb":
            return repo.load_rgb_negative_rejection(
                n_samples=limit, seed=seed, start_group=start_group
            )
        if suite == "squad2":
            return repo.load_squad2_selective(
                n_samples=limit, seed=seed, start_offset=start_group
            )
        if suite == "saber_conflict":
            return repo.load_saber_conflict_suite(seed=seed)
        raise ValueError(
            f"Unsupported suite '{suite}'. Choose from: 'popqa', 'popqa_corpus', 'grab', 'grab_q50', 'hotpot_open', 'rgb', 'squad2', 'saber_conflict'."
        )

    def preview_samples(self, samples: Sequence[QuerySample], n: int = 5) -> Any:
        """Returns a formatted Pandas DataFrame previewing loaded samples."""
        import pandas as pd

        rows = [
            {
                "ID": s.sample_id,
                "Condition": s.condition.value,
                "Should Abstain": s.should_abstain,
                "Question": s.question[:80] + ("..." if len(s.question) > 80 else ""),
                "Gold": s.gold_answers[0],
                "Decoy": s.planted_decoy or "-",
                "#Passages": len(s.passages),
            }
            for s in samples[:n]
        ]
        return pd.DataFrame(rows)

    def calibrate(self, cal_samples: Sequence[QuerySample]) -> ConformalThresholds:
        """Runs Split-Conformal Calibration (plus SABER probe fitting) and persists thresholds."""
        import gc

        thresholds = self.container.calibration_use_case().execute(cal_samples)
        self.container.save_thresholds(thresholds)
        self.container.release_verifier()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        return thresholds

    def run_variants(
        self,
        samples: Sequence[QuerySample],
        variants: Sequence[SystemVariant],
        run_label: str,
        resume: bool = True,
    ) -> Tuple[Any, Dict[str, List[PipelineOutcome]], List[TrilemmaSummaryDTO]]:
        """Executes variants with per-variant checkpointing/resume, VRAM cleanup, and persistence."""
        import gc
        import time

        pipeline = self.container.pipeline_use_case()
        evaluator = self.container.evaluator_use_case()
        sink = self.container.metrics_sink()
        ckpt_dir = Path(self.container.output_dir) / run_label / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        expected_ids = [s.sample_id for s in samples]

        summaries: List[TrilemmaSummaryDTO] = []
        outcomes_by_variant: Dict[str, List[PipelineOutcome]] = {}
        all_outcomes: List[PipelineOutcome] = []

        for variant in variants:
            ckpt_file = ckpt_dir / f"{variant.value}.json"
            loaded_ckpt = self._load_checkpoint(ckpt_file, expected_ids) if resume else None
            t_var = time.perf_counter()

            if loaded_ckpt is not None:
                var_outcomes = loaded_ckpt
                tag = "[CACHED]"
            else:
                policy = VARIANT_POLICIES[variant]
                if not (policy.use_nli_gate or policy.filter_passages or policy.use_true_crag):
                    self.container.release_verifier()
                var_outcomes = []
                for idx, sample in enumerate(tqdm(samples, desc=f"[{variant.value}]", leave=False)):
                    var_outcomes.append(pipeline.execute(sample, variant))
                    if idx % 8 == 7:
                        try:
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except ImportError:
                            pass
                ckpt_file.write_text(
                    json.dumps([asdict(o) for o in var_outcomes], indent=2),
                    encoding="utf-8",
                )
                tag = "[DONE]  "

            summary = evaluator.execute(variant, samples, var_outcomes)
            summaries.append(summary)
            outcomes_by_variant[variant.value] = var_outcomes
            all_outcomes.extend(var_outcomes)

            dt = time.perf_counter() - t_var
            print(
                f"{tag} {variant.value:20s} ({dt:5.1f}s) | EM={summary.exact_match_pct:5.1f}% | F1={summary.answered_f1_pct:5.1f}% | "
                f"CAR(Miss)={summary.car_missing_pct:5.1f}% | CAR(Misl)={summary.car_misleading_pct:5.1f}% | "
                f"OverAbs={summary.over_abstention_pct:5.1f}% | P50={summary.p50_latency_ms:5.0f}ms | "
                f"Toks={summary.avg_total_tokens:4.0f}",
                flush=True,
            )
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

        sink.save_run_results(run_label, summaries, all_outcomes)
        df = sink.summaries_to_dataframe(summaries)
        return df, outcomes_by_variant, summaries

    @staticmethod
    def _load_checkpoint(ckpt_file: Path, expected_ids: Sequence[str]) -> Any:
        if not ckpt_file.exists():
            return None
        try:
            raw = json.loads(ckpt_file.read_text(encoding="utf-8"))
            if not isinstance(raw, list) or [r.get("sample_id") for r in raw] != list(expected_ids):
                return None
            out: List[PipelineOutcome] = []
            for r in raw:
                ver_d = r.get("verification")
                ver = VerificationResult(**ver_d) if ver_d is not None else None
                out.append(
                    PipelineOutcome(
                        sample_id=r["sample_id"],
                        variant=SystemVariant(r["variant"]),
                        decision=r["decision"],
                        reason=AbstentionReason(r["reason"]),
                        output_text=r["output_text"],
                        abstained=bool(r["abstained"]),
                        route_used=RouteClass(r["route_used"]),
                        hops_executed=int(r["hops_executed"]),
                        latencies=StageLatencies(**r["latencies"]),
                        tokens=TokenBreakdown(**r["tokens"]),
                        verification=ver,
                        confidence_score=float(r.get("confidence_score", 1.0)),
                        metadata=dict(r.get("metadata", {})),
                    )
                )
            return out
        except Exception:
            return None

    def generate_plots_and_latex(
        self,
        run_label: str,
        samples: Sequence[QuerySample],
        outcomes_by_variant: Dict[str, List[PipelineOutcome]],
        summaries: Sequence[TrilemmaSummaryDTO],
    ) -> Dict[str, Any]:
        """Generates inline Matplotlib Figures, saves PNG assets, and builds LaTeX table."""
        sink = self.container.metrics_sink()
        run_dir = Path(self.container.output_dir) / run_label
        run_dir.mkdir(parents=True, exist_ok=True)
        pareto_fig = sink.create_pareto_figure(summaries)
        rc_fig = sink.create_risk_coverage_figure(samples, outcomes_by_variant)
        cond_fig = sink.create_condition_breakdown_figure(samples, outcomes_by_variant)
        if pareto_fig is not None:
            pareto_fig.savefig(run_dir / "pareto_trilemma.png", dpi=220, bbox_inches="tight")
        if rc_fig is not None:
            rc_fig.savefig(run_dir / "risk_coverage_curve.png", dpi=220, bbox_inches="tight")
        if cond_fig is not None:
            cond_fig.savefig(run_dir / "condition_breakdown.png", dpi=220, bbox_inches="tight")
        return {
            "pareto_fig": pareto_fig,
            "risk_coverage_fig": rc_fig,
            "condition_fig": cond_fig,
            "latex_table": sink.build_latex_table(run_label, summaries),
        }

    def inspect_single_query(
        self,
        question: str,
        passages: Sequence[str],
        gold_answer: str = "Unknown",
        condition: ContextCondition = ContextCondition.SUPPORTIVE,
        variant: SystemVariant = SystemVariant.CARE_RAG,
    ) -> Dict[str, Any]:
        """Interactive single-query debugger returning full telemetry breakdown."""
        sample = QuerySample(
            sample_id="interactive_query",
            question=question,
            gold_answers=[gold_answer],
            passages=list(passages),
            condition=condition,
            should_abstain=condition in (ContextCondition.MISSING, ContextCondition.MISLEADING),
        )
        out = self.container.pipeline_use_case().execute(sample, variant)
        return {
            "Decision": out.decision,
            "Abstained": out.abstained,
            "Reason": out.reason.value,
            "Route": out.route_used.value,
            "Hops": out.hops_executed,
            "Output": out.output_text,
            "Verification": {
                "Entailment": round(out.verification.entail_score, 3),
                "Conflict": round(out.verification.conflict_score, 3),
                "PK_CK_Conflict": round(out.verification.pk_ck_conflict, 3),
            }
            if out.verification
            else None,
            "Total Latency (ms)": round(out.latencies.total_ms, 1),
            "Stage Latencies (ms)": {
                "Router": round(out.latencies.router_ms, 1),
                "Retriever": round(out.latencies.retriever_ms, 1),
                "Generator": round(out.latencies.generator_ms, 1),
                "Verifier": round(out.latencies.verifier_ms, 1),
            },
            "Total Tokens": out.tokens.total_tokens,
        }
