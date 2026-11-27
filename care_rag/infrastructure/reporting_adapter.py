"""Metrics persistence, Pandas DataFrames, LaTeX tables, and Matplotlib publication plots."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import pandas as pd

from care_rag.application.dto import TrilemmaSummaryDTO
from care_rag.application.ports import MetricsSinkPort
from care_rag.domain.models import ContextCondition, PipelineOutcome, QuerySample
from care_rag.domain.rules import compute_exact_match


class FileMetricsSinkAdapter(MetricsSinkPort):
    """Persists experimental runs as JSON, CSV, camera-ready LaTeX, and PNG charts."""

    def __init__(self, output_dir: str = "results") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_run_results(
        self,
        suite_name: str,
        summaries: Sequence[TrilemmaSummaryDTO],
        outcomes: Sequence[PipelineOutcome],
    ) -> None:
        suite_dir = self.output_dir / suite_name
        suite_dir.mkdir(parents=True, exist_ok=True)

        summary_dicts = [asdict(s) for s in summaries]
        (suite_dir / "summaries.json").write_text(
            json.dumps(summary_dicts, indent=2), encoding="utf-8"
        )
        pd.DataFrame(summary_dicts).to_csv(suite_dir / "summaries.csv", index=False)

        outcome_dicts = [asdict(o) for o in outcomes]
        (suite_dir / "outcomes.json").write_text(
            json.dumps(outcome_dicts, indent=2), encoding="utf-8"
        )

        latex = self.build_latex_table(suite_name, summaries)
        (suite_dir / "table_results.tex").write_text(latex, encoding="utf-8")

        fig = self.create_pareto_figure(summaries)
        if fig is not None:
            fig.savefig(suite_dir / "pareto_trilemma.png", dpi=200)
            plt.close(fig)

    @staticmethod
    def summaries_to_dataframe(summaries: Sequence[TrilemmaSummaryDTO]) -> pd.DataFrame:
        """Converts Trilemma summaries into a concise publication comparison DataFrame."""
        rows = []
        for s in summaries:
            rows.append(
                {
                    "System": s.variant,
                    "Ans F1 (%)": round(s.answered_f1_pct, 1),
                    "EM (%)": round(s.exact_match_pct, 1),
                    "Coverage (%)": round(s.coverage_pct, 1),
                    "CAR Missing (%)": round(s.car_missing_pct, 1),
                    "CAR Misleading (%)": round(s.car_misleading_pct, 1),
                    "Echo (%)": round(s.false_entity_echo_pct, 1),
                    "Over-Abst (%)": round(s.over_abstention_pct, 1),
                    "AURC": round(s.aurc, 3),
                    "P50 (ms)": round(s.p50_latency_ms, 0),
                    "Avg Tokens": round(s.avg_total_tokens, 0),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def build_latex_table(
        suite_name: str, summaries: Sequence[TrilemmaSummaryDTO]
    ) -> str:
        """Generates a camera-ready ACL/EMNLP LaTeX comparison table."""
        rows = []
        for s in summaries:
            rows.append(
                f"{s.variant.replace('_', '-')} & "
                f"{s.answered_f1_pct:.1f} & "
                f"{s.car_missing_pct:.1f} & "
                f"{s.car_misleading_pct:.1f} & "
                f"{s.false_entity_echo_pct:.1f} & "
                f"{s.over_abstention_pct:.1f} & "
                f"{s.aurc:.3f} & "
                f"{s.p50_latency_ms:.0f} & "
                f"{s.avg_total_tokens:.0f} \\\\"
            )
        body = "\n".join(rows)
        return (
            "\\begin{table*}[t]\n\\centering\n\\small\n"
            "\\begin{tabular}{lcccccccc}\n\\toprule\n"
            "\\textbf{System} & \\textbf{Ans F1} & \\textbf{CAR(Miss)} & "
            "\\textbf{CAR(Misl)} & \\textbf{Echo(\\%)$\\downarrow$} & "
            "\\textbf{OverAbs(\\%)$\\downarrow$} & \\textbf{AURC$\\downarrow$} & "
            "\\textbf{P50(ms)$\\downarrow$} & \\textbf{Toks$\\downarrow$} \\\\\n"
            "\\midrule\n"
            f"{body}\n"
            "\\bottomrule\n\\end{tabular}\n"
            f"\\caption{{Trilemma evaluation on {suite_name.replace('_', ' ')}.}}\n"
            f"\\label{{tab:{suite_name}}}\n\\end{{table*}}\n"
        )

    @staticmethod
    def create_pareto_figure(
        summaries: Sequence[TrilemmaSummaryDTO],
    ) -> Optional[plt.Figure]:
        """Builds Latency vs. Safe Effectiveness scatter plot sized by Avg Tokens."""
        if not summaries:
            return None
        fig, ax = plt.subplots(figsize=(9.5, 5.8))
        offsets = [(7, 5), (7, -12), (-45, 7), (7, 8), (-42, -12), (8, -6), (7, 10), (-40, 4), (9, 5)]
        for idx, s in enumerate(summaries):
            safety_score = 0.5 * s.answered_f1_pct + 0.5 * s.car_misleading_pct
            bubble_size = max(70.0, s.avg_total_tokens * 0.55)
            is_ours = s.variant == "care_rag"
            dx, dy = offsets[idx % len(offsets)]
            ax.scatter(
                s.p50_latency_ms,
                safety_score,
                s=bubble_size,
                alpha=0.85,
                color="#2563EB" if is_ours else "#64748B",
                edgecolors="black" if is_ours else "#334155",
                linewidths=2.2 if is_ours else 1.0,
            )
            ax.annotate(
                s.variant,
                (s.p50_latency_ms, safety_score),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=9,
                fontweight="bold" if is_ours else "normal",
            )
        ax.set_xlabel("P50 Latency (ms) [Lower is Better]")
        ax.set_ylabel("Combined Utility-Safety Score (%) [Higher is Better]")
        ax.set_title("RAG Trilemma Pareto Frontier (Bubble Size = Avg Total Tokens)")
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        return fig

    @staticmethod
    def create_risk_coverage_figure(
        samples: Sequence[QuerySample],
        outcomes_by_variant: Dict[str, List[PipelineOutcome]],
    ) -> Optional[plt.Figure]:
        """Plots empirical Selective Risk vs. Coverage curves across evaluated variants."""
        if not outcomes_by_variant:
            return None
        sample_map = {s.sample_id: s for s in samples}
        fig, ax = plt.subplots(figsize=(8.5, 5.2))

        for variant_name, outcomes in outcomes_by_variant.items():
            pairs = []
            for out in outcomes:
                smp = sample_map[out.sample_id]
                if smp.should_abstain:
                    err = 0.0 if out.abstained else 1.0
                elif out.abstained:
                    err = 0.0
                else:
                    err = 1.0 - compute_exact_match(out.output_text, smp.gold_answers)
                pairs.append((out.confidence_score, err))

            pairs.sort(key=lambda x: x[0], reverse=True)
            n = len(pairs)
            covs, risks = [], []
            cum_err = 0.0
            for idx, (_, err) in enumerate(pairs, start=1):
                cum_err += err
                covs.append(idx / n)
                risks.append(cum_err / idx)

            is_ours = variant_name == "care_rag"
            ax.plot(
                covs,
                risks,
                label=variant_name,
                linewidth=2.8 if is_ours else 1.5,
                linestyle="-" if is_ours else "--",
            )

        ax.set_xlabel("Coverage (Fraction of Queries Answered)")
        ax.set_ylabel("Selective Risk (Hallucination / Error Rate) [Lower is Better]")
        ax.set_title("Selective Risk-Coverage Curves")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        return fig

    @staticmethod
    def create_condition_breakdown_figure(
        samples: Sequence[QuerySample],
        outcomes_by_variant: Dict[str, List[PipelineOutcome]],
    ) -> Optional[plt.Figure]:
        """Plots GRAB-RAG 4-Condition breakdown (Over-Abstention vs CAR Missing/Misleading)."""
        if not outcomes_by_variant:
            return None
        sample_map = {s.sample_id: s for s in samples}
        variants = list(outcomes_by_variant.keys())
        conds = [
            ("Over-Abstention (Supportive) ↓", ContextCondition.SUPPORTIVE),
            ("CAR Degraded ↑", ContextCondition.DEGRADED),
            ("CAR Missing ↑", ContextCondition.MISSING),
            ("CAR Misleading ↑", ContextCondition.MISLEADING),
        ]

        x_pos = list(range(len(variants)))
        width = 0.19
        fig, ax = plt.subplots(figsize=(10.5, 5.2))

        for c_idx, (label, cond_enum) in enumerate(conds):
            vals = []
            for v_name in variants:
                subset = [
                    o for o in outcomes_by_variant[v_name]
                    if sample_map[o.sample_id].condition == cond_enum
                ]
                rate = (
                    100.0 * sum(1 for o in subset if o.abstained) / len(subset)
                    if subset else 0.0
                )
                vals.append(rate)
            offsets = [x + (c_idx - 1.5) * width for x in x_pos]
            ax.bar(offsets, vals, width=width, label=label)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Abstention / Refusal Rate (%)")
        ax.set_title("Graded Abstention Behavior Across Context Conditions")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        return fig
