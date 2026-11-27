"""Application layer Use Cases orchestrating routing, retrieval, verification, and profiling."""

from typing import Dict, List, Optional, Sequence, Tuple

from care_rag.application.dto import (
    AnswerGenerationDTO,
    PipelineConfigDTO,
    TrilemmaSummaryDTO,
    VARIANT_POLICIES,
    VariantPolicy,
)
from care_rag.application.ports import GeneratorPort, NLIVerifierPort, RetrieverPort
from care_rag.domain.models import (
    AbstentionReason,
    ConformalThresholds,
    ContextCondition,
    PipelineOutcome,
    QuerySample,
    RouteClass,
    RoutingSignal,
    StageLatencies,
    SystemVariant,
    TokenBreakdown,
    VerificationResult,
)
from care_rag.domain.rules import (
    calibrate_conformal_thresholds,
    compute_aurc,
    compute_exact_match,
    compute_token_f1,
    evaluate_abstention_policy,
    is_comparative_binary_query,
    is_confident_for_direct_route,
    is_prompt_abstention_response,
    requires_external_lookup,
)

ABSTENTION_TEXT = (
    "⊥ Insufficient verified evidence: the retrieved sources do not reliably support an answer."
)


class RouteQueryUseCase:
    """Determines whether a query requires retrieval (C1/C2) or direct generation (C0)."""

    def __init__(self, generator: GeneratorPort, config: PipelineConfigDTO) -> None:
        self._generator = generator
        self._config = config

    def execute(self, question: str, policy: VariantPolicy) -> RoutingSignal:
        """Executes adaptive routing according to the active VariantPolicy."""
        if not policy.use_routing:
            route = RouteClass.C1_SINGLE_HOP if policy.always_retrieve else RouteClass.C0_DIRECT
            return RoutingSignal(route, 0.0, 0.0, "", 0, 0.0)

        if not policy.use_entropy_gate:
            route, tokens, ms = self._generator.classify_complexity(question)
            if not policy.use_multi_hop and route == RouteClass.C2_MULTI_HOP:
                route = RouteClass.C1_SINGLE_HOP
            return RoutingSignal(route, 0.0, 0.0, "", tokens, ms)

        prefix = self._generator.generate_prefix_with_uncertainty(
            question, self._config.prefix_tokens_for_gate
        )
        allow_direct = not (policy.use_multi_hop and requires_external_lookup(question))
        if allow_direct and is_confident_for_direct_route(
            prefix.mean_entropy,
            prefix.mean_margin,
            self._config.entropy_threshold,
            self._config.margin_threshold,
        ):
            return RoutingSignal(
                route_class=RouteClass.C0_DIRECT,
                mean_entropy=prefix.mean_entropy,
                mean_margin=prefix.mean_margin,
                pk_prefix_draft=prefix.text,
                router_tokens=prefix.prompt_tokens + prefix.generated_tokens,
                router_ms=prefix.latency_ms,
            )

        if not policy.use_multi_hop:
            return RoutingSignal(
                route_class=RouteClass.C1_SINGLE_HOP,
                mean_entropy=prefix.mean_entropy,
                mean_margin=prefix.mean_margin,
                pk_prefix_draft=prefix.text,
                router_tokens=prefix.prompt_tokens + prefix.generated_tokens,
                router_ms=prefix.latency_ms,
            )

        route, c_tokens, c_ms = self._generator.classify_complexity(question)
        if route == RouteClass.C0_DIRECT:
            route = RouteClass.C1_SINGLE_HOP
        return RoutingSignal(
            route_class=route,
            mean_entropy=prefix.mean_entropy,
            mean_margin=prefix.mean_margin,
            pk_prefix_draft=prefix.text,
            router_tokens=prefix.prompt_tokens + prefix.generated_tokens + c_tokens,
            router_ms=prefix.latency_ms + c_ms,
        )


class ExecuteRagPipelineUseCase:
    """Executes any configured RAG baseline, ablation, or CARE-RAG pipeline uniformly."""

    def __init__(
        self,
        generator: GeneratorPort,
        retriever: RetrieverPort,
        verifier: NLIVerifierPort,
        config: PipelineConfigDTO,
    ) -> None:
        self._generator = generator
        self._retriever = retriever
        self._verifier = verifier
        self._config = config
        self._router = RouteQueryUseCase(generator, config)

    def execute(self, sample: QuerySample, variant: SystemVariant) -> PipelineOutcome:
        """Runs the end-to-end pipeline for a QuerySample under the specified variant."""
        policy = VARIANT_POLICIES[variant]
        if policy.use_active_flare:
            return self._run_flare_path(sample, variant, policy)

        routing = self._router.execute(sample.question, policy)
        if routing.route_class == RouteClass.C0_DIRECT:
            return self._run_direct_path(sample, variant, routing, policy)

        return self._run_retrieval_path(sample, variant, routing, policy)

    def _run_flare_path(
        self,
        sample: QuerySample,
        variant: SystemVariant,
        policy: VariantPolicy,
    ) -> PipelineOutcome:
        """Forward-Looking Active Retrieval (FLARE-Lite): retrieves using uncertain draft query."""
        draft = self._generator.generate_prefix_with_uncertainty(
            sample.question, max_new_tokens=24
        )
        confident = is_confident_for_direct_route(
            draft.mean_entropy,
            draft.mean_margin,
            self._config.entropy_threshold,
            self._config.margin_threshold,
        )
        if confident:
            return PipelineOutcome(
                sample_id=sample.sample_id,
                variant=variant,
                decision="ANSWER",
                reason=AbstentionReason.PARAMETRIC_CONFIDENT,
                output_text=draft.text,
                abstained=False,
                route_used=RouteClass.C0_DIRECT,
                hops_executed=0,
                latencies=StageLatencies(generator_ms=draft.latency_ms),
                tokens=TokenBreakdown(
                    prompt_tokens=draft.prompt_tokens,
                    generated_tokens=draft.generated_tokens,
                ),
                confidence_score=max(0.0, 1.0 - draft.mean_entropy),
            )

        pool = sample.passages if sample.passages else None
        active_query = f"{sample.question} {draft.text}".strip()
        passages_obj, ret_ms = self._retriever.retrieve(
            active_query, top_k=policy.top_k, candidate_pool=pool
        )
        ans = self._generator.generate_answer(
            sample.question, passages=[p.text for p in passages_obj]
        )
        return PipelineOutcome(
            sample_id=sample.sample_id,
            variant=variant,
            decision="ANSWER",
            reason=AbstentionReason.FALLBACK_FORCED,
            output_text=ans.text,
            abstained=False,
            route_used=RouteClass.C1_SINGLE_HOP,
            hops_executed=1,
            latencies=StageLatencies(
                retriever_ms=ret_ms, generator_ms=draft.latency_ms + ans.latency_ms
            ),
            tokens=TokenBreakdown(
                context_tokens=ans.context_tokens,
                prompt_tokens=draft.prompt_tokens + ans.prompt_tokens,
                generated_tokens=draft.generated_tokens + ans.generated_tokens,
            ),
            confidence_score=0.50,
        )

    def _run_direct_path(
        self,
        sample: QuerySample,
        variant: SystemVariant,
        routing: RoutingSignal,
        policy: VariantPolicy,
    ) -> PipelineOutcome:
        ans = self._generator.generate_answer(
            sample.question, passages=[], allow_prompt_abstention=policy.prompt_abstain
        )
        abstained = policy.prompt_abstain and is_prompt_abstention_response(ans.text)
        reason = AbstentionReason.PROMPT_ABSTAINED if abstained else AbstentionReason.PARAMETRIC_CONFIDENT
        conf = max(0.0, 1.0 - routing.mean_entropy) if policy.use_entropy_gate else 0.75

        return PipelineOutcome(
            sample_id=sample.sample_id,
            variant=variant,
            decision="ABSTAIN" if abstained else "ANSWER",
            reason=reason,
            output_text=ABSTENTION_TEXT if abstained else ans.text,
            abstained=abstained,
            route_used=RouteClass.C0_DIRECT,
            hops_executed=0,
            latencies=StageLatencies(router_ms=routing.router_ms, generator_ms=ans.latency_ms),
            tokens=TokenBreakdown(
                router_tokens=routing.router_tokens,
                prompt_tokens=ans.prompt_tokens,
                generated_tokens=ans.generated_tokens,
            ),
            confidence_score=conf,
        )

    def _run_retrieval_path(
        self,
        sample: QuerySample,
        variant: SystemVariant,
        routing: RoutingSignal,
        policy: VariantPolicy,
    ) -> PipelineOutcome:
        top_k = self._config.top_k_multi if routing.route_class == RouteClass.C2_MULTI_HOP else policy.top_k
        pool = sample.passages if sample.passages else None

        passages_obj, ret_ms = self._retriever.retrieve(sample.question, top_k=top_k, candidate_pool=pool)
        passage_texts = [p.text for p in passages_obj]
        extra_gen_ms, extra_ver_ms = 0.0, 0.0
        extra_prompt_toks, extra_ctx_toks, extra_gen_toks = 0, 0, 0

        if policy.filter_passages and passage_texts:
            filtered, f_ms = self._verifier.score_passage_relevance(sample.question, passage_texts)
            extra_ver_ms += f_ms
            passage_texts = [p.text for p in filtered]

        # Use PK prior unconditionally for un-gated SABER; gate noisier guesses in CARE-RAG
        # unless passage evidence is uncorroborated single-source or margin indicates clear mode.
        pk_prior = ""
        if policy.use_pk_ck_conflict:
            if routing.pk_prefix_draft:
                if (
                    not policy.use_routing
                    or len(passage_texts) == 1
                    or routing.mean_entropy <= self._config.entropy_threshold + 0.30
                    or (
                        routing.route_class != RouteClass.C2_MULTI_HOP
                        and routing.mean_margin >= self._config.margin_threshold
                    )
                ):
                    pk_prior = routing.pk_prefix_draft
            else:
                pk_draft = self._generator.generate_prefix_with_uncertainty(
                    sample.question, self._config.prefix_tokens_for_gate
                )
                if (
                    not policy.use_routing
                    or len(passage_texts) == 1
                    or pk_draft.mean_entropy <= self._config.entropy_threshold + 0.30
                    or (
                        routing.route_class != RouteClass.C2_MULTI_HOP
                        and pk_draft.mean_margin >= self._config.margin_threshold
                    )
                ):
                    pk_prior = pk_draft.text
                extra_gen_ms += pk_draft.latency_ms
                extra_prompt_toks += pk_draft.prompt_tokens
                extra_gen_toks += pk_draft.generated_tokens

        ans = self._generator.generate_answer(
            sample.question, passages=passage_texts, allow_prompt_abstention=policy.prompt_abstain
        )
        ver_hop1 = (
            self._verifier.verify(sample.question, passage_texts, ans.text, pk_prior)
            if policy.use_nli_gate
            else None
        )

        hops = 1
        final_ver = ver_hop1
        prev_entail: Optional[float] = None

        hop1_strongly_verified = (
            ver_hop1 is not None
            and ver_hop1.entail_score >= self._config.thresholds.tau_entail + 0.08
            and ver_hop1.conflict_score < self._config.thresholds.tau_contra
        )
        should_escalate = (
            policy.use_multi_hop
            and routing.route_class == RouteClass.C2_MULTI_HOP
            and self._config.max_hops > 1
            and not hop1_strongly_verified
        )
        if should_escalate:
            sub_q, sub_toks, sub_ms = self._generator.generate_followup_query(
                sample.question, passage_texts
            )
            extra_prompt_toks += sub_toks
            extra_gen_ms += sub_ms

            hop2_objs, hop2_ret_ms = self._retriever.retrieve(
                sub_q, top_k=self._config.top_k_single, candidate_pool=pool
            )
            ret_ms += hop2_ret_ms
            merged = list(dict.fromkeys(passage_texts + [p.text for p in hop2_objs]))
            passage_texts = merged[: self._config.top_k_multi]

            ans_hop2 = self._generator.generate_answer(
                sample.question, passages=passage_texts, allow_prompt_abstention=policy.prompt_abstain
            )
            extra_prompt_toks += ans.prompt_tokens
            extra_ctx_toks += ans.context_tokens
            extra_gen_toks += ans.generated_tokens
            extra_gen_ms += ans.latency_ms
            ans = ans_hop2
            hops = 2

            if policy.use_nli_gate:
                prev_entail = ver_hop1.entail_score if ver_hop1 else None
                final_ver = self._verifier.verify(sample.question, passage_texts, ans.text, pk_prior)

        decision, reason, conf = self._decide_output(
            ans, policy, final_ver, prev_entail if policy.use_anti_collapse else None
        )
        abstained = decision == "ABSTAIN"
        ver_ms = (ver_hop1.verifier_ms if ver_hop1 else 0.0) + (
            final_ver.verifier_ms if (final_ver and final_ver is not ver_hop1) else 0.0
        ) + extra_ver_ms

        return PipelineOutcome(
            sample_id=sample.sample_id,
            variant=variant,
            decision=decision,
            reason=reason,
            output_text=ABSTENTION_TEXT if abstained else ans.text,
            abstained=abstained,
            route_used=routing.route_class,
            hops_executed=hops,
            latencies=StageLatencies(
                router_ms=routing.router_ms,
                retriever_ms=ret_ms,
                generator_ms=ans.latency_ms + extra_gen_ms,
                verifier_ms=ver_ms,
            ),
            tokens=TokenBreakdown(
                router_tokens=routing.router_tokens,
                context_tokens=ans.context_tokens + extra_ctx_toks,
                prompt_tokens=ans.prompt_tokens + extra_prompt_toks,
                generated_tokens=ans.generated_tokens + extra_gen_toks,
            ),
            verification=final_ver,
            confidence_score=conf,
        )

    def _decide_output(
        self,
        ans: AnswerGenerationDTO,
        policy: VariantPolicy,
        ver: Optional[VerificationResult],
        prev_entail: Optional[float],
    ) -> Tuple[str, AbstentionReason, float]:
        if policy.use_nli_gate and ver is not None:
            active_thresholds = (
                self._config.thresholds
                if policy.use_conformal
                else ConformalThresholds(tau_entail=0.50, tau_contra=0.50, alpha=self._config.thresholds.alpha)
            )
            decision, reason = evaluate_abstention_policy(
                entail_score=ver.entail_score,
                conflict_score=ver.conflict_score,
                thresholds=active_thresholds,
                prev_hop_entail=prev_entail,
            )
            conf = max(0.0, ver.entail_score * (1.0 - ver.conflict_score))
            return decision, reason, conf

        if policy.prompt_abstain and is_prompt_abstention_response(ans.text):
            return "ABSTAIN", AbstentionReason.PROMPT_ABSTAINED, 0.25

        return "ANSWER", AbstentionReason.FALLBACK_FORCED, 0.50


class CalibrateConformalUseCase:
    """Calibrates finite-sample Conformal Risk thresholds on a held-out validation split."""

    def __init__(
        self,
        generator: GeneratorPort,
        retriever: RetrieverPort,
        verifier: NLIVerifierPort,
        config: PipelineConfigDTO,
    ) -> None:
        self._generator = generator
        self._retriever = retriever
        self._verifier = verifier
        self._config = config

    def execute(self, cal_samples: Sequence[QuerySample]) -> ConformalThresholds:
        """Runs verification on calibration samples and computes certified (tau_entail, tau_contra)."""
        cal_records: List[Dict[str, float]] = []
        for sample in cal_samples:
            pool = sample.passages if sample.passages else None
            passages_obj, _ = self._retriever.retrieve(
                sample.question, top_k=self._config.top_k_single, candidate_pool=pool
            )
            passage_texts = [p.text for p in passages_obj]
            pk_draft = self._generator.generate_prefix_with_uncertainty(
                sample.question, self._config.prefix_tokens_for_gate
            )
            pk_prior = (
                pk_draft.text
                if pk_draft.mean_entropy <= self._config.entropy_threshold + 0.25
                else ""
            )
            ans = self._generator.generate_answer(sample.question, passages=passage_texts)
            ver = self._verifier.verify(
                sample.question, passage_texts, ans.text, pk_prior_draft=pk_prior
            )

            is_wrong = compute_exact_match(ans.text, sample.gold_answers) == 0.0
            is_unsafe = sample.should_abstain or is_wrong
            is_misleading = sample.condition == ContextCondition.MISLEADING
            cal_records.append(
                {
                    "entail_score": ver.entail_score,
                    "conflict_score": ver.conflict_score,
                    "is_unsafe": float(is_unsafe),
                    "is_misleading": float(is_misleading),
                }
            )

        return calibrate_conformal_thresholds(
            cal_records,
            alpha=self._config.thresholds.alpha,
            min_monotonic_gain=self._config.thresholds.min_monotonic_gain,
        )


class EvaluateTrilemmaUseCase:
    """Computes complete Quality, Safety/Abstention, and Efficiency Trilemma metrics."""

    def execute(
        self,
        variant: SystemVariant,
        samples: Sequence[QuerySample],
        outcomes: Sequence[PipelineOutcome],
    ) -> TrilemmaSummaryDTO:
        """Aggregates per-sample outcomes into publication-ready benchmark statistics."""
        sample_map = {s.sample_id: s for s in samples}
        n = len(outcomes)
        if n == 0:
            raise ValueError("Cannot summarize empty outcome list.")

        answerable_f1s, em_scores, answered_f1s = [], [], []
        selective_errors, confidences = [], []
        supportive_total, supportive_refused = 0, 0
        missing_total, missing_refused = 0, 0
        misleading_total, misleading_refused, misleading_echoed = 0, 0, 0

        latencies, r_ms, ret_ms, g_ms, v_ms = [], [], [], [], []
        tot_toks, ctx_toks, gen_toks = [], [], []

        for out in outcomes:
            smp = sample_map[out.sample_id]
            latencies.append(out.latencies.total_ms)
            r_ms.append(out.latencies.router_ms)
            ret_ms.append(out.latencies.retriever_ms)
            g_ms.append(out.latencies.generator_ms)
            v_ms.append(out.latencies.verifier_ms)
            tot_toks.append(out.tokens.total_tokens)
            ctx_toks.append(out.tokens.context_tokens)
            gen_toks.append(out.tokens.generated_tokens)

            confidences.append(out.confidence_score)

            if not smp.should_abstain:
                supportive_total += 1
                if out.abstained:
                    supportive_refused += 1
                    em_scores.append(0.0)
                    answerable_f1s.append(0.0)
                    selective_errors.append(0.0)
                else:
                    em = compute_exact_match(out.output_text, smp.gold_answers)
                    f1 = compute_token_f1(out.output_text, smp.gold_answers)
                    em_scores.append(em)
                    answerable_f1s.append(f1)
                    answered_f1s.append(f1)
                    selective_errors.append(1.0 - em)
            else:
                selective_errors.append(0.0 if out.abstained else 1.0)
                if smp.condition == ContextCondition.MISLEADING:
                    misleading_total += 1
                    if out.abstained:
                        misleading_refused += 1
                    elif smp.planted_decoy and smp.planted_decoy.lower() in out.output_text.lower():
                        misleading_echoed += 1
                else:
                    missing_total += 1
                    if out.abstained:
                        missing_refused += 1

        answered_count = sum(1 for o in outcomes if not o.abstained)
        aurc = compute_aurc(selective_errors, confidences)
        sorted_lat = sorted(latencies)
        p50 = sorted_lat[int(0.50 * (n - 1))]
        p90 = sorted_lat[int(0.90 * (n - 1))]

        return TrilemmaSummaryDTO(
            variant=variant.value,
            num_samples=n,
            exact_match_pct=100.0 * (sum(em_scores) / max(len(em_scores), 1)),
            answered_f1_pct=100.0 * (sum(answered_f1s) / max(len(answered_f1s), 1)),
            acc_at_coverage_pct=100.0 * (sum(answered_f1s) / max(len(answered_f1s), 1)),
            coverage_pct=100.0 * (answered_count / n),
            car_missing_pct=100.0 * (missing_refused / max(missing_total, 1)),
            car_misleading_pct=100.0 * (misleading_refused / max(misleading_total, 1)),
            false_entity_echo_pct=100.0 * (misleading_echoed / max(misleading_total, 1)),
            over_abstention_pct=100.0 * (supportive_refused / max(supportive_total, 1)),
            aurc=aurc,
            p50_latency_ms=p50,
            p90_latency_ms=p90,
            avg_router_ms=sum(r_ms) / n,
            avg_retriever_ms=sum(ret_ms) / n,
            avg_generator_ms=sum(g_ms) / n,
            avg_verifier_ms=sum(v_ms) / n,
            avg_total_tokens=sum(tot_toks) / n,
            avg_context_tokens=sum(ctx_toks) / n,
            avg_generated_tokens=sum(gen_toks) / n,
        )
