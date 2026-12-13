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
    is_confident_for_direct_route,
    is_prompt_abstention_response,
    requires_external_lookup,
)

ABSTENTION_TEXT = (
    "⊥ Insufficient verified evidence: the retrieved sources do not reliably support an answer."
)


def _select_pk_prior(
    policy: VariantPolicy,
    question: str,
    prefix_text: str,
    mean_entropy: float,
    mean_margin: float,
    config: PipelineConfigDTO,
) -> str:
    """
    Keeps PK prior unconditionally for SABER-Lite or only when:
      1. Draft entropy is below calibration cutoff, AND
      2. If lookup guard is active, the query does not require external date/comparative lookup.
    """
    if not policy.use_pk_ck_conflict or not prefix_text.strip():
        return ""
    if not policy.use_routing:
        return prefix_text
    if policy.use_lookup_guard and requires_external_lookup(question):
        return ""
    if mean_entropy <= 0.25 and mean_margin >= 3.00:
        return prefix_text
    return ""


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
        allow_direct = not (policy.use_lookup_guard and requires_external_lookup(question))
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
        if policy.use_true_flare:
            return self._run_true_flare_path(sample, variant, policy)
        if policy.use_saber_probe:
            return self._run_saber_probe_path(sample, variant, policy)
        if policy.use_true_crag:
            return self._run_true_crag_path(sample, variant, policy)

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

    def _run_true_flare_path(
        self,
        sample: QuerySample,
        variant: SystemVariant,
        policy: VariantPolicy,
    ) -> PipelineOutcome:
        """
        Faithful FLARE (Jiang et al., EMNLP 2023): generates candidate sentence,
        checks per-token probability against theta, retrieves on low-prob spans,
        and regenerates with retrieved evidence.
        """
        draft, tok_probs = self._generator.generate_with_token_probs(
            sample.question, passages=[], max_new_tokens=24
        )
        probs = [p for _, p in tok_probs] or [1.0]
        min_prob = min(probs)
        low_terms = [
            tok.strip() for tok, p in tok_probs if p < self._config.flare_prob_threshold and tok.strip()
        ]
        if not low_terms and min_prob >= self._config.flare_prob_threshold:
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
                confidence_score=min_prob,
            )

        pool = sample.passages if sample.passages else None
        query = f"{sample.question} {' '.join(low_terms[:6])}".strip()
        passages_obj, ret_ms = self._retriever.retrieve(
            query, top_k=policy.top_k, candidate_pool=pool
        )
        ans, regen_probs = self._generator.generate_with_token_probs(
            sample.question, passages=[p.text for p in passages_obj], max_new_tokens=20
        )
        final_min_p = min([p for _, p in regen_probs] or [0.5])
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
            confidence_score=final_min_p,
        )

    def _run_true_crag_path(
        self,
        sample: QuerySample,
        variant: SystemVariant,
        policy: VariantPolicy,
    ) -> PipelineOutcome:
        """
        Faithful CRAG (Yan et al., 2024/2026): grades initial retrieval into
        {CORRECT, AMBIGUOUS, INCORRECT}, applies decompose-then-recompose strip filtering,
        and performs corrective query-rewrite corpus fallback on AMBIGUOUS/INCORRECT.
        """
        pool = sample.passages if sample.passages else None
        passages_obj, ret_ms = self._retriever.retrieve(
            sample.question, top_k=policy.top_k, candidate_pool=pool
        )
        passage_texts = [p.text for p in passages_obj]

        action, refined, ver_ms = self._verifier.crag_evaluate_and_refine(
            sample.question,
            passage_texts,
            upper_threshold=self._config.crag_upper_threshold,
            lower_threshold=self._config.crag_lower_threshold,
        )

        extra_gen_ms = 0.0
        extra_prompt_toks = 0
        hops = 1
        final_passages = refined

        if action in ("INCORRECT", "AMBIGUOUS"):
            sub_q, sub_toks, sub_ms = self._generator.generate_followup_query(
                sample.question, passage_texts
            )
            extra_gen_ms += sub_ms
            extra_prompt_toks += sub_toks
            ext_objs, ext_ret_ms = self._retriever.retrieve(
                sub_q, top_k=policy.top_k, candidate_pool=pool
            )
            ret_ms += ext_ret_ms
            hops = 2 if pool is None else 1
            ext_texts = [p.text for p in ext_objs]
            if action == "INCORRECT":
                _, ext_refined, ver2_ms = self._verifier.crag_evaluate_and_refine(
                    sample.question,
                    ext_texts,
                    upper_threshold=self._config.crag_upper_threshold,
                    lower_threshold=self._config.crag_lower_threshold,
                )
                ver_ms += ver2_ms
                final_passages = ext_refined if ext_refined else ext_texts[:2]
            else:
                final_passages = list(dict.fromkeys(refined + ext_texts[:2]))

        if not final_passages:
            final_passages = passage_texts[:2]

        ans = self._generator.generate_answer(
            sample.question, passages=final_passages, allow_prompt_abstention=False
        )
        conf = 0.85 if action == "CORRECT" else (0.55 if action == "AMBIGUOUS" else 0.25)
        return PipelineOutcome(
            sample_id=sample.sample_id,
            variant=variant,
            decision="ANSWER",
            reason=AbstentionReason.FALLBACK_FORCED,
            output_text=ans.text,
            abstained=False,
            route_used=RouteClass.C1_SINGLE_HOP,
            hops_executed=hops,
            latencies=StageLatencies(
                retriever_ms=ret_ms,
                generator_ms=ans.latency_ms + extra_gen_ms,
                verifier_ms=ver_ms,
            ),
            tokens=TokenBreakdown(
                context_tokens=ans.context_tokens,
                prompt_tokens=ans.prompt_tokens + extra_prompt_toks,
                generated_tokens=ans.generated_tokens,
            ),
            confidence_score=conf,
        )

    def _run_saber_probe_path(
        self,
        sample: QuerySample,
        variant: SystemVariant,
        policy: VariantPolicy,
    ) -> PipelineOutcome:
        """
        Faithful SABER 4-cell arbitrator (Zhu et al., arXiv:2605.18792):
        generates independent PK and CK candidate answers, predicts (P(pk), P(ck))
        from query hidden state, and selects {C00: Abstain, C10: PK, C01/C11: CK}.
        """
        pool = sample.passages if sample.passages else None
        passages_obj, ret_ms = self._retriever.retrieve(
            sample.question, top_k=policy.top_k, candidate_pool=pool
        )
        passage_texts = [p.text for p in passages_obj]

        pk_ans = self._generator.generate_answer(sample.question, passages=[])
        ck_ans = self._generator.generate_answer(sample.question, passages=passage_texts)

        beliefs = self._generator.predict_saber_beliefs(sample.question, passage_texts)
        if beliefs is None:
            # Fallback if probe wasn't fitted
            return PipelineOutcome(
                sample_id=sample.sample_id,
                variant=variant,
                decision="ANSWER",
                reason=AbstentionReason.VERIFIED_GROUNDED,
                output_text=ck_ans.text,
                abstained=False,
                route_used=RouteClass.C1_SINGLE_HOP,
                hops_executed=1,
                latencies=StageLatencies(
                    retriever_ms=ret_ms, generator_ms=pk_ans.latency_ms + ck_ans.latency_ms
                ),
                tokens=TokenBreakdown(
                    context_tokens=ck_ans.context_tokens,
                    prompt_tokens=pk_ans.prompt_tokens + ck_ans.prompt_tokens,
                    generated_tokens=pk_ans.generated_tokens + ck_ans.generated_tokens,
                ),
                confidence_score=0.50,
            )

        p_pk, p_ck = beliefs
        tau = 0.50
        if p_pk < tau and p_ck < tau:
            decision, reason, out_txt, abstained = (
                "ABSTAIN",
                AbstentionReason.INSUFFICIENT_EVIDENCE,
                ABSTENTION_TEXT,
                True,
            )
            conf = max(p_pk, p_ck)
        elif p_pk >= tau and p_ck < tau:
            decision, reason, out_txt, abstained = (
                "ANSWER",
                AbstentionReason.PARAMETRIC_CONFIDENT,
                pk_ans.text,
                False,
            )
            conf = p_pk
        else:
            decision, reason, out_txt, abstained = (
                "ANSWER",
                AbstentionReason.VERIFIED_GROUNDED,
                ck_ans.text,
                False,
            )
            conf = max(p_pk, p_ck)

        return PipelineOutcome(
            sample_id=sample.sample_id,
            variant=variant,
            decision=decision,
            reason=reason,
            output_text=out_txt,
            abstained=abstained,
            route_used=RouteClass.C1_SINGLE_HOP,
            hops_executed=1,
            latencies=StageLatencies(
                retriever_ms=ret_ms,
                generator_ms=pk_ans.latency_ms + ck_ans.latency_ms,
            ),
            tokens=TokenBreakdown(
                context_tokens=ck_ans.context_tokens,
                prompt_tokens=pk_ans.prompt_tokens + ck_ans.prompt_tokens,
                generated_tokens=pk_ans.generated_tokens + ck_ans.generated_tokens,
            ),
            confidence_score=conf,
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
            keep_floor = (
                min(len(passage_texts), 4)
                if routing.route_class == RouteClass.C2_MULTI_HOP
                else None
            )
            filtered, f_ms = self._verifier.score_passage_relevance(
                sample.question, passage_texts, min_keep=keep_floor
            )
            extra_ver_ms += f_ms
            passage_texts = [p.text for p in filtered]

        pk_prior = ""
        if policy.use_pk_ck_conflict:
            if routing.pk_prefix_draft:
                pk_prior = _select_pk_prior(
                    policy,
                    sample.question,
                    routing.pk_prefix_draft,
                    routing.mean_entropy,
                    routing.mean_margin,
                    self._config,
                )
            else:
                pk_draft = self._generator.generate_prefix_with_uncertainty(
                    sample.question, self._config.prefix_tokens_for_gate
                )
                pk_prior = _select_pk_prior(
                    policy,
                    sample.question,
                    pk_draft.text,
                    pk_draft.mean_entropy,
                    pk_draft.mean_margin,
                    self._config,
                )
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
            and ver_hop1.entail_score >= max(0.65, self._config.thresholds.tau_entail + 0.08)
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
            hop1_anchor = [passage_texts[0]] if passage_texts else []
            hop2_txts = [p.text for p in hop2_objs]
            if policy.filter_passages and hop2_objs:
                filtered_h2, f2_ms = self._verifier.score_passage_relevance(
                    sub_q, hop2_txts, min_keep=min(len(hop2_txts), 2)
                )
                extra_ver_ms += f2_ms
                if filtered_h2:
                    hop2_txts = [p.text for p in filtered_h2]
            merged = list(dict.fromkeys(hop1_anchor + hop2_txts[:2] + passage_texts[1:] + hop2_txts[2:]))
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
        """Runs calibration-aligned verification and fits Conformal + SABER thresholds."""
        cal_records: List[Dict[str, float]] = []
        saber_hidden: List[List[float]] = []
        saber_ypk: List[int] = []
        saber_yck: List[int] = []
        care_policy = VARIANT_POLICIES[SystemVariant.CARE_RAG]

        for idx, sample in enumerate(cal_samples, 1):
            raw_cls = self._generator.classify_complexity(sample.question)
            route = (
                raw_cls[0]
                if (isinstance(raw_cls, tuple) and raw_cls and isinstance(raw_cls[0], RouteClass))
                else RouteClass.C1_SINGLE_HOP
            )
            if route == RouteClass.C0_DIRECT:
                route = RouteClass.C1_SINGLE_HOP

            top_k = (
                self._config.top_k_multi
                if route == RouteClass.C2_MULTI_HOP
                else self._config.top_k_single
            )
            pool = sample.passages if sample.passages else None
            passages_obj, _ = self._retriever.retrieve(
                sample.question, top_k=top_k, candidate_pool=pool
            )
            passage_texts = [p.text for p in passages_obj]
            keep_floor = (
                min(len(passage_texts), 4) if route == RouteClass.C2_MULTI_HOP else None
            )
            filtered, _ = self._verifier.score_passage_relevance(
                sample.question, passage_texts, min_keep=keep_floor
            )
            passage_texts = [p.text for p in filtered] if filtered else passage_texts

            pk_draft = self._generator.generate_prefix_with_uncertainty(
                sample.question, self._config.prefix_tokens_for_gate
            )
            pk_prior = _select_pk_prior(
                care_policy,
                sample.question,
                pk_draft.text,
                pk_draft.mean_entropy,
                pk_draft.mean_margin,
                self._config,
            )
            ans = self._generator.generate_answer(sample.question, passages=passage_texts)
            ver = self._verifier.verify(
                sample.question, passage_texts, ans.text, pk_prior_draft=pk_prior
            )

            if (
                care_policy.use_multi_hop
                and route == RouteClass.C2_MULTI_HOP
                and self._config.max_hops > 1
                and not (ver.entail_score >= 0.70 and ver.conflict_score < 0.35)
            ):
                sub_q, _, _ = self._generator.generate_followup_query(
                    sample.question, passage_texts
                )
                hop2_objs, _ = self._retriever.retrieve(
                    sub_q, top_k=self._config.top_k_single, candidate_pool=pool
                )
                hop1_anchor = [passage_texts[0]] if passage_texts else []
                hop2_txts = [p.text for p in hop2_objs]
                if care_policy.filter_passages and hop2_objs:
                    filtered_h2, _ = self._verifier.score_passage_relevance(
                        sub_q, hop2_txts, min_keep=min(len(hop2_txts), 2)
                    )
                    if filtered_h2:
                        hop2_txts = [p.text for p in filtered_h2]
                merged = list(dict.fromkeys(hop1_anchor + hop2_txts[:2] + passage_texts[1:] + hop2_txts[2:]))
                passage_texts = merged[: self._config.top_k_multi]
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

            # Collect behavior labels for SABER hidden-state probe if adapter supports it
            try:
                vec = self._generator.extract_hidden_states(sample.question, passages=())
                pk_ok = 1 if (not sample.should_abstain and compute_exact_match(pk_draft.text, sample.gold_answers) == 1.0) else 0
                ck_ok = 1 if (not sample.should_abstain and not is_wrong) else 0
                saber_hidden.append(vec)
                saber_ypk.append(pk_ok)
                saber_yck.append(ck_ok)
            except NotImplementedError:
                pass
            if idx % 25 == 0 or idx == len(cal_samples):
                print(f"  [Calibrate] {idx}/{len(cal_samples)} processed", flush=True)

        saber_probe = getattr(self._generator, "saber_probe", None)
        if saber_probe is not None and saber_hidden:
            saber_probe.fit(saber_hidden, saber_ypk, saber_yck)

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
