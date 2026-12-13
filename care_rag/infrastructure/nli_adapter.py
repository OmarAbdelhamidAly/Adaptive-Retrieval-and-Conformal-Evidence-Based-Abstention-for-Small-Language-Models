"""Cross-Encoder NLI & CRAG Relevance Adapter implementing NLIVerifierPort."""

import re
import time
from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from care_rag.application.ports import NLIVerifierPort
from care_rag.domain.models import EvidencePassage, VerificationResult
from care_rag.domain.rules import (
    compute_exact_match,
    compute_token_f1,
    is_comparative_binary_query,
    normalize_text,
)


def extract_strips_from_passage(passage: str, group_size: int = 2) -> List[str]:
    """
    CRAG-style sentence-level decompose step (Yan et al., 2024/2026):
    splits a passage into clean overlapping/grouped sentence strips so noisy distractors
    can be pruned without discarding valid evidence sentences.
    """
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage.strip()) if s.strip()]
    if not parts:
        return [passage.strip()] if passage.strip() else []
    if len(parts) <= group_size:
        return [" ".join(parts)]
    strips: List[str] = []
    for i in range(0, len(parts), group_size):
        chunk = " ".join(parts[i : i + group_size])
        if chunk:
            strips.append(chunk)
    return strips


class DebertaNLIVerifierAdapter(NLIVerifierPort):
    """Lightweight FP16 Cross-Encoder/Sequence NLI & Relevance verifier for 8 GB local execution."""

    _STOPWORDS = frozenset(
        {
            "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
            "was", "were", "are", "is", "the", "a", "an", "of", "in", "on", "at",
            "to", "for", "and", "or", "by", "with", "from", "that", "this", "did",
            "does", "do", "same", "held", "has", "have", "had", "be", "been",
        }
    )

    def __init__(
        self,
        model_id: str = "facebook/bart-large-mnli",
        relevance_keep_min_contra: float = 0.60,
        relevance_min_keep: int = 2,
        offload_to_cpu: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._offload_to_cpu = bool(offload_to_cpu and self.device == "cuda")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        load_target = "cpu" if self._offload_to_cpu else self.device
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_id, dtype=dtype)
            .to(load_target)
            .eval()
        )
        label_map = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_idx = label_map["entailment"]
        self.contra_idx = label_map["contradiction"]
        self._keep_max_contra = relevance_keep_min_contra
        self._min_keep = relevance_min_keep

    @contextmanager
    def _gpu_context(self) -> Iterator[None]:
        """Executes NLI forward pass and releases unused CUDA cache blocks."""
        if self._offload_to_cpu:
            self.model.to("cuda")
        try:
            yield
        finally:
            if self._offload_to_cpu:
                self.model.to("cpu")
            if self.device == "cuda":
                torch.cuda.empty_cache()

    @staticmethod
    def _clip(text: str, max_chars: int = 900) -> str:
        text = text.strip()
        return text if len(text) <= max_chars else text[:max_chars] + "..."

    @staticmethod
    def _to_claim(question: str, answer: str) -> str:
        clean = answer.strip().rstrip(".")
        low = clean.lower()
        if low in {"yes", "no"}:
            return f"Based on the evidence, the answer is {low} to: {question}"
        if low.startswith(("yes,", "yes ")):
            return f"Based on the evidence, the answer is yes to: {question}"
        if low.startswith(("no,", "no ")):
            return f"Based on the evidence, the answer is no to: {question}"
        toks = low.split()
        if len(toks) >= 4 and any(
            v in toks[1:]
            for v in (
                "is", "was", "are", "were", "died", "born", "won", "directed",
                "wrote", "founded", "created", "came", "has", "have", "had",
            )
        ):
            return f"{clean}."
        q_clean = question.strip().rstrip("?").strip()
        wh_match = re.match(
            r"^(?:who|what(?:\s+(?:year|date|city|country|company|person|team|language|currency|religion|author|director|actor|singer|president|prime\s+minister|governor|monarch|dynasty))?|which(?:\s+[a-zA-Z\-]+){0,3})\s+(is|was|are|were|won|directed|wrote|founded|created|composed|died|came|happened|became|played|starred|lies|sits|built|discovered|invented|started|began|ended|holds|held)\s+(.+)$",
            q_clean,
            flags=re.IGNORECASE,
        )
        if wh_match:
            verb, rest = wh_match.group(1), wh_match.group(2).strip()
            rest_words = rest.split()
            dangling = {"from", "in", "on", "at", "by", "for", "to", "with", "of", "about"}
            if rest_words and rest_words[-1].lower() not in dangling and not ("," in rest and " or " in rest.lower()):
                return f"{clean} {verb} {rest}."
        return f'The answer to the question "{question}" is {clean}.'

    def _extract_sentence_bridge(
        self, question: str, answer: str, passages: Sequence[str], max_sents: int = 4
    ) -> str:
        """Builds a compact cross-passage evidence bridge prioritizing top matching sentences."""
        q_toks = set(re.findall(r"[a-z0-9]+", f"{question} {answer}".lower())) - self._STOPWORDS
        cand_sents: List[Tuple[int, int, str]] = []
        for pid, passage in enumerate(passages[:5]):
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if len(s.strip()) > 10]
            if not sents:
                sents = [self._clip(passage, 280)]
            scored = []
            for sent in sents:
                s_toks = set(re.findall(r"[a-z0-9]+", sent.lower())) - self._STOPWORDS
                scored.append((len(q_toks & s_toks), sent))
            scored.sort(key=lambda item: item[0], reverse=True)
            for ov, sent in scored[:2]:
                cand_sents.append((ov, pid, sent))

        cand_sents.sort(key=lambda item: item[0], reverse=True)
        chosen: List[str] = []
        seen_pids = set()
        for _, pid, sent in cand_sents:
            if pid not in seen_pids:
                chosen.append(sent)
                seen_pids.add(pid)
            if len(chosen) >= max_sents:
                break
        for _, _, sent in cand_sents:
            if sent not in chosen and len(chosen) < max_sents:
                chosen.append(sent)
        return " ".join(chosen)

    def _score_batch(
        self, pairs: Sequence[Tuple[str, str]], batch_size: int = 8
    ) -> List[Tuple[float, float]]:
        if not pairs:
            return []
        results: List[Tuple[float, float]] = []
        with self._gpu_context():
            for start in range(0, len(pairs), batch_size):
                chunk = pairs[start : start + batch_size]
                premises = [p for p, _ in chunk]
                hypotheses = [h for _, h in chunk]
                encoded = self.tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                with torch.inference_mode():
                    logits = self.model(**encoded).logits
                    probs = F.softmax(logits.float(), dim=-1).cpu()
                for row in probs:
                    results.append(
                        (float(row[self.entail_idx].item()), float(row[self.contra_idx].item()))
                    )
                del encoded, logits, probs
        return results

    def verify(
        self,
        question: str,
        passages: Sequence[str],
        candidate_answer: str,
        pk_prior_draft: str = "",
    ) -> VerificationResult:
        """
        Three-way NLI Knowledge Arbitration Calculus:
          1. Passage / Multi-Hop Bridge -> Candidate Entailment
          2. Relevance-Gated Inter-Evidence Contradiction (direct premise-to-premise check)
          3. Entropy-Gated Parametric Prior (PK) vs. Grounded Contextual Evidence (CK)
        """
        t0 = time.perf_counter()
        if not passages:
            return VerificationResult(0.0, 0.0, 0.0, 0.0, (time.perf_counter() - t0) * 1000.0)

        with self._gpu_context():
            hypothesis = self._to_claim(question, candidate_answer)
            clipped_passages = [self._clip(p, 1100) for p in passages]
            pairs: List[Tuple[str, str]] = [(p, hypothesis) for p in clipped_passages]
            top_two = " ".join(self._clip(p, 700) for p in passages[:2])
            top_four = " ".join(self._clip(p, 480) for p in passages[:4])
            bridge = self._extract_sentence_bridge(question, candidate_answer, passages, max_sents=4)
            pairs.append((top_two, hypothesis))
            pairs.append((top_four, hypothesis))
            pairs.append((bridge or top_two, hypothesis))

            n_p = len(clipped_passages)
            if n_p >= 2:
                rel_hyp = f"This text provides facts needed to answer: {question}"
                pairs.extend((self._clip(p, 700), rel_hyp) for p in passages)

            scores = self._score_batch(pairs)
            passage_scores = scores[:n_p]
            joint_e, joint_c = scores[n_p]
            four_e, four_c = scores[n_p + 1]
            bridge_e, bridge_c = scores[n_p + 2]
            rel_scores = scores[n_p + 3 :] if n_p >= 2 else []

            best_p_idx = max(range(n_p), key=lambda i: passage_scores[i][0])
            best_p_e, best_p_c = passage_scores[best_p_idx]

            unit_candidates = [
                (best_p_e, best_p_c, clipped_passages[best_p_idx]),
                (joint_e, joint_c, top_two),
                (four_e, four_c, top_four),
                (bridge_e, bridge_c, bridge or top_two),
            ]
            entail_score, ck_contra, best_support_text = max(unit_candidates, key=lambda u: u[0])

            corroborating_count = sum(1 for e, c in passage_scores if e >= 0.40 and c < 0.30)

            # Strictly verify inter-passage conflict ONLY when best_p directly entails an entity/claim
            # and not on multi-entity comparative binary questions (where differing entities prove Yes/No).
            inter_contra = 0.0
            direct_conflict_pairs: List[Tuple[str, str]] = []
            direct_ans_contras: List[float] = []
            is_comp_q = is_comparative_binary_query(question)
            if n_p >= 2 and best_p_e >= 0.55 and not is_comp_q:
                for i, (e_ans, c_ans) in enumerate(passage_scores):
                    if i == best_p_idx:
                        continue
                    q_ent, q_con = rel_scores[i]
                    if q_ent >= 0.50 and q_con < 0.30 and e_ans < 0.35:
                        direct_conflict_pairs.append(
                            (clipped_passages[best_p_idx], clipped_passages[i])
                        )
                        direct_ans_contras.append(c_ans)

                if direct_conflict_pairs:
                    pair_res = self._score_batch(direct_conflict_pairs)
                    for (_, p2p_contra), c_ans in zip(pair_res, direct_ans_contras):
                        inter_contra = max(inter_contra, min(c_ans, p2p_contra))

            effective_inter_contra = (
                0.0
                if (corroborating_count >= 2 and best_p_e >= 0.70)
                else inter_contra
            )

            # PK vs retrieved supporting evidence check (skip if PK matches candidate answer or consensus holds)
            pk_ck_contra = 0.0
            if pk_prior_draft.strip():
                pk_norm = normalize_text(pk_prior_draft)
                ans_norm = normalize_text(candidate_answer)
                neg_mismatch = ("not" in pk_norm.split()) != ("not" in ans_norm.split())
                yn_mismatch = (
                    bool(pk_norm and ans_norm)
                    and pk_norm.split()[0] in {"yes", "no"}
                    and ans_norm.split()[0] in {"yes", "no"}
                    and pk_norm.split()[0] != ans_norm.split()[0]
                )
                pk_agrees = (
                    not neg_mismatch
                    and not yn_mismatch
                    and bool(pk_norm and ans_norm)
                    and (
                        compute_exact_match(candidate_answer, [pk_prior_draft]) >= 1.0
                        or compute_exact_match(pk_prior_draft, [candidate_answer]) >= 1.0
                        or compute_token_f1(candidate_answer, [pk_prior_draft]) >= 0.70
                    )
                )
                if not pk_agrees:
                    pk_statement = self._to_claim(question, pk_prior_draft)
                    pk_e, pk_c = self._score_batch([(self._clip(best_support_text, 900), pk_statement)])[0]
                    # Only count contradiction if PK clearly disagrees and is not entailed
                    pk_ck_contra = pk_c if pk_e < 0.35 else 0.0

        effective_pk_contra = 0.0 if corroborating_count >= 2 else pk_ck_contra
        conflict_score = max(ck_contra, effective_inter_contra, effective_pk_contra)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return VerificationResult(
            entail_score=min(1.0, max(0.0, entail_score)),
            conflict_score=min(1.0, max(0.0, conflict_score)),
            pk_ck_conflict=min(1.0, max(0.0, pk_ck_contra)),
            inter_chunk_conflict=min(1.0, max(0.0, inter_contra)),
            verifier_ms=elapsed_ms,
        )

    def score_passage_relevance(
        self,
        question: str,
        passages: Sequence[str],
        min_keep: Optional[int] = None,
    ) -> Tuple[List[EvidencePassage], float]:
        """Filters low-relevance/contradictory distractors while honoring min_keep floor."""
        t0 = time.perf_counter()
        if not passages:
            return [], 0.0
        rel_hyp = f"This text provides facts needed to answer: {question}"
        pairs = [(self._clip(p, 700), rel_hyp) for p in passages]
        scores = self._score_batch(pairs)
        ranked = [
            (EvidencePassage(passage_id=i, text=p, score=e - c), e, c)
            for i, (p, (e, c)) in enumerate(zip(passages, scores))
        ]
        ranked.sort(key=lambda item: item[0].score, reverse=True)

        floor = min(len(passages), self._min_keep if min_keep is None else min_keep)
        # Keep passages with positive/reasonable relevance or low contradiction
        kept = [
            ep for ep, e, c in ranked if (c < self._keep_max_contra and (e - c) > -0.35)
        ]
        if len(kept) < floor:
            seen = {ep.passage_id for ep in kept}
            for ep, _, _ in ranked:
                if ep.passage_id not in seen:
                    kept.append(ep)
                    seen.add(ep.passage_id)
                if len(kept) >= floor:
                    break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return kept, elapsed_ms

    def crag_evaluate_and_refine(
        self,
        question: str,
        passages: Sequence[str],
        upper_threshold: float = 0.20,
        lower_threshold: float = -0.35,
    ) -> Tuple[str, List[str], float]:
        """
        Faithful CRAG 3-action evaluator + decompose-recompose strip filter:
        Returns (action in {'CORRECT','AMBIGUOUS','INCORRECT'}, refined_strips, ms).
        """
        t0 = time.perf_counter()
        if not passages:
            return "INCORRECT", [], 0.0

        rel_hyp = f"This text provides facts needed to answer: {question}"
        psg_scores = self._score_batch([(self._clip(p, 700), rel_hyp) for p in passages])
        rel_margins = [e - c for e, c in psg_scores]

        if any(s >= upper_threshold for s in rel_margins):
            action = "CORRECT"
        elif any(s >= lower_threshold for s in rel_margins):
            action = "AMBIGUOUS"
        else:
            action = "INCORRECT"

        if action == "INCORRECT":
            return action, [], (time.perf_counter() - t0) * 1000.0

        strips: List[str] = []
        for p, margin in zip(passages, rel_margins):
            if margin >= lower_threshold:
                strips.extend(extract_strips_from_passage(p, group_size=2))
        if not strips:
            strips = [s for p in passages[:2] for s in extract_strips_from_passage(p, group_size=2)]

        strip_scores = self._score_batch([(self._clip(st, 500), rel_hyp) for st in strips])
        scored_strips = sorted(
            [(st, e - c) for st, (e, c) in zip(strips, strip_scores)],
            key=lambda item: item[1],
            reverse=True,
        )
        refined = [st for st, sc in scored_strips[:6] if sc > lower_threshold]
        if not refined and scored_strips:
            refined = [scored_strips[0][0]]
        return action, refined, (time.perf_counter() - t0) * 1000.0


TransformersNLIVerifierAdapter = DebertaNLIVerifierAdapter
