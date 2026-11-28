"""Cross-Encoder / NLI Adapter implementing NLIVerifierPort."""

import time
from contextlib import contextmanager
from typing import Iterator, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from care_rag.application.ports import NLIVerifierPort
from care_rag.domain.models import EvidencePassage, VerificationResult


class DebertaNLIVerifierAdapter(NLIVerifierPort):
    """NLI verifier detecting Missing vs. Conflicting/Misleading contexts cleanly."""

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
        relevance_keep_min_contra: float = 0.70,
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_id, dtype=dtype)
            .to(self.device)
            .eval()
        )
        # Dynamically inspect id2label (handles both DeBERTa and BART-MNLI label orders)
        label_map = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_idx = label_map["entailment"]
        self.contra_idx = label_map["contradiction"]
        self._keep_max_contra = relevance_keep_min_contra

    @contextmanager
    def _gpu_context(self) -> Iterator[None]:
        """Executes NLI forward pass and flushes unused cached CUDA blocks afterward."""
        try:
            yield
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()

    @staticmethod
    def _clip(text: str, max_chars: int = 850) -> str:
        text = text.strip()
        return text if len(text) <= max_chars else text[:max_chars] + "..."

    @staticmethod
    def _to_claim(question: str, answer: str) -> str:
        clean = answer.strip().rstrip(".")
        low = clean.lower()
        if low in {"yes", "no"}:
            return f"Based on the evidence, the answer is {low} to: {question}"
        return f'The answer to the question "{question}" is {clean}.'

    def _extract_sentence_bridge(
        self, question: str, answer: str, passages: Sequence[str], max_sents: int = 4
    ) -> str:
        """Builds a compact cross-passage evidence bridge prioritizing top matching sentences."""
        import re

        q_toks = set(re.findall(r"[a-z0-9]+", f"{question} {answer}".lower())) - self._STOPWORDS
        cand_sents: List[Tuple[int, int, str]] = []
        for pid, passage in enumerate(passages[:4]):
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

    def _score_batch(self, pairs: Sequence[Tuple[str, str]], batch_size: int = 2) -> List[Tuple[float, float]]:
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
                    max_length=384,
                    return_tensors="pt",
                ).to(self.device)
                with torch.inference_mode():
                    logits = self.model(**encoded).logits
                    probs = F.softmax(logits.float(), dim=-1).cpu()
                for row in probs:
                    results.append((float(row[self.entail_idx].item()), float(row[self.contra_idx].item())))
                del encoded, logits, probs
        return results

    def verify(
        self,
        question: str,
        passages: Sequence[str],
        candidate_answer: str,
        pk_prior_draft: str = "",
    ) -> VerificationResult:
        t0 = time.perf_counter()
        if not passages:
            return VerificationResult(0.0, 0.0, 0.0, 0.0, (time.perf_counter() - t0) * 1000.0)

        with self._gpu_context():
            hypothesis = self._to_claim(question, candidate_answer)
            clipped_passages = [self._clip(p, 850) for p in passages]
            pairs: List[Tuple[str, str]] = [(p, hypothesis) for p in clipped_passages]
            top_two = " ".join(self._clip(p, 580) for p in passages[:2])
            bridge = self._extract_sentence_bridge(question, candidate_answer, passages, max_sents=4)
            pairs.append((top_two, hypothesis))
            pairs.append((bridge or top_two, hypothesis))

            n_p = len(clipped_passages)
            if n_p >= 2:
                rel_hyp = f"This text contains relevant facts to answer: {question}"
                pairs.extend((self._clip(p, 700), rel_hyp) for p in passages)

            scores = self._score_batch(pairs)
            passage_scores = scores[:n_p]
            joint_e, joint_c = scores[n_p]
            bridge_e, bridge_c = scores[n_p + 1]
            rel_scores = scores[n_p + 2 :] if n_p >= 2 else []

            best_p_idx = max(range(n_p), key=lambda i: passage_scores[i][0])
            best_p_e, best_p_c = passage_scores[best_p_idx]

            # Best overall support unit across individual chunks, pairwise joint text, and cross-hop bridge
            unit_candidates = [
                (best_p_e, best_p_c, clipped_passages[best_p_idx]),
                (joint_e, joint_c, top_two),
                (bridge_e, bridge_c, bridge or top_two),
            ]
            entail_score, ck_contra, best_support_text = max(unit_candidates, key=lambda u: u[0])

            # Count independent passages supporting the answer (multi-source consensus)
            corroborating_count = sum(1 for e, c in passage_scores if e >= 0.35 and c < 0.30)

            # Answer-conditioned inter-passage conflict
            inter_contra = 0.0
            relevant_contra_count = 0
            strong_contra_count = 0
            if n_p >= 2:
                for i, (_, c_ans) in enumerate(passage_scores):
                    if i == best_p_idx:
                        continue
                    q_ent, q_con = rel_scores[i]
                    if q_ent >= 0.20 and q_con < 0.45:
                        inter_contra = max(inter_contra, c_ans)
                        if c_ans >= 0.55:
                            relevant_contra_count += 1
                        if q_ent >= 0.25 and c_ans >= 0.85:
                            strong_contra_count += 1

            effective_inter_contra = (
                0.0
                if (
                    corroborating_count >= 2
                    and strong_contra_count == 0
                    and relevant_contra_count < corroborating_count
                )
                else inter_contra
            )

            # PK vs retrieved supporting evidence check
            pk_ck_contra = 0.0
            if pk_prior_draft.strip():
                pk_statement = self._to_claim(question, pk_prior_draft)
                pk_ck_contra = self._score_batch([(self._clip(best_support_text, 900), pk_statement)])[0][1]

        effective_pk_contra = (
            0.0 if (corroborating_count >= 2 and relevant_contra_count == 0) else pk_ck_contra
        )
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
        self, question: str, passages: Sequence[str]
    ) -> Tuple[List[EvidencePassage], float]:
        """CRAG-style lightweight passage filter retaining at least top-3 high-signal chunks."""
        t0 = time.perf_counter()
        if not passages:
            return [], 0.0
        rel_hyp = f"This text contains relevant facts to answer: {question}"
        pairs = [(self._clip(p, 700), rel_hyp) for p in passages]
        scores = self._score_batch(pairs)
        ranked = [
            (EvidencePassage(passage_id=i, text=p, score=e - c), c)
            for i, (p, (e, c)) in enumerate(zip(passages, scores))
        ]
        ranked.sort(key=lambda item: item[0].score, reverse=True)

        kept = [item[0] for item in ranked if item[1] < self._keep_max_contra]
        min_keep = min(len(passages), 4)
        if len(kept) < min_keep:
            seen = {ep.passage_id for ep in kept}
            for item, _ in ranked:
                if item.passage_id not in seen:
                    kept.append(item)
                    seen.add(item.passage_id)
                if len(kept) >= min_keep:
                    break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return kept, elapsed_ms


TransformersNLIVerifierAdapter = DebertaNLIVerifierAdapter
