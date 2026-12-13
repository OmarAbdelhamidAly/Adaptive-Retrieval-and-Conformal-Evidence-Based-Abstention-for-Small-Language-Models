"""LLM Generator Adapter supporting Qwen2.5, Llama-3.2, FLARE probs, and SABER probes."""

import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from care_rag.application.dto import AnswerGenerationDTO, PrefixGenerationDTO
from care_rag.application.ports import GeneratorPort
from care_rag.domain.models import RouteClass
from care_rag.infrastructure.complexity_router import AdaptiveComplexityRouter

_COMPLEXITY_PROMPT = (
    "Classify retrieval need as [C0] (well-known single fact), [C1] (single-passage lookup), or [C2] (multi-hop chaining multiple facts or comparison).\n"
    "Question: What is the capital city of France?\nAnswer: [C0]\n"
    "Question: Who won the Best Director Oscar at the 2020 ceremony?\nAnswer: [C1]\n"
    "Question: Were Scott Derrickson and Ed Wood of the same nationality?\nAnswer: [C2]\n"
    "Question: What position was held by the actress who played Corliss Archer in Kiss and Tell?\nAnswer: [C2]\n"
    "Question: {question}\nAnswer:"
)


class SABERProbeArbitrator:
    """
    Faithful SABER 4-cell predictor (Zhu et al., arXiv:2605.18792):
    fits two regularized binary logistic probes on query-only mid-layer hidden states
    to predict (P(pk_correct), P(ck_correct)) and drive {C00, C01, C10, C11}.
    """

    def __init__(self, threshold: float = 0.50) -> None:
        self.threshold = threshold
        self.scaler: Optional[StandardScaler] = None
        self.head_pk: Optional[LogisticRegression] = None
        self.head_ck: Optional[LogisticRegression] = None

    @property
    def is_fitted(self) -> bool:
        return self.scaler is not None and self.head_pk is not None and self.head_ck is not None

    def fit(
        self,
        hidden_states: Sequence[Sequence[float]],
        y_pk: Sequence[int],
        y_ck: Sequence[int],
    ) -> None:
        if not hidden_states or len(hidden_states) < 6:
            return
        X = np.asarray(hidden_states, dtype=np.float32)
        yp = np.asarray(y_pk, dtype=int)
        yc = np.asarray(y_ck, dtype=int)
        if len(np.unique(yp)) < 2 or len(np.unique(yc)) < 2:
            return
        self.scaler = StandardScaler()
        Xs = self.scaler.fit_transform(X)
        self.head_pk = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=42)
        self.head_ck = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=42)
        self.head_pk.fit(Xs, yp)
        self.head_ck.fit(Xs, yc)

    def predict(self, hidden_vec: Sequence[float]) -> Optional[Tuple[float, float]]:
        if not self.is_fitted:
            return None
        X = np.asarray([hidden_vec], dtype=np.float32)
        Xs = self.scaler.transform(X)
        p_pk = float(self.head_pk.predict_proba(Xs)[0, 1])
        p_ck = float(self.head_ck.predict_proba(Xs)[0, 1])
        return p_pk, p_ck


class QwenGeneratorAdapter(GeneratorPort):
    """Generic HuggingFace CausalLM adapter (Qwen2.5 / Llama-3.2 / Phi-3.5) with probes & logit telemetry."""

    def __init__(
        self,
        model_id: str = "unsloth/qwen2.5-3b-instruct-unsloth-bnb-4bit",
        max_passage_chars: int = 650,
        router_dir: str = ".data_cache/adaptive_router_distilbert",
    ) -> None:
        self.model_id = model_id
        self.max_passage_chars = max_passage_chars
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: Dict[str, object] = {"device_map": "auto" if self.device == "cuda" else None}
        if "4bit" not in model_id.lower() and "bnb" not in model_id.lower():
            load_kwargs["dtype"] = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).eval()
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None
        self.model.generation_config.max_length = None

        self.complexity_router = AdaptiveComplexityRouter(model_dir=router_dir)
        self.saber_probe = SABERProbeArbitrator()
        num_layers = int(getattr(self.model.config, "num_hidden_layers", 24))
        self._mid_layer_idx = max(1, num_layers // 2)

    def _encode_chat(self, user_content: str, system_content: Optional[str] = None):
        messages = []
        if system_content:
            messages.append({"role": "system", "content": system_content})
        messages.append({"role": "user", "content": user_content})
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            if system_content:
                messages = [{"role": "user", "content": f"{system_content}\n\n{user_content}"}]
                rendered = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                rendered = user_content
        return self.tokenizer([rendered], return_tensors="pt").to(self.device)

    def _clip_passage(self, text: str) -> str:
        if len(text) <= self.max_passage_chars:
            return text
        return text[: self.max_passage_chars].rsplit(" ", 1)[0] + "..."

    def generate_prefix_with_uncertainty(
        self, question: str, max_new_tokens: int = 12
    ) -> PrefixGenerationDTO:
        inputs = self._encode_chat(f"Answer concisely in one short phrase: {question}")
        prompt_tokens = int(inputs.input_ids.shape[1])

        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if outputs.scores:
            scores_t = torch.stack(outputs.scores, dim=0).squeeze(1).float()
            probs_t = F.softmax(scores_t, dim=-1)
            mean_entropy = float(
                (-(probs_t * torch.log(probs_t.clamp(min=1e-9))).sum(dim=-1)).mean().item()
            )
            top2_t = torch.topk(scores_t, k=2, dim=-1).values
            mean_margin = float((top2_t[:, 0] - top2_t[:, 1]).mean().item())
        else:
            mean_entropy, mean_margin = 0.0, 0.0

        gen_ids = outputs.sequences[0][prompt_tokens:].cpu()
        draft = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        gen_len = int(len(gen_ids))
        del outputs, inputs
        return PrefixGenerationDTO(
            text=draft,
            mean_entropy=mean_entropy,
            mean_margin=mean_margin,
            prompt_tokens=prompt_tokens,
            generated_tokens=gen_len,
            latency_ms=elapsed_ms,
        )

    def classify_complexity(self, question: str) -> Tuple[RouteClass, int, float]:
        if self.complexity_router.is_ready:
            return self.complexity_router.predict(question)

        inputs = self._encode_chat(_COMPLEXITY_PROMPT.format(question=question))
        prompt_tokens = int(inputs.input_ids.shape[1])

        t0 = time.perf_counter()
        with torch.inference_mode():
            seq = self.model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = seq[0][prompt_tokens:].cpu()
        raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        gen_len = int(len(gen_ids))
        del seq, inputs
        match = re.search(r"(C0|C1|C2)", raw)
        route = RouteClass(match.group(1)) if match else RouteClass.C1_SINGLE_HOP
        return route, prompt_tokens + gen_len, elapsed_ms

    def generate_answer(
        self,
        question: str,
        passages: Sequence[str],
        allow_prompt_abstention: bool = False,
    ) -> AnswerGenerationDTO:
        clipped = [self._clip_passage(p) for p in passages]
        context_str = "\n".join(f"[{i+1}] {p}" for i, p in enumerate(clipped))
        context_tokens = self.count_tokens(context_str) if context_str else 0

        if not clipped:
            if allow_prompt_abstention:
                instruction = (
                    "Answer concisely in a short phrase (1-8 words). "
                    "If you do not know the answer with confidence, respond ONLY with: 'I don't know.'\n"
                    f"Question: {question}\nAnswer:"
                )
            else:
                instruction = (
                    f"Answer the question concisely in a short phrase (1-8 words).\nQuestion: {question}\nAnswer:"
                )
        elif allow_prompt_abstention:
            instruction = (
                "Answer concisely in 1-8 words using ONLY the provided evidence passages. "
                "If the passages are missing, contradictory, or do not contain verified proof, "
                "respond ONLY with: 'Insufficient verified evidence to answer.'\n\n"
                f"Passages:\n{context_str}\n\nQuestion: {question}\nAnswer:"
            )
        else:
            instruction = (
                "Answer concisely in a short phrase (1-8 words) based on the provided passages.\n\n"
                f"Passages:\n{context_str}\n\nQuestion: {question}\nAnswer:"
            )

        inputs = self._encode_chat(instruction)
        prompt_tokens = int(inputs.input_ids.shape[1])

        t0 = time.perf_counter()
        with torch.inference_mode():
            seq = self.model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = seq[0][prompt_tokens:].cpu()
        answer = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        gen_len = int(len(gen_ids))
        del seq, inputs
        return AnswerGenerationDTO(
            text=answer,
            prompt_tokens=prompt_tokens,
            context_tokens=context_tokens,
            generated_tokens=gen_len,
            latency_ms=elapsed_ms,
        )

    def generate_with_token_probs(
        self,
        question: str,
        passages: Sequence[str],
        max_new_tokens: int = 24,
    ) -> Tuple[AnswerGenerationDTO, List[Tuple[str, float]]]:
        """Generates candidate response alongside per-token max softmax probabilities (FLARE)."""
        clipped = [self._clip_passage(p) for p in passages]
        context_str = "\n".join(f"[{i+1}] {p}" for i, p in enumerate(clipped))
        context_tokens = self.count_tokens(context_str) if context_str else 0

        if not clipped:
            instruction = (
                f"Answer concisely in one short phrase (1-12 words).\nQuestion: {question}\nAnswer:"
            )
        else:
            instruction = (
                "Answer concisely in one short phrase (1-12 words) based on the provided passages.\n\n"
                f"Passages:\n{context_str}\n\nQuestion: {question}\nAnswer:"
            )

        inputs = self._encode_chat(instruction)
        prompt_tokens = int(inputs.input_ids.shape[1])

        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = outputs.sequences[0][prompt_tokens:].cpu()
        token_probs: List[Tuple[str, float]] = []
        for idx, step_logits in enumerate(outputs.scores):
            probs = F.softmax(step_logits[0].float(), dim=-1)
            tok_id = int(gen_ids[idx].item()) if idx < len(gen_ids) else int(probs.argmax().item())
            if tok_id == self.tokenizer.eos_token_id:
                break
            tok_str = self.tokenizer.decode([tok_id], skip_special_tokens=True)
            tok_p = float(probs[tok_id].item())
            if tok_str:
                token_probs.append((tok_str, tok_p))

        answer = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        gen_len = int(len(gen_ids))
        del outputs, inputs
        return (
            AnswerGenerationDTO(
                text=answer,
                prompt_tokens=prompt_tokens,
                context_tokens=context_tokens,
                generated_tokens=gen_len,
                latency_ms=elapsed_ms,
            ),
            token_probs,
        )

    def extract_hidden_states(
        self,
        question: str,
        passages: Sequence[str] = (),
    ) -> List[float]:
        """Extracts mid-layer last-token hidden representation (SABER extract_hidden protocol)."""
        prompt = question.strip()
        if passages:
            prompt = f"{prompt}\n" + " ".join(self._clip_passage(p) for p in passages[:2])
        enc = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=1024
        ).to(self.device)
        with torch.inference_mode():
            out = self.model(**enc, output_hidden_states=True)
            layer_idx = min(self._mid_layer_idx, len(out.hidden_states) - 1)
            vec = out.hidden_states[layer_idx][0, -1, :].float().cpu().tolist()
        del out, enc
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return vec

    def predict_saber_beliefs(
        self,
        question: str,
        passages: Sequence[str],
    ) -> Optional[Tuple[float, float]]:
        """Predicts (P(pk_correct), P(ck_correct)) using query-only hidden probe."""
        if not self.saber_probe.is_fitted:
            return None
        vec = self.extract_hidden_states(question, passages=())
        return self.saber_probe.predict(vec)

    def generate_followup_query(
        self, question: str, partial_passages: Sequence[str]
    ) -> Tuple[str, int, float]:
        ctx = "\n".join(self._clip_passage(p) for p in partial_passages[:3])
        prompt = (
            f"Original Question: {question}\n"
            f"Partial Evidence:\n{ctx}\n\n"
            "Identify the missing bridge entity or intermediate fact needed to answer the question, "
            "and output ONLY a 5-10 word search query:"
        )
        inputs = self._encode_chat(prompt)
        prompt_tokens = int(inputs.input_ids.shape[1])

        t0 = time.perf_counter()
        with torch.inference_mode():
            seq = self.model.generate(
                **inputs,
                max_new_tokens=18,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = seq[0][prompt_tokens:].cpu()
        sub_q = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        gen_len = int(len(gen_ids))
        del seq, inputs
        return sub_q or question, prompt_tokens + gen_len, elapsed_ms

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return int(len(self.tokenizer.encode(text, add_special_tokens=False)))
