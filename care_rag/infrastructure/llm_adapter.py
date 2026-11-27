"""LLM Generator Adapter for Qwen2.5 implementing GeneratorPort."""

import re
import time
from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from care_rag.application.dto import AnswerGenerationDTO, PrefixGenerationDTO
from care_rag.application.ports import GeneratorPort
from care_rag.domain.models import RouteClass

_COMPLEXITY_PROMPT = (
    "Classify retrieval need into [C0] (famous entity), [C1] (single-fact lookup), or [C2] (multi-hop/comparison).\n"
    "Q: Capital city of Japan? -> [C0]\n"
    "Q: Winner of 2020 US Open? -> [C1]\n"
    "Q: Were Scott Derrickson and Ed Wood the same nationality? -> [C2]\n"
    "Q: Position held by the actress playing Corliss Archer in Kiss and Tell? -> [C2]\n"
    "Q: {question}\nClass:"
)


class QwenGeneratorAdapter(GeneratorPort):
    """HuggingFace Transformers adapter for Qwen2.5 (BF16 or 4-bit BnB) with logit telemetry."""

    def __init__(
        self,
        model_id: str = "unsloth/qwen2.5-3b-instruct-unsloth-bnb-4bit",
        max_passage_chars: int = 650,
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

    def _encode_chat(self, user_content: str):
        messages = [{"role": "user", "content": user_content}]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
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

        entropies, margins = [], []
        for step_logits in outputs.scores:
            logits = step_logits[0].float()
            probs = F.softmax(logits, dim=-1)
            ent = -(probs * torch.log(probs.clamp(min=1e-9))).sum().item()
            top2 = torch.topk(logits, k=2).values
            entropies.append(ent)
            margins.append((top2[0] - top2[1]).item())

        gen_ids = outputs.sequences[0][prompt_tokens:].cpu()
        draft = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        gen_len = int(len(gen_ids))
        del outputs, inputs
        return PrefixGenerationDTO(
            text=draft,
            mean_entropy=sum(entropies) / max(len(entropies), 1),
            mean_margin=sum(margins) / max(len(margins), 1),
            prompt_tokens=prompt_tokens,
            generated_tokens=gen_len,
            latency_ms=elapsed_ms,
        )

    def classify_complexity(self, question: str) -> Tuple[RouteClass, int, float]:
        inputs = self._encode_chat(_COMPLEXITY_PROMPT.format(question=question))
        prompt_tokens = int(inputs.input_ids.shape[1])

        t0 = time.perf_counter()
        with torch.inference_mode():
            seq = self.model.generate(
                **inputs,
                max_new_tokens=6,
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
            instruction = f"Answer the question concisely in a short phrase (1-8 words).\nQuestion: {question}\nAnswer:"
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

    def generate_followup_query(
        self, question: str, partial_passages: Sequence[str]
    ) -> Tuple[str, int, float]:
        ctx = "\n".join(self._clip_passage(p) for p in partial_passages[:2])
        prompt = (
            f"Original Question: {question}\n"
            f"Partial Evidence:\n{ctx}\n\n"
            "Output ONLY a short 5-10 word search query for the missing intermediate fact:"
        )
        inputs = self._encode_chat(prompt)
        prompt_tokens = int(inputs.input_ids.shape[1])

        t0 = time.perf_counter()
        with torch.inference_mode():
            seq = self.model.generate(
                **inputs,
                max_new_tokens=16,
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
        return len(self.tokenizer.encode(text, add_special_tokens=False))
