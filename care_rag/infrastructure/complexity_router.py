"""Lightweight Adaptive-RAG Complexity Router Classifier (C0 / C1 / C2)."""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import time

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from care_rag.domain.models import RouteClass

_LABEL_TO_IDX = {"C0": 0, "C1": 1, "C2": 2}
_IDX_TO_ROUTE = {
    0: RouteClass.C0_DIRECT,
    1: RouteClass.C1_SINGLE_HOP,
    2: RouteClass.C2_MULTI_HOP,
}


class AdaptiveComplexityRouter:
    """
    Fine-tuned compact sequence classifier (Jeong et al., NAACL 2024 Adaptive-RAG style)
    mapping queries to {C0: Parametric, C1: Single-Hop, C2: Multi-Hop} without LLM prompt collapse.
    """

    def __init__(
        self,
        model_dir: str = ".data_cache/adaptive_router_distilbert",
        base_model: str = "distilbert-base-uncased",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.base_model = base_model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None
        if (self.model_dir / "config.json").exists():
            self.load(self.model_dir)

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self, path: Optional[Path] = None) -> None:
        src = str(path or self.model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(src)
        self.model = AutoModelForSequenceClassification.from_pretrained(src).to("cpu").eval()

    def train_and_save(
        self,
        questions: Sequence[str],
        labels: Sequence[RouteClass],
        epochs: int = 3,
        batch_size: int = 32,
        lr: float = 4e-5,
    ) -> float:
        """Trains 3-class DistilBERT complexity router on strictly disjoint training splits."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model, num_labels=3
        ).to(self.device)

        enc = self.tokenizer(
            list(questions),
            padding=True,
            truncation=True,
            max_length=96,
            return_tensors="pt",
        )
        y = torch.tensor([_LABEL_TO_IDX[r.value] for r in labels], dtype=torch.long)
        ds = TensorDataset(enc["input_ids"], enc["attention_mask"], y)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        self.model.train()
        for _ in range(epochs):
            for input_ids, attn_mask, yb in loader:
                optimizer.zero_grad()
                out = self.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attn_mask.to(self.device),
                    labels=yb.to(self.device),
                )
                out.loss.backward()
                optimizer.step()

        self.model.eval()
        correct = 0
        with torch.inference_mode():
            for input_ids, attn_mask, yb in loader:
                logits = self.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attn_mask.to(self.device),
                ).logits
                preds = logits.argmax(dim=-1).cpu()
                correct += int((preds == yb).sum().item())
        acc = correct / max(len(y), 1)

        self.model_dir.mkdir(parents=True, exist_ok=True)
        # Move to CPU so router adds 0 MB VRAM overhead during dual LLM + NLI runs
        self.model.to("cpu")
        self.model.save_pretrained(str(self.model_dir))
        self.tokenizer.save_pretrained(str(self.model_dir))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return acc

    def predict(self, question: str) -> Tuple[RouteClass, int, float]:
        if not self.is_ready:
            raise RuntimeError("AdaptiveComplexityRouter has not been trained or loaded.")
        t0 = time.perf_counter()
        enc = self.tokenizer(
            [question],
            truncation=True,
            max_length=96,
            return_tensors="pt",
        )
        toks = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            logits = self.model(**enc).logits[0]
            pred_idx = int(logits.argmax().item())
        ms = (time.perf_counter() - t0) * 1000.0
        return _IDX_TO_ROUTE[pred_idx], toks, ms
