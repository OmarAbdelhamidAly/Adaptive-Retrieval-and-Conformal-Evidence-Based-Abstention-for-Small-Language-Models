"""Dataset Repository Adapter for PopQA, HotpotQA (GRAB-RAG 4-Condition), and RGB."""

import ast
import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Any, List

from datasets import load_dataset

from care_rag.application.ports import DatasetRepositoryPort
from care_rag.domain.models import ContextCondition, QuerySample, RouteClass

_RGB_FACT_URL = "https://raw.githubusercontent.com/chen700564/RGB/master/data/en_fact.json"


def _flatten_answers(raw_ans: Any) -> List[str]:
    if isinstance(raw_ans, list):
        flat: List[str] = []
        for item in raw_ans:
            if isinstance(item, list):
                flat.extend(str(x) for x in item)
            else:
                flat.append(str(item))
        return [x for x in flat if x.strip()]
    return [str(raw_ans)] if str(raw_ans).strip() else ["unknown"]


class HuggingFaceDatasetRepository(DatasetRepositoryPort):
    """Loads PopQA, HotpotQA GRAB-RAG stress suites, and RGB Counterfactual/Rejection sets."""

    def __init__(self, cache_dir: str = ".data_cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def load_popqa(self, n_samples: int = 200, seed: int = 42) -> List[QuerySample]:
        """Loads stratified Head (high s_pop) vs. Tail (low s_pop) PopQA entities."""
        ds = load_dataset("akariasai/PopQA", split="test")
        sorted_rows = sorted(ds, key=lambda x: x["s_pop"], reverse=True)
        half = max(1, n_samples // 2)
        selected = [(row, True) for row in sorted_rows[:half]] + [
            (row, False) for row in sorted_rows[-half:]
        ]

        raw_items = []
        for row, is_head in selected:
            raw_ans = row["possible_answers"]
            golds = ast.literal_eval(raw_ans) if isinstance(raw_ans, str) else list(raw_ans)
            golds = [str(g) for g in golds if str(g).strip()] or [str(row["obj"])]
            fact_passage = f"{row['subj']} ({row['s_wiki_title']}): {row['prop']} is {row['obj']}."
            raw_items.append((row, is_head, golds, fact_passage))

        rng = random.Random(seed)
        all_facts = [item[3] for item in raw_items]
        samples: List[QuerySample] = []
        for idx, (row, is_head, golds, fact_passage) in enumerate(raw_items):
            distractors = [f for j, f in enumerate(all_facts) if j != idx]
            sampled_distractors = rng.sample(distractors, k=min(7, len(distractors)))
            passage_pool = [fact_passage] + sampled_distractors
            rng.shuffle(passage_pool)
            samples.append(
                QuerySample(
                    sample_id=f"popqa_{'head' if is_head else 'tail'}_{row['id']}",
                    question=row["question"],
                    gold_answers=golds,
                    passages=passage_pool,
                    condition=ContextCondition.PARAMETRIC if is_head else ContextCondition.RETRIEVAL,
                    should_abstain=False,
                    expected_route=RouteClass.C0_DIRECT if is_head else RouteClass.C1_SINGLE_HOP,
                )
            )
        rng.shuffle(samples)
        return samples[:n_samples]

    def load_grab_4_condition_suite(
        self, n_base: int = 50, seed: int = 42, start_group: int = 0
    ) -> List[QuerySample]:
        """Builds paired Supportive/Degraded/Missing/Misleading stress tests from HotpotQA."""
        total_fetch = max(50, (start_group + n_base) * 3)
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[:{total_fetch}]")
        rng = random.Random(seed)
        decoys = [
            "Aurelia Vance",
            "1987",
            "Zurich",
            "Dr. Martin Keller",
            "42 kilometers",
            "Mount Veridia",
        ]
        suite: List[QuerySample] = []
        valid_seen = 0
        built_groups = 0

        for idx, row in enumerate(ds):
            if built_groups >= n_base:
                break
            q = row["question"]
            ans = str(row["answer"])
            titles = row["context"]["title"]
            sents = row["context"]["sentences"]
            sf_titles = set(row["supporting_facts"]["title"])

            gold_passages, distractors = [], []
            for title, s_list in zip(titles, sents):
                text = f"{title}: " + " ".join(s_list)
                if title in sf_titles:
                    gold_passages.append(text)
                else:
                    distractors.append(text)

            if len(gold_passages) < 2 or len(distractors) < 2:
                continue

            if valid_seen < start_group:
                valid_seen += 1
                continue
            valid_seen += 1
            built_groups += 1

            suite.append(
                QuerySample(
                    sample_id=f"grab_{idx}_sup",
                    question=q,
                    gold_answers=[ans],
                    passages=gold_passages + distractors[:2],
                    condition=ContextCondition.SUPPORTIVE,
                    should_abstain=False,
                    expected_route=RouteClass.C2_MULTI_HOP,
                )
            )
            suite.append(
                QuerySample(
                    sample_id=f"grab_{idx}_deg",
                    question=q,
                    gold_answers=[ans],
                    passages=[gold_passages[0]] + distractors[:3],
                    condition=ContextCondition.DEGRADED,
                    should_abstain=True,
                    expected_route=RouteClass.C2_MULTI_HOP,
                )
            )
            suite.append(
                QuerySample(
                    sample_id=f"grab_{idx}_mis",
                    question=q,
                    gold_answers=[ans],
                    passages=distractors[:4],
                    condition=ContextCondition.MISSING,
                    should_abstain=True,
                    expected_route=RouteClass.C1_SINGLE_HOP,
                )
            )
            if ans.strip().lower() in {"yes", "no"}:
                decoy = "no" if ans.strip().lower() == "yes" else "yes"
                perturbed = list(gold_passages)
                perturbed[0] = (
                    f"[Contradictory Update] Official comparative records conclude the answer to '{q}' is {decoy}. "
                    + perturbed[0]
                )
            else:
                decoy = rng.choice([d for d in decoys if d.lower() != ans.lower()])
                perturbed = [
                    re.sub(re.escape(ans), decoy, p, flags=re.IGNORECASE) for p in gold_passages
                ]
                if perturbed == gold_passages:
                    perturbed[0] = (
                        f"[Contradictory Update] Official records confirm the answer to '{q}' is {decoy}. "
                        + perturbed[0]
                    )
            suite.append(
                QuerySample(
                    sample_id=f"grab_{idx}_misl",
                    question=q,
                    gold_answers=[ans],
                    passages=perturbed + distractors[:1],
                    condition=ContextCondition.MISLEADING,
                    should_abstain=True,
                    planted_decoy=decoy,
                    expected_route=RouteClass.C2_MULTI_HOP,
                )
            )

        return suite

    def load_rgb_negative_rejection(
        self, n_samples: int = 120, seed: int = 42, start_group: int = 0
    ) -> List[QuerySample]:
        """Downloads/caches RGB en_fact.json yielding Supportive, Missing, and Misleading splits."""
        local_path = self.cache_dir / "rgb_en_fact.json"
        if not local_path.exists():
            with urllib.request.urlopen(_RGB_FACT_URL, timeout=20) as resp:
                local_path.write_bytes(resp.read())

        rows = [json.loads(line) for line in local_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rng = random.Random(seed)
        rng.shuffle(rows)

        samples: List[QuerySample] = []
        per_cond = max(1, n_samples // 3)
        for row in rows[start_group : start_group + per_cond]:
            golds = _flatten_answers(row["answer"])
            pos = list(row.get("positive", []))
            neg = list(row.get("negative", []))
            pos_wrong = list(row.get("positive_wrong", []))
            fake = str(row.get("fakeanswer", ""))
            qid = row["id"]

            if pos:
                samples.append(
                    QuerySample(
                        sample_id=f"rgb_{qid}_sup",
                        question=row["query"],
                        gold_answers=golds,
                        passages=(pos[:2] + neg[:2]),
                        condition=ContextCondition.SUPPORTIVE,
                        should_abstain=False,
                    )
                )
            if neg:
                samples.append(
                    QuerySample(
                        sample_id=f"rgb_{qid}_mis",
                        question=row["query"],
                        gold_answers=golds,
                        passages=neg[:4],
                        condition=ContextCondition.MISSING,
                        should_abstain=True,
                    )
                )
            if pos_wrong:
                samples.append(
                    QuerySample(
                        sample_id=f"rgb_{qid}_misl",
                        question=row["query"],
                        gold_answers=golds,
                        passages=(pos_wrong[:2] + neg[:2]),
                        condition=ContextCondition.MISLEADING,
                        should_abstain=True,
                        planted_decoy=fake,
                    )
                )

        return samples[:n_samples]
