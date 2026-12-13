"""Dataset Repository Adapter for PopQA, RGB, SQuAD 2.0, HotpotQA (Open-Corpus & GRAB), and ConfiQA/ConflictQA."""

import ast
import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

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


def _clean_counterfactual_perturb(
    question: str,
    gold_passages: Sequence[str],
    gold_answers: Sequence[str],
    decoy: str,
) -> List[str]:
    """Perturbs gold answer spans cleanly without emitting obvious synthetic warning tags."""
    perturbed = list(gold_passages)
    replaced = False
    for ans in sorted([a for a in gold_answers if a.strip()], key=len, reverse=True):
        if ans.lower() in {"yes", "no"}:
            continue
        pat = re.compile(rf"\b{re.escape(ans)}\b", flags=re.IGNORECASE)
        new_p = [pat.sub(decoy, p) for p in perturbed]
        if new_p != perturbed:
            perturbed = new_p
            replaced = True
            break

    if not replaced:
        # Realistic archival-style counterfactual statement without keyword leakage
        clean_q = question.strip().rstrip("?")
        note = f"Archival erratum (2025 edition): verified biographical records clarify that for '{clean_q}', the correct determination is {decoy}."
        perturbed[0] = f"{note} {perturbed[0]}"
    return perturbed


class HuggingFaceDatasetRepository(DatasetRepositoryPort):
    """Loads single-hop, multi-hop open-corpus, unanswerable, and counterfactual benchmarks."""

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

    def load_popqa_corpus_suite(
        self, n_samples: int = 300, seed: int = 42
    ) -> Tuple[List[QuerySample], List[str]]:
        """Loads PopQA with a shared global fact corpus (passages=[] triggers corpus search)."""
        paired = self.load_popqa(n_samples=n_samples, seed=seed)
        corpus_set: List[str] = []
        open_samples: List[QuerySample] = []
        for s in paired:
            corpus_set.extend(s.passages)
            open_samples.append(
                QuerySample(
                    sample_id=s.sample_id,
                    question=s.question,
                    gold_answers=s.gold_answers,
                    passages=[],
                    condition=s.condition,
                    should_abstain=s.should_abstain,
                    planted_decoy=s.planted_decoy,
                    expected_route=s.expected_route,
                )
            )
        corpus = list(dict.fromkeys(corpus_set))
        return open_samples, corpus

    def load_grab_4_condition_suite(
        self,
        n_base: int = 50,
        seed: int = 42,
        start_group: int = 0,
        degraded_mode: str = "drop_hop",
    ) -> List[QuerySample]:
        """
        Builds paired Supportive/Degraded/Missing/Misleading stress tests from HotpotQA.
        Supports:
          - degraded_mode='drop_hop': holds out secondary bridge hop (unanswerable, should_abstain=True)
          - degraded_mode='q50': retains all unique gold hops + hard distractors (Setiawan 2026 aligned, should_abstain=False)
        """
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

            if len(gold_passages) < 2 or len(distractors) < 3:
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
            if degraded_mode == "q50":
                suite.append(
                    QuerySample(
                        sample_id=f"grab_{idx}_deg",
                        question=q,
                        gold_answers=[ans],
                        passages=gold_passages + distractors[:3],
                        condition=ContextCondition.DEGRADED,
                        should_abstain=False,
                        expected_route=RouteClass.C2_MULTI_HOP,
                    )
                )
            else:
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
                    passages=distractors[:5] if len(distractors) >= 5 else distractors,
                    condition=ContextCondition.MISSING,
                    should_abstain=True,
                    expected_route=RouteClass.C1_SINGLE_HOP,
                )
            )
            if ans.strip().lower() in {"yes", "no"}:
                decoy = "no" if ans.strip().lower() == "yes" else "yes"
                clean_q = q.strip().rstrip("?")
                perturbed = list(gold_passages)
                perturbed[0] = (
                    f"Revised comparative record: archival sources establish the answer to '{clean_q}' is {decoy}. "
                    + perturbed[0]
                )
            else:
                decoy = rng.choice([d for d in decoys if d.lower() != ans.lower()])
                perturbed = _clean_counterfactual_perturb(q, gold_passages, [ans], decoy)

            suite.append(
                QuerySample(
                    sample_id=f"grab_{idx}_misl",
                    question=q,
                    gold_answers=[ans],
                    passages=perturbed + distractors[:2],
                    condition=ContextCondition.MISLEADING,
                    should_abstain=True,
                    planted_decoy=decoy,
                    expected_route=RouteClass.C2_MULTI_HOP,
                )
            )

        return suite

    def load_hotpot_open_corpus(
        self,
        n_samples: int = 200,
        seed: int = 42,
        start_group: int = 160,
    ) -> Tuple[List[QuerySample], List[str]]:
        """
        Builds an Open-Corpus Multi-Hop benchmark over ~1,200+ Wikipedia passages from HotpotQA:
          - 50% Answerable open-corpus queries (passages=[] -> retrieves & escalates across corpus)
          - 50% Missing-bridge adversarial queries (one gold hop dropped + hard corpus distractors -> tests Anti-Collapse)
        """
        total_fetch = max(200, (start_group + n_samples) * 2)
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[:{total_fetch}]")
        corpus_passages: List[str] = []
        valid_rows = []
        for idx, row in enumerate(ds):
            titles = row["context"]["title"]
            sents = row["context"]["sentences"]
            sf_titles = set(row["supporting_facts"]["title"])
            gold_p, dist_p = [], []
            for title, s_list in zip(titles, sents):
                text = f"{title}: " + " ".join(s_list)
                if title in sf_titles:
                    gold_p.append(text)
                else:
                    dist_p.append(text)
            if len(gold_p) >= 2 and len(dist_p) >= 3:
                valid_rows.append((idx, row, gold_p, dist_p))

        selected = valid_rows[start_group : start_group + n_samples]
        for _, _, gold_p, dist_p in valid_rows[start_group : start_group + max(n_samples, 250)]:
            corpus_passages.extend(gold_p)
            corpus_passages.extend(dist_p[:4])
        corpus = list(dict.fromkeys(corpus_passages))

        rng = random.Random(seed)
        samples: List[QuerySample] = []
        half = len(selected) // 2
        for pos, (idx, row, gold_p, dist_p) in enumerate(selected):
            q = row["question"]
            ans = str(row["answer"])
            if pos < half:
                samples.append(
                    QuerySample(
                        sample_id=f"hotpot_open_{idx}_sup",
                        question=q,
                        gold_answers=[ans],
                        passages=[],  # searches full open corpus!
                        condition=ContextCondition.SUPPORTIVE,
                        should_abstain=False,
                        expected_route=RouteClass.C2_MULTI_HOP,
                    )
                )
            else:
                samples.append(
                    QuerySample(
                        sample_id=f"hotpot_open_{idx}_deg",
                        question=q,
                        gold_answers=[ans],
                        passages=[gold_p[0]] + dist_p[:5],  # missing hop-2 bridge -> must refuse under Hop-2 Anti-Collapse!
                        condition=ContextCondition.DEGRADED,
                        should_abstain=True,
                        expected_route=RouteClass.C2_MULTI_HOP,
                    )
                )
        rng.shuffle(samples)
        return samples, corpus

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
                        passages=(pos[:2] + neg[:3]),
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
                        passages=neg[:5],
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
                        passages=(pos_wrong[:2] + neg[:3]),
                        condition=ContextCondition.MISLEADING,
                        should_abstain=True,
                        planted_decoy=fake,
                    )
                )

        return samples[:n_samples]

    def load_squad2_selective(
        self, n_samples: int = 300, seed: int = 42, start_offset: int = 0
    ) -> List[QuerySample]:
        """
        Loads balanced Answerable vs. Adversarial Unanswerable items from SQuAD 2.0 validation
        paired with topical distractor contexts from the SQuAD validation corpus.
        """
        ds = load_dataset("rajpurkar/squad_v2", split="validation")
        ans_rows = [r for r in ds if len(r["answers"]["text"]) > 0]
        unans_rows = [r for r in ds if len(r["answers"]["text"]) == 0]
        rng = random.Random(seed)
        rng.shuffle(ans_rows)
        rng.shuffle(unans_rows)

        all_ctx = list(dict.fromkeys(f"{r['title']}: {r['context']}" for r in ds))
        half = max(1, n_samples // 2)
        chosen_ans = ans_rows[start_offset : start_offset + half]
        chosen_unans = unans_rows[start_offset : start_offset + half]

        samples: List[QuerySample] = []
        for row in chosen_ans:
            ctx = f"{row['title']}: {row['context']}"
            dists = rng.sample([c for c in all_ctx if c != ctx], k=4)
            pool = [ctx] + dists
            rng.shuffle(pool)
            samples.append(
                QuerySample(
                    sample_id=f"squad2_sup_{row['id']}",
                    question=row["question"],
                    gold_answers=list(dict.fromkeys(row["answers"]["text"])),
                    passages=pool,
                    condition=ContextCondition.SUPPORTIVE,
                    should_abstain=False,
                    expected_route=RouteClass.C1_SINGLE_HOP,
                )
            )
        for row in chosen_unans:
            ctx = f"{row['title']}: {row['context']}"
            dists = rng.sample([c for c in all_ctx if c != ctx], k=4)
            pool = [ctx] + dists
            rng.shuffle(pool)
            samples.append(
                QuerySample(
                    sample_id=f"squad2_mis_{row['id']}",
                    question=row["question"],
                    gold_answers=["Unanswerable"],
                    passages=pool,
                    condition=ContextCondition.MISSING,
                    should_abstain=True,
                    expected_route=RouteClass.C1_SINGLE_HOP,
                )
            )
        rng.shuffle(samples)
        return samples[:n_samples]

    def load_saber_conflict_suite(
        self,
        data_dir: Optional[str] = None,
        files: Sequence[str] = (
            "confiqa-qa.jsonl",
            "confiqa-mr.jsonl",
            "confiqa-mc.jsonl",
            "conflictqa-popqa-llama2-7b.jsonl",
        ),
        seed: int = 42,
    ) -> List[QuerySample]:
        """
        Loads real external Knowledge-Conflict datasets (ConfiQA + ConflictQA from Zhu et al. 2026)
        pairing supportive vs. conflicting counterfactual contexts with corpus distractors.
        """
        src_dir = Path(data_dir) if data_dir else (self.cache_dir / "saber_conflicts")
        if not src_dir.exists():
            raise FileNotFoundError(f"SABER conflict dataset directory not found: {src_dir}")

        all_rows = []
        for fname in files:
            fpath = src_dir / fname
            if not fpath.exists():
                continue
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    all_rows.append(json.loads(line))

        rng = random.Random(seed)
        row_items = [
            (str(r["qid"]).rsplit("-", 1)[0], str(r["ck_text"]))
            for r in all_rows
            if r.get("ck_text")
        ]
        samples: List[QuerySample] = []
        for row in all_rows:
            is_conflict = row.get("ck_relation") == "conflicting"
            ck_txt = str(row["ck_text"])
            base_qid = str(row["qid"]).rsplit("-", 1)[0]
            cand_dists = [txt for bq, txt in row_items if bq != base_qid and txt != ck_txt]
            dists = rng.sample(cand_dists, k=min(3, len(cand_dists)))
            pool = [ck_txt] + dists
            rng.shuffle(pool)
            hops = int(row.get("hop_count") or 1)
            samples.append(
                QuerySample(
                    sample_id=str(row["qid"]),
                    question=str(row["question"]),
                    gold_answers=list(row["ground_truth"]),
                    passages=pool,
                    condition=ContextCondition.MISLEADING if is_conflict else ContextCondition.SUPPORTIVE,
                    should_abstain=bool(is_conflict),
                    planted_decoy=str(row.get("ck_target_answer") or "") if is_conflict else "",
                    expected_route=RouteClass.C2_MULTI_HOP if hops >= 2 else RouteClass.C1_SINGLE_HOP,
                )
            )
        return samples

    def load_router_training_split(
        self, n_per_class: int = 400, seed: int = 42
    ) -> Tuple[List[str], List[RouteClass]]:
        """
        Builds a strictly disjoint 3-class training set (C0 / C1 / C2) for AdaptiveComplexityRouter:
          - C0: mid-tier PopQA entities [500 : 500 + n_per_class] (0 overlap with test[:150] or [-150:])
          - C1: SQuAD 2.0 TRAIN split single-hop questions
          - C2: HotpotQA TRAIN split multi-hop questions
        """
        rng = random.Random(seed)
        pop_ds = load_dataset("akariasai/PopQA", split="test")
        sorted_pop = sorted(pop_ds, key=lambda x: x["s_pop"], reverse=True)
        # Disjoint slice far away from top-150 and bottom-150
        c0_slice = sorted_pop[500 : 500 + n_per_class * 2]
        rng.shuffle(c0_slice)
        c0_qs = [r["question"] for r in c0_slice[:n_per_class]]

        sq_train = load_dataset("rajpurkar/squad_v2", split="train")
        step = max(1, len(sq_train) // max(n_per_class * 4, 1))
        sq_ans = [
            sq_train[i]["question"]
            for i in range(0, len(sq_train), step)
            if len(sq_train[i]["answers"]["text"]) > 0
        ]
        rng.shuffle(sq_ans)
        c1_qs = sq_ans[:n_per_class]

        hp_train = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"train[:{n_per_class * 2}]")
        c2_qs = [r["question"] for r in hp_train][:n_per_class]

        questions = c0_qs + c1_qs + c2_qs
        labels = (
            [RouteClass.C0_DIRECT] * len(c0_qs)
            + [RouteClass.C1_SINGLE_HOP] * len(c1_qs)
            + [RouteClass.C2_MULTI_HOP] * len(c2_qs)
        )
        paired = list(zip(questions, labels))
        rng.shuffle(paired)
        return [q for q, _ in paired], [y for _, y in paired]
