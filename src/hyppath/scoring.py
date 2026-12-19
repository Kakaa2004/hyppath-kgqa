"""Path features, grounded execution cache and reliability features."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Iterable, Mapping, Sequence

from .kg import KnowledgeGraph
from .schema import canonical_path


@dataclass
class ScoringConfig:
    """Hand-set inductive-bias weights for the path search objective.

    These weights are *not* fitted on the test set.  They combine dense
    semantic alignment, LLM plan support, executability and a mild cardinality
    prior.  A separate calibration layer maps the resulting scores to
    reliability probabilities using development data.
    """

    w_sem: float = 1.0
    w_plan_exact: float = 0.75
    w_plan_soft: float = 0.20
    w_exec: float = 0.10
    w_card: float = 0.0
    # BGE similarities drift upward for long, lexically rich compositions.
    # Subtracting a small complexity cost per hop gave a large dev-set gain
    # over raw cosine ranking (lambda=0.02 was selected on calibration only).
    sem_depth_penalty: float = 0.02
    plan_is_primary: bool = True


@dataclass
class CandidatePath:
    path: tuple[str, ...]
    answers: frozenset[str]
    sem: float
    plan_exact: float
    plan_soft: float
    plan_rank: float
    g_raw: float
    features: dict[str, float] = field(default_factory=dict)

    @property
    def executable(self) -> bool:
        return bool(self.answers)

    def as_dict(self) -> dict:
        return {
            "path": list(self.path),
            "answers": sorted(self.answers),
            "sem": self.sem,
            "plan_exact": self.plan_exact,
            "plan_soft": self.plan_soft,
            "plan_rank": self.plan_rank,
            "g_raw": self.g_raw,
        }


class PathEvaluator:
    """Evaluate paths for one (question, topic, semantic prior) tuple."""

    def __init__(
        self,
        kg: KnowledgeGraph,
        start: str,
        sem_scores: Mapping[tuple[str, ...], float],
        plan_paths: Sequence[Sequence[str]] = (),
        weights: ScoringConfig | None = None,
        use_plan: bool = True,
    ):
        self.kg = kg
        self.start = start
        self.sem_scores = sem_scores
        self.weights = weights or ScoringConfig()
        self.use_plan = use_plan
        seen: set[tuple[str, ...]] = set()
        self.plans: list[tuple[str, ...]] = []
        for raw in plan_paths:
            try:
                p = canonical_path(raw)
            except Exception:
                continue
            if p and p not in seen and len(p) <= 3:
                seen.add(p)
                self.plans.append(p)
        self.plan_set = set(self.plans)
        self._graph_cache: dict[tuple[str, tuple[str, ...]], frozenset[str]] = {}
        self._raw_cache: dict[tuple[str, tuple[str, ...]], frozenset[str]] = {}
        self.results: dict[tuple[str, ...], CandidatePath] = {}

    def execute(self, path: Sequence[str]) -> frozenset[str]:
        key = tuple(path)
        if key not in self._graph_cache:
            self._graph_cache[key] = self.kg.execute(
                self.start, key, exclude_start=True, cache=self._graph_cache
            )
        return self._graph_cache[key]

    def raw_frontier(self, path: Sequence[str]) -> frozenset[str]:
        key = tuple(path)
        if key not in self._raw_cache:
            self._raw_cache[key] = self.kg.execute(
                self.start, key, exclude_start=False, cache=self._raw_cache
            )
        return self._raw_cache[key]

    def semantic(self, path: Sequence[str]) -> float:
        """Depth-calibrated dense potential used by search and scoring."""
        return self.semantic_raw(path) - self.weights.sem_depth_penalty * len(path)

    def semantic_raw(self, path: Sequence[str]) -> float:
        return float(self.sem_scores.get(tuple(path), 0.0))

    def plan_features(self, path: tuple[str, ...]) -> tuple[float, float, float]:
        if not self.use_plan or not self.plans:
            return 0.0, 0.0, 0.0
        exact = 1.0 if path in self.plan_set else 0.0
        soft = 0.0
        for j, proposal in enumerate(self.plans):
            ratio = SequenceMatcher(None, path, proposal, autojunk=False).ratio()
            soft = max(soft, ratio)
        rank = 0.0
        if exact:
            index = self.plans.index(path)  # first occurrence in LLM output order
            rank = 1.0 / (1.0 + index)
        return exact, float(soft), float(rank)

    def _score(
        self,
        sem: float,
        exact: float,
        soft: float,
        rank: float,
        answers: frozenset[str],
    ) -> float:
        w = self.weights
        # rank is exposed as a diagnostic and for reliability features; the
        # search objective only uses exact membership plus graded overlap.
        return (
            w.w_sem * sem
            + w.w_plan_exact * exact
            + w.w_plan_soft * soft
            + w.w_exec * float(bool(answers))
            + w.w_card * math.log1p(len(answers))
        )

    def get(self, path: Sequence[str]) -> CandidatePath:
        key = tuple(path)
        if key not in self.results:
            answers = self.execute(key)
            sem = self.semantic(key)
            exact, soft, rank = self.plan_features(key)
            g = self._score(sem, exact, soft, rank, answers)
            self.results[key] = CandidatePath(
                path=key,
                answers=answers,
                sem=sem,
                plan_exact=exact,
                plan_soft=soft,
                plan_rank=rank,
                g_raw=g,
            )
        return self.results[key]

    def seed_plans(self) -> list[CandidatePath]:
        return [self.get(p) for p in self.plans]

    def executable_ranked(self) -> list[CandidatePath]:
        return sorted(
            (c for c in self.results.values() if c.executable),
            key=lambda c: (-c.g_raw, len(c.path), c.path),
        )

    def best(self) -> CandidatePath | None:
        ranked = self.executable_ranked()
        return ranked[0] if ranked else None


def answer_clusters(candidates: Iterable[CandidatePath]) -> list[dict]:
    """Group executable paths by the exact answer set they ground."""
    groups: dict[frozenset[str], list[CandidatePath]] = {}
    for cand in candidates:
        if not cand.executable:
            continue
        groups.setdefault(cand.answers, []).append(cand)
    clusters: list[dict] = []
    for answers, paths in groups.items():
        paths = sorted(paths, key=lambda c: (-c.g_raw, len(c.path), c.path))
        top_g = paths[0].g_raw
        # A tiny multiplicity bonus rewards independent paths that converge to
        # the same grounded answer set without letting volume dominate quality.
        score = top_g + 0.025 * math.log1p(len(paths) - 1)
        clusters.append(
            {
                "answers": answers,
                "paths": paths,
                "score": score,
                "top_g": top_g,
                "support": len(paths),
            }
        )
    clusters.sort(key=lambda c: (-c["score"], len(next(iter(c["answers"]))), sorted(c["answers"])))
    return clusters


def evidence_features(
    evaluator: PathEvaluator,
    proposal_paths: Sequence[Sequence[str]] = (),
) -> dict:
    """Return a top answer-set hypothesis together with contrastive evidence.

    Positive evidence = high-quality executable paths reaching the leading
    answer set.  Contrastive evidence = distance from the best competing
    hypothesis (a *different* answer set) rather than raw self-confidence.
    """
    candidates = [c for c in evaluator.results.values() if c.executable]
    if not candidates:
        return {
            "answer": [],
            "selected_path": None,
            "selected_answers": [],
            "evidence_paths": [],
            "features": {"no_evidence": 1.0},
            "clusters": [],
            "runner_up": None,
            "contrastive_margin": 0.0,
        }
    clusters = answer_clusters(candidates)
    top = clusters[0]
    top_path = top["paths"][0]
    top_set = top["answers"]
    runner = clusters[1] if len(clusters) > 1 else None
    runner_score = runner["score"] if runner else 0.0
    margin = top["score"] - runner_score
    ranked = sorted(candidates, key=lambda c: (-c.g_raw, len(c.path), c.path))
    k = min(10, len(ranked))
    consensus = sum(1 for c in ranked[:k] if c.answers == top_set) / k
    # Softmax posterior at a sharp temperature is the *uncalibrated* baseline;
    # the learned reliability model in calibrate.py uses the richer features.
    scores = [c["score"] for c in clusters[:10]]
    shift = max(scores)
    z = sum(math.exp((s - shift) / 0.15) for s in scores)
    raw_posterior = math.exp((top["score"] - shift) / 0.15) / z
    feats: dict[str, float] = {
        "no_evidence": 0.0,
        "g_top": float(top["score"]),
        "g_margin": float(margin),
        "sem_top": float(top_path.sem),
        "plan_exact_top": float(any(p.plan_exact > 0 for p in top["paths"])),
        "sem_runner_gap": float(
            top_path.sem - (runner["paths"][0].sem if runner else 0.0)
        ),
        "consensus_top10": float(consensus),
        "log_cardinality": float(math.log1p(len(top_set))),
        "num_clusters_log": float(math.log1p(len(clusters))),
        "raw_posterior": float(raw_posterior),
        "support_log": float(math.log1p(top["support"])),
        "path_depth": float(len(top_path.path)),
    }
    return {
        "answer": sorted(top_set),
        "selected_path": list(top_path.path),
        "selected_answers": list(top_path.answers),
        "evidence_paths": [
            {
                "path": list(p.path),
                "g_raw": p.g_raw,
                "sem": p.sem,
                "plan_exact": p.plan_exact,
                "answers_count": len(p.answers),
            }
            for p in ranked[:8]
        ],
        "features": feats,
        "clusters": [
            {
                "answers": sorted(c["answers"]),
                "score": c["score"],
                "support": c["support"],
                "top_path": list(c["paths"][0].path),
            }
            for c in clusters[:5]
        ],
        "runner_up": (
            {
                "answers": sorted(runner["answers"]),
                "score": runner["score"],
                "top_path": list(runner["paths"][0].path),
            }
            if runner
            else None
        ),
        "contrastive_margin": float(margin),
    }
