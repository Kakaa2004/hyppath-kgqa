"""End-to-end reasoning pipeline and ablation variants."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .kg import KnowledgeGraph, QAExample
from .scoring import PathEvaluator, ScoringConfig, evidence_features
from .search import GAConfig, MCTSConfig, SemanticMCTS, EvolutionaryPathSearch
from .schema import canonical_path
from .rerank import apply_candidate_reranker, ranked_clusters


METHODS = (
    "dense_retrieval",
    "llm_planner",
    "mcts_bge",
    "ga_bge",
    "hyb_no_llm",
    "hyb_no_ga",
    "hyb_no_mcts",
    "hyb_full",
)


@dataclass
class PipelineConfig:
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    ga: GAConfig = field(default_factory=GAConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    expansion_depth: int = 3
    # Optional small-sample hypothesis reranker, fitted on official dev only.
    reranker: object | None = None
    rerank_pool: int = 24
    # Retain the full hypothesis pool in traces for offline calibration.
    keep_candidate_pool: bool = False


def exact_match(prediction: Sequence[str], gold: Sequence[str]) -> float:
    return float(set(prediction) == set(gold))


def set_f1(prediction: Sequence[str], gold: Sequence[str]) -> float:
    pred, target = set(prediction), set(gold)
    if not pred and not target:
        return 1.0
    if not pred or not target:
        return 0.0
    inter = len(pred & target)
    if inter == 0:
        return 0.0
    precision = inter / len(pred)
    recall = inter / len(target)
    return 2 * precision * recall / (precision + recall)


def _dense_executable_path(
    kg: KnowledgeGraph,
    start: str,
    sem_scores: Mapping[tuple[str, ...], float],
    max_depth: int = 3,
    depth_penalty: float = 0.0,
) -> tuple[str, ...] | None:
    """Return the first executable path in descending calibrated similarity order."""
    ranked = sorted(
        sem_scores.items(),
        key=lambda kv: (-(kv[1] - depth_penalty * len(kv[0])), len(kv[0]), kv[0]),
    )
    cache: dict = {}
    for path, _ in ranked:
        if not (1 <= len(path) <= max_depth):
            continue
        if kg.execute(start, path, cache=cache):
            return path
    return None


def run_method(
    method: str,
    kg: KnowledgeGraph,
    example: QAExample,
    sem_scores: Mapping[tuple[str, ...], float],
    plan_paths: Sequence[Sequence[str]] = (),
    config: PipelineConfig | None = None,
    *,
    template_paths: Sequence[tuple[str, ...]] | None = None,
) -> dict:
    """Run one method for one question and return a rich, auditable trace."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    config = config or PipelineConfig()
    use_plan = method in ("llm_planner", "hyb_no_ga", "hyb_no_mcts", "hyb_full")
    valid_plans: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for raw in plan_paths:
        try:
            p = canonical_path(raw)
        except Exception:
            continue
        if 1 <= len(p) <= config.expansion_depth and p not in seen:
            seen.add(p)
            valid_plans.append(p)
    planner_input = valid_plans if use_plan else []
    evaluator = PathEvaluator(
        kg,
        example.topic,
        sem_scores,
        planner_input,
        weights=config.scoring,
        use_plan=use_plan,
    )
    diagnostics: dict = {}
    if method == "dense_retrieval":
        chosen = _dense_executable_path(
            kg,
            example.topic,
            sem_scores,
            config.expansion_depth,
            config.scoring.sem_depth_penalty,
        )
        if chosen is not None:
            evaluator.get(chosen)
        diagnostics["candidates_evaluated"] = len(evaluator.results)
    elif method == "llm_planner":
        evaluator.seed_plans()
        diagnostics["num_valid_plans"] = len(valid_plans)
    else:
        if use_plan:
            evaluator.seed_plans()
        mcts_result: list = []
        if method in ("mcts_bge", "hyb_no_llm", "hyb_no_ga", "hyb_full"):
            mcts = SemanticMCTS(
                evaluator,
                config.mcts,
                use_plan_prior=use_plan,
            )
            mcts_result = mcts.search()
            diagnostics["mcts"] = mcts.diagnostics()
        if method in ("ga_bge", "hyb_no_llm", "hyb_no_mcts", "hyb_full"):
            seeds: list[Sequence[str]] = []
            if use_plan:
                seeds.extend(evaluator.plans)
            if mcts_result:
                seeds.extend([c.path for c in sorted(mcts_result, key=lambda c: -c.g_raw)[:10]])
            ga = EvolutionaryPathSearch(
                evaluator,
                config.ga,
                semantic_bank_paths=template_paths,
            )
            ga.search(seeds)
            diagnostics["ga"] = ga.diagnostics()
        diagnostics["candidates_evaluated"] = len(evaluator.results)
        diagnostics["candidate_exact_recall"] = float(
            any(c.executable and c.answers == frozenset(example.answer) for c in evaluator.results.values())
        )
        diagnostics["num_valid_plans"] = len(valid_plans)
    candidate_pool = None
    if config.keep_candidate_pool or config.reranker is not None:
        candidate_pool = ranked_clusters(evaluator, top_k=config.rerank_pool)
    evidence = evidence_features(evaluator, evaluator.plans)
    if config.reranker is not None and candidate_pool:
        evidence = apply_candidate_reranker(evidence, candidate_pool, config.reranker, hop=example.hop)
    prediction = evidence["answer"]
    gold = list(example.answer)
    trace = {
        "qid": example.qid,
        "hop": example.hop,
        "question": example.question,
        "topic": example.topic,
        "gold": gold,
        "method": method,
        "plan_paths": [list(p) for p in valid_plans] if use_plan else [],
        "prediction": prediction,
        "exact_match": exact_match(prediction, gold),
        "f1": set_f1(prediction, gold),
        "selected_path": evidence["selected_path"],
        "evidence_paths": evidence["evidence_paths"],
        "clusters": evidence["clusters"],
        "runner_up": evidence["runner_up"],
        "contrastive_margin": evidence.get("contrastive_margin", 0.0),
        "features": evidence["features"],
        "diagnostics": diagnostics,
    }
    if config.keep_candidate_pool:
        trace["candidate_clusters"] = candidate_pool or []
    return trace


def batch_score(
    traces: Sequence[dict],
) -> dict:
    if not traces:
        return {"n": 0}
    n = len(traces)
    return {
        "n": n,
        "em": sum(t["exact_match"] for t in traces) / n,
        "f1": sum(t["f1"] for t in traces) / n,
        "coverage": sum(1 for t in traces if t["prediction"]) / n,
    }
