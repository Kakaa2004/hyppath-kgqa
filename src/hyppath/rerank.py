"""Small-sample feature calibration for ranking grounded hypotheses."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .calibrate import LogisticCalibrator, feature_vector
from .scoring import PathEvaluator, answer_clusters


# Features are deliberately low-dimensional and auditable: each describes
# either the dense prior, the LLM proposal, or the structural evidence.
CANDIDATE_FEATURES: tuple[str, ...] = (
    "base_cluster_score",
    "base_g_top",
    "sem_cal_top",
    "sem_raw_top",
    "depth_top",
    "depth_min",
    "depth_span",
    "plan_exact_any",
    "plan_rank_best",
    "plan_soft_best",
    "plan_answer_support",
    "plan_first_action_support",
    "plan_depth_support",
    "log_answer_count",
    "log_support",
    "action_diversity",
    "single_answer",
)


def candidate_feature_vector(features: dict) -> list[float]:
    return [float(features.get(name, 0.0)) for name in CANDIDATE_FEATURES]


@dataclass
class HopwiseReranker:
    """A separate small-sample hypothesis scorer for each reasoning depth.

    MetaQA's 1/2/3-hop questions expose different cues (a plausible direct
    relation versus a composed relation sequence).  Sharing one coefficient
    vector across depths lets the abundant easy cases dominate and destroys
    accuracy on three-hop questions.  The reasoning depth is therefore a
    stratifying variable, and each stratum gets its own regularised model.
    """

    l2: float = 10.0
    models: dict[str, LogisticCalibrator] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=lambda: list(CANDIDATE_FEATURES))

    def predict_proba_for_hop(self, X: Sequence[Sequence[float]], hop: int) -> list[float]:
        key = str(int(hop))
        if key not in self.models:
            raise KeyError(f"No reranker fitted for hop={hop}")
        return [float(x) for x in self.models[key].predict_proba(X)]

    def to_dict(self) -> dict:
        return {
            "kind": "hopwise_standardized_logistic",
            "l2": self.l2,
            "feature_names": list(self.feature_names),
            "models": {key: model.to_dict() for key, model in self.models.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "HopwiseReranker":
        model = cls(l2=float(payload.get("l2", 10.0)))
        model.feature_names = list(payload.get("feature_names", CANDIDATE_FEATURES))
        model.models = {
            str(key): LogisticCalibrator.from_dict(value)
            for key, value in payload["models"].items()
        }
        return model

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        import json
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "HopwiseReranker":
        import json
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("kind") != "hopwise_standardized_logistic":
            raise ValueError("Not a hop-wise reranker checkpoint")
        return cls.from_dict(payload)


def load_reranker(path: str | Path) -> LogisticCalibrator | HopwiseReranker:
    """Load either the legacy global model or the hop-wise production model."""
    import json
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("kind") == "hopwise_standardized_logistic":
        return HopwiseReranker.from_dict(payload)
    return LogisticCalibrator.from_dict(payload)


def ranked_clusters(evaluator: PathEvaluator, top_k: int | None = None) -> list[dict]:
    """Build answer-set hypotheses and their pre-reranking features.

    Hypotheses are grouped by exact KG answer set.  A cluster can be supported
    by several distinct executable paths.  We retain the best path under the
    base objective for inspection and describe the whole cluster in features.
    """
    raw_clusters = answer_clusters(evaluator.results.values())
    plan_answers: list[frozenset[str]] = []
    for plan in evaluator.plans:
        ans = evaluator.execute(plan)
        if ans:
            plan_answers.append(ans)
    plan_depths = [len(p) for p in evaluator.plans]
    plan_first = [p[0] for p in evaluator.plans if p]
    records: list[dict] = []
    for cluster in raw_clusters:
        answers = cluster["answers"]
        paths = cluster["paths"]
        top = paths[0]
        depths = [len(p.path) for p in paths]
        depth_top = len(top.path)
        first_action = top.path[0]
        feats = {
            "base_cluster_score": float(cluster["score"]),
            "base_g_top": float(top.g_raw),
            "sem_cal_top": float(top.sem),
            "sem_raw_top": float(evaluator.semantic_raw(top.path)),
            "depth_top": float(depth_top),
            "depth_min": float(min(depths)),
            "depth_span": float(max(depths) - min(depths)),
            "plan_exact_any": float(any(p.plan_exact > 0 for p in paths)),
            "plan_rank_best": float(max(p.plan_rank for p in paths)),
            "plan_soft_best": float(max(p.plan_soft for p in paths)),
            "plan_answer_support": float(sum(a == answers for a in plan_answers)),
            "plan_first_action_support": float(sum(a == first_action for a in plan_first)),
            "plan_depth_support": float(sum(d == depth_top for d in plan_depths)),
            "log_answer_count": float(math.log1p(len(answers))),
            "log_support": float(math.log1p(len(paths))),
            "action_diversity": float(len(set(top.path)) / depth_top),
            "single_answer": float(len(answers) == 1),
        }
        records.append(
            {
                "answers": sorted(answers),
                "score": float(cluster["score"]),
                "support": int(cluster["support"]),
                "top_path": list(top.path),
                "features": feats,
                "paths": [
                    {
                        "path": list(p.path),
                        "g_raw": float(p.g_raw),
                        "sem": float(p.sem),
                        "plan_exact": float(p.plan_exact),
                        "answers_count": len(p.answers),
                    }
                    for p in paths[:8]
                ],
            }
        )
    records.sort(key=lambda c: (-c["score"], len(c["answers"]), c["answers"]))
    if top_k is not None:
        records = records[:top_k]
    return records


def rerank_clusters(
    clusters: Sequence[dict],
    reranker: LogisticCalibrator | HopwiseReranker,
    hop: int | None = None,
) -> list[dict]:
    """Attach calibrated relevance probabilities and sort hypotheses."""
    if not clusters:
        return []
    X = [candidate_feature_vector(c["features"]) for c in clusters]
    if isinstance(reranker, HopwiseReranker):
        if hop is None:
            raise ValueError("hop is required for a hop-wise reranker")
        probs = reranker.predict_proba_for_hop(X, hop)
    else:
        probs = reranker.predict_proba(X)
    scored = []
    for cluster, prob in zip(clusters, probs):
        record = dict(cluster)
        record["rerank_score"] = float(prob)
        record["features"] = {**cluster["features"], "rerank_score": float(prob)}
        scored.append(record)
    scored.sort(key=lambda c: (-c["rerank_score"], -c["score"], len(c["answers"]), c["answers"]))
    return scored


def apply_candidate_reranker(
    evidence: dict,
    candidate_pool: Sequence[dict],
    reranker: LogisticCalibrator | HopwiseReranker,
    hop: int | None = None,
) -> dict:
    """Return evidence rewritten by the calibrated hypothesis reranker."""
    reranked = rerank_clusters(candidate_pool, reranker, hop=hop)
    if not reranked:
        return dict(evidence)
    top = reranked[0]
    runner = reranked[1] if len(reranked) > 1 else None
    probs = [c.get("rerank_score", 0.0) for c in reranked[:10]]
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs if p > 0)
    return {
        **evidence,
        "answer": list(top["answers"]),
        "selected_path": list(top["top_path"]),
        "selected_answers": list(top["answers"]),
        "clusters": [
            {
                "answers": c["answers"],
                "score": c["rerank_score"],
                "support": c["support"],
                "top_path": c["top_path"],
            }
            for c in reranked[:5]
        ],
        "runner_up": (
            {
                "answers": runner["answers"],
                "score": runner["rerank_score"],
                "top_path": runner["top_path"],
            }
            if runner else None
        ),
        "contrastive_margin": float(
            top["rerank_score"] - (runner["rerank_score"] if runner else 0.0)
        ),
        "features": {
            **evidence["features"],
            "rerank_score": float(top["rerank_score"]),
            "rerank_margin": float(
                top["rerank_score"] - (runner["rerank_score"] if runner else 0.0)
            ),
            "rerank_entropy_top10": float(entropy),
            "base_g_selected": float(top["features"]["base_g_top"]),
            "plan_answer_support_selected": float(top["features"]["plan_answer_support"]),
        },
    }


def train_candidate_calibrator(
    traces: Sequence[dict],
    *,
    l2: float = 1.0,
    top_k: int | None = None,
) -> tuple[LogisticCalibrator, dict]:
    """Fit a binary hypothesis-correctness model from calibration traces."""
    X: list[list[float]] = []
    y: list[int] = []
    groups = 0
    for trace in traces:
        clusters = trace.get("candidate_clusters", [])
        if top_k is not None:
            clusters = clusters[:top_k]
        gold = set(trace["gold"])
        for cluster in clusters:
            X.append(candidate_feature_vector(cluster["features"]))
            y.append(int(set(cluster["answers"]) == gold))
        groups += int(bool(clusters))
    model = LogisticCalibrator(l2=l2)
    model.fit(X, y)
    model.feature_names = list(CANDIDATE_FEATURES)
    positive = int(sum(y))
    return model, {"n_pairs": len(y), "n_positive": positive, "n_questions": groups}


def train_hopwise_candidate_calibrator(
    traces: Sequence[dict],
    *,
    l2: float = 10.0,
) -> tuple[HopwiseReranker, dict]:
    """Fit one hypothesis-correctness model per reasoning depth."""
    wrapper = HopwiseReranker(l2=l2)
    info: dict = {"n_pairs": 0, "n_positive": 0, "n_questions": 0, "by_hop": {}}
    for hop in sorted({int(t["hop"]) for t in traces}):
        subset = [t for t in traces if int(t["hop"]) == hop]
        model, part = train_candidate_calibrator(subset, l2=l2)
        if part["n_pairs"] == 0:
            continue
        wrapper.models[str(hop)] = model
        info["by_hop"][str(hop)] = part
        for key in ("n_pairs", "n_positive", "n_questions"):
            info[key] += part[key]
    return wrapper, info


def candidate_metrics(model: LogisticCalibrator, traces: Sequence[dict]) -> dict:
    """Diagnostics for how often the highest-probability cluster is exactly right."""
    correct = 0
    coverage = 0
    gold_in_pool = 0
    for trace in traces:
        clusters = rerank_clusters(trace.get("candidate_clusters", []), model, hop=trace.get("hop"))
        if not clusters:
            continue
        coverage += 1
        gold = set(trace["gold"])
        correct += int(set(clusters[0]["answers"]) == gold)
        gold_in_pool += int(any(set(c["answers"]) == gold for c in clusters))
    n = len(traces)
    return {
        "n": n,
        "em": correct / n if n else 0.0,
        "coverage": coverage / n if n else 0.0,
        "gold_in_pool": gold_in_pool / n if n else 0.0,
    }
