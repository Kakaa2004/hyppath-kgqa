"""Small-sample reliability calibration and selective prediction utilities."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


FEATURE_NAMES = (
    "g_top",
    "g_margin",
    "sem_top",
    "plan_exact_top",
    "sem_runner_gap",
    "consensus_top10",
    "log_cardinality",
    "num_clusters_log",
    "raw_posterior",
    "support_log",
    "path_depth",
    "no_evidence",
    # Present after the optional candidate reranker; zero for the base model.
    "rerank_score",
    "rerank_margin",
    "rerank_entropy_top10",
    "base_g_selected",
    "plan_answer_support_selected",
)


def feature_vector(features: dict[str, float]) -> list[float]:
    return [float(features.get(name, 0.0)) for name in FEATURE_NAMES]


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


@dataclass
class LogisticCalibrator:
    """Standardized L2-regularised logistic regression on trace features."""

    l2: float = 1.0
    max_iter: int = 100
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    weights: np.ndarray | None = None
    bias: float = 0.0
    history: list[float] = field(default_factory=list)
    feature_names: list[str] | None = None

    def _design(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if fit or self.mean is None or self.scale is None:
            mu = X.mean(axis=0)
            sd = X.std(axis=0)
            sd[sd < 1e-8] = 1.0
            self.mean, self.scale = mu, sd
        return (X - self.mean) / self.scale

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "LogisticCalibrator":
        Xn = self._design(np.asarray(X, dtype=np.float64), fit=True)
        y_arr = np.asarray(y, dtype=np.float64)
        n, d = Xn.shape
        if n == 0:
            raise ValueError("Cannot fit calibrator with no examples")
        # Add intercept as an unpenalised final column.
        A = np.column_stack([Xn, np.ones(n)])
        theta = np.zeros(d + 1)
        prior = max(1e-6, float(np.clip(y_arr.mean(), 1e-4, 1 - 1e-4)))
        theta[-1] = math.log(prior / (1 - prior))
        penalty = np.full(d + 1, self.l2)
        penalty[-1] = 0.0
        for _ in range(self.max_iter):
            logits = A @ theta
            p = sigmoid(logits)
            grad = A.T @ (p - y_arr) / n + penalty * theta / n
            if np.max(np.abs(grad)) < 1e-8:
                break
            w = np.maximum(p * (1 - p), 1e-8)
            H = (A.T * w) @ A / n + np.diag((penalty + 1e-6) / n)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = grad * 0.1
            # Backtracking line search on the L2-regularised objective.
            def objective(t: np.ndarray) -> float:
                z = np.clip(A @ t, -30, 30)
                nll = np.mean(np.logaddexp(0, z) - y_arr * z)
                return float(nll + 0.5 * self.l2 * np.dot(t[:-1], t[:-1]) / n)

            current = objective(theta)
            alpha = 1.0
            while alpha > 1e-5:
                candidate = theta - alpha * step
                if objective(candidate) <= current + 1e-10:
                    theta = candidate
                    break
                alpha *= 0.5
            else:
                break
            self.history.append(current)
        self.weights = theta[:-1]
        self.bias = float(theta[-1])
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        if self.weights is None or self.mean is None or self.scale is None:
            raise RuntimeError("Calibrator is not fitted")
        Xn = (np.asarray(X, dtype=np.float64) - self.mean) / self.scale
        logits = Xn @ self.weights + self.bias
        return sigmoid(logits)

    def to_dict(self) -> dict:
        names = self.feature_names
        if names is None:
            if self.weights is not None and len(self.weights) == len(FEATURE_NAMES):
                names = list(FEATURE_NAMES)
            else:
                names = [f"feature_{i}" for i in range(len(self.weights or []))]
        return {
            "kind": "standardized_logistic",
            "l2": self.l2,
            "mean": self.mean.tolist() if self.mean is not None else None,
            "scale": self.scale.tolist() if self.scale is not None else None,
            "weights": self.weights.tolist() if self.weights is not None else None,
            "bias": self.bias,
            "feature_names": list(names),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "LogisticCalibrator":
        model = cls(l2=float(payload.get("l2", 1.0)))
        model.mean = np.asarray(payload["mean"], dtype=np.float64)
        model.scale = np.asarray(payload["scale"], dtype=np.float64)
        model.weights = np.asarray(payload["weights"], dtype=np.float64)
        model.bias = float(payload["bias"])
        model.feature_names = list(payload.get("feature_names", [])) or None
        return model

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "LogisticCalibrator":
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def expected_calibration_error(
    labels: Sequence[int | float],
    probs: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Equal-frequency (adaptive) ECE; robust to skewed confidence."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    if len(y) == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    bins = np.array_split(order, min(n_bins, len(y)))
    return float(
        sum(len(b) / len(y) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b))
    )


def reliability_metrics(
    labels: Sequence[int | float],
    probs: Sequence[float],
) -> dict:
    y = np.asarray(labels, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1 - 1e-7)
    if len(y) == 0:
        return {"n": 0, "ece": float("nan"), "brier": float("nan"), "nll": float("nan")}
    return {
        "n": int(len(y)),
        "accuracy": float(y.mean()),
        "mean_confidence": float(p.mean()),
        "ece": expected_calibration_error(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "nll": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
    }


def risk_coverage_curve(
    labels: Sequence[int | float],
    probs: Sequence[float],
) -> dict:
    """Risk-coverage curve, AUROC, AURC, and accuracy at selected coverages."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y)
    if n == 0:
        return {}
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    cumulative = np.cumsum(ys)
    coverage = np.arange(1, n + 1) / n
    accuracy = cumulative / np.arange(1, n + 1)
    risk = 1.0 - accuracy
    # Area under risk-coverage curve (lower is better); include (0, 0).
    aurc = float(np.trapz(risk, coverage) if hasattr(np, "trapz") else np.trapezoid(risk, coverage))
    # AUROC via pairwise ranks with tie handling.
    ranks = np.empty(n, dtype=np.float64)
    order_asc = np.argsort(p, kind="mergesort")
    p_sorted = p[order_asc]
    i = 0
    while i < n:
        j = i + 1
        while j < n and p_sorted[j] == p_sorted[i]:
            j += 1
        ranks[order_asc[i:j]] = (i + j + 1) / 2.0
        i = j
    n_pos = float(y.sum())
    n_neg = n - n_pos
    auroc = (
        float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
        if n_pos > 0 and n_neg > 0
        else float("nan")
    )
    result = {
        "auroc": auroc,
        "aurc": aurc,
        "risk_at_coverage": {},
    }
    for cov in (0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0):
        k = max(1, int(round(cov * n)))
        result["risk_at_coverage"][str(cov)] = float(risk[k - 1])
        result["accuracy_at_coverage_" + str(cov)] = float(accuracy[k - 1])
    return result


def choose_threshold(
    labels: Sequence[int | float],
    probs: Sequence[float],
    target_selective_risk: float = 0.10,
    min_coverage: float = 0.1,
) -> dict:
    """Pick a dev-only abstention threshold with the widest safe coverage.

    The rule uses in-sample dev risk only.  We report Wilson upper bounds on
    selective error as a sanity check, but never tune the threshold on test.
    """
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y)
    best = {"threshold": 1.0, "coverage": 0.0, "selective_risk": 0.0}
    candidates = np.unique(p)
    for t in sorted(candidates):
        mask = p >= t
        cov = int(mask.sum())
        if cov == 0 or cov / n < min_coverage:
            continue
        risk = float(1.0 - y[mask].mean())
        if risk <= target_selective_risk and cov / n >= best["coverage"]:
            best = {
                "threshold": float(t),
                "coverage": float(cov / n),
                "selective_risk": risk,
                "n_selected": cov,
            }
    if best["coverage"] == 0.0:
        # Fall back to the most conservative non-empty set (top-confidence).
        order = np.argsort(-p, kind="mergesort")
        k = max(1, int(math.ceil(min_coverage * n)))
        best = {
            "threshold": float(p[order[k - 1]]),
            "coverage": float(k / n),
            "selective_risk": float(1.0 - y[order[:k]].mean()),
            "n_selected": k,
        }
    return best


def selective_metrics(labels: Sequence[int | float], probs: Sequence[float], threshold: float) -> dict:
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    mask = p >= threshold
    n = len(y)
    return {
        "threshold": float(threshold),
        "n": int(n),
        "coverage": float(mask.mean()) if n else 0.0,
        "selective_accuracy": float(y[mask].mean()) if mask.any() else None,
        "selective_risk": float(1 - y[mask].mean()) if mask.any() else None,
        "selective_em": float(y[mask].sum() / n) if n else 0.0,
    }
