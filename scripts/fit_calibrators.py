"""Fit the hypothesis reranker and reliability model on official dev only.

The reranker is selected by grouped K-fold cross-validation over the calibration
split.  For reliability training we use out-of-fold reranker scores so that the
confidence model does not learn on in-sample (over-optimistic) margins.
The official test split is never read by this script.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hyppath.calibrate import (  # noqa: E402
    FEATURE_NAMES,
    LogisticCalibrator,
    choose_threshold,
    feature_vector,
    reliability_metrics,
    risk_coverage_curve,
)
from hyppath.rerank import (  # noqa: E402
    CANDIDATE_FEATURES,
    HopwiseReranker,
    apply_candidate_reranker,
    rerank_clusters,
    train_hopwise_candidate_calibrator,
)


def folds_by_hop(traces: list[dict], k: int, seed: int) -> list[list[dict]]:
    rng = random.Random(seed)
    folds: list[list[dict]] = [[] for _ in range(k)]
    for hop in sorted({t["hop"] for t in traces}):
        rows = [t for t in traces if t["hop"] == hop]
        rng.shuffle(rows)
        for i, row in enumerate(rows):
            folds[i % k].append(row)
    return folds


def rerank_trace(trace: dict, model: LogisticCalibrator | HopwiseReranker) -> dict:
    """Re-score a stored hypothesis pool and return a lightweight OOF trace."""
    pool = trace.get("candidate_clusters", [])
    base = {"features": trace["features"]}
    out = apply_candidate_reranker(base, pool, model, hop=trace["hop"]) if pool else dict(base)
    answer = out.get("answer", [])
    gold = set(trace["gold"])
    return {
        "qid": trace["qid"],
        "hop": trace["hop"],
        "gold": sorted(gold),
        "answer": answer,
        "em": int(set(answer) == gold),
        "coverage": int(bool(pool)),
        "features": out["features"],
        "top_cluster": (reranked_top(pool, model, trace["hop"]) if pool else None),
    }


def reranked_top(pool: list[dict], model: LogisticCalibrator | HopwiseReranker, hop: int) -> dict | None:
    rows = rerank_clusters(pool, model, hop=hop)
    if not rows:
        return None
    r = rows[0]
    return {"answers": r["answers"], "score": r["rerank_score"], "support": r["support"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", required=True, help="Calibration traces with candidate_clusters")
    parser.add_argument("--manifest", default=str(ROOT / "data" / "processed" / "manifest_v2.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "calibration"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--l2-grid", nargs="+", type=float, default=[0.3, 1.0, 3.0, 10.0])
    parser.add_argument("--reliability-l2", type=float, default=1.0)
    parser.add_argument("--target-selective-risk", type=float, default=0.10)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    expected_qids = [r["qid"] for r in manifest["splits"]["calibration"]]
    with open(args.traces, encoding="utf-8") as handle:
        traces = [json.loads(line) for line in handle if line.strip()]
    traces = [t for t in traces if t.get("candidate_clusters") is not None]
    found = {t["qid"] for t in traces}
    missing = [q for q in expected_qids if q not in found]
    if missing:
        raise SystemExit(f"Calibration trace pool incomplete: missing {len(missing)} qids")
    order = {q: i for i, q in enumerate(expected_qids)}
    traces.sort(key=lambda t: order[t["qid"]])
    folds = folds_by_hop(traces, args.folds, args.seed)
    print(f"traces={len(traces)} folds={[len(f) for f in folds]}", flush=True)

    # 1) Choose the L2 strength by out-of-fold top-hypothesis EM.
    selection: list[dict] = []
    best = None
    for l2 in args.l2_grid:
        oof: list[dict] = []
        for i, held in enumerate(folds):
            train = [t for j, f in enumerate(folds) if j != i for t in f]
            model, fit_info = train_hopwise_candidate_calibrator(train, l2=l2)
            oof.extend(rerank_trace(t, model) for t in held)
        em = sum(t["em"] for t in oof) / len(oof)
        cover = sum(t["coverage"] for t in oof) / len(oof)
        per_hop = {
            str(h): sum(t["em"] for t in oof if t["hop"] == h) / max(1, sum(t["hop"] == h for t in oof))
            for h in (1, 2, 3)
        }
        row = {"l2": l2, "oof_em": em, "pool_coverage": cover, "per_hop": per_hop}
        selection.append(row)
        print("candidate reranker", json.dumps(row), flush=True)
        if best is None or (em, cover) > (best["oof_em"], best["pool_coverage"]):
            best = row
    chosen_l2 = best["l2"]
    final_reranker, final_info = train_hopwise_candidate_calibrator(traces, l2=chosen_l2)
    final_reranker.save(out_dir / "candidate_reranker.json")

    # 2) Out-of-fold rerank evidence for reliability calibration.
    oof_rerank: list[dict] = []
    for i, held in enumerate(folds):
        train = [t for j, f in enumerate(folds) if j != i for t in f]
        model, _ = train_hopwise_candidate_calibrator(train, l2=chosen_l2)
        oof_rerank.extend(rerank_trace(t, model) for t in held)
    order2 = {q: i for i, q in enumerate(expected_qids)}
    oof_rerank.sort(key=lambda t: order2[t["qid"]])

    X = [feature_vector(t["features"]) for t in oof_rerank]
    y = [t["em"] for t in oof_rerank]
    reliability = LogisticCalibrator(l2=args.reliability_l2)
    reliability.fit(X, y)
    reliability.feature_names = list(FEATURE_NAMES)
    reliability.save(out_dir / "reliability.json")

    # 3) Cross-fitted probabilities to set abstention threshold on dev.
    cv_probs = [0.0] * len(oof_rerank)
    for i, held in enumerate(folds):
        held_ids = {t["qid"] for t in held}
        train_idx = [j for j, t in enumerate(oof_rerank) if t["qid"] not in held_ids]
        held_idx = [j for j, t in enumerate(oof_rerank) if t["qid"] in held_ids]
        m = LogisticCalibrator(l2=args.reliability_l2)
        m.fit([X[j] for j in train_idx], [y[j] for j in train_idx])
        for j in held_idx:
            cv_probs[j] = float(m.predict_proba([X[j]])[0])
    threshold = choose_threshold(y, cv_probs, target_selective_risk=args.target_selective_risk)
    all_probs = reliability.predict_proba(X).tolist()
    report = {
        "n_calibration": len(traces),
        "folds": args.folds,
        "seed": args.seed,
        "reranker": {
            "candidate_features": list(CANDIDATE_FEATURES),
            "l2_grid_report": selection,
            "selected_l2": chosen_l2,
            "final_fit": final_info,
            "oof_em": best["oof_em"],
            "oof_per_hop": best["per_hop"],
            "pool_coverage": best["pool_coverage"],
            "kind": "hopwise_standardized_logistic",
            "by_hop_models": final_reranker.to_dict()["models"],
        },
        "reliability": {
            "features": list(FEATURE_NAMES),
            "l2": args.reliability_l2,
            "oof_in_sample_metrics": reliability_metrics(y, all_probs),
            "cross_fitted_metrics": reliability_metrics(y, cv_probs),
            "cross_fitted_risk_coverage": risk_coverage_curve(y, cv_probs),
            "weights": reliability.to_dict()["weights"],
            "bias": reliability.bias,
        },
        "abstention": {
            **threshold,
            "rule": "answer only if calibrated exact-match probability >= threshold",
            "selected_on": "cross-fitted dev probabilities",
            "target_selective_risk": args.target_selective_risk,
        },
    }
    (out_dir / "calibration_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "calibration_oof.jsonl", "w", encoding="utf-8") as handle:
        for t, p, cp in zip(oof_rerank, all_probs, cv_probs):
            handle.write(json.dumps({**t, "probability": float(p), "cross_fitted_probability": float(cp)}, ensure_ascii=False) + "\n")
    print(json.dumps({
        "selected_l2": chosen_l2,
        "reranker_oof_em": best["oof_em"],
        "reliability_cross_fitted": report["reliability"]["cross_fitted_metrics"],
        "abstention": report["abstention"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
