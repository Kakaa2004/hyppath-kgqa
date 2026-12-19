"""Aggregate the frozen held-out results, bootstrap intervals and reliability diagnostics.

The script is read-only with respect to the test split: it only summarizes the
trace files produced by ``run_experiments.py``.  The abstention threshold is
read from calibration_report.json and was selected on cross-fitted dev scores.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hyppath.calibrate import (  # noqa: E402
    FEATURE_NAMES,
    LogisticCalibrator,
    feature_vector,
    reliability_metrics,
    risk_coverage_curve,
    selective_metrics,
)

METHODS = ["dense_retrieval", "llm_planner", "mcts_bge", "ga_bge", "hyb_no_llm", "hyb_no_ga", "hyb_no_mcts", "hyb_full"]
LABELS = {
    "dense_retrieval": "Dense-BGE top-1",
    "llm_planner": "LLM planner only",
    "mcts_bge": "MCTS-BGE",
    "ga_bge": "GA-BGE",
    "hyb_no_llm": "Hybrid w/o LLM",
    "hyb_no_ga": "Hybrid w/o GA",
    "hyb_no_mcts": "Hybrid w/o MCTS",
    "hyb_full": "Hybrid full (base scorer)",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def r4(x):
    return None if x is None else round(float(x), 4)


def r6(x):
    return None if x is None else round(float(x), 6)


def paired_mcnemar(a: list[int], b: list[int]) -> dict:
    """Exact two-sided McNemar test, with b/c naming relative to (a, b)."""
    aa = [int(x) for x in a]
    bb = [int(x) for x in b]
    n01 = sum(x == 0 and y == 1 for x, y in zip(aa, bb))
    n10 = sum(x == 1 and y == 0 for x, y in zip(aa, bb))
    n_disc = n01 + n10
    if n_disc == 0:
        p = 1.0
    else:
        tail = sum(math.comb(n_disc, k) for k in range(0, min(n01, n10) + 1))
        p = min(1.0, 2.0 * tail / (2 ** n_disc))
    return {"a_only_correct": n10, "b_only_correct": n01, "n_discordant": n_disc, "p_two_sided": float(p)}


def paired_bootstrap_delta(a: list[int], b: list[int], n_boot: int = 4000, seed: int = 20261219) -> dict:
    """Paired bootstrap of EM(b) - EM(a) over questions."""
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    n = len(aa)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = bb[idx].mean() - aa[idx].mean()
    point = float(bb.mean() - aa.mean())
    return {
        "delta_em": point,
        "bootstrap_95ci": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        "bootstrap_win_rate": float((deltas > 0).mean()),
    }


def bootstrap_ci(traces: list[dict], n_boot: int = 2000, seed: int = 20261220) -> dict:
    """Stratified-by-hop percentile intervals for EM and F1."""
    rng = np.random.default_rng(seed)
    hops = [str(h) for h in (1, 2, 3)]
    by_hop = {h: [t for t in traces if str(t["hop"]) == h] for h in hops}
    ems = np.empty(n_boot)
    f1s = np.empty(n_boot)
    for i in range(n_boot):
        taken = []
        for h in hops:
            rows = by_hop[h]
            idx = rng.integers(0, len(rows), len(rows))
            taken.extend(rows[j] for j in idx)
        ems[i] = np.mean([float(t["exact_match"]) for t in taken])
        f1s[i] = np.mean([float(t["f1"]) for t in taken])
    return {
        "method": "paired bootstrap stratified by hop",
        "n_boot": n_boot,
        "em_95ci": [float(np.percentile(ems, 2.5)), float(np.percentile(ems, 97.5))],
        "f1_95ci": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / "artifacts" / "runs" / "final"))
    ap.add_argument("--calibration", default=str(ROOT / "artifacts" / "calibration_hopwise"))
    ap.add_argument("--out-dir", default=str(ROOT / "artifacts" / "reports"))
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    cal_dir = Path(args.calibration)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_json(ROOT / "data" / "processed" / "manifest.json")

    result: dict = {"split": "test", "source_split": "MetaQA vanilla test", "n_questions": 360, "per_hop_n": 120, "methods": {}}
    raw_traces: dict[str, list[dict]] = {}
    for method in METHODS:
        path = run_dir / f"test_{method}_base_semrepro.jsonl"
        rows = read_jsonl(path)
        raw_traces[method] = rows
        summary = read_json(path.with_suffix(".summary.json"))
        entry = {
            "em": r4(summary["em"]),
            "f1": r4(summary["f1"]),
            "coverage": r4(summary["coverage"]),
            "abstention_rate": r4(summary.get("abstention_rate", 0.0)),
            "candidate_exact_recall": r4(summary.get("candidate_exact_recall")),
            "avg_candidates": r4(summary.get("avg_candidates")),
            "per_hop_em": {k: r4(v["em"]) for k, v in summary["per_hop"].items()},
            "per_hop_f1": {k: r4(v["f1"]) for k, v in summary["per_hop"].items()},
            "ci": bootstrap_ci(rows),
        }
        result["methods"][method] = entry

    # Post-hoc diagnostic only: the same dev-fitted reranker applied to ablated candidate pools.
    posthoc: dict = {}
    for method in ["mcts_bge", "ga_bge", "hyb_no_llm", "hyb_no_ga", "hyb_no_mcts"]:
        path = run_dir / f"test_{method}_calibrated_ablation.jsonl"
        if path.exists():
            s = read_json(path.with_suffix(".summary.json"))
            posthoc[method] = {
                "em": r4(s["em"]), "f1": r4(s["f1"]),
                "per_hop_em": {k: r4(v["em"]) for k, v in s["per_hop"].items()},
                "candidate_exact_recall": r4(s.get("candidate_exact_recall")),
                "avg_candidates": r4(s.get("avg_candidates")),
            }
    result["posthoc_reranker_on_ablations"] = posthoc

    calibrated = read_jsonl(run_dir / "test_hyb_full_calibrated.jsonl")
    raw_traces["hyb_full_calibrated"] = calibrated
    report = read_json(cal_dir / "calibration_report.json")
    rel_model = LogisticCalibrator.load(cal_dir / "reliability.json")
    X = [feature_vector(t["features"]) for t in calibrated]
    probs = [float(x) for x in rel_model.predict_proba(X)]
    y = [int(t["exact_match"]) for t in calibrated]
    threshold = float(report["abstention"]["threshold"])
    raw_posterior = [float(t["features"]["raw_posterior"]) for t in calibrated]

    for i, t in enumerate(calibrated):
        t["_prob"] = probs[i]
    result["calibrated_final"] = {
        "em": r4(np.mean(y)), "f1": r4(np.mean([t["f1"] for t in calibrated])),
        "per_hop_em": {h: r4(np.mean([t["exact_match"] for t in calibrated if str(t["hop"]) == h])) for h in ("1", "2", "3")},
        "per_hop_f1": {h: r4(np.mean([t["f1"] for t in calibrated if str(t["hop"]) == h])) for h in ("1", "2", "3")},
        "ci": bootstrap_ci(calibrated),
        "reliability": reliability_metrics(y, probs),
        "uncalibrated_base_softmax": reliability_metrics(y, raw_posterior),
        "risk_coverage": risk_coverage_curve(y, probs),
        "selective": selective_metrics(y, probs, threshold),
        "threshold_from_dev": threshold,
        "threshold_note": "selected on cross-fitted calibration (dev) probabilities; frozen before evaluation",
        "by_hop_reliability": {
            h: {
                "reliability": reliability_metrics([y[i] for i in range(len(y)) if str(calibrated[i]["hop"]) == h],
                                                    [probs[i] for i in range(len(y)) if str(calibrated[i]["hop"]) == h]),
                "selective": selective_metrics([y[i] for i in range(len(y)) if str(calibrated[i]["hop"]) == h],
                                                [probs[i] for i in range(len(y)) if str(calibrated[i]["hop"]) == h], threshold),
            } for h in ("1", "2", "3")
        },
        "high_confidence_errors": int(sum(not yy and pp >= threshold for yy, pp in zip(y, probs))),
        "correct_below_threshold": int(sum(yy and pp < threshold for yy, pp in zip(y, probs))),
    }
    result["calibration_training"] = {
        "n_calibration": report["n_calibration"], "folds": report["folds"],
        "reranker_offline_cv_em": report["reranker"]["oof_em"],
        "reranker_offline_cv_per_hop_em": report["reranker"]["oof_per_hop"],
        "reranker_final_fit_pairs": report["reranker"]["final_fit"],
        "reliability_cross_fitted": report["reliability"]["cross_fitted_metrics"],
        "abstention_selected_on_dev": report["abstention"],
    }
    result["paired_comparisons"] = {}
    pairs = [
        ("hyb_full_base_vs_reranked", "hyb_full", "hyb_full_calibrated", "primary: calibrated reranker vs base scorer"),
        ("full_vs_no_mcts_base", "hyb_no_mcts", "hyb_full", "base ablation: MCTS contribution"),
        ("full_vs_no_ga_base", "hyb_no_ga", "hyb_full", "base ablation: GA contribution"),
        ("full_vs_no_llm_base", "hyb_no_llm", "hyb_full", "base ablation: LLM contribution"),
        ("full_base_vs_dense", "dense_retrieval", "hyb_full", "base retrieval comparison"),
        ("calibrated_full_vs_no_mcts_posthoc", "hyb_no_mcts_calibrated_ablation", "hyb_full_calibrated", "post-hoc"),
        ("calibrated_full_vs_no_ga_posthoc", "hyb_no_ga_calibrated_ablation", "hyb_full_calibrated", "post-hoc"),
        ("calibrated_full_vs_no_llm_posthoc", "hyb_no_llm_calibrated_ablation", "hyb_full_calibrated", "post-hoc"),
    ]
    for name, a, b, note in pairs:
        pa = list(run_dir.glob(f"test_{a}.jsonl")) if a.endswith("_ablation") else [run_dir / f"test_{a}_{'calibrated' if a == 'hyb_full_calibrated' else 'base_semrepro'}.jsonl"]
        pb = list(run_dir.glob(f"test_{b}.jsonl")) if b.endswith("_ablation") else [run_dir / f"test_{b}_{'calibrated' if b == 'hyb_full_calibrated' else 'base_semrepro'}.jsonl"]
        # filenames for post-hoc are handled above; calibrated final has its own name.
        pa = raw_traces.get(a)
        pb = raw_traces.get(b)
        if pa is None:
            pa = read_jsonl(run_dir / f"test_{a}.jsonl")
        if pb is None:
            pb = read_jsonl(run_dir / f"test_{b}.jsonl")
        da = {t["qid"]: t for t in pa}
        db = {t["qid"]: t for t in pb}
        qids = sorted(set(da) & set(db))
        ya = [int(da[q]["exact_match"]) for q in qids]
        yb = [int(db[q]["exact_match"]) for q in qids]
        result["paired_comparisons"][name] = {"note": note, "n": len(qids), **paired_mcnemar(ya, yb), **paired_bootstrap_delta(ya, yb)}

    # Planner diagnostics directly from generated plans and the LLM-only trace.
    plan_rows = read_jsonl(ROOT / "artifacts" / "plans" / "qwen_plans_test_legacy_v1.jsonl")
    llm_trace = {t["qid"]: t for t in raw_traces["llm_planner"]}
    result["llm_planner_diagnostics_test"] = {}
    for hop in ("1", "2", "3"):
        ps = [p for p in plan_rows if str(p["hop"]) == hop]
        ts = [llm_trace[p["qid"]] for p in ps]
        result["llm_planner_diagnostics_test"][hop] = {
            "n": len(ps),
            "parse_success_rate": r4(np.mean([p["parse_ok"] for p in ps])),
            "nonempty_valid_rate": r4(np.mean([bool(p["plans"]) for p in ps])),
            "mean_valid_plans": r4(np.mean([len(p["plans"]) for p in ps])),
            "em_when_nonempty": r4(np.mean([t["exact_match"] for p in ps for t in [llm_trace[p["qid"]]] if p["plans"]])),
            "end_to_end_em": r4(np.mean([t["exact_match"] for t in ts])),
        }
    result["planner_totals"] = {
        "n": len(plan_rows), "parse_success": int(sum(p["parse_ok"] for p in plan_rows)),
        "with_valid_plan": int(sum(bool(p["plans"]) for p in plan_rows)),
    }
    pool_path = run_dir / "test_hyb_full_poolcheck.jsonl"
    if pool_path.exists():
        pool_rows = read_jsonl(pool_path)
        coverage = {}
        for hop in ("1", "2", "3"):
            part = [r for r in pool_rows if str(r["hop"]) == hop]
            coverage[hop] = {
                "n": len(part),
                "gold_in_top32_rate": r4(np.mean([
                    any(set(c["answers"]) == set(r["gold"]) for c in r["candidate_clusters"]) for r in part
                ])),
                "avg_pool_clusters": r4(np.mean([len(r["candidate_clusters"]) for r in part])),
            }
        result["reranker_pool_diagnostics"] = {
            "note": "gold exact-answer-set coverage inside the top-32 base-score cluster pool; diagnostic only",
            "overall": r4(np.mean([
                any(set(c["answers"]) == set(r["gold"]) for c in r["candidate_clusters"]) for r in pool_rows
            ])),
            "by_hop": coverage,
        }

    # Compact per-hop table.
    result["table_rows"] = []
    for m in METHODS:
        e = result["methods"][m]
        result["table_rows"].append({"name": LABELS[m], "em": e["em"], "f1": e["f1"], "hop1": e["per_hop_em"]["1"], "hop2": e["per_hop_em"]["2"], "hop3": e["per_hop_em"]["3"], "coverage": e["coverage"], "pool_recall": e["candidate_exact_recall"], "avg_candidates": e["avg_candidates"]})
    e = result["calibrated_final"]
    result["table_rows"].append({"name": "HybPath full + reranker + confidence (ours)", "em": e["em"], "f1": e["f1"], "hop1": e["per_hop_em"]["1"], "hop2": e["per_hop_em"]["2"], "hop3": e["per_hop_em"]["3"], "coverage": 1.0, "pool_recall": None, "avg_candidates": None})
    result["table_rows"].append({"name": "Ours + selective answer (τ_dev = {:.4f})".format(threshold), "em": r4(e["selective"]["selective_em"]), "f1": None, "hop1": None, "hop2": None, "hop3": None, "coverage": r4(e["selective"]["coverage"]), "pool_recall": None, "avg_candidates": None, "selective_accuracy": r4(e["selective"]["selective_accuracy"]), "selective_risk": r4(e["selective"]["selective_risk"])})

    (out_dir / "final_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"table_rows": result["table_rows"], "calibrated_reliability": result["calibrated_final"]["reliability"], "selective": result["calibrated_final"]["selective"], "paired": result["paired_comparisons"], "llm_diag": result["llm_planner_diagnostics_test"]}, ensure_ascii=False, indent=1))
    print("saved", out_dir / "final_results.json")


if __name__ == "__main__":
    main()
