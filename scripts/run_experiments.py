"""Run method ablations on a manifest split; writes auditable per-question traces."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hyppath.kg import KnowledgeGraph, QAExample  # noqa: E402
from hyppath.pipeline import METHODS, PipelineConfig, batch_score, run_method  # noqa: E402
from hyppath.rerank import load_reranker  # noqa: E402
from hyppath.search import GAConfig, MCTSConfig  # noqa: E402
from hyppath.scoring import ScoringConfig  # noqa: E402


def load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "data" / "processed" / "manifest.json"))
    parser.add_argument("--kb", default=str(ROOT / "data" / "metaqa" / "kb_kb.txt"))
    parser.add_argument("--semantic", default=str(ROOT / "artifacts" / "semantic" / "semantic_scores.npz"))
    parser.add_argument("--templates", default=str(ROOT / "artifacts" / "semantic" / "templates" / "paths.json"))
    parser.add_argument("--plans", default=str(ROOT / "artifacts" / "plans" / "qwen_plans.jsonl"))
    parser.add_argument("--split", default="pilot")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "runs"))
    parser.add_argument("--mcts-simulations", type=int, default=120)
    parser.add_argument("--mcts-c-puct", type=float, default=1.25)
    parser.add_argument("--mcts-temperature", type=float, default=0.05)
    parser.add_argument("--llm-prior-weight", type=float, default=0.35)
    parser.add_argument("--ga-population", type=int, default=36)
    parser.add_argument("--ga-generations", type=int, default=16)
    parser.add_argument("--ga-elitism", type=int, default=4)
    parser.add_argument("--ga-mutation", type=float, default=0.35)
    parser.add_argument("--ga-crossover", type=float, default=0.75)
    parser.add_argument("--w-sem", type=float, default=1.0)
    parser.add_argument("--w-plan-exact", type=float, default=0.75)
    parser.add_argument("--w-plan-soft", type=float, default=0.20)
    parser.add_argument("--w-exec", type=float, default=0.10)
    parser.add_argument("--w-card", type=float, default=0.0)
    parser.add_argument("--sem-depth-penalty", type=float, default=0.02)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reranker", default="", help="Optional dev-fitted hypothesis reranker JSON")
    parser.add_argument("--rerank-pool", type=int, default=24, help="Number of top base hypotheses kept for candidate reranking")
    parser.add_argument("--keep-candidate-pool", action="store_true", help="Store top hypotheses for calibration")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    records = manifest["splits"][args.split]
    if args.limit:
        records = records[: args.limit]
    kg = KnowledgeGraph.from_metaqa(args.kb)
    with open(args.templates, encoding="utf-8") as handle:
        template_paths = [tuple(p) for p in json.load(handle)]
    sem_npz = np.load(args.semantic, allow_pickle=False)
    sem_qids = [str(x) for x in sem_npz["qids"]]
    sem_rows = sem_npz["scores"]
    sem_index = {qid: i for i, qid in enumerate(sem_qids)}
    plans_by_qid: dict[str, list] = {}
    plans_path = Path(args.plans)
    if plans_path.exists():
        with open(plans_path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                plans_by_qid[row["qid"]] = row.get("plans", [])
    print(f"loaded KG={kg.stats['triples']} triples, templates={len(template_paths)}, plans={len(plans_by_qid)}", flush=True)
    cfg = PipelineConfig(
        mcts=MCTSConfig(
            simulations=args.mcts_simulations,
            c_puct=args.mcts_c_puct,
            prior_temperature=args.mcts_temperature,
            llm_prior_weight=args.llm_prior_weight,
        ),
        ga=GAConfig(
            population_size=args.ga_population,
            generations=args.ga_generations,
            elitism=args.ga_elitism,
            mutation_rate=args.ga_mutation,
            crossover_rate=args.ga_crossover,
        ),
        scoring=ScoringConfig(
            w_sem=args.w_sem,
            w_plan_exact=args.w_plan_exact,
            w_plan_soft=args.w_plan_soft,
            w_exec=args.w_exec,
            w_card=args.w_card,
            sem_depth_penalty=args.sem_depth_penalty,
        ),
        reranker=load_reranker(args.reranker) if args.reranker else None,
        rerank_pool=args.rerank_pool,
        keep_candidate_pool=args.keep_candidate_pool,
    )
    config_record = vars(args).copy()
    config_record["effective_pipeline_config"] = {
        "mcts": vars(cfg.mcts),
        "ga": vars(cfg.ga),
        "scoring": vars(cfg.scoring),
        "reranker": args.reranker or None,
        "rerank_pool": args.rerank_pool,
        "keep_candidate_pool": args.keep_candidate_pool,
    }
    (out_dir / f"config_{args.split}{args.tag}.json").write_text(
        json.dumps(config_record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    started = time.time()
    for method in args.methods:
        path = out_dir / f"{args.split}_{method}{args.tag}.jsonl"
        done = load_done(path) if args.resume else set()
        if not args.resume and path.exists():
            # Explicit overwrite of the named method output for this split/tag.
            path.unlink()
        mode = "a" if args.resume else "w"
        print(f"=== {method}: {len(records)-len(done)} remaining ===", flush=True)
        t_method = time.time()
        with open(path, mode, encoding="utf-8") as out:
            for i, rec in enumerate(records, 1):
                if rec["qid"] in done:
                    continue
                sem_row = sem_rows[sem_index[rec["qid"]]]
                sem_scores = {p: float(sem_row[j]) for j, p in enumerate(template_paths)}
                example = QAExample(
                    qid=rec["qid"],
                    hop=int(rec["hop"]),
                    question=rec["question"],
                    answer=tuple(rec["answer"]),
                    topic=rec["topic"],
                )
                trace = run_method(
                    method,
                    kg,
                    example,
                    sem_scores,
                    plans_by_qid.get(rec["qid"], []),
                    cfg,
                    template_paths=template_paths,
                )
                trace["split"] = args.split
                out.write(json.dumps(trace, ensure_ascii=False) + "\n")
                out.flush()
                if i % 5 == 0 or i == len(records):
                    print(
                        f"{method} {i}/{len(records)} elapsed={time.time()-t_method:.1f}s",
                        flush=True,
                    )
        # Summarise complete output file.
        with open(path, encoding="utf-8") as handle:
            traces = []
            for line in handle:
                try:
                    traces.append(json.loads(line))
                except Exception:
                    continue
        summary = batch_score(traces)
        summary.update(
            {
                "split": args.split,
                "method": method,
                "per_hop": {},
                "abstention_rate": sum(1 for t in traces if not t["prediction"]) / len(traces) if traces else 0.0,
                "avg_candidates": float(np.mean([t["diagnostics"].get("candidates_evaluated", 0) for t in traces])) if traces else 0.0,
                "candidate_exact_recall": float(np.mean([t["diagnostics"].get("candidate_exact_recall", 0.0) for t in traces])) if traces else 0.0,
            }
        )
        for hop in (1, 2, 3):
            subset = [t for t in traces if t["hop"] == hop]
            if subset:
                s = batch_score(subset)
                summary["per_hop"][str(hop)] = s
        (out_dir / f"{args.split}_{method}{args.tag}.summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    print("ALL DONE elapsed", round(time.time() - started, 1), "s", flush=True)


if __name__ == "__main__":
    main()
