"""Build the Web demo replay bundle from held-out, calibrated test traces.

Only four representative questions are selected for the UI.  Every field shown
in the answer card is copied from the real inference trace; no answer, score,
or evidence path is authored by the frontend.  The confidence model and the
operating threshold were fitted on the dev/calibration split, never test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hyppath.calibrate import FEATURE_NAMES, LogisticCalibrator, feature_vector  # noqa: E402
from hyppath.kg import KnowledgeGraph  # noqa: E402
from hyppath.schema import verbalize_path  # noqa: E402


ACTION_LABEL = {
    "directed_by+": "查导演", "directed_by-": "查导演作品",
    "written_by+": "查编剧", "written_by-": "查编剧作品",
    "starred_actors+": "查演员", "starred_actors-": "查演员作品",
    "has_genre+": "查类型", "has_genre-": "查该类型影片",
    "in_language+": "查语言", "in_language-": "查该语言影片",
    "release_year+": "查年份", "release_year-": "查该年份影片",
    "has_tags+": "查标签", "has_tags-": "查该标签影片",
    "has_imdb_rating+": "查评分", "has_imdb_rating-": "查该评分影片",
    "has_imdb_votes+": "查 IMDb 票数", "has_imdb_votes-": "查该票数档影片",
}

# Curated for coverage of 1/2/3-hop reasoning and of an explicit abstention.
# The decision and answer text still come solely from the saved trace + model.
SELECTED = [
    ("1hop-02241", "单跳：电影到演员", "演员查询"),
    ("2hop-14810", "两跳：编剧到其作品演员", "语义桥接"),
    ("3hop-12102", "三跳：导演的导演到影片语言", "组合推理"),
    ("3hop-13779", "三跳：不确定时主动拒答", "选择性拒答"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", default=str(ROOT / "artifacts/runs/final/test_hyb_full_calibrated.jsonl"))
    parser.add_argument("--reliability", default=str(ROOT / "artifacts/calibration_hopwise/reliability.json"))
    parser.add_argument("--report", default=str(ROOT / "artifacts/calibration_hopwise/calibration_report.json"))
    parser.add_argument("--kb", default=str(ROOT / "data/metaqa/kb_kb.txt"))
    parser.add_argument("--out", default=str(ROOT / "artifacts/demo/demo_cache.json"))
    args = parser.parse_args()

    traces_path = Path(args.traces)
    traces = {}
    with traces_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            traces[row["qid"]] = row
    kb = KnowledgeGraph.from_metaqa(args.kb)
    reliability = LogisticCalibrator.load(args.reliability)
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    threshold = float(report["abstention"]["threshold"])
    probs = reliability.predict_proba([feature_vector(r["features"]) for r in traces.values()])
    probs_map = {qid: float(p) for qid, p in zip(traces, probs)}

    examples = []
    for qid, title, kind in SELECTED:
        t = traces[qid]
        p = probs_map[qid]
        path = t["selected_path"]
        steps = []
        for i, action in enumerate(path):
            reached = sorted(kb.execute(t["topic"], path[: i + 1]))
            steps.append({
                "action": action,
                "label": ACTION_LABEL[action],
                "count": len(reached),
                "examples": reached[:3],
            })
        examples.append({
            "qid": qid,
            "hop": t["hop"],
            "question": t["question"],
            "topic": t["topic"],
            "title": title,
            "kind": kind,
            "answer": t["prediction"],
            "confidence": p,
            "threshold": threshold,
            "decision": "answer" if p >= threshold else "abstain",
            "path": path,
            "path_formula": " → ".join(path),
            "path_text": verbalize_path(path),
            "steps": steps,
            "plans": t["plan_paths"],
            "candidates": [
                {"answers": c["answers"], "score": float(c["score"]), "support": int(c["support"]), "top_path": c["top_path"]}
                for c in t["clusters"][:3]
            ],
            "features": {k: float(t["features"].get(k, 0.0)) for k in FEATURE_NAMES},
            # Kept only for offline audit; the UI does not display it.
            "audit": {"gold": t["gold"], "exact_match": bool(t["exact_match"]), "split": "held-out test"},
        })

    summary = json.loads((ROOT / "artifacts/runs/final/test_hyb_full_calibrated.summary.json").read_text(encoding="utf-8"))
    rel_metrics = json.loads(Path(args.report).read_text(encoding="utf-8"))["reliability"]["cross_fitted_metrics"]
    # For the badge we report held-out ECE of the final confidence model.
    test_rows = list(traces.values())
    from hyppath.calibrate import reliability_metrics
    test_rel = reliability_metrics([int(r["exact_match"]) for r in test_rows], [probs_map[r["qid"]] for r in test_rows])
    digest = hashlib.sha256(traces_path.read_bytes()).hexdigest()[:16]
    cache = {
        "mode": "heldout-trace-replay",
        "mode_label": "离线证据回放 · 真实留出轨迹",
        "threshold": threshold,
        "trace_digest": digest,
        "overview": {
            "test_em": f"{summary['em'] * 100:.1f}%",
            "test_ece": f"{test_rel['ece'] * 100:.1f}%",
            "triples": f"{kb.stats['triples']:,}",
            "paths": "6,174",
        },
        "reliability": test_rel,
        "examples": examples,
        "provenance": {
            "traces": "artifacts/runs/final/test_hyb_full_calibrated.jsonl",
            "sha256_16": digest,
            "n_test": len(traces),
            "selected": [q for q, _, _ in SELECTED],
            "note": "UI replays persisted held-out traces from the complete pipeline, not live GPU generation.",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size:,} bytes); examples={len(examples)} threshold={threshold:.6f}")
    for e in examples:
        print(e["qid"], e["decision"], round(e["confidence"], 4), e["path"], e["answer"][:4])


if __name__ == "__main__":
    main()
