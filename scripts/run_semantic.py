"""Encode all relational path templates and question queries with BGE."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hyppath.semantic import BGEEncoder, TemplateBank  # noqa: E402
from hyppath.schema import verbalize_path  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "data" / "processed" / "manifest.json"))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "semantic"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-depth", type=int, default=3)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    template_dir = out_dir / "templates"
    bank_path = template_dir / "template_embs.npy"
    encoder = BGEEncoder(args.model_dir, device=args.device, batch_size=args.batch_size)
    if bank_path.exists() and (template_dir / "paths.json").exists():
        bank = TemplateBank.load(template_dir)
        print("loaded cached templates", len(bank))
    else:
        bank = TemplateBank.build(max_depth=args.max_depth)
        phrases = [verbalize_path(p) for p in bank.paths]
        t0 = time.time()
        embs = encoder.encode(phrases)
        bank.embeddings = embs
        bank.save(template_dir)
        print("encoded templates", embs.shape, "in", round(time.time() - t0, 1), "s")
    with open(args.manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    records = []
    for split in ("calibration", "pilot", "test"):
        records.extend(manifest["splits"].get(split, []))
    questions = [r["question"].replace("[", "").replace("]", "") for r in records]
    t0 = time.time()
    q_embs = encoder.encode(questions, max_length=128)
    scores = (q_embs @ bank.embeddings.T).astype(np.float32)
    np.savez_compressed(
        out_dir / "semantic_scores.npz",
        qids=np.asarray([r["qid"] for r in records]),
        scores=scores,
    )
    stats = {
        "num_templates": len(bank),
        "num_questions": len(records),
        "embedding_dim": int(q_embs.shape[1]),
        "score_shape": list(scores.shape),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "elapsed_sec": round(time.time() - t0, 2),
        "model_dir": str(args.model_dir),
        "template_phrase_examples": {
            "+".join(p): verbalize_path(p)
            for p in [("directed_by+",), ("directed_by-", "has_genre+")]
        },
    }
    (out_dir / "embedding_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
