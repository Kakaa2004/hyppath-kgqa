"""Run the constrained few-shot Qwen path planner on the manifest questions."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hyppath.kg import KnowledgeGraph  # noqa: E402
from hyppath.planner import PROMPT_VERSION, build_messages, build_messages_legacy, parse_plan_response  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "data" / "processed" / "manifest.json"))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--kb", default=str(ROOT / "data" / "metaqa" / "kb_kb.txt"))
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "plans" / "qwen_plans.jsonl"))
    parser.add_argument("--splits", nargs="+", default=["calibration", "pilot", "test"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prompt-version", choices=["legacy_v1", "graph_profile_v2"], default="legacy_v1")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    with open(args.manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    records = []
    for split in args.splits:
        records.extend(manifest["splits"].get(split, []))
    if args.limit:
        records = records[: args.limit]
    print("records", len(records), "torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    kg = KnowledgeGraph.from_metaqa(args.kb)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map=args.device,
    )
    model.eval()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume and out_path.exists():
        with open(out_path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    done.add(json.loads(line)["qid"])
                except Exception:
                    continue
        records = [r for r in records if r["qid"] not in done]
        print("resume: already done", len(done), "remaining", len(records), flush=True)
    elif out_path.exists():
        out_path.unlink()
    prompts = [
        tokenizer.apply_chat_template(
            (build_messages_legacy(r["question"]) if args.prompt_version == "legacy_v1" else build_messages(
                r["question"], topic_profile=kg.one_hop_profile(r["topic"]))),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in records
    ]
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as out, torch.inference_mode():
        for start in range(0, len(records), args.batch_size):
            batch_records = records[start : start + args.batch_size]
            batch_prompts = prompts[start : start + args.batch_size]
            inputs = tokenizer(
                batch_prompts,
                padding=True,
                truncation=True,
                max_length=2048,
                return_tensors="pt",
            ).to(model.device)
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0.0,
                temperature=args.temperature if args.temperature > 0.0 else None,
                top_p=0.9 if args.temperature > 0.0 else None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
            prompt_lengths = inputs["attention_mask"].sum(dim=1).tolist()
            for row, record, prompt_len in zip(generated, batch_records, prompt_lengths):
                raw = tokenizer.decode(row[int(prompt_len) :], skip_special_tokens=True)
                parsed = parse_plan_response(raw)
                out.write(json.dumps(
                    {
                        "qid": record["qid"],
                        "hop": record["hop"],
                        "split": record["split"],
                        "question": record["question"],
                        "raw_response": raw,
                        "plans": parsed["plans"],
                        "parse_ok": parsed["parse_ok"],
                        "parse_error": parsed.get("parse_error"),
                        "rejected_plans": parsed.get("rejected_plans", 0),
                        "recovered": bool(parsed.get("recovered", False)),
                        "prompt_version": args.prompt_version,
                        "topic_profile": kg.one_hop_profile(record["topic"]),
                    },
                    ensure_ascii=False,
                ) + "\n")
            out.flush()
            done = min(len(records), start + args.batch_size)
            print(f"batch {done}/{len(records)} elapsed={time.time()-t0:.1f}s", flush=True)
    with open(out_path, encoding="utf-8") as handle:
        results = [json.loads(line) for line in handle if line.strip()]
    n = len(results)
    summary = {
        "model_dir": args.model_dir,
        "split": args.splits,
        "n": n,
        "parsed_ok": sum(r["parse_ok"] for r in results),
        "with_at_least_one_valid_plan": sum(bool(r["plans"]) for r in results),
        "mean_valid_plans": sum(len(r["plans"]) for r in results) / n if n else 0,
        "elapsed_sec": round(time.time() - t0, 2),
        "prompt_version": args.prompt_version,
        "generation": {"do_sample": args.temperature > 0.0, "temperature": args.temperature, "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size},
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
