"""Create a deterministic, hop-stratified evaluation manifest from MetaQA."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hyppath.kg import read_metaqa_qa  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "metaqa"))
    parser.add_argument("--output", default=str(ROOT / "data" / "processed" / "manifest.json"))
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--calibration-per-hop", type=int, default=90)
    parser.add_argument("--pilot-per-hop", type=int, default=6)
    parser.add_argument("--test-per-hop", type=int, default=120)
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    rng = random.Random(args.seed)
    manifest: dict = {
        "seed": args.seed,
        "sampling": "uniform random without replacement, stratified by official hop split",
        "splits": {},
    }
    for hop in (1, 2, 3):
        dev = read_metaqa_qa(data_dir / f"{hop}-hop_vanilla_qa_dev.txt", hop)
        test = read_metaqa_qa(data_dir / f"{hop}-hop_vanilla_qa_test.txt", hop)
        dev_indices = list(range(len(dev)))
        test_indices = list(range(len(test)))
        rng.shuffle(dev_indices)
        rng.shuffle(test_indices)
        need_dev = args.calibration_per_hop + args.pilot_per_hop
        sel_dev = dev_indices[:need_dev]
        cal = [dev[i].as_dict() for i in sel_dev[: args.calibration_per_hop]]
        pilot = [dev[i].as_dict() for i in sel_dev[args.calibration_per_hop :]]
        test_sample = [test[i].as_dict() for i in test_indices[: args.test_per_hop]]
        for record in cal:
            record["split"] = "calibration"
            record["source"] = "official_dev"
        for record in pilot:
            record["split"] = "pilot"
            record["source"] = "official_dev"
        for record in test_sample:
            record["split"] = "test"
            record["source"] = "official_test"
        manifest["splits"].setdefault("calibration", []).extend(cal)
        manifest["splits"].setdefault("pilot", []).extend(pilot)
        manifest["splits"].setdefault("test", []).extend(test_sample)
        print(f"{hop}-hop: dev={len(dev)} test={len(test)} cal={len(cal)} pilot={len(pilot)} test_sample={len(test_sample)}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=1)
    print("wrote", out)
    for name, rows in manifest["splits"].items():
        print(name, len(rows), {h: sum(r["hop"] == h for r in rows) for h in (1, 2, 3)})


if __name__ == "__main__":
    main()
