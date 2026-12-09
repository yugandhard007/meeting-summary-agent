"""Re-score a saved run against the current gold labels and scorer, without calling the model.

    python evals/rescore.py evals/results/<run>

Use after correcting a label or fixing the scorer, so the numbers stay tied to the
exact model outputs that were saved. Rewrites summary.md / summary.json in place and
keeps the original as summary.original.md.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_eval import write_summary  # noqa: E402
from scoring import parse_baseline, score_meeting  # noqa: E402


def main(run_dir: str) -> int:
    out = Path(run_dir)
    old = json.loads((out / "summary.json").read_text())
    config = old["config"]
    if not (out / "summary.original.md").exists():
        shutil.copy(out / "summary.md", out / "summary.original.md")
    systems = {"agent": []}
    meta = {"agent": {"in": 0, "out": 0, "secs": 0.0, "calls": 0, "repaired": 0, "dropped": 0},
            "baseline": {"in": 0, "out": 0, "secs": 0.0, "calls": 0}}
    has_baseline = any(out.glob("*.baseline.json"))
    if has_baseline:
        systems["baseline"] = []
    for f in sorted(out.glob("*.agent.json")):
        stem = f.name.split(".")[0]
        gold = json.loads((ROOT / "data" / "gold" / f"{stem}.json").read_text())
        saved = json.loads(f.read_text())
        res = saved["result"]
        notes = res["notes"]
        sc = score_meeting(notes["action_items"], [d["decision"] for d in notes["decisions"]], gold)
        saved["score"] = sc
        f.write_text(json.dumps(saved, indent=2, ensure_ascii=False))
        systems["agent"].append(sc)
        m = meta["agent"]
        m["in"] += res["usage"]["input_tokens"]; m["out"] += res["usage"]["output_tokens"]
        m["secs"] += res["seconds"]; m["calls"] += res["usage"]["calls"]
        m["repaired"] += res["repaired"]; m["dropped"] += len(res["dropped"])
        if has_baseline:
            bf = out / f"{stem}.baseline.json"
            b = json.loads(bf.read_text())
            acts, decs = parse_baseline(b["text"])
            b["score"] = score_meeting(acts, decs, gold)
            bf.write_text(json.dumps(b, indent=2, ensure_ascii=False))
            systems["baseline"].append(b["score"])
    if has_baseline:
        # Baseline tokens and time were not saved per meeting; carry the run totals over.
        ob = old["baseline"]
        meta["baseline"].update(calls=ob["llm_calls"], secs=ob["mean_seconds"] * config["meetings"])
    override = {"baseline": old["baseline"]["cost_usd"]} if has_baseline else None
    md = write_summary(out, systems, meta, config, override)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
