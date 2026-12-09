"""Run the agent (and optionally the single-prompt baseline) over the labelled meetings.

    python evals/run_eval.py --provider anthropic            # agent only
    python evals/run_eval.py --provider anthropic --baseline # agent + baseline
    python evals/run_eval.py --max-chars 3000                # force the chunked path

Writes evals/results/<run>/: per-meeting JSON, match tables, and summary.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))
sys.path.insert(0, str(ROOT))

from meeting_agent.agent import MeetingAgent, baseline  # noqa: E402
from meeting_agent.llm import LLM  # noqa: E402
from scoring import parse_baseline, prf, score_meeting  # noqa: E402

# USD per million tokens (input, output) for cost estimates; edit if prices change.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


def price(model: str, inp: int, out: int) -> float | None:
    key = model.replace("anthropic.", "")
    if key not in PRICES:
        return None
    pi, po = PRICES[key]
    return (inp * pi + out * po) / 1e6


def aggregate(scores: list[dict]) -> dict:
    a = {k: sum(s["actions"][k] for s in scores) for k in scores[0]["actions"]}
    d = {k: sum(s["decisions"][k] for s in scores) for k in scores[0]["decisions"]}
    return {
        "action_items": prf(a["tp"], a["pred"], a["gold"]),
        "owner_accuracy": a["owner_correct"] / a["tp"] if a["tp"] else 0.0,
        "due_accuracy": a["due_correct"] / a["due_gold"] if a["due_gold"] else 0.0,
        "decisions": prf(d["tp"], d["pred"], d["gold"]),
        "counts": {"actions": a, "decisions": d},
    }


def write_summary(out: Path, systems: dict, meta: dict, config: dict, cost_override: dict | None = None) -> str:
    n = config["meetings"]
    summary = {k: aggregate(v) for k, v in systems.items()}
    for k in summary:
        mm = meta[k]
        summary[k]["cost_usd"] = (cost_override or {}).get(k, price(config["model"], mm["in"], mm["out"]))
        summary[k]["mean_seconds"] = mm["secs"] / n
        summary[k]["llm_calls"] = mm["calls"]
        if k == "agent":
            summary[k]["meetings_repaired"] = mm["repaired"]
            summary[k]["items_dropped_by_grounding"] = mm["dropped"]
    summary["config"] = config
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    def pct(x):
        return f"{100 * x:.0f}%"
    rows = ["| Metric | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    metrics = [("Action items precision", lambda s: pct(s["action_items"]["precision"])),
               ("Action items recall", lambda s: pct(s["action_items"]["recall"])),
               ("Action items F1", lambda s: pct(s["action_items"]["f1"])),
               ("Owner correct (matched items)", lambda s: pct(s["owner_accuracy"])),
               ("Due date correct (matched items)", lambda s: pct(s["due_accuracy"])),
               ("Decisions precision", lambda s: pct(s["decisions"]["precision"])),
               ("Decisions recall", lambda s: pct(s["decisions"]["recall"])),
               ("Mean seconds per meeting", lambda s: f"{s['mean_seconds']:.1f}"),
               ("Total cost (USD)", lambda s: "n/a" if s["cost_usd"] is None else f"{s['cost_usd']:.3f}")]
    for name, fn in metrics:
        rows.append(f"| {name} | " + " | ".join(fn(summary[k]) for k in systems) + " |")
    md = "\n".join(rows)
    md += f"\n\nConfig: {json.dumps(config)}\n"
    md += (f"\nAgent: {meta['agent']['repaired']} meeting(s) needed a repair round; "
           f"{meta['agent']['dropped']} item(s) dropped by the grounding check.\n")
    (out / "summary.md").write_text(md)
    return md


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "bedrock"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-chars", type=int, default=12000)
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on file names")
    args = ap.parse_args()

    files = sorted((ROOT / "data" / "transcripts").iterdir())
    if args.only:
        files = [f for f in files if args.only in f.name]
    run = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "results" / run
    out.mkdir(parents=True)

    systems = {"agent": []}
    if args.baseline:
        systems["baseline"] = []
    meta = {"agent": {"in": 0, "out": 0, "secs": 0.0, "calls": 0, "repaired": 0, "dropped": 0},
            "baseline": {"in": 0, "out": 0, "secs": 0.0, "calls": 0}}
    model_name = None

    for f in files:
        gold = json.loads((ROOT / "data" / "gold" / (f.stem + ".json")).read_text())
        raw = f.read_text(encoding="utf-8")

        llm = LLM(args.provider, args.model, args.effort)
        model_name = llm.model
        res = MeetingAgent(llm, max_chars=args.max_chars, repair=not args.no_repair).run(raw)
        n = res.notes
        sc = score_meeting([a.model_dump() for a in n.action_items], [d.decision for d in n.decisions], gold)
        systems["agent"].append(sc)
        m = meta["agent"]
        m["in"] += res.usage["input_tokens"]; m["out"] += res.usage["output_tokens"]
        m["secs"] += res.seconds; m["calls"] += res.usage["calls"]
        m["repaired"] += res.repaired; m["dropped"] += len(res.dropped)
        (out / f"{f.stem}.agent.json").write_text(json.dumps({"result": res.to_dict(), "score": sc}, indent=2, ensure_ascii=False))
        line = f"{f.stem:34s} agent  actions {sc['actions']['tp']}/{sc['actions']['gold']} (pred {sc['actions']['pred']})"

        if args.baseline:
            bl = LLM(args.provider, args.model, args.effort)
            t0 = time.perf_counter()
            text = baseline(bl, raw)
            secs = time.perf_counter() - t0
            acts, decs = parse_baseline(text)
            bsc = score_meeting(acts, decs, gold)
            systems["baseline"].append(bsc)
            b = meta["baseline"]
            b["in"] += bl.usage.input_tokens; b["out"] += bl.usage.output_tokens; b["secs"] += secs; b["calls"] += 1
            (out / f"{f.stem}.baseline.json").write_text(json.dumps({"text": text, "score": bsc, "usage": {"input_tokens": bl.usage.input_tokens, "output_tokens": bl.usage.output_tokens}, "seconds": round(secs, 2)}, indent=2, ensure_ascii=False))
            line += f" | baseline {bsc['actions']['tp']}/{bsc['actions']['gold']} (pred {bsc['actions']['pred']})"
        print(line, flush=True)

    config = {"model": model_name, "provider": args.provider, "effort": args.effort,
              "max_chars": args.max_chars, "repair": not args.no_repair, "meetings": len(files)}
    print("\n" + write_summary(out, systems, meta, config))
    print(f"Results in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
