"""meeting-agent summarize notes.txt [--json] | meeting-agent ask notes.txt "question" """

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import MeetingAgent
from .llm import LLM
from .render import to_markdown


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="meeting-agent")
    p.add_argument("--provider", choices=["anthropic", "bedrock"], default="anthropic")
    p.add_argument("--model", default=None)
    p.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("file")
    s.add_argument("--json", action="store_true", help="print the full JSON result")
    a = sub.add_parser("ask")
    a.add_argument("file")
    a.add_argument("question")
    args = p.parse_args(argv)

    agent = MeetingAgent(LLM(args.provider, args.model, args.effort))
    raw = Path(args.file).read_text(encoding="utf-8")
    if args.cmd == "summarize":
        res = agent.run(raw)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(to_markdown(res.notes))
            if res.dropped:
                print(f"_{len(res.dropped)} item(s) removed because the transcript did not support them._", file=sys.stderr)
    else:
        print(agent.ask(raw, args.question))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
