"""The pipeline: parse -> extract (map over chunks for long meetings) -> merge ->
verify against the transcript -> one repair round -> drop what still fails."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from . import grounding, prompts
from .schema import MeetingNotes
from .transcript import Turn, chunk_turns, parse_transcript, render, speakers


@dataclass
class AgentResult:
    notes: MeetingNotes
    dropped: list[dict] = field(default_factory=list)
    repaired: bool = False
    chunks: int = 1
    issues_before_repair: int = 0
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return {"notes": self.notes.model_dump(), "dropped": self.dropped, "repaired": self.repaired,
                "chunks": self.chunks, "issues_before_repair": self.issues_before_repair,
                "usage": self.usage, "seconds": round(self.seconds, 2)}


class MeetingAgent:
    def __init__(self, llm, max_chars: int = 12000, repair: bool = True):
        self.llm = llm
        self.max_chars = max_chars
        self.repair = repair

    def _extract(self, turns: list[Turn], people: list[str], part: str = "") -> MeetingNotes:
        user = prompts.EXTRACT.format(people=", ".join(people), part=part, transcript=render(turns))
        return self.llm.structured("extract", prompts.SYSTEM, user, MeetingNotes)

    def run(self, raw_transcript: str) -> AgentResult:
        t0 = time.perf_counter()
        turns = parse_transcript(raw_transcript)
        if not turns:
            raise ValueError("transcript is empty")
        people = speakers(turns)
        full_text = render(turns)

        chunks = chunk_turns(turns, self.max_chars)
        if len(chunks) == 1:
            notes = self._extract(turns, people)
        else:
            parts = [self._extract(c, people, f" (part {i + 1} of {len(chunks)})") for i, c in enumerate(chunks)]
            body = "\n\n".join(f"<part n=\"{i + 1}\">\n{p.model_dump_json(indent=1)}\n</part>" for i, p in enumerate(parts))
            notes = self.llm.structured("merge", prompts.SYSTEM,
                                        prompts.MERGE.format(people=", ".join(people), parts=body), MeetingNotes)

        issues = grounding.check(notes, full_text, people)
        n_before = len(issues)
        repaired = False
        if issues and self.repair:
            problems = "\n".join(f"- {i.kind} #{i.index + 1}: {i.problem}" for i in issues)
            notes = self.llm.structured("repair", prompts.SYSTEM, prompts.REPAIR.format(
                problems=problems, people=", ".join(people), transcript=full_text,
                notes=notes.model_dump_json(indent=1)), MeetingNotes)
            repaired = True
            issues = grounding.check(notes, full_text, people)
        notes, dropped = grounding.drop_flagged(notes, issues)

        u = self.llm.usage
        return AgentResult(notes=notes, dropped=dropped, repaired=repaired, chunks=len(chunks),
                           issues_before_repair=n_before,
                           usage={"calls": u.calls, "input_tokens": u.input_tokens,
                                  "output_tokens": u.output_tokens, "steps": list(u.history)},
                           seconds=time.perf_counter() - t0)

    def ask(self, raw_transcript: str, question: str) -> str:
        text = render(parse_transcript(raw_transcript))
        return self.llm.text("ask", prompts.SYSTEM, prompts.ANSWER.format(transcript=text, question=question))


def baseline(llm, raw_transcript: str) -> str:
    """Single free-text prompt, no schema, no verification."""
    return llm.text("baseline", "You are a helpful assistant.", prompts.BASELINE.format(transcript=raw_transcript))
