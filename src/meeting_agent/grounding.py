"""Deterministic checks that every decision and action item is backed by the transcript.

A model can write a fluent action item that nobody agreed to. Each item must therefore
carry a verbatim quote, and this module confirms the quote really occurs in the
transcript (allowing for small punctuation and casing differences) and that the owner
is someone who was in the meeting or named in it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .schema import MeetingNotes
from .transcript import first_name

_WORD = re.compile(r"[a-z0-9]+")


def _words(s: str) -> list[str]:
    return _WORD.findall(s.lower().replace("’", "'"))


def quote_score(quote: str, transcript: str) -> float:
    """1.0 if the quote's words appear contiguously in the transcript, else the best
    fuzzy ratio over windows of the same length."""
    q = _words(quote)
    t = _words(transcript)
    if not q:
        return 0.0
    qs = " ".join(q)
    if qs in " ".join(t):
        return 1.0
    n = len(q)
    best = 0.0
    first = set(q[:3])
    for i in range(0, max(1, len(t) - n + 1)):
        if t[i] not in first and i % 4:
            continue
        r = SequenceMatcher(None, qs, " ".join(t[i:i + n])).ratio()
        if r > best:
            best = r
    return best


MIN_QUOTE_WORDS = 4  # shorter quotes ("Agreed.") match almost anything


def _evidence_problem(quote: str, transcript: str, threshold: float) -> str | None:
    if len(_words(quote)) < MIN_QUOTE_WORDS:
        return f"evidence quote too short to verify: {quote!r}"
    if quote_score(quote, transcript) < threshold:
        return f"evidence quote not found in transcript: {quote!r}"
    return None


@dataclass
class Issue:
    kind: str       # "decision" | "action_item" | "open_question"
    index: int
    problem: str


def check(notes: MeetingNotes, transcript: str, people: list[str], threshold: float = 0.85) -> list[Issue]:
    issues: list[Issue] = []
    known = {p.lower() for p in people}
    text_lower = transcript.lower()
    for i, d in enumerate(notes.decisions):
        if (p := _evidence_problem(d.evidence, transcript, threshold)):
            issues.append(Issue("decision", i, p))
    for i, a in enumerate(notes.action_items):
        if (p := _evidence_problem(a.evidence, transcript, threshold)):
            issues.append(Issue("action_item", i, p))
        if a.owner:
            first = first_name(a.owner).lower()
            if first not in known and not re.search(rf"\b{re.escape(first)}\b", text_lower):
                issues.append(Issue("action_item", i, f"owner {a.owner!r} is not a speaker or named in the transcript"))
    for i, q in enumerate(notes.open_questions):
        if (p := _evidence_problem(q.evidence, transcript, threshold)):
            issues.append(Issue("open_question", i, p))
    return issues


def drop_flagged(notes: MeetingNotes, issues: list[Issue]) -> tuple[MeetingNotes, list[dict]]:
    bad = {(i.kind, i.index) for i in issues}
    dropped: list[dict] = []
    keep = {"decision": [], "action_item": [], "open_question": []}
    for kind, items in (("decision", notes.decisions), ("action_item", notes.action_items),
                        ("open_question", notes.open_questions)):
        for i, item in enumerate(items):
            if (kind, i) in bad:
                dropped.append({"kind": kind, "item": item.model_dump(),
                                "problems": [x.problem for x in issues if (x.kind, x.index) == (kind, i)]})
            else:
                keep[kind].append(item)
    cleaned = notes.model_copy(update={"decisions": keep["decision"], "action_items": keep["action_item"],
                                       "open_questions": keep["open_question"]})
    return cleaned, dropped
