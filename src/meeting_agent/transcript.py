"""Parse transcripts in the common formats into speaker turns, and split long ones.

Supported: 'Name: text', '**Name**: "text"' (markdown), '[00:01:02] Name: text',
WebVTT ('<v Name>text' or cue text 'Name: text') and SRT. Lines without a speaker
are attached to the previous turn.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TS = r"(?:\[?\(?\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?\)?\]?\s*)"
_SPEAKER_LINE = re.compile(
    rf"^\s*{_TS}?(?:[-*]\s*)?\**(?P<name>[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){{0,3}})\**"
    r"(?:\s*\([^)]{1,60}\))?\**\s*:\s*\**\s*(?P<text>.+)$"
)
_VTT_VOICE = re.compile(r"^\s*<v\s+(?P<name>[^>]+)>(?P<text>.*?)(?:</v>)?\s*$")
_CUE_TIMING = re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}\s*-->\s*")
_SKIP_NAMES = {"Note", "Notes", "Location", "Date", "Attendees", "Agenda", "Time", "Subject", "Http", "Https"}


_HONORIFICS = {"mr", "mrs", "ms", "dr", "prof", "shri", "smt"}


def first_name(name: str) -> str:
    """'Mr. Kulkarni' -> 'Kulkarni', 'Elon Musk' -> 'Elon'."""
    parts = [p for p in name.replace(".", ". ").split() if p.strip(".").lower() not in _HONORIFICS]
    return parts[0].strip(".,") if parts else name.strip()


@dataclass
class Turn:
    idx: int
    speaker: str
    text: str


def _clean(text: str) -> str:
    text = text.strip().strip("*").strip()
    if len(text) >= 2 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1]
    return text.strip()


def parse_transcript(raw: str) -> list[Turn]:
    turns: list[Turn] = []
    for line in raw.replace("\r\n", "\n").split("\n"):
        s = line.strip()
        if not s or s == "WEBVTT" or s.isdigit() or _CUE_TIMING.match(s) or set(s) <= set("-*=_#"):
            continue
        m = _VTT_VOICE.match(s) or _SPEAKER_LINE.match(s)
        if m and m.group("name").strip() not in _SKIP_NAMES:
            name = first_name(m.group("name"))
            text = _clean(m.group("text"))
            if turns and turns[-1].speaker == name:
                turns[-1].text += " " + text
            else:
                turns.append(Turn(len(turns), name, text))
        elif turns:
            turns[-1].text += " " + _clean(s)
        else:
            turns.append(Turn(0, "Header", _clean(s)))
    return turns


def speakers(turns: list[Turn]) -> list[str]:
    seen: list[str] = []
    for t in turns:
        if t.speaker != "Header" and t.speaker not in seen:
            seen.append(t.speaker)
    return seen


def render(turns: list[Turn]) -> str:
    return "\n".join(f"{t.speaker}: {t.text}" for t in turns)


def chunk_turns(turns: list[Turn], max_chars: int, overlap_turns: int = 2) -> list[list[Turn]]:
    """Split on turn boundaries into chunks of at most ~max_chars, repeating the last
    few turns of a chunk at the start of the next one so a commitment that spans the
    boundary is not lost."""
    if sum(len(t.text) + len(t.speaker) + 2 for t in turns) <= max_chars:
        return [turns]
    chunks: list[list[Turn]] = []
    cur: list[Turn] = []
    size = 0
    for t in turns:
        n = len(t.text) + len(t.speaker) + 2
        if cur and size + n > max_chars:
            chunks.append(cur)
            cur = cur[-overlap_turns:] if overlap_turns else []
            size = sum(len(x.text) + len(x.speaker) + 2 for x in cur)
        cur.append(t)
        size += n
    if cur:
        chunks.append(cur)
    return chunks
