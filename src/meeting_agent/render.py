from .schema import MeetingNotes


def to_markdown(notes: MeetingNotes) -> str:
    out = [f"# {notes.title}", "", "## Summary"]
    out += [f"- {s}" for s in notes.summary]
    out += ["", "## Decisions"]
    out += [f"- {d.decision}  \n  > \"{d.evidence}\"" for d in notes.decisions] or ["- None"]
    out += ["", "## Action items", "", "| Owner | Task | Due |", "|---|---|---|"]
    out += [f"| {a.owner or 'Unassigned'} | {a.task} | {a.due or '-'} |" for a in notes.action_items] or ["| - | None | - |"]
    out += ["", "## Open questions and risks"]
    out += [f"- {q.question}" for q in notes.open_questions] or ["- None"]
    return "\n".join(out) + "\n"
