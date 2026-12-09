SYSTEM = """You turn meeting transcripts into notes a team can act on.

Rules:
- Use only what is in the transcript. Never add tasks, owners or dates that were not said.
- An action item needs a person who committed to it ("I'll...", "I can take that") or was asked and agreed. General wishes ("we should look into...") with no one taking them on go to open_questions, not action_items.
- If a task or decision was changed later in the meeting, keep only the final version and the final owner.
- A proposal that was rejected or put on hold is not a decision.
- owner is the person's first name as it appears in the transcript.
- due is the deadline in the words used in the meeting. Do not convert it to a date.
- Every evidence field is copied character for character from the transcript: 5 to 25 consecutive words from one speaker turn. Do not paraphrase it or join two turns.
- If there are no decisions or action items, return empty lists. That is a valid answer.
"""

EXTRACT = """Attendees who spoke: {people}

Transcript{part}:
<transcript>
{transcript}
</transcript>

Write the meeting notes."""

MERGE = """These are notes from consecutive parts of one long meeting (the parts overlap by a few turns).
Merge them into notes for the whole meeting:
- Combine duplicates into one item (the same task mentioned in two parts is one task).
- If a later part changes or cancels an earlier task or decision, keep only the final state.
- Keep evidence quotes exactly as they are. Do not write new ones.
- Write a fresh 3 to 6 bullet summary for the whole meeting.

Attendees who spoke: {people}

{parts}"""

REPAIR = """Your notes failed an automatic check against the transcript. Problems:
{problems}

Fix every problem: copy each evidence quote exactly from the transcript, use the owner's name as it appears there, and remove any item the transcript does not support. Keep everything that passed.

Attendees who spoke: {people}

<transcript>
{transcript}
</transcript>

<notes>
{notes}
</notes>

Return the corrected notes."""

ANSWER = """Answer the question using only the meeting transcript below. Quote the line that supports your answer. If the transcript does not answer it, say so.

<transcript>
{transcript}
</transcript>

Question: {question}"""

# The single-prompt approach this project started from; kept as the eval baseline.
BASELINE = """Summarize the following meeting notes.
Use short bullet points under three headings: Key updates, Decisions, Action items (with owner).

Meeting notes:
{transcript}"""
