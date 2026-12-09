"""Output schema. Every decision and action item carries a verbatim quote from the
transcript, so a deterministic check can confirm it was really said."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ActionItem(BaseModel):
    task: str = Field(description="What has to be done, as a short imperative sentence.")
    owner: Optional[str] = Field(
        description="First name of the person who committed to or was given the task. "
        "null if nobody took it on."
    )
    due: Optional[str] = Field(
        description="Deadline exactly as said in the meeting (e.g. 'Friday', '15 March'). null if none."
    )
    evidence: str = Field(
        description="A short verbatim quote (5-25 words) copied exactly from the transcript "
        "that shows this task was agreed."
    )


class Decision(BaseModel):
    decision: str = Field(description="The decision that was made, as one sentence.")
    evidence: str = Field(description="A short verbatim quote copied exactly from the transcript.")


class OpenQuestion(BaseModel):
    question: str = Field(description="A question or risk raised but not resolved.")
    evidence: str = Field(description="A short verbatim quote copied exactly from the transcript.")


class MeetingNotes(BaseModel):
    title: str = Field(description="A short title for the meeting.")
    summary: list[str] = Field(description="3 to 6 bullet points: the key updates, most important first.")
    decisions: list[Decision] = Field(description="Only final decisions. A proposal that was rejected or reversed is not a decision.")
    action_items: list[ActionItem] = Field(description="Only tasks someone committed to or was asked to do. Use the final owner if a task was reassigned. Empty list if there are none.")
    open_questions: list[OpenQuestion] = Field(description="Unresolved questions and risks.")
