"""Grounded meeting-notes agent: transcript in, verified decisions and action items out."""

from .schema import ActionItem, Decision, MeetingNotes, OpenQuestion
from .agent import MeetingAgent, AgentResult

__all__ = ["ActionItem", "Decision", "MeetingNotes", "OpenQuestion", "MeetingAgent", "AgentResult"]
__version__ = "0.1.0"
