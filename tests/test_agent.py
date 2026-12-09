from meeting_agent.agent import MeetingAgent
from meeting_agent.llm import FakeLLM

RAW = "Meera: Let's ship v3 next week.\nArjun: I'll write the rollback runbook by Friday.\n"
GOOD = {"title": "t", "summary": ["ship v3"], "open_questions": [],
        "decisions": [{"decision": "Ship v3", "evidence": "Let's ship v3 next week."}],
        "action_items": [{"task": "Write rollback runbook", "owner": "Arjun", "due": "Friday",
                          "evidence": "I'll write the rollback runbook by Friday."}]}
BAD = {**GOOD, "action_items": GOOD["action_items"] + [
    {"task": "Book offsite", "owner": "Meera", "due": None, "evidence": "Meera will book the offsite venue"}]}

def test_clean_output_needs_one_call():
    llm = FakeLLM(lambda step, user: GOOD)
    res = MeetingAgent(llm).run(RAW)
    assert [s for s, _ in llm.calls] == ["extract"]
    assert not res.repaired and not res.dropped
    assert res.notes.action_items[0].owner == "Arjun"

def test_repair_round_fixes_hallucination():
    llm = FakeLLM(lambda step, user: BAD if step == "extract" else GOOD)
    res = MeetingAgent(llm).run(RAW)
    assert [s for s, _ in llm.calls] == ["extract", "repair"]
    assert res.repaired and res.issues_before_repair == 1
    assert len(res.notes.action_items) == 1
    assert "evidence quote not found" in llm.calls[1][1]

def test_unrepaired_items_are_dropped():
    llm = FakeLLM(lambda step, user: BAD)
    res = MeetingAgent(llm).run(RAW)
    assert len(res.notes.action_items) == 1
    assert res.dropped[0]["item"]["task"] == "Book offsite"

def test_long_meeting_uses_map_then_merge():
    raw = "\n".join(f"{'Meera' if i % 2 else 'Arjun'}: point {i} " + "y" * 100 for i in range(30))
    raw += "\nArjun: I'll write the rollback runbook by Friday.\nMeera: Let's ship v3 next week."
    llm = FakeLLM(lambda step, user: GOOD)
    res = MeetingAgent(llm, max_chars=1000).run(raw)
    steps = [s for s, _ in llm.calls]
    assert res.chunks > 1 and steps.count("extract") == res.chunks and steps[-1] == "merge"
