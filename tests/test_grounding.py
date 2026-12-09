from meeting_agent.grounding import check, drop_flagged, quote_score
from meeting_agent.schema import ActionItem, Decision, MeetingNotes

T = "Arjun: I'll simulate the lower threshold on last month's traffic and check the alert count.\nMeera: Good."

def notes(**kw):
    base = dict(title="t", summary=["s"], decisions=[], action_items=[], open_questions=[])
    base.update(kw)
    return MeetingNotes(**base)

def test_quote_exact_and_punctuation_insensitive():
    assert quote_score("I'll simulate the lower threshold on last month's traffic", T) == 1.0
    assert quote_score("i'll SIMULATE the lower threshold, on last month's traffic", T) == 1.0

def test_invented_quote_fails():
    assert quote_score("we will double the marketing budget next quarter", T) < 0.85

def test_check_flags_bad_evidence_and_unknown_owner():
    n = notes(action_items=[
        ActionItem(task="simulate", owner="Arjun", due=None, evidence="simulate the lower threshold on last month's traffic"),
        ActionItem(task="budget", owner="Zed", due=None, evidence="double the budget"),
    ], decisions=[Decision(decision="x", evidence="check the alert count")])
    issues = check(n, T, ["Arjun", "Meera"])
    assert {(i.kind, i.index) for i in issues} == {("action_item", 1)}
    assert len([i for i in issues if "owner" in i.problem]) == 1
    cleaned, dropped = drop_flagged(n, issues)
    assert [a.owner for a in cleaned.action_items] == ["Arjun"]
    assert dropped[0]["item"]["owner"] == "Zed"

def test_too_short_quote_is_flagged():
    n = notes(decisions=[Decision(decision="x", evidence="Good.")])
    assert "too short" in check(n, T, ["Arjun", "Meera"])[0].problem
