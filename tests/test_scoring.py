import json
from pathlib import Path

from scoring import parse_baseline, score_meeting, token_f1

GOLD_DIR = Path(__file__).resolve().parents[1] / "evals" / "data" / "gold"

def test_gold_scores_perfectly_against_itself():
    for f in GOLD_DIR.glob("*.json"):
        g = json.loads(f.read_text())
        preds = [{"task": a["task"], "owner": a["owner"][0] if isinstance(a["owner"], list) else a["owner"],
                  "due": a["due"]} for a in g["action_items"]]
        s = score_meeting(preds, [d["text"] for d in g["decisions"]], g)
        assert s["actions"]["tp"] == s["actions"]["gold"] == s["actions"]["owner_correct"], f.name
        assert s["decisions"]["tp"] == s["decisions"]["gold"], f.name

def test_paraphrase_matches_but_unrelated_does_not():
    assert token_f1("Write the rollback runbook", "Arjun to draft a short rollback runbook") >= 0.3
    assert token_f1("Write the rollback runbook", "Set up the drift dashboard") < 0.3

def test_wrong_owner_counts():
    g = {"decisions": [], "action_items": [{"task": "Write the API docs", "owner": "Aisha", "due": "before the 10th"}]}
    s = score_meeting([{"task": "Write API docs", "owner": "Ben", "due": "the 10th"}], [], g)
    assert s["actions"]["tp"] == 1 and s["actions"]["owner_correct"] == 0 and s["actions"]["due_correct"] == 1

def test_parse_baseline_sections():
    text = """## Key updates
- v3 recall is 0.81
## Decisions
- Ship v3 to everyone
**Action items (with owner)**
- Arjun: simulate the lower threshold (by Wednesday)
- Sofia - update the release note
"""
    acts, decs = parse_baseline(text)
    assert decs == ["Ship v3 to everyone"]
    assert [a["task"] for a in acts][1] == "Sofia - update the release note"
