"""Deterministic scoring against hand-labelled gold notes.

A predicted action item matches a gold one when their task descriptions share enough
content words (token F1 >= TASK_THRESHOLD after stop-word removal and light stemming).
Matching is one-to-one and greedy by similarity. Owner and due date are then scored
only on matched pairs. No LLM is used to grade, so results are reproducible; the
per-item match table is written out so a person can audit every decision."""

from __future__ import annotations

import re

TASK_THRESHOLD = 0.3
DECISION_THRESHOLD = 0.3

_STOP = set("""a an the to of for and or in on at by with from into is are be it its this that these those
we our us you your i my me he she they them their his her as so if then than not no do does did done will
would can could should shall may might up out over about all any each more most other some such only own
same very just also back after before new next please let lets get got make made have has had""".split())
_HONORIFICS = {"mr", "mrs", "ms", "dr", "prof"}


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_tokens(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def token_f1(a: str, b: str) -> float:
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta or not tb:
        return 0.0
    common = len(ta & tb)
    if not common:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def norm_name(name) -> str:
    if not name:
        return ""
    parts = [p for p in re.findall(r"[a-z]+", str(name).lower()) if p not in _HONORIFICS]
    return parts[0] if parts else ""


def norm_due(due) -> str:
    if not due:
        return ""
    return " ".join(w for w in re.findall(r"[a-z0-9]+", str(due).lower()) if w not in {"the", "by", "of"})


def greedy_match(pred: list[str], gold: list[str], threshold: float) -> list[tuple[int, int, float]]:
    pairs = sorted(((token_f1(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)), reverse=True)
    used_p, used_g, out = set(), set(), []
    for s, i, j in pairs:
        if s < threshold:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((i, j, s))
    return out


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else (1.0 if n_gold == 0 else 0.0)
    r = tp / n_gold if n_gold else (1.0 if n_pred == 0 else 0.0)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def score_meeting(pred_actions: list[dict], pred_decisions: list[str], gold: dict) -> dict:
    """pred_actions: [{"task", "owner", "due"}] (owner/due may be None, or for the free-text
    baseline a raw line in which the owner's name is searched)."""
    g_actions = gold["action_items"]
    m = greedy_match([a["task"] for a in pred_actions], [g["task"] for g in g_actions], TASK_THRESHOLD)
    owner_ok = due_ok = due_n = 0
    rows = []
    for i, j, s in m:
        p, g = pred_actions[i], g_actions[j]
        gold_owners = g["owner"] if isinstance(g["owner"], list) else [g["owner"]]
        gold_owners = [norm_name(o) for o in gold_owners if o]
        if p.get("owner_line") is not None:  # baseline: owner name must appear in the bullet
            line = p["owner_line"].lower()
            o_ok = any(re.search(rf"\b{o}\b", line) for o in gold_owners) if gold_owners else True
        else:
            o_ok = norm_name(p.get("owner")) in gold_owners if gold_owners else not p.get("owner")
        owner_ok += o_ok
        if g.get("due"):
            due_n += 1
            gd, pd = norm_due(g["due"]), norm_due(p.get("due") or p.get("owner_line") or "")
            due_ok += bool(pd) and (gd in pd or pd in gd)
        rows.append({"pred": p["task"], "gold": g["task"], "sim": round(s, 2), "owner_ok": bool(o_ok)})
    matched_p = {i for i, _, _ in m}
    matched_g = {j for _, j, _ in m}
    rows += [{"pred": a["task"], "gold": None} for i, a in enumerate(pred_actions) if i not in matched_p]
    rows += [{"pred": None, "gold": g["task"]} for j, g in enumerate(g_actions) if j not in matched_g]

    dm = greedy_match(pred_decisions, [d["text"] for d in gold["decisions"]], DECISION_THRESHOLD)
    return {
        "actions": {"tp": len(m), "pred": len(pred_actions), "gold": len(g_actions),
                    "owner_correct": owner_ok, "due_correct": due_ok, "due_gold": due_n},
        "decisions": {"tp": len(dm), "pred": len(pred_decisions), "gold": len(gold["decisions"])},
        "rows": rows,
    }


def parse_baseline(text: str) -> tuple[list[dict], list[str]]:
    """Pull bullets out of the 'Decisions' and 'Action items' sections of free text."""
    section = None
    actions, decisions = [], []
    for line in text.splitlines():
        s = line.strip()
        head = re.sub(r"[#*_:\s]+", " ", s).strip().lower()
        if head.startswith("decision") and len(head) < 30:
            section = "d"; continue
        if head.startswith("action item") and len(head) < 40:
            section = "a"; continue
        if head.startswith("key update") and len(head) < 30:
            section = None; continue
        if re.match(r"^(#+\s|\*\*[^*]+\*\*\s*$)", s):
            section = None; continue
        m = re.match(r"^(?:[-*•]|\d+[.)])\s+(.*)", s)
        if not m or section is None:
            continue
        item = m.group(1).replace("**", "").strip()
        if re.match(r"^(none|no (tasks|action items|decisions|formal))\b", item.lower()):
            continue  # the model saying there are none is not an item
        if section == "d":
            decisions.append(item)
        else:
            actions.append({"task": item, "owner_line": item})
    return actions, decisions
