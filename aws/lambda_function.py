"""AWS Lambda entry point. Two triggers:

1. HTTP API  POST /summaries   body: a .txt upload (multipart/form-data, field 'file'),
   raw text, or JSON {"transcript": "...", "question": "..."}.  Returns the notes as JSON
   and stores them in S3.
2. S3        a .txt/.vtt/.srt dropped under  incoming/  is summarised into  summaries/<name>.json
   and  summaries/<name>.md  (no 30-second API Gateway limit on this path).
"""

from __future__ import annotations

import base64
import json
import os
import urllib.parse
from datetime import datetime, timezone
from email import message_from_bytes

import boto3

from meeting_agent import MeetingAgent
from meeting_agent.llm import LLM
from meeting_agent.render import to_markdown

BUCKET = os.environ["OUTPUT_BUCKET"]
MAX_BYTES = 1_000_000
s3 = boto3.client("s3")
_agent = None


def agent() -> MeetingAgent:
    global _agent
    if _agent is None:
        _agent = MeetingAgent(LLM(provider="bedrock", effort=os.getenv("EFFORT", "low")))
    _agent.llm.usage.__init__()  # per-request usage
    return _agent


def _resp(code: int, body: dict) -> dict:
    return {"statusCode": code, "headers": {"content-type": "application/json"},
            "body": json.dumps(body, ensure_ascii=False)}


def read_body(event: dict) -> tuple[str, str | None]:
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    ctype = headers.get("content-type", "text/plain")
    body = event.get("body") or ""
    data = base64.b64decode(body) if event.get("isBase64Encoded") else body.encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ValueError("transcript too large (limit 1 MB)")
    if ctype.startswith("application/json"):
        obj = json.loads(data or b"{}")
        return obj.get("transcript", ""), obj.get("question")
    if ctype.startswith("multipart/"):
        # The parser needs the Content-Type header (it carries the boundary).
        msg = message_from_bytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + data)
        text, question = "", None
        for part in msg.walk():
            if part.is_multipart():
                continue
            name = part.get_param("name", header="content-disposition")
            payload = (part.get_payload(decode=True) or b"").decode("utf-8", errors="replace")
            if name == "question":
                question = payload.strip()
            elif part.get_filename() or name in ("file", "document", "transcript"):
                text += payload + "\n"
        return text, question
    return data.decode("utf-8", errors="replace"), None


def _save(stem: str, result) -> str:
    s3.put_object(Bucket=BUCKET, Key=f"summaries/{stem}.json",
                  Body=json.dumps(result.to_dict(), ensure_ascii=False, indent=2).encode(),
                  ContentType="application/json")
    s3.put_object(Bucket=BUCKET, Key=f"summaries/{stem}.md", Body=to_markdown(result.notes).encode(),
                  ContentType="text/markdown; charset=utf-8")
    return f"s3://{BUCKET}/summaries/{stem}.json"


def handle_s3(event: dict) -> dict:
    done = []
    for rec in event["Records"]:
        bucket = rec["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(rec["s3"]["object"]["key"])
        raw = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8", errors="replace")
        stem = key.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        done.append(_save(stem, agent().run(raw)))
    return {"saved": done}


def lambda_handler(event, context):
    if "Records" in event:
        return handle_s3(event)
    try:
        text, question = read_body(event)
    except (ValueError, json.JSONDecodeError) as e:
        return _resp(400, {"error": str(e)})
    if not text.strip():
        return _resp(400, {"error": "no transcript found: send a .txt file as 'file', raw text, or JSON {\"transcript\": ...}"})
    try:
        if question:
            return _resp(200, {"answer": agent().ask(text, question)})
        result = agent().run(text)
    except Exception as e:  # surfaced in CloudWatch; the client gets a clean 502
        print(f"summary failed: {type(e).__name__}: {e}")
        return _resp(502, {"error": "summary generation failed, see logs"})
    stem = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    location = _save(stem, result)
    print(json.dumps({"chunks": result.chunks, "repaired": result.repaired, "dropped": len(result.dropped),
                      "usage": {k: v for k, v in result.usage.items() if k != "steps"}, "seconds": round(result.seconds, 2)}))
    return _resp(200, {"s3": location, **result.to_dict()})
