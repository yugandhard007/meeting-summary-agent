# Meeting Notes Agent

Turns a meeting transcript into notes a team can act on: decisions, action items with owner and deadline, and open questions. Every decision and action item carries a verbatim quote from the transcript, and a deterministic check confirms the quote was really said before the item is kept. Runs locally against the Claude API or serverless on AWS (Lambda + Claude on Amazon Bedrock).

**Why the quote check matters:** a plain "summarise this meeting" prompt writes fluent action items, but it also invents owners, keeps tasks that were later reassigned, and turns "we should look into…" into commitments. Those mistakes are hard to spot in a summary. Here, the model has to point at the line it used, and anything it can't support is sent back for one repair round and then removed.

## Architecture

```mermaid
flowchart LR
    A[Transcript<br/>.txt / .vtt / .srt / markdown] --> B[Parse speaker turns]
    B --> C{Longer than<br/>12k chars?}
    C -- no --> D[Extract<br/>structured output]
    C -- yes --> E[Extract per chunk<br/>overlapping turns] --> F[Merge parts<br/>dedupe, keep final state]
    D --> G[Grounding check<br/>quote in transcript?<br/>owner in meeting?]
    F --> G
    G -- all pass --> H[Notes JSON + Markdown]
    G -- issues --> I[One repair round<br/>model sees the exact problems] --> J[Re-check, drop what still fails] --> H
```

On AWS:

```mermaid
flowchart LR
    U[curl / Postman] -->|POST /summaries| API[API Gateway HTTP API]
    API --> L[Lambda<br/>meeting_agent]
    S3in[(S3 incoming/)] -->|ObjectCreated| L
    L -->|Messages API| BR[Claude on Amazon Bedrock]
    L --> S3out[(S3 summaries/<br/>.json + .md)]
```

- **Structured output** with a pydantic schema (`MeetingNotes`), so the response is always valid JSON with the same fields.
- **Grounding** (`grounding.py`): each quote must match the transcript word-for-word (punctuation and case ignored, fuzzy ratio ≥ 0.85 for small slips) and be at least 4 words long; each owner must be a speaker or named in the meeting.
- **Long meetings**: split on speaker turns with a two-turn overlap so a commitment that straddles a boundary isn't lost, then a merge step removes duplicates and keeps only the final version of a reassigned task.
- **Two triggers on AWS**: the HTTP API returns the notes directly (30-second API Gateway limit); dropping a file in `incoming/` has no time limit, for long recordings.
- **Least privilege**: the function gets `AmazonBedrockMantleInferenceAccess` and read/write on its own bucket only. The bucket blocks public access and is encrypted.

## Evaluation

`evals/` holds 12 meetings written for this project with hand-labelled decisions and action items (47 action items, 31 decisions). They cover the cases that break simple summarisers:

| Case | File |
|---|---|
| Task reassigned mid-meeting, decision reversed | `09_reassigned_and_reversed`, `11_quarterly_planning_long` |
| No action items at all (a brainstorm) | `08_brainstorm_no_actions` |
| Hindi-English code-mixed speech | `05_campaign_hinglish` |
| WebVTT captions from a video call | `10_client_call.vtt` |
| Timestamps, honorifics (`Mr. Kulkarni`) | `03_customer_escalation`, `12_residents_association` |
| Long meeting (79 turns) that exercises chunking | `11_quarterly_planning_long` |

Scoring (`evals/scoring.py`) is deterministic, no LLM grader: a predicted action item matches a gold one when their task descriptions share enough content words (token F1 ≥ 0.3), matched one-to-one; owner and deadline are then scored on matched pairs. The baseline is the single free-text prompt "Summarize … under Key updates, Decisions, Action items (with owner)". Every match decision is saved per meeting so it can be audited.

### Results

> **Pending first run.** Run `make eval-baseline` (needs an Anthropic API key or `ant auth login`) and paste `evals/results/<run>/summary.md` here.

| Metric | Agent | Baseline |
|---|---|---|
| Action items precision | – | – |
| Action items recall | – | – |
| Owner correct | – | – |
| Due date correct | – | – |
| Decisions precision / recall | – | – |
| Cost for 12 meetings (USD) | – | – |

## Run it

```bash
pip install -e ".[dev]"
ant auth login            # or: export ANTHROPIC_API_KEY=...

meeting-agent summarize evals/data/transcripts/09_reassigned_and_reversed.txt
meeting-agent summarize meeting.vtt --json          # full result: notes, dropped items, token usage
meeting-agent ask meeting.txt "Who owns the API docs?"
meeting-agent --provider bedrock summarize meeting.txt   # Claude on Amazon Bedrock, uses your AWS credentials

make test                 # 19 offline tests, no API calls
make eval-baseline        # agent vs baseline on the 12 labelled meetings
```

Default model is `claude-opus-5-5` at low effort (`--model` / `--effort` to change).

### Deploy to AWS

Requires the AWS SAM CLI and Bedrock model access in your region.

```bash
make deploy               # builds the Lambda package and runs `sam deploy --guided`
curl -F "file=@meeting.txt" https://<api-id>.execute-api.<region>.amazonaws.com/summaries
aws s3 cp long_meeting.vtt s3://<bucket>/incoming/   # notes appear under summaries/
```

## Project layout

```
src/meeting_agent/   schema, transcript parsing + chunking, grounding check, agent pipeline, CLI
aws/                 Lambda handler (HTTP + S3 triggers) and SAM template
evals/               12 labelled meetings, scorer, eval runner
tests/               offline tests with a fake model
```

## Limitations and next steps

- The eval set is small and written for this project; real recordings come with ASR errors and crosstalk. Next: add 20 meetings from the public AMI corpus, labelled the same way.
- Task matching uses word overlap, which under-counts heavy paraphrases. The saved match tables make these easy to review by hand.
- Owners are first names as spoken; mapping them to user accounts (for Jira or Slack follow-ups) is the obvious next integration.

Inspired by a basic single-prompt Lambda summariser, which is kept here as the evaluation baseline.

## License

MIT
