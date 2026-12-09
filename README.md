# Meeting Notes Agent

Turns a meeting transcript into notes a team can act on: decisions, action items with owner and deadline, and open questions. Every decision and action item carries a verbatim quote from the transcript, and a deterministic check confirms the quote was really said before the item is kept. Runs locally against the Claude API or serverless on AWS (Lambda + Claude on Amazon Bedrock).

**Demo** (live run: a meeting where tasks are reassigned and a decision is reversed, then a follow-up question; recorded with Claude): [full video with captions](assets/demo.mp4)

![Demo](assets/demo.gif)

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

`evals/` holds 12 meetings written for this project with hand-labelled decisions and action items (48 action items, 31 decisions). They cover the cases that break simple summarisers:

| Case | File |
|---|---|
| Task reassigned mid-meeting, decision reversed | `09_reassigned_and_reversed`, `11_quarterly_planning_long` |
| No action items at all (a brainstorm) | `08_brainstorm_no_actions` |
| Hindi-English code-mixed speech | `05_campaign_hinglish` |
| WebVTT captions from a video call | `10_client_call.vtt` |
| Timestamps, honorifics (`Mr. Kulkarni`) | `03_customer_escalation`, `12_residents_association` |
| Long meeting (79 turns, 12 action items) | `11_quarterly_planning_long` |

Scoring (`evals/scoring.py`) is deterministic, no LLM grader: a predicted action item matches a gold one when their task descriptions share enough content words (token F1 ≥ 0.3), matched one-to-one; owner and deadline are then scored on matched pairs. The baseline is the single free-text prompt "Summarize … under Key updates, Decisions, Action items (with owner)". Every match decision is saved per meeting so it can be audited.

### Results

`claude-opus-5-5` at low effort, Claude API, 12 meetings, run on 9 Dec 2026 (`evals/results/20261209-212844/`):

| Metric | Agent | Baseline (single prompt) |
|---|---|---|
| Action items precision | **100%** (48/48) | 91% (48/53) |
| Action items recall | 100% (48/48) | 100% (48/48) |
| Owner correct | 100% | 100% |
| Due date correct | **100%** (36/36) | 94% (34/36) |
| Decisions precision | **90%** (27/30) | 67% (29/43) |
| Decisions recall | 87% (27/31) | 94% (29/31) |
| Mean seconds per meeting | 10.0 | 4.9 |
| Cost for all 12 meetings | $0.32 | $0.15 |

What the numbers say:
- Both find every real task with the right owner; a strong model gets that right either way. The difference is in what else they add. The baseline lists five tasks nobody took on, for example two "follow-ups" in the brainstorm that had no owner (`08`), and "decide the public launch date" with no owner (`09`). The agent lists none.
- On decisions the baseline writes 43 for 31 real ones: it restates action items and plans as decisions. The agent is stricter (90% precision) and misses 4, mostly decisions that were only implied, such as "don't run v2 and v3 in parallel".
- The grounding check sent one meeting (`07`) back for repair; nothing had to be dropped in the end.
- The agent costs about twice as much and takes twice as long, because it writes quotes for every item and returns structured output. That's 3 cents a meeting.

Two corrections were made after this run, both re-scored from the saved outputs with `evals/rescore.py`, with no new model calls. The first was a labelling error: in `11`, "Jonas, you add cohort retention…" is an action item, and both systems found it but the gold list missed it. The second was a scorer bug: a baseline bullet saying "None" was counted as an action item. The numbers before these corrections are in `summary.original.md` (agent 98% and baseline 87% action-item precision).

The long meeting (9,400 characters) fits in one call at the default 12,000-character limit, so this run didn't use the chunked path. `make eval-chunked` forces it.

## Run it

```bash
pip install -e ".[dev]"
ant auth login            # or: export ANTHROPIC_API_KEY=...

meeting-agent summarize evals/data/transcripts/09_reassigned_and_reversed.txt
meeting-agent summarize meeting.vtt --json          # full result: notes, dropped items, token usage
meeting-agent ask meeting.txt "Who owns the API docs?"
meeting-agent --provider bedrock summarize meeting.txt   # Claude on Amazon Bedrock, uses your AWS credentials

make test                 # offline tests, no API calls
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
