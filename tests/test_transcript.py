from meeting_agent.transcript import chunk_turns, parse_transcript, speakers

def test_plain_and_markdown_and_timestamps():
    raw = """Weekly sync
**Elon Musk** (CEO): "Good morning."
[00:00:12] Priya: The bug is fixed.
Mr. Kulkarni: Namaskar.
continued line
"""
    t = parse_transcript(raw)
    assert speakers(t) == ["Elon", "Priya", "Kulkarni"]
    assert t[1].text == "Good morning."
    assert t[-1].text.endswith("continued line")

def test_vtt():
    raw = "WEBVTT\n\n1\n00:00:01.000 --> 00:00:02.000\n<v Martin>Hello there.</v>\n"
    t = parse_transcript(raw)
    assert [(x.speaker, x.text) for x in t] == [("Martin", "Hello there.")]

def test_header_lines_are_not_speakers():
    t = parse_transcript("Attendees: Meera, Arjun\nMeera: Hi.")
    assert speakers(t) == ["Meera"]

def test_chunking_overlaps_and_covers_everything():
    raw = "\n".join(f"P{i % 3}: sentence number {i} " + "x" * 80 for i in range(40))
    t = parse_transcript(raw)
    chunks = chunk_turns(t, 1000, overlap_turns=2)
    assert len(chunks) > 1
    seen = {x.idx for c in chunks for x in c}
    assert seen == {x.idx for x in t}
    assert chunks[1][0].idx == chunks[0][-2].idx
