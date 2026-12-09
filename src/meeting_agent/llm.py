"""Thin wrapper over the Anthropic SDK. One code path for the Claude API and for
Claude on Amazon Bedrock (Mantle endpoint): both expose the same Messages API."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = os.getenv("MEETING_AGENT_MODEL", "claude-opus-5-5")
DEFAULT_BEDROCK_MODEL = os.getenv("MEETING_AGENT_BEDROCK_MODEL", "anthropic.claude-opus-5-5")


class LLMError(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    history: list[dict] = field(default_factory=list)

    def add(self, step: str, inp: int, out: int, secs: float) -> None:
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.seconds += secs
        self.history.append({"step": step, "input_tokens": inp, "output_tokens": out, "seconds": round(secs, 2)})


class LLM:
    """`structured()` returns a validated pydantic object; `text()` returns plain text."""

    def __init__(self, provider: str = "anthropic", model: Optional[str] = None,
                 effort: str = "low", region: Optional[str] = None):
        import anthropic

        if provider == "bedrock":
            self.client = anthropic.AnthropicBedrockMantle(
                aws_region=region or os.getenv("AWS_REGION", "us-west-2"))
            self.model = model or DEFAULT_BEDROCK_MODEL
        elif provider == "anthropic":
            self.client = anthropic.Anthropic()
            self.model = model or DEFAULT_MODEL
        else:
            raise ValueError(f"unknown provider {provider!r}")
        self.effort = effort
        self.usage = Usage()

    def _check(self, resp) -> None:
        if resp.stop_reason == "refusal":
            raise LLMError("model declined the request")
        if resp.stop_reason == "max_tokens":
            raise LLMError("output hit max_tokens; raise max_tokens or chunk the transcript")

    def structured(self, step: str, system: str, user: str, schema: Type[T]) -> T:
        t0 = time.perf_counter()
        resp = self.client.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
            output_config={"effort": self.effort},
        )
        self._check(resp)
        self.usage.add(step, resp.usage.input_tokens, resp.usage.output_tokens, time.perf_counter() - t0)
        return resp.parsed_output

    def text(self, step: str, system: str, user: str) -> str:
        t0 = time.perf_counter()
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort},
        )
        self._check(resp)
        self.usage.add(step, resp.usage.input_tokens, resp.usage.output_tokens, time.perf_counter() - t0)
        return "".join(b.text for b in resp.content if b.type == "text").strip()


class FakeLLM:
    """Offline stand-in for tests: `responder(step, user_prompt)` returns the object or text."""

    def __init__(self, responder: Callable[[str, str], object]):
        self.responder = responder
        self.usage = Usage()
        self.model = "fake"
        self.calls: list[tuple[str, str]] = []

    def structured(self, step, system, user, schema):
        self.calls.append((step, user))
        self.usage.add(step, len(user) // 4, 100, 0.0)
        out = self.responder(step, user)
        return out if isinstance(out, schema) else schema.model_validate(out)

    def text(self, step, system, user):
        self.calls.append((step, user))
        self.usage.add(step, len(user) // 4, 100, 0.0)
        return str(self.responder(step, user))
