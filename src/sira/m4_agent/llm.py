"""A small client for an OpenAI-compatible chat endpoint, with token accounting.

The project has no inference budget, so the controller talks to a locally served
open-weight model rather than a hosted API. Nothing here depends on which model
that is: the endpoint, the model name and the schema come from the caller, and
every call records its token use so the cost comparison in RQ3 is measured rather
than estimated.

Structured output is requested through the endpoint's JSON schema support, which
constrains the reply to the action set. That is a property of the serving stack
rather than of the prompt, so a model cannot answer with an action that does not
exist, and the injection results below are about which allowed action it picks.
"""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

TRANSPORT_ERRORS = (OSError, http.client.HTTPException, json.JSONDecodeError)

DEFAULT_BASE_URL = os.environ.get("SIRA_LLM_BASE_URL", "http://127.0.0.1:18158/v1")
DEFAULT_MODEL = os.environ.get("SIRA_LLM_MODEL", "qwen3-8b")


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0

    def add(self, other: Usage) -> None:
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.latency_ms += other.latency_ms

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class Reply:
    content: str
    usage: Usage
    parsed: dict[str, Any] | None = None
    error: str | None = None


@dataclass
class LLMClient:
    """Chat completions against an OpenAI-compatible server."""

    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    temperature: float = 0.0
    # A seed only changes anything when the temperature is above zero. The headline
    # run is greedy and reproducible; the repeat runs that estimate how much of the
    # result is sampling noise set both.
    seed: int | None = None
    max_tokens: int = 400
    timeout: float = 120.0
    # The endpoint is reached over a forwarded port, which can drop a connection
    # part way through a benchmark of several hundred requests. A dropped request
    # is retried so that one reset does not discard the whole run.
    retries: int = 3
    retry_delay: float = 5.0
    usage: Usage = field(default_factory=Usage)
    # Requests are sent from several threads during a benchmark, so the running
    # totals are taken under a lock.
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def available(self) -> bool:
        try:
            self._get(f"{self.base_url}/models")
            return True
        except Exception:
            return False

    def _get(self, url: str) -> dict:
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
            return json.loads(response.read())

    def chat(
        self,
        system: str,
        user: str,
        schema: dict | None = None,
        max_tokens: int | None = None,
    ) -> Reply:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            # The served model supports an optional reasoning phase; it is turned
            # off so that the token counts measure the decision, not the thinking.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "decision", "schema": schema},
            }

        body = json.dumps(payload).encode()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        data = None
        failure = ""
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(  # noqa: S310
                    request, timeout=self.timeout
                ) as response:
                    data = json.loads(response.read())
                break
            except urllib.error.HTTPError as exc:
                # The server answered and refused. Repeating the same request
                # would get the same refusal, so it is reported as it stands.
                failure = f"HTTP {exc.code}: {exc.reason}"
                break
            except TRANSPORT_ERRORS as exc:
                failure = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < self.retries:
                    time.sleep(self.retry_delay)

        if data is None:
            elapsed = (time.perf_counter() - started) * 1000
            usage = Usage(calls=1, latency_ms=elapsed)
            with self._lock:
                self.usage.add(usage)
            return Reply(content="", usage=usage, error=failure)

        elapsed = (time.perf_counter() - started) * 1000
        counts = data.get("usage") or {}
        usage = Usage(
            calls=1,
            input_tokens=int(counts.get("prompt_tokens", 0)),
            output_tokens=int(counts.get("completion_tokens", 0)),
            latency_ms=elapsed,
        )
        with self._lock:
            self.usage.add(usage)

        content = data["choices"][0]["message"]["content"] or ""
        parsed = None
        if schema is not None:
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                return Reply(
                    content=content, usage=usage, error="reply was not the requested JSON object"
                )
        return Reply(content=content, usage=usage, parsed=parsed)
