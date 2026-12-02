"""The OpenAI-compatible clients (D-003): chat, and embeddings for the dense literature store. A backend is
only config: base URL, key and model."""

from __future__ import annotations

import asyncio
import json
import math
import time
import unicodedata
from collections.abc import AsyncIterator
from typing import Any

import httpx
import numpy as np

from . import stages
from .config import EmbeddingConfig, ModelBackendConfig


RETRY_S = 2.0  # pause between attempts while the backend is unreachable or loading
PER_MESSAGE = 8  # tokens a chat template adds per message (role markers), for the estimate below
CASED = ("Ll",)  # the Unicode category of the letters safe_tokens counts at chars_per_token (lowercase)
LENGTH = "length"  # the finish_reason of a reply the backend cut at its max_tokens (OpenAI)


def estimate_tokens(messages: list[dict[str, Any]], chars_per_token: float, tools: list | None = None) -> int:
    """Prompt tokens of a chat request, estimated from characters (no tokenizer: any backend works)."""
    chars = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
    for m in messages:
        c = m.get("content") or ""
        chars += len(c) if isinstance(c, str) else sum(len(p.get("text", "")) for p in c if isinstance(p, dict))
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            chars += len(fn.get("name") or "") + len(fn.get("arguments") or "")
    return math.ceil(chars / chars_per_token) + PER_MESSAGE * len(messages)


def safe_tokens(messages: list[dict[str, Any]], chars_per_token: float) -> int:
    """Tokens of chat messages by a count that is a bound for everything but lowercase text: the texts
    estimate_tokens counts, with white space and lowercase letters of at most two bytes in UTF-8 (Latin, Greek,
    Cyrillic, Armenian; not the lowercase of fullwidth, small-capital, mathematical or rarer letters, which the
    tokenizer splits finely) at chars_per_token, and every other character at its length in UTF-8 bytes (a
    byte-level tokenizer never makes more tokens than a text has bytes: a digit, a mark or a capital Latin letter
    one, a Chinese character three, an emoji four), plus the same allowance per message and per tool call (the
    template's markup around a call is in no text: on the logged calls of the 9B up to 6 tokens per call more than
    the texts of the call)."""
    texts, calls = [], 0
    for m in messages:
        c = m.get("content") or ""
        texts += [c] if isinstance(c, str) else [p.get("text", "") for p in c if isinstance(p, dict)]
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            texts += [fn.get("name") or "", fn.get("arguments") or ""]
            calls += 1
    cheap = dear = 0
    for ch in (ch for text in texts for ch in text):
        if _cheap(ch):
            cheap += 1
        else:
            dear += _bytes(ch)
    return math.ceil(cheap / chars_per_token) + dear + PER_MESSAGE * (len(messages) + calls)


def safe_prefix(text: str, tokens: int, chars_per_token: float) -> str:
    """The longest start of `text` that the rule of safe_tokens counts as at most `tokens` (the text alone)."""
    cheap = dear = 0
    for i, ch in enumerate(text):
        if _cheap(ch):
            cheap += 1
        else:
            dear += _bytes(ch)
        if math.ceil(cheap / chars_per_token) + dear > tokens:
            return text[:i]
    return text


def _cheap(ch: str) -> bool:
    """White space or a lowercase letter of at most two bytes in UTF-8: what safe_tokens counts at
    chars_per_token."""
    return ch.isspace() or (ord(ch) < 0x800 and unicodedata.category(ch) in CASED)


def _bytes(ch: str) -> int:
    """The length of a character in UTF-8."""
    code = ord(ch)
    return 1 if code < 0x80 else 2 if code < 0x800 else 3 if code < 0x10000 else 4


class UpstreamError(Exception):
    """The backend could not be reached, timed out before answering, or answered non-2xx."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.message = message
        self.status = status


class LLMClient:
    def __init__(self, cfg: ModelBackendConfig, http: httpx.AsyncClient | None = None):
        self.cfg = cfg
        self._http = http or httpx.AsyncClient(timeout=httpx.Timeout(cfg.timeout_s, connect=10.0))
        self.calls = 0  # model calls made so far (read by the eval runner)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def stream_chat(self, messages: list[dict[str, Any]], *, stage: str = stages.MODEL,
                          **fields: Any) -> AsyncIterator[dict[str, Any]]:
        """Yield parsed `chat.completion.chunk` dicts until `[DONE]`.

        `fields` (e.g. tools, tool_choice, sampling) are merged into the body last and win. A top-level field
        whose value is None is not sent, whether it comes from `extra_body` or from `fields` (a model profile sets
        a field to null to stop sending it; nested values are sent as they are).
        Raises UpstreamError before the first chunk if the call fails; a refused connection or a 503
        (model loading, server restarting) is retried until `wait_s` has passed. Closing the
        iteration early closes the upstream connection. `stage` names the call in an open stage log
        (haisenberg.stages) and is never sent: the record gets the seconds, the tokens of the stream's
        `usage` (when the backend sends one), the characters received and the call's own fields.
        """
        cfg = self.cfg
        self.calls += 1
        body = {
            "model": cfg.model_id,
            "messages": messages,
            "stream": True,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            **({"seed": cfg.seed} if cfg.seed is not None else {}),
            **cfg.extra_body,
            **fields,
        }
        body = {k: v for k, v in body.items() if v is not None}  # null: a field the config stopped sending
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        url = cfg.api_base.rstrip("/") + "/chat/completions"
        with stages.stage(stage, stages.MODEL) as record:
            started = time.monotonic()
            if record is not None:
                record.update(first_s=None, prompt_tokens=None, completion_tokens=None, reasoning_chars=0,
                              answer_chars=0, finish_reason=None, tools=len(fields.get("tools") or []),
                              fields={k: v for k, v in fields.items() if k != "tools"})
            response = await self._send(lambda: self._http.build_request("POST", url, json=body, headers=headers))
            try:
                if not response.is_success:
                    await response.aread()
                    raise UpstreamError(_error_message(response), response.status_code)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    if data:
                        chunk = json.loads(data)
                        if record is not None:
                            _note(record, chunk, started)
                        yield chunk
            finally:
                await response.aclose()

    async def _send(self, build) -> httpx.Response:
        """Send until the backend answers with anything but 503, retrying refusals until `wait_s` is over.
        No response means nothing was generated, so sending again is safe."""
        api, deadline = self.cfg.api_base, time.monotonic() + self.cfg.wait_s
        while True:
            try:
                response = await self._http.send(build(), stream=True)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as e:
                if time.monotonic() >= deadline:  # RemoteProtocolError: e.g. a WSL relay with nothing behind it
                    raise UpstreamError(f"backend unreachable at {api}: {e}") from e
            except httpx.TimeoutException as e:  # only with a configured read limit (timeout_s)
                raise UpstreamError(f"backend at {api} timed out") from e
            except httpx.TransportError as e:
                raise UpstreamError(f"backend unreachable at {api}: {e}") from e
            else:
                if response.status_code != 503 or time.monotonic() >= deadline:
                    return response
                await response.aclose()
            await asyncio.sleep(min(RETRY_S, max(0.0, deadline - time.monotonic())))


class EmbeddingClient:
    """`POST <api_base>/embeddings`, synchronous: the knowledge tools and the index build call it from plain code
    and threads."""

    def __init__(self, cfg: EmbeddingConfig, http: httpx.Client | None = None):
        self.cfg = cfg
        self._http = http or httpx.Client(timeout=httpx.Timeout(cfg.timeout_s, connect=10.0))

    def close(self) -> None:
        self._http.close()

    def embed(self, texts: list[str]) -> np.ndarray:
        """One L2-normalised float32 row per text, in input order. Raises UpstreamError; an error answer carries
        its HTTP status (llama-server: 400 for an input longer than the model's context)."""
        cfg = self.cfg
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        try:
            response = self._http.post(cfg.api_base.rstrip("/") + "/embeddings",
                                       json={"model": cfg.model_id, "input": texts}, headers=headers)
        except httpx.HTTPError as e:
            raise UpstreamError(f"embeddings backend unreachable at {cfg.api_base}: {e}") from e
        if not response.is_success:
            raise UpstreamError(_error_message(response), response.status_code)
        rows = sorted(response.json()["data"], key=lambda d: d["index"])
        vectors = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _note(record: dict[str, Any], chunk: dict[str, Any], started: float) -> None:
    """Add one chunk of a stream to its call's stage record."""
    if record["first_s"] is None:
        record["first_s"] = round(time.monotonic() - started, 3)
    if isinstance(usage := chunk.get("usage"), dict):  # OpenAI: in the last chunk, when the request asked for it
        record.update(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") or {}
        record["reasoning_chars"] += len(delta.get("reasoning_content") or "")
        record["answer_chars"] += len(delta.get("content") or "")
        record["finish_reason"] = choice.get("finish_reason") or record["finish_reason"]


def _error_message(response: httpx.Response) -> str:
    try:
        message = response.json()["error"]["message"]
        if isinstance(message, str) and message:
            return message
    except (ValueError, KeyError, TypeError):
        pass
    return response.text[:500] or f"backend answered HTTP {response.status_code}"
