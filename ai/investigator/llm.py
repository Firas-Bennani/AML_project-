"""One small client for any OpenAI-compatible model: Ollama, Groq, Gemini, OpenAI, vLLM...

Without LLM_MODEL, a script takes the place of the model (scripted.py) and the
platform says so.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

import openai


class LLMError(Exception):
    """The model could not answer. The message is shown to the user."""


@dataclass
class Reply:
    message: dict                       # assistant message, ready to be sent back
    calls: list[tuple[str, str, str]]   # (call id, tool name, raw JSON arguments)
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply: ...


@dataclass
class Settings:
    model: str = ""
    verifier_model: str = ""
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    timeout: float = 300
    price_in: float | None = None       # USD per million tokens, to compute a cost
    price_out: float | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        # "LLM_MODEL=LLM_MODEL=x" or quotes: easy mistakes in a .env file.
        get = lambda k: os.getenv(k, "").strip().removeprefix(f"{k}=").strip().strip("\"'")
        price = lambda k: float(get(k)) if get(k) else None
        model = get("LLM_MODEL")
        return cls(model, get("LLM_VERIFIER_MODEL") or model, get("LLM_BASE_URL"), get("LLM_API_KEY"),
                   float(get("LLM_TIMEOUT_SECONDS") or 300), price("LLM_PRICE_INPUT"), price("LLM_PRICE_OUTPUT"))

    def cost(self, tokens_in: int, tokens_out: int) -> float | None:
        if self.price_in is None or self.price_out is None:
            return None
        return round((tokens_in * self.price_in + tokens_out * self.price_out) / 1e6, 6)


ATTEMPTS = 6
LONGEST_WAIT = 90       # seconds: beyond that it is a daily quota, not a burst


class OpenAICompatible:
    def __init__(self, model: str, s: Settings) -> None:
        self.name = model
        # Retries are done below: the library would also retry a slow local model that timed out.
        self._client = openai.OpenAI(base_url=s.base_url or None, api_key=s.api_key or "not-needed",
                                     timeout=s.timeout, max_retries=0)
        self._extra: dict = {"temperature": 0}

    def _create(self, messages: list[dict], tools: list[dict]):
        for attempt in range(1, ATTEMPTS + 1):
            try:
                return self._client.chat.completions.create(model=self.name, messages=messages, tools=tools, **self._extra)
            except openai.APITimeoutError:
                raise
            except openai.BadRequestError as exc:
                if not self._extra or "temperature" not in str(exc):
                    raise
                self._extra = {}        # some reasoning models refuse this setting
            except (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError) as exc:
                wait = _asked_wait(exc) or 2 ** attempt
                last = 3 if isinstance(exc, openai.APIConnectionError) else ATTEMPTS   # a wrong address fails fast
                if attempt == last or wait > LONGEST_WAIT:
                    raise
                time.sleep(wait)
        raise LLMError("the LLM provider refuses the request")

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        start = time.monotonic()
        try:
            r = self._create(messages, tools)
        except openai.AuthenticationError as exc:
            raise LLMError("the LLM provider refused the key: check LLM_API_KEY") from exc
        except openai.NotFoundError as exc:
            raise LLMError(f"model {self.name} was not found by the provider: check LLM_MODEL") from exc
        except openai.RateLimitError as exc:
            wait = _asked_wait(exc)
            raise LLMError("the LLM provider's rate limit or quota is reached: try again "
                           + (f"in {wait / 60:.0f} minutes" if wait else "later")) from exc
        except openai.APITimeoutError as exc:
            raise LLMError("the model took too long to answer: raise LLM_TIMEOUT_SECONDS or use a smaller model") from exc
        except openai.APIConnectionError as exc:
            raise LLMError("the LLM server cannot be reached: check LLM_BASE_URL") from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"the LLM provider answered with error {exc.status_code}: {str(exc)[:200]}") from exc
        if not r.choices:
            raise LLMError("the LLM provider sent an empty answer")
        m = r.choices[0].message
        calls = [c for c in m.tool_calls or [] if c.type == "function"]
        message = {"role": "assistant", "content": m.content or ""}
        if calls:       # full dump: some providers need their extra fields back (Gemini's thought signature)
            message["tool_calls"] = [c.model_dump(exclude_none=True) for c in calls]
        return Reply(message, [(c.id, c.function.name, c.function.arguments or "{}") for c in calls],
                     getattr(r.usage, "prompt_tokens", 0) or 0, getattr(r.usage, "completion_tokens", 0) or 0,
                     time.monotonic() - start)


def _asked_wait(exc: Exception) -> float | None:
    """The delay the provider asks for, in seconds."""
    try:
        return float(exc.response.headers["retry-after"])
    except (AttributeError, KeyError, ValueError):
        return None


def arguments(raw: str) -> dict:
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"arguments are not valid JSON: {exc.msg}") from None
    if not isinstance(value, dict):
        raise ValueError("arguments must be a JSON object")
    return value


def json_in(text: str) -> dict | None:
    """Small local models sometimes write the call as text instead of calling the tool."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    try:
        value = json.loads(text[start:end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def models(s: Settings) -> tuple[ChatModel, ChatModel]:
    """(investigator, verifier)"""
    if not s.model:
        from investigator.scripted import ScriptedModel
        return ScriptedModel(), ScriptedModel()
    return OpenAICompatible(s.model, s), OpenAICompatible(s.verifier_model or s.model, s)
