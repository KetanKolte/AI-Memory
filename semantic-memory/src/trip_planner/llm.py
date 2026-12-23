"""Chat clients for the chatbot's replies (mem0's extraction model is configured in config.py).

`make_chat_llm()` picks the provider from LLM_PROVIDER. All clients expose `chat(messages) -> str`.
"""
from __future__ import annotations

import re

import groq
import ollama
import openai
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from .config import Settings

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _clean(text: str | None) -> str:
    # Some reasoning models inline their chain of thought as <think>...</think>; never show it.
    return _THINK.sub("", text or "").strip()


class OllamaChat:
    """Local chat via Ollama (handles thinking models such as qwen3)."""

    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self._client = ollama.Client(host=self.s.ollama_base_url)
        self._think_supported = True

    def chat(self, messages: list[dict[str, str]]) -> str:
        kwargs = dict(model=self.s.chat_model, messages=messages, options={"temperature": 0.7})
        if self._think_supported:
            try:
                # Skip chain-of-thought for chat replies (faster); no-op for non-thinking models.
                resp = self._client.chat(**kwargs, think=False)
            except ollama.ResponseError:
                self._think_supported = False  # model/server rejects `think`; stop sending it
                resp = self._client.chat(**kwargs)
        else:
            resp = self._client.chat(**kwargs)
        return _clean(resp["message"]["content"])


class GroqChat:
    """Cloud chat via Groq. NOTE: messages and memories are sent to Groq's servers."""

    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self._client = groq.Groq(api_key=self.s.require_groq_key())

    def chat(self, messages: list[dict[str, str]]) -> str:
        try:
            resp = self._client.chat.completions.create(
                model=self.s.chat_model, messages=messages, temperature=0.7
            )
        except groq.NotFoundError as e:
            raise RuntimeError(
                f"Groq says model {self.s.chat_model!r} does not exist or this API key has no access to it. "
                "Run `uv run python scripts/list_groq_models.py` to see the models your key can use, then set "
                "CHAT_MODEL (and EXTRACT_MODEL) in .env."
            ) from e
        except groq.RateLimitError as e:
            retry = getattr(getattr(e, "response", None), "headers", {}).get("retry-after")
            raise RuntimeError(
                f"Groq rate limit reached for {self.s.chat_model}"
                + (f" (retry in ~{retry}s)" if retry else "")
                + ". Wait a moment, or pick another model via CHAT_MODEL."
            ) from e
        return _clean(resp.choices[0].message.content)


class GeminiChat:
    """Cloud chat via Google Gemini. NOTE: messages and memories are sent to Google's servers."""

    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self._client = genai.Client(api_key=self.s.require_gemini_key())

    def chat(self, messages: list[dict[str, str]]) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            genai_types.Content(role="model" if m["role"] == "assistant" else "user",
                                parts=[genai_types.Part(text=m["content"])])
            for m in messages if m["role"] != "system"
        ]
        cfg = genai_types.GenerateContentConfig(temperature=0.7, **({"system_instruction": system} if system else {}))
        try:
            resp = self._client.models.generate_content(model=self.s.chat_model, contents=contents, config=cfg)
        except genai_errors.ClientError as e:
            code = getattr(e, "code", None)
            if code == 404:
                raise RuntimeError(
                    f"Gemini says model {self.s.chat_model!r} was not found for this API key. Run "
                    "`uv run python scripts/list_gemini_models.py` to see usable models, then set CHAT_MODEL "
                    "(and EXTRACT_MODEL) in .env."
                ) from e
            if code == 429:
                raise RuntimeError(
                    f"Gemini rate limit or quota reached for {self.s.chat_model}. Wait a moment, or pick "
                    "another model via CHAT_MODEL."
                ) from e
            raise
        text = resp.text  # None when the response was blocked or empty
        if not text:
            raise RuntimeError(f"Gemini returned no text for {self.s.chat_model} (response blocked or empty).")
        return _clean(text)


class OpenAIChat:
    """Cloud chat via OpenAI. NOTE: messages and memories are sent to OpenAI's servers."""

    # Reasoning models (o-series, gpt-5*) only accept the default temperature and reject any other value.
    _FIXED_TEMPERATURE = re.compile(r"^(o\d|gpt-5)")

    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self._client = openai.OpenAI(api_key=self.s.require_openai_key())

    def chat(self, messages: list[dict[str, str]]) -> str:
        kwargs = {} if self._FIXED_TEMPERATURE.match(self.s.chat_model) else {"temperature": 0.7}
        try:
            resp = self._client.chat.completions.create(model=self.s.chat_model, messages=messages, **kwargs)
        except openai.NotFoundError as e:
            raise RuntimeError(
                f"OpenAI says model {self.s.chat_model!r} does not exist or this API key has no access to it. "
                "Run `uv run python scripts/list_openai_models.py` to see the models your key can use, then set "
                "CHAT_MODEL (and EXTRACT_MODEL) in .env."
            ) from e
        except openai.RateLimitError as e:
            retry = getattr(getattr(e, "response", None), "headers", {}).get("retry-after")
            raise RuntimeError(
                f"OpenAI rate limit or quota reached for {self.s.chat_model}"
                + (f" (retry in ~{retry}s)" if retry else "")
                + ". Wait a moment, check your billing/quota, or pick another model via CHAT_MODEL."
            ) from e
        return _clean(resp.choices[0].message.content)


ChatLLM = OllamaChat | GroqChat | GeminiChat | OpenAIChat  # type alias for annotations


def make_chat_llm(settings: Settings | None = None) -> ChatLLM:
    s = settings or Settings()
    return {"groq": GroqChat, "gemini": GeminiChat, "openai": OpenAIChat}.get(s.llm_provider, OllamaChat)(s)
