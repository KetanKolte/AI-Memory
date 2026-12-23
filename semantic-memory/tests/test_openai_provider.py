"""Provider switch (LLM_PROVIDER=openai). Fake OpenAI client; embeddings still use the fake Ollama client."""
import types

import httpx
import openai
import pytest

from tests.test_pipeline_offline import FakeClient, _embed  # noqa: F401
from trip_planner.config import OPENAI_CHAT_MODEL, OPENAI_EXTRACT_MODEL, Settings, build_mem0_config
from trip_planner.llm import OpenAIChat, make_chat_llm


class FakeOpenAI:
    calls: list[dict] = []

    def __init__(self, api_key=None, **kw):
        FakeOpenAI.api_key = api_key
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **params):
        FakeOpenAI.calls.append(params)
        msg = types.SimpleNamespace(content="<think>planning</think>Try Lisbon!", tool_calls=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


@pytest.fixture()
def openai_env(monkeypatch, tmp_path):
    for k in ("CHAT_MODEL", "EXTRACT_MODEL", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-123")
    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    FakeOpenAI.calls = []
    return tmp_path


def test_defaults(openai_env):
    s = Settings(data_dir=openai_env)
    assert (s.chat_model, s.extract_model) == (OPENAI_CHAT_MODEL, OPENAI_EXTRACT_MODEL)


def test_missing_key_fails_fast_with_clear_message(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = Settings(llm_provider="openai", data_dir=tmp_path)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        build_mem0_config(s)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        make_chat_llm(s)


def test_mem0_config_keeps_local_embeddings_and_no_secret(openai_env):
    s = Settings(data_dir=openai_env)
    cfg = build_mem0_config(s)
    assert cfg["llm"]["provider"] == "openai" and cfg["llm"]["config"]["model"] == OPENAI_EXTRACT_MODEL
    assert cfg["embedder"]["provider"] == "ollama" and cfg["vector_store"]["provider"] == "qdrant"
    assert "test-key-123" not in repr(cfg) and "test-key-123" not in repr(s)


def test_factory_and_chat_strips_think(openai_env):
    chat = make_chat_llm(Settings(data_dir=openai_env))
    assert isinstance(chat, OpenAIChat)
    assert chat.chat([{"role": "user", "content": "hi"}]) == "Try Lisbon!"
    call = FakeOpenAI.calls[-1]
    assert call["model"] == OPENAI_CHAT_MODEL and call["temperature"] == 0.7 and FakeOpenAI.api_key == "test-key-123"


@pytest.mark.parametrize("model", ["gpt-5-mini", "o4-mini"])
def test_reasoning_models_get_no_temperature(openai_env, monkeypatch, model):
    monkeypatch.setenv("CHAT_MODEL", model)
    OpenAIChat(Settings(data_dir=openai_env)).chat([{"role": "user", "content": "hi"}])
    assert "temperature" not in FakeOpenAI.calls[-1]


def _chat_raising(exc):
    class Boom(FakeOpenAI):
        def _create(self, **p):
            raise exc

    chat = OpenAIChat.__new__(OpenAIChat)
    chat.s, chat._client = Settings(llm_provider="openai"), Boom()
    return chat


def test_rate_limit_is_readable():
    resp = httpx.Response(429, request=httpx.Request("POST", "http://x"), headers={"retry-after": "7"})
    chat = _chat_raising(openai.RateLimitError("rate limited", response=resp, body=None))
    with pytest.raises(RuntimeError, match=r"rate limit.*gpt-4\.1-mini.*~7s"):
        chat.chat([{"role": "user", "content": "hi"}])


def test_model_not_found_names_the_fix():
    resp = httpx.Response(404, request=httpx.Request("POST", "http://x"))
    chat = _chat_raising(openai.NotFoundError("model_not_found", response=resp, body=None))
    with pytest.raises(RuntimeError, match=r"no access.*list_openai_models\.py.*CHAT_MODEL"):
        chat.chat([{"role": "user", "content": "hi"}])
