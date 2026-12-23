"""Provider switch (LLM_PROVIDER=groq). Fake Groq client; embeddings still use the fake Ollama client."""
import types

import groq
import httpx
import pytest

from tests.test_pipeline_offline import FakeClient, _embed  # noqa: F401
from trip_planner.chatbot import TripPlannerBot
from trip_planner.config import GROQ_CHAT_MODEL, GROQ_EXTRACT_MODEL, Settings, build_mem0_config
from trip_planner.llm import GroqChat, OllamaChat, make_chat_llm
from trip_planner.memory import SemanticMemory
from trip_planner.trace import TraceLog


class FakeGroq:
    calls: list[dict] = []

    def __init__(self, api_key=None, **kw):
        FakeGroq.api_key = api_key
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **params):
        import json

        FakeGroq.calls.append(params)
        if params.get("response_format"):  # mem0's extraction call
            FakeClient.last_extraction_prompt = params["messages"][-1]["content"]
            item = FakeClient.script.pop(0) if FakeClient.script else []
            content = item if isinstance(item, str) else json.dumps({"memory": item})
        else:
            content = "<think>planning</think>Try Lisbon!"
        msg = types.SimpleNamespace(content=content, tool_calls=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


@pytest.fixture()
def groq_env(monkeypatch, tmp_path):
    for k in ("CHAT_MODEL", "EXTRACT_MODEL", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-123")
    monkeypatch.setattr("mem0.embeddings.ollama.Client", FakeClient)  # embeddings stay on Ollama
    monkeypatch.setattr("mem0.llms.groq.Groq", FakeGroq)
    monkeypatch.setattr("groq.Groq", FakeGroq)
    monkeypatch.setattr("mem0.memory.main.mem0_dir", str(tmp_path / "mem0"))
    FakeGroq.calls, FakeClient.script = [], []
    return tmp_path


def test_defaults_per_provider(monkeypatch):
    for k in ("CHAT_MODEL", "EXTRACT_MODEL", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    s = Settings()
    assert (s.chat_model, s.extract_model) == (GROQ_CHAT_MODEL, GROQ_EXTRACT_MODEL) == ("llama-3.1-8b-instant", "llama-3.3-70b-versatile")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen3:8b")  # backward compatible: one model for both roles
    s = Settings()
    assert (s.chat_model, s.extract_model) == ("qwen3:8b", "qwen3:8b")


def test_env_overrides_and_invalid_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("CHAT_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("EXTRACT_MODEL", "openai/gpt-oss-120b")
    s = Settings()
    assert (s.chat_model, s.extract_model) == ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        Settings()


def test_missing_key_fails_fast_with_clear_message(monkeypatch, tmp_path):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    s = Settings(llm_provider="groq", data_dir=tmp_path)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        build_mem0_config(s)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        make_chat_llm(s)


def test_mem0_config_for_groq_keeps_local_embeddings_and_no_secret(groq_env):
    s = Settings(data_dir=groq_env)
    cfg = build_mem0_config(s)
    assert cfg["llm"]["provider"] == "groq" and cfg["llm"]["config"]["model"] == "llama-3.3-70b-versatile"
    assert cfg["embedder"]["provider"] == "ollama" and cfg["vector_store"]["provider"] == "qdrant"
    assert "test-key-123" not in repr(cfg) and "test-key-123" not in repr(s)


def test_factory_picks_client_by_provider(groq_env, monkeypatch):
    assert isinstance(make_chat_llm(Settings(data_dir=groq_env)), GroqChat)
    monkeypatch.setattr("trip_planner.llm.ollama.Client", FakeClient)
    assert isinstance(make_chat_llm(Settings(llm_provider="ollama", data_dir=groq_env)), OllamaChat)


def test_groq_chat_uses_chat_model_and_strips_think(groq_env):
    reply = GroqChat(Settings(data_dir=groq_env)).chat([{"role": "user", "content": "hi"}])
    assert reply == "Try Lisbon!"
    assert FakeGroq.calls[-1]["model"] == "llama-3.1-8b-instant" and FakeGroq.api_key == "test-key-123"


def test_groq_rate_limit_is_readable():
    class Boom(FakeGroq):
        def _create(self, **p):
            resp = httpx.Response(429, request=httpx.Request("POST", "http://x"), headers={"retry-after": "7"})
            raise groq.RateLimitError("rate limited", response=resp, body=None)

    chat = GroqChat.__new__(GroqChat)
    chat.s, chat._client = Settings(llm_provider="groq"), Boom()
    with pytest.raises(RuntimeError, match=r"rate limit.*llama-3.1-8b-instant.*~7s"):
        chat.chat([{"role": "user", "content": "hi"}])


def test_bot_turn_end_to_end_on_groq(groq_env):
    s = Settings(data_dir=groq_env)
    mem = SemanticMemory(settings=s)
    bot = TripPlannerBot(mem, traces=TraceLog(groq_env / "traces.jsonl"))
    FakeClient.script = [[{"id": "0", "text": "Gets headaches on night flights", "attributed_to": "user"}]]
    r = bot.respond("u1", "night flights give me a headache", [])
    assert r.reply == "Try Lisbon!"
    extraction = [c for c in FakeGroq.calls if c.get("response_format")][0]
    assert extraction["model"] == "llama-3.3-70b-versatile" and extraction["response_format"] == {"type": "json_object"}
    chat = [c for c in FakeGroq.calls if not c.get("response_format")][0]
    assert chat["model"] == "llama-3.1-8b-instant"
    t = r.trace
    assert (t.provider, t.extract_model, t.chat_model) == ("groq", "llama-3.3-70b-versatile", "llama-3.1-8b-instant")
    assert [m["memory"] for m in t.diff["added"]] == ["Gets headaches on night flights"]
    assert "## Custom Instructions" in FakeClient.last_extraction_prompt
    mem._m.close()


def test_groq_model_not_found_names_the_fix():
    class Boom(FakeGroq):
        def _create(self, **p):
            resp = httpx.Response(404, request=httpx.Request("POST", "http://x"))
            raise groq.NotFoundError("model_not_found", response=resp, body=None)

    chat = GroqChat.__new__(GroqChat)
    chat.s, chat._client = Settings(llm_provider="groq"), Boom()
    with pytest.raises(RuntimeError, match=r"no access.*list_groq_models\.py.*CHAT_MODEL"):
        chat.chat([{"role": "user", "content": "hi"}])
