"""Provider switch (LLM_PROVIDER=gemini). Fake google-genai client; embeddings still use the fake Ollama client."""
import json
import types

import pytest
from google import genai
from google.genai import errors as genai_errors

from tests.test_pipeline_offline import FakeClient  # noqa: F401
from trip_planner.chatbot import TripPlannerBot
from trip_planner.config import GEMINI_CHAT_MODEL, GEMINI_EXTRACT_MODEL, Settings, build_mem0_config
from trip_planner.llm import GeminiChat, GroqChat, OllamaChat, make_chat_llm
from trip_planner.memory import SemanticMemory
from trip_planner.trace import TraceLog


def _text_of(content) -> str:
    return content.parts[0].text


class FakeGenAI:
    """Stands in for google.genai.Client (used by both mem0's Gemini LLM and our GeminiChat)."""

    calls: list[dict] = []
    api_key = None

    def __init__(self, api_key=None, **kw):
        FakeGenAI.api_key = api_key
        self.models = types.SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config):
        FakeGenAI.calls.append({"model": model, "contents": contents, "config": config})
        if config.response_mime_type == "application/json":  # mem0's extraction call
            FakeClient.last_extraction_prompt = _text_of(contents[-1])
            item = FakeClient.script.pop(0) if FakeClient.script else []
            text = item if isinstance(item, str) else json.dumps({"memory": item})
        else:
            text = "<think>planning</think>Try Lisbon!"
        part = types.SimpleNamespace(text=text, function_call=None)
        cand = types.SimpleNamespace(content=types.SimpleNamespace(parts=[part]))
        return types.SimpleNamespace(candidates=[cand], text=text)


@pytest.fixture()
def gemini_env(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr("mem0.embeddings.ollama.Client", FakeClient)  # embeddings stay on Ollama
    monkeypatch.setattr(genai, "Client", FakeGenAI)
    monkeypatch.setattr("mem0.memory.main.mem0_dir", str(tmp_path / "mem0"))
    FakeGenAI.calls, FakeClient.script = [], []
    return tmp_path


def test_defaults_and_overrides(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    s = Settings()
    assert (s.chat_model, s.extract_model) == (GEMINI_CHAT_MODEL, GEMINI_EXTRACT_MODEL)
    monkeypatch.setenv("CHAT_MODEL", "my-chat")
    monkeypatch.setenv("EXTRACT_MODEL", "my-extract")
    assert (Settings().chat_model, Settings().extract_model) == ("my-chat", "my-extract")


def test_key_resolution_and_fail_fast(monkeypatch, tmp_path):
    s = Settings(llm_provider="gemini", data_dir=tmp_path)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        build_mem0_config(s)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        make_chat_llm(s)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-style-key")  # fallback name
    assert Settings(llm_provider="gemini").gemini_api_key == "google-style-key"
    monkeypatch.setenv("GEMINI_API_KEY", "preferred-key")
    assert Settings(llm_provider="gemini").gemini_api_key == "preferred-key"


def test_mem0_config_for_gemini_has_no_secret_but_env_is_set_for_mem0(gemini_env):
    s = Settings(data_dir=gemini_env)
    cfg = build_mem0_config(s)
    assert cfg["llm"]["provider"] == "gemini" and cfg["llm"]["config"]["model"] == GEMINI_EXTRACT_MODEL
    assert cfg["embedder"]["provider"] == "ollama"
    assert "test-gemini-key" not in repr(cfg) and "test-gemini-key" not in repr(s)
    import os

    assert os.environ["GOOGLE_API_KEY"] == "test-gemini-key"  # mem0's Gemini client reads this name


def test_factory_picks_each_provider(gemini_env, monkeypatch):
    assert isinstance(make_chat_llm(Settings(data_dir=gemini_env)), GeminiChat)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert isinstance(make_chat_llm(Settings(llm_provider="groq", data_dir=gemini_env)), GroqChat)
    monkeypatch.setattr("trip_planner.llm.ollama.Client", FakeClient)
    assert isinstance(make_chat_llm(Settings(llm_provider="ollama", data_dir=gemini_env)), OllamaChat)


def test_gemini_chat_maps_roles_system_and_strips_think(gemini_env):
    msgs = [
        {"role": "system", "content": "You are a trip planner."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "plan Lisbon"},
    ]
    assert GeminiChat(Settings(data_dir=gemini_env)).chat(msgs) == "Try Lisbon!"
    call = FakeGenAI.calls[-1]
    assert call["model"] == GEMINI_CHAT_MODEL and FakeGenAI.api_key == "test-gemini-key"
    assert [c.role for c in call["contents"]] == ["user", "model", "user"]  # assistant -> model, no system turn
    assert call["config"].system_instruction == "You are a trip planner."


@pytest.mark.parametrize("code,pattern", [(404, r"not found.*list_gemini_models\.py.*CHAT_MODEL"), (429, r"rate limit or quota")])
def test_gemini_errors_are_readable(gemini_env, code, pattern):
    class Boom(FakeGenAI):
        def _generate(self, model, contents, config):
            raise genai_errors.ClientError(code, {"error": {"message": "x", "status": "X"}})

    chat = GeminiChat.__new__(GeminiChat)
    chat.s, chat._client = Settings(llm_provider="gemini"), Boom()
    with pytest.raises(RuntimeError, match=pattern):
        chat.chat([{"role": "user", "content": "hi"}])


def test_empty_gemini_reply_is_an_error(gemini_env):
    class Empty(FakeGenAI):
        def _generate(self, model, contents, config):
            return types.SimpleNamespace(candidates=[], text=None)

    chat = GeminiChat.__new__(GeminiChat)
    chat.s, chat._client = Settings(llm_provider="gemini"), Empty()
    with pytest.raises(RuntimeError, match="no text"):
        chat.chat([{"role": "user", "content": "hi"}])


def test_bot_turn_end_to_end_on_gemini(gemini_env):
    mem = SemanticMemory(settings=Settings(data_dir=gemini_env))
    bot = TripPlannerBot(mem, traces=TraceLog(gemini_env / "traces.jsonl"))
    FakeClient.script = [[{"id": "0", "text": "Gets headaches on night flights", "attributed_to": "user"}]]
    r = bot.respond("u1", "night flights give me a headache", [])
    assert r.reply == "Try Lisbon!"
    extraction = [c for c in FakeGenAI.calls if c["config"].response_mime_type == "application/json"][0]
    assert extraction["model"] == GEMINI_EXTRACT_MODEL
    chat = [c for c in FakeGenAI.calls if c["config"].response_mime_type != "application/json"][0]
    assert chat["model"] == GEMINI_CHAT_MODEL
    t = r.trace
    assert (t.provider, t.extract_model, t.chat_model) == ("gemini", GEMINI_EXTRACT_MODEL, GEMINI_CHAT_MODEL)
    assert [m["memory"] for m in t.diff["added"]] == ["Gets headaches on night flights"]
    assert "## Custom Instructions" in FakeClient.last_extraction_prompt
    mem._m.close()
