"""Integration tests for SemanticMemory. They need a running Ollama with the configured models,
so they skip automatically when Ollama is unreachable."""
import pytest

from trip_planner.config import Settings, build_mem0_config
from trip_planner.memory import SemanticMemory


def _ollama_ready(s: Settings) -> bool:
    try:
        import ollama

        names = {m.model for m in ollama.Client(host=s.ollama_base_url).list().models}
        return any(n.startswith(s.chat_model) for n in names) and any(n.startswith(s.extract_model) for n in names) and any(n.startswith(s.embed_model) for n in names)
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _ollama_ready(Settings()), reason="Ollama or required models not available")


@pytest.fixture()
def mem(tmp_path, monkeypatch):
    monkeypatch.setattr("mem0.memory.main.mem0_dir", str(tmp_path / "mem0"))  # mem0's global telemetry store
    m = SemanticMemory(config=build_mem0_config(Settings(data_dir=tmp_path)))
    yield m
    m._m.close()


def test_add_and_semantic_search(mem):
    out = mem.remember([{"role": "user", "content": "I'm vegetarian and travel with two kids."}], "u1")
    assert out.extracted and out.events  # tracing data is captured
    hits = mem.recall("what food should we look for?", "u1")
    assert any("vegetarian" in h["memory"].lower() for h in hits)


def test_user_isolation(mem):
    mem.remember([{"role": "user", "content": "I'm allergic to peanuts."}], "u1")
    assert mem.list_all("u2") == []


def test_update_and_delete(mem):
    mem.remember([{"role": "user", "content": "My home airport is Pune."}], "u1")
    [m] = mem.list_all("u1")[:1]
    mem.update(m["id"], "Home airport is Mumbai")
    assert mem.list_all("u1")[0]["memory"] == "Home airport is Mumbai"
    mem.delete(m["id"])
    assert mem.list_all("u1") == []

