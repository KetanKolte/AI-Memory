"""Provider failures (503 overloaded, 429 quota, ...) must not hang the UI or lose the user's work."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.test_pipeline_offline import FakeClient, mem  # noqa: F401  (mem = fixture)
from trip_planner.chatbot import TripPlannerBot
from trip_planner.trace import TraceLog

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class StubLLM:
    def __init__(self, fail=False):
        self.fail = fail

    def chat(self, messages):
        if self.fail:
            raise RuntimeError("Gemini rate limit or quota reached")
        return "Try Lisbon!"


@pytest.fixture(autouse=True)
def _reset_fakes():
    FakeClient.script, FakeClient.chat_failures = [], 0
    yield
    FakeClient.script, FakeClient.chat_failures = [], 0


# ---------------- bot level ----------------
def test_extraction_failure_keeps_the_reply_and_records_the_error(mem, tmp_path):
    bot = TripPlannerBot(mem, llm=StubLLM(), traces=TraceLog(tmp_path / "t.jsonl"))
    FakeClient.script = [RuntimeError("503 UNAVAILABLE: high demand")]
    r = bot.respond("u1", "night flights give me a headache", [])
    assert r.reply == "Try Lisbon!"                       # the answer is NOT thrown away
    assert "503" in r.trace.extraction_error and r.trace.events == []
    assert mem.list_all("u1") == []                       # nothing saved...
    assert bot.traces.load("u1")[-1]["extraction_error"]  # ...but the failure is on record


def test_retry_memory_saves_without_regenerating_the_reply(mem, tmp_path):
    bot = TripPlannerBot(mem, llm=StubLLM(), traces=TraceLog(tmp_path / "t.jsonl"))
    FakeClient.script = [RuntimeError("503 UNAVAILABLE")]
    bot.respond("u1", "night flights give me a headache", [])
    FakeClient.script = [[{"id": "0", "text": "Gets headaches on night flights", "attributed_to": "user"}]]
    t = bot.retry_memory("u1", "night flights give me a headache", "Try Lisbon!")
    assert t.extraction_error is None
    assert [m["memory"] for m in t.diff["added"]] == ["Gets headaches on night flights"]


def test_chat_failure_propagates_and_saves_nothing(mem, tmp_path):
    bot = TripPlannerBot(mem, llm=StubLLM(fail=True), traces=TraceLog(tmp_path / "t.jsonl"))
    with pytest.raises(RuntimeError, match="quota"):
        bot.respond("u1", "hello", [])
    assert bot.traces.load() == [] and mem.list_all("u1") == []


# ---------------- UI level (headless Streamlit) ----------------
def _app(tmp_path, monkeypatch):
    st.cache_resource.clear()  # the cached bot would otherwise leak between app tests
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    for t in ("mem0.embeddings.ollama.Client", "mem0.llms.ollama.Client", "trip_planner.llm.ollama.Client"):
        monkeypatch.setattr(t, FakeClient)
    monkeypatch.setattr("mem0.memory.main.mem0_dir", str(tmp_path / "mem0"))
    monkeypatch.setattr("trip_planner.config.ROOT", tmp_path.parent)
    return AppTest.from_file(APP, default_timeout=60).run()


def test_ui_chat_failure_shows_error_and_retry_works(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    assert not at.exception
    FakeClient.chat_failures = 1  # first chat call fails with a 503
    at.chat_input[0].set_value("plan Lisbon").run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["failed_turn"]["prompt"] == "plan Lisbon"
    assert at.session_state["messages"] == []             # no orphan user message in the history
    assert any("Could not get a reply" in e.value and "503" in e.value for e in at.error)
    FakeClient.script = [[{"id": "0", "text": "Likes Lisbon", "attributed_to": "user"}]]
    at.button(key="retry_turn").click().run()             # the retry button works
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["failed_turn"] is None
    assert [m["role"] for m in at.session_state["messages"]] == ["user", "assistant"]
    assert at.session_state["messages"][1]["content"] == "Try Lisbon!"


def test_ui_extraction_failure_keeps_reply_and_offers_retry(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    FakeClient.script = [RuntimeError("503 UNAVAILABLE: high demand")]
    at.chat_input[0].set_value("night flights give me a headache").run()
    assert not at.exception, [e.value for e in at.exception]
    msgs = at.session_state["messages"]
    assert msgs[1]["content"] == "Try Lisbon!" and msgs[1]["trace"]["extraction_error"]
    assert any("memory was not saved" in w.value for w in at.warning)
    FakeClient.script = [[{"id": "0", "text": "Gets headaches on night flights", "attributed_to": "user"}]]
    at.button(key="retry_mem_1").click().run()
    assert not at.exception, [e.value for e in at.exception]
    t = at.session_state["messages"][1]["trace"]
    assert t["extraction_error"] is None and t["diff"]["added"][0]["memory"] == "Gets headaches on night flights"
    assert not any("memory was not saved" in w.value for w in at.warning)
