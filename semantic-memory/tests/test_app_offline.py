"""Runs the real Streamlit script headlessly (AppTest) with a fake Ollama, to catch UI exceptions."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.test_pipeline_offline import FakeClient  # noqa: F401  (also registers fixtures' helpers)

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_chat_and_trace_tabs(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROVIDER", "ollama")  # do not let a developer .env switch providers under test
    monkeypatch.setattr("mem0.embeddings.ollama.Client", FakeClient)
    monkeypatch.setattr("mem0.llms.ollama.Client", FakeClient)
    monkeypatch.setattr("mem0.memory.main.mem0_dir", str(tmp_path / "mem0"))
    monkeypatch.setattr("trip_planner.config.ROOT", tmp_path.parent)  # data_dir = ROOT / DATA_DIR
    monkeypatch.setattr("trip_planner.llm.ollama.Client", FakeClient)
    FakeClient.script = [[{"id": "0", "text": "Is vegetarian"}]]

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.chat_input[0].set_value("I'm vegetarian, plan Lisbon").run()
    assert not at.exception, [e.value for e in at.exception]
    msgs = at.session_state["messages"]
    assert msgs[-1]["content"] == "Try Lisbon!"
    t = msgs[-1]["trace"]
    assert [m["memory"] for m in t["diff"]["added"]] == ["Is vegetarian"]
    assert [x["text"] for x in t["extracted"]] == ["Is vegetarian"] and t["events"][0]["event"] == "ADD"
    texts = " ".join(m.value for m in at.markdown)
    assert "Memories after this step" in texts and "Is vegetarian" in texts
