"""Offline end-to-end test of memory + tracing using a fake Ollama client (no Ollama needed).
It exercises real mem0 2.x + real Qdrant; only the LLM/embedding calls are scripted."""
import hashlib
import json

import pytest

from trip_planner.chatbot import TripPlannerBot
from trip_planner.config import Settings, build_mem0_config
from trip_planner.memory import SemanticMemory
from trip_planner.trace import TraceLog

DIMS = 768


def _embed(text: str) -> list[float]:
    v = [0.0] * DIMS
    for w in text.lower().split():
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIMS] += 1.0
    n = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / n for x in v]


class FakeClient:
    chat_failures: int = 0  # next N normal chat replies raise (simulates a 503)
    last_extraction_prompt: str = ""  # user message of the most recent mem0 extraction call
    script: list[list[dict]] = []  # each entry = the "memory" list the extraction LLM returns next

    def __init__(self, *a, **k): ...
    def list(self): return {"models": [{"model": "llama3.1:8b"}, {"model": "nomic-embed-text:latest"}, {"name": "x"}]}
    def pull(self, *a, **k): ...

    def embed(self, model, input):
        texts = [input] if isinstance(input, str) else input
        return {"embeddings": [_embed(t) for t in texts]}

    def chat(self, **params):
        if params.get("format") != "json":  # normal chat reply (ChatLLM), not mem0's extraction call
            if FakeClient.chat_failures > 0:
                FakeClient.chat_failures -= 1
                raise RuntimeError("503 UNAVAILABLE: model is overloaded")
            return {"message": {"content": "<think>hmm</think>Try Lisbon!"}}
        FakeClient.last_extraction_prompt = params["messages"][-1]["content"]
        mem = FakeClient.script.pop(0) if FakeClient.script else []
        if isinstance(mem, Exception):  # simulate the extraction call failing (rate limit, 503, ...)
            raise mem
        if isinstance(mem, str):  # raw model output, e.g. invalid JSON
            return {"message": {"content": mem}}
        return {"message": {"content": json.dumps({"memory": mem})}}


@pytest.fixture()
def mem(tmp_path, monkeypatch):
    monkeypatch.setattr("mem0.embeddings.ollama.Client", FakeClient)
    monkeypatch.setattr("mem0.llms.ollama.Client", FakeClient)
    monkeypatch.setattr("mem0.memory.main.mem0_dir", str(tmp_path / "mem0"))  # mem0's global telemetry store
    FakeClient.script = []
    # pin the flag: the developer's real .env must not influence tests
    m = SemanticMemory(config=build_mem0_config(Settings(data_dir=tmp_path, llm_provider="ollama")), use_custom_instructions=True)
    yield m
    m._m.close()


def test_extraction_captured_and_duplicates_skipped(mem):
    msg = [{"role": "user", "content": "I'm vegetarian."}]
    FakeClient.script = [[{"id": "0", "text": "Is vegetarian"}]]
    out = mem.remember(msg, "u1")
    assert [e["memory"] for e in out.events] == ["Is vegetarian"]
    assert [x["text"] for x in out.extracted] == ["Is vegetarian"] and out.skipped == [] and out.raw

    FakeClient.script = [[{"id": "0", "text": "Is vegetarian"}, {"id": "1", "text": "Dislikes early flights"}]]
    out = mem.remember(msg, "u1")
    assert [e["memory"] for e in out.events] == ["Dislikes early flights"]
    assert [x["text"] for x in out.skipped] == ["Is vegetarian"]  # exact duplicate dropped by mem0
    assert len(mem.list_all("u1")) == 2


def test_contradiction_is_added_not_updated(mem):
    FakeClient.script = [[{"id": "0", "text": "Is vegetarian"}], [{"id": "0", "text": "Now eats fish (previously vegetarian)"}]]
    mem.remember("I'm vegetarian", "u1")
    out = mem.remember("I eat fish now", "u1")
    assert [e["event"] for e in out.events] == ["ADD"]
    assert len(mem.list_all("u1")) == 2


def test_list_all_not_truncated_at_20(mem):
    for i in range(25):
        mem._m.add(f"Fact {i} unique{i}", user_id="u1", infer=False)
    assert len(mem.list_all("u1")) == 25


def test_bot_turn_writes_trace_and_manual_actions_traced(mem, tmp_path):
    class StubLLM:
        def chat(self, messages):
            self.last = messages
            return "Try Lisbon!"

    stub = StubLLM()
    bot = TripPlannerBot(mem, llm=stub, traces=TraceLog(tmp_path / "traces.jsonl"))

    FakeClient.script = [[{"id": "0", "text": "Is vegetarian"}]]
    r1 = bot.respond("u1", "I'm vegetarian, plan Lisbon", [])
    assert r1.trace.diff["added"][0]["memory"] == "Is vegetarian"
    assert "don't know anything" in stub.last[0]["content"]

    FakeClient.script = [[]]
    r2 = bot.respond("u1", "what should we eat vegetarian", [])
    assert r2.trace.retrieved and "Is vegetarian" in stub.last[0]["content"]  # recalled into the prompt
    assert r2.trace.diff == {"added": [], "removed": [], "changed": []}

    mid = mem.list_all("u1")[0]["id"]
    bot.edit_memory("u1", mid, "Is vegan")
    bot.delete_memory("u1", mid)
    kinds = [(t["kind"], t["action"]) for t in bot.traces.load("u1")]
    assert kinds == [("turn", None), ("turn", None), ("manual", "edit"), ("manual", "delete")]
    t = bot.traces.load("u1")
    assert t[2]["diff"]["changed"][0]["new"] == "Is vegan" and t[3]["diff"]["removed"]


def test_malformed_items_are_flagged_not_lost_silently(mem):
    # model used "memory" instead of "text" for each item: mem0 drops them without any error
    FakeClient.script = [[{"id": "0", "memory": "Travels with a family of four"}, {"id": "1", "memory": "Eats non-veg"}]]
    out = mem.remember("plan a trip for 4", "u1")
    assert out.events == [] and out.extracted == [] and out.skipped == []
    assert [m["memory"] for m in out.malformed] == ["Travels with a family of four", "Eats non-veg"]
    assert mem.list_all("u1") == []


def test_valid_and_malformed_items_in_same_response(mem):
    FakeClient.script = [[{"id": "0", "text": "Is gluten intolerant"}, {"id": "1", "memory": "bad item"}]]
    out = mem.remember("I'm gluten intolerant", "u1")
    assert [e["memory"] for e in out.events] == ["Is gluten intolerant"]
    assert [x["text"] for x in out.extracted] == ["Is gluten intolerant"]
    assert len(out.malformed) == 1 and out.skipped == []


def test_bare_string_item_crashes_mem0_but_is_flagged_not_raised(mem):
    # mem0 itself raises AttributeError here and stores nothing; we report it instead of failing the chat turn
    FakeClient.script = [[{"id": "0", "text": "Is gluten intolerant"}, "just a string"]]
    out = mem.remember("I'm gluten intolerant", "u1")
    assert out.events == [] and out.skipped == []  # the valid item is NOT mislabelled as a duplicate
    assert any("crashed" in m.get("error", "") for m in out.malformed) and {"value": "just a string"} in out.malformed
    assert mem.list_all("u1") == []


def test_unparseable_output_is_flagged(mem):
    FakeClient.script = ["Sure! Here are the memories: not json at all"]
    out = mem.remember("hello", "u1")
    assert out.events == [] and "unparseable" in out.malformed[0]["error"]


def test_empty_object_is_not_malformed(mem):
    FakeClient.script = ["{  }"]  # model says "nothing to store" without the memory key; that is fine
    out = mem.remember("What is the weather?", "u1")
    assert out.malformed == [] and out.extracted == []


def test_instructions_name_the_text_key():
    from trip_planner.prompts import FACT_EXTRACTION_INSTRUCTIONS as I

    assert '"text"' in I


def test_custom_instructions_flag_controls_what_mem0_receives(mem):
    from trip_planner.prompts import FACT_EXTRACTION_INSTRUCTIONS as I

    assert mem.use_custom_instructions is True
    FakeClient.script = [[], []]
    out_on = mem.remember("hello there", "u1")
    assert "## Custom Instructions" in FakeClient.last_extraction_prompt and I.strip()[:40] in FakeClient.last_extraction_prompt
    assert out_on.custom_instructions is True

    mem.use_custom_instructions = False
    out_off = mem.remember("hello again", "u1")
    assert "## Custom Instructions" not in FakeClient.last_extraction_prompt
    assert out_off.custom_instructions is False


def test_flag_default_comes_from_env(monkeypatch):
    monkeypatch.setenv("USE_CUSTOM_INSTRUCTIONS", "false")
    assert Settings().use_custom_instructions is False
    monkeypatch.setenv("USE_CUSTOM_INSTRUCTIONS", "TRUE")
    assert Settings().use_custom_instructions is True


def test_empty_response_is_flagged_and_prompt_captured(mem):
    FakeClient.script = [""]  # model returned no text at all (not even "{}")
    out = mem.remember("night flights give me a headache", "u1")
    assert out.events == [] and out.extracted == []
    assert any("EMPTY" in m.get("error", "") for m in out.malformed)
    assert out.raw == "" and "## New Messages" in out.prompt and "headache" in out.prompt


def test_flag_off_prompt_has_no_custom_section_in_trace(mem, tmp_path):
    mem.use_custom_instructions = False
    FakeClient.script = [[{"id": "0", "text": "Gets headaches on night flights"}]]
    out = mem.remember("night flights give me a headache", "u1")
    assert out.custom_instructions is False and "## Custom Instructions" not in out.prompt
    assert [e["memory"] for e in out.events] == ["Gets headaches on night flights"]


def test_wrong_top_level_key_is_flagged(mem):
    # e.g. a prompt example showing {"memories": [...]}: the model obeys it, mem0 reads only "memory"
    FakeClient.script = ['{"memories": [{"text": "User travels with children."}]}']
    out = mem.remember("trip for 4, me wife and 2 kids", "u1")
    assert out.events == [] and out.extracted == []
    assert any('no "memory" key' in m.get("error", "") and "memories" in m["error"] for m in out.malformed)
    assert mem.list_all("u1") == []


def test_instructions_output_format_matches_what_mem0_parses():
    """Guards against prompt examples that teach the model a format mem0 silently ignores."""
    from trip_planner.prompts import FACT_EXTRACTION_INSTRUCTIONS as I

    assert '"memory"' in I and '{"memory": []}' in I
    assert '"memories"' not in I.replace('Never use "memories"', "")  # only allowed inside the "never use" warning


def test_recall_uses_configured_top_k_and_threshold(mem):
    for i in range(12):  # all share the word "trip", so each has similarity ~0.7 with the query "trip"
        mem._m.add(f"trip memory{i}", user_id="u1", infer=False)
    mem._m.add("alpha beta", user_id="u1", infer=False)  # unrelated: similarity 0 with "trip"
    assert mem.settings.retrieval_top_k == 8 and mem.settings.retrieval_threshold == 0.3  # defaults
    hits = mem.recall("trip", "u1")
    assert len(hits) == 8 and all(h["memory"].startswith("trip") for h in hits)  # capped; unrelated one excluded
    assert len(mem.recall("trip", "u1", limit=3)) == 3
    assert len(mem.recall("trip", "u1", threshold=0.99)) == 0  # nothing is that similar
    assert "alpha beta" in [h["memory"] for h in mem.recall("trip", "u1", limit=20, threshold=0.0)]


def test_retrieval_settings_from_env_and_validation(monkeypatch):
    from trip_planner.config import Settings

    monkeypatch.setenv("RETRIEVAL_TOP_K", "12")
    monkeypatch.setenv("RETRIEVAL_THRESHOLD", "0.45")
    s = Settings()
    assert (s.retrieval_top_k, s.retrieval_threshold) == (12, 0.45)
    for name, bad in (("RETRIEVAL_THRESHOLD", "1.5"), ("RETRIEVAL_THRESHOLD", "abc"), ("RETRIEVAL_TOP_K", "0")):
        monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError, match=name):
            Settings()
        monkeypatch.undo()
        monkeypatch.setenv("RETRIEVAL_TOP_K", "12")
        monkeypatch.setenv("RETRIEVAL_THRESHOLD", "0.45")
