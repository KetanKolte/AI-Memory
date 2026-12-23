from trip_planner.trace import Trace, TraceLog, diff_snapshots


def test_diff_snapshots():
    before = [{"id": "1", "memory": "a"}, {"id": "2", "memory": "b"}]
    after = [{"id": "2", "memory": "b2"}, {"id": "3", "memory": "c"}]
    d = diff_snapshots(before, after)
    assert [m["id"] for m in d["added"]] == ["3"]
    assert [m["id"] for m in d["removed"]] == ["1"]
    assert d["changed"] == [{"id": "2", "old": "b", "new": "b2"}]


def test_tracelog_roundtrip_and_user_filter(tmp_path):
    log = TraceLog(tmp_path / "t.jsonl")
    log.append(Trace(kind="turn", user_id="a", user_message="hi"))
    log.append(Trace(kind="manual", user_id="b", action="delete"))
    assert [t["user_id"] for t in log.load()] == ["a", "b"]
    assert len(log.load("a")) == 1
    log.clear("a")
    assert [t["user_id"] for t in log.load()] == ["b"]


def test_extraction_token_cap_is_configurable(monkeypatch):
    from trip_planner.config import Settings, build_mem0_config

    assert build_mem0_config(Settings())["llm"]["config"]["max_tokens"] == 8000  # default, was 2000
    monkeypatch.setenv("EXTRACT_MAX_TOKENS", "4000")
    assert build_mem0_config(Settings())["llm"]["config"]["max_tokens"] == 4000
