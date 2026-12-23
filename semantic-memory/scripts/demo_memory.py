"""CLI walkthrough of mem0 2.x semantic memory (no UI). Needs Ollama running with the models pulled.

Run from semantic-memory/:  uv run python scripts/demo_memory.py
Shows: extraction, semantic search, what a contradiction does in mem0 2.x (adds, doesn't update),
and noise handling.
"""
import os
import sys
from pathlib import Path

os.environ["DATA_DIR"] = ".data_demo"  # separate store so the demo can run while the app is open
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trip_planner.config import Settings, build_mem0_config  # noqa: E402
from trip_planner.memory import SemanticMemory  # noqa: E402

USER = "demo_user"


def say(title: str, rows) -> None:
    print(f"\n=== {title} ===")
    for r in rows:
        print("  -", r)
    if not rows:
        print("  (none)")


def remember(mem: SemanticMemory, text: str, title: str) -> None:
    out = mem.remember([{"role": "user", "content": text}], USER)
    say(f"{title}: extracted", [x.get("text") for x in out.extracted])
    say(f"{title}: stored", [f"{e['event']} {e['memory']}" for e in out.events])
    say(f"{title}: skipped duplicates", [x.get("text") for x in out.skipped])


def main() -> None:
    mem = SemanticMemory(config=build_mem0_config(Settings()))
    mem.reset(USER)

    remember(mem, "I'm vegetarian, hate early flights and travel with two kids.", "1. ADD")
    say("2. SEARCH 'where should we eat?'", [f"{m['score']:.2f} {m['memory']}" for m in mem.recall("where should we eat?", USER)])
    remember(mem, "Actually I started eating fish, so I'm pescatarian now.", "3. CONTRADICT (2.x adds; it won't update)")
    say("4. ALL MEMORIES (note both diet memories)", [m["memory"] for m in mem.list_all(USER)])
    say("5. SEARCH again (no recency factor: old and new diet facts may both come back)", [f"{m['score']:.2f} {m['memory']}" for m in mem.recall("what can they eat?", USER)])
    remember(mem, "What's the capital of Italy?", "6. NOISE (expect nothing stored)")

    mem.reset(USER)
    print("\nCleaned up demo user.")


if __name__ == "__main__":
    main()
