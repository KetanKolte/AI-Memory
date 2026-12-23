"""Per-cycle tracing: what was retrieved, extracted, stored, skipped, and how the memory set changed.
Entries are appended to .data/traces.jsonl so they survive restarts."""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def slim(memories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"id": m["id"], "memory": m["memory"], "created_at": m.get("created_at"), "updated_at": m.get("updated_at")}
        for m in memories
    ]


def diff_snapshots(before: list[dict], after: list[dict]) -> dict[str, list]:
    b, a = {m["id"]: m for m in before}, {m["id"]: m for m in after}
    return {
        "added": [a[i] for i in a if i not in b],
        "removed": [b[i] for i in b if i not in a],
        "changed": [{"id": i, "old": b[i]["memory"], "new": a[i]["memory"]} for i in a if i in b and a[i]["memory"] != b[i]["memory"]],
    }


@dataclass
class Trace:
    kind: str                      # "turn" (chat cycle) or "manual" (edit/delete/clear from the UI)
    user_id: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    user_message: str | None = None
    reply: str | None = None
    action: str | None = None      # manual traces only
    retrieved: list[dict] = field(default_factory=list)   # memories injected into the prompt (with score)
    extracted: list[dict] = field(default_factory=list)   # what mem0's LLM proposed to remember
    events: list[dict] = field(default_factory=list)      # what mem0 actually stored (ADD only in 2.x)
    skipped: list[dict] = field(default_factory=list)     # extracted but dropped as exact duplicates
    malformed: list[dict] = field(default_factory=list)   # unusable items/output that mem0 drops silently
    extraction_error: str | None = None                   # memory extraction FAILED (e.g. 503/429); the reply was still delivered
    raw_extraction: str | None = None
    custom_instructions: bool | None = None               # were custom extraction instructions used? (turns only)
    top_k: int | None = None                              # retrieval settings used for this turn
    threshold: float | None = None
    provider: str | None = None                           # LLM provider for this turn (ollama | groq)
    chat_model: str | None = None
    extract_model: str | None = None
    extraction_prompt: str | None = None                  # user prompt the extraction LLM received (existing memories, messages, instructions)
    before: list[dict] = field(default_factory=list)
    after: list[dict] = field(default_factory=list)
    diff: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class TraceLog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, trace: Trace) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace.to_dict(), default=str) + "\n")

    def load(self, user_id: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [r for r in rows if user_id is None or r["user_id"] == user_id]

    def clear(self, user_id: str) -> None:
        keep = [r for r in self.load() if r["user_id"] != user_id]
        self.path.write_text("".join(json.dumps(r, default=str) + "\n" for r in keep), encoding="utf-8")
