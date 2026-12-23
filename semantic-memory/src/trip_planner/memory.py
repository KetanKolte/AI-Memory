"""Thin wrapper over mem0.Memory. All mem0 API details live here so other memory
folders (episodic, procedural, ...) can expose the same small interface later.

mem0 2.x is ADD-only: it never UPDATEs/DELETEs on its own, so a contradiction becomes a second
memory. To make that visible, `remember` captures mem0's raw extraction LLM output."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any

from mem0 import Memory
from mem0.memory.utils import extract_json, remove_code_blocks

from .config import Settings, build_mem0_config
from .prompts import FACT_EXTRACTION_INSTRUCTIONS
from .trace import slim

MAX_MEMORIES = 1000  # mem0's get_all defaults to 20, which would silently truncate the list


@dataclass
class RememberOutcome:
    events: list[dict[str, Any]] = field(default_factory=list)     # stored memories (event == "ADD")
    extracted: list[dict[str, Any]] = field(default_factory=list)  # what the extraction LLM proposed
    skipped: list[dict[str, Any]] = field(default_factory=list)    # proposed but dropped (exact duplicate)
    malformed: list[dict[str, Any]] = field(default_factory=list)  # unusable output mem0 drops silently (no "text", bad JSON)
    raw: str | None = None                                         # raw extraction LLM response
    custom_instructions: bool = True                               # were our custom instructions sent for this call?
    prompt: str | None = None                                      # user prompt sent to the extraction LLM (not mem0's fixed system prompt)


class SemanticMemory:
    def __init__(self, settings: Settings | None = None, config: dict | None = None,
                 use_custom_instructions: bool | None = None):
        self.settings = settings or Settings()
        self._m = Memory.from_config(config or build_mem0_config(self.settings))
        # Flag; can be flipped at any time (e.g. from the UI). Defaults to USE_CUSTOM_INSTRUCTIONS env.
        self.use_custom_instructions = (
            self.settings.use_custom_instructions if use_custom_instructions is None else use_custom_instructions
        )
        self._lock = threading.Lock()
        self._captured: list[str] = []
        self._captured_prompts: list[str] = []
        orig = self._m.llm.generate_response

        def capturing(*args, **kwargs):
            msgs = kwargs.get("messages") or (args[0] if args else None) or []
            self._captured_prompts.append(msgs[-1]["content"] if msgs else "")
            out = orig(*args, **kwargs)
            self._captured.append(out if isinstance(out, str) else json.dumps(out, default=str))
            return out

        self._m.llm.generate_response = capturing

    def remember(self, messages: list[dict[str, str]] | str, user_id: str) -> RememberOutcome:
        crashed = False
        with self._lock:
            self._captured.clear()
            self._captured_prompts.clear()
            use_custom = self.use_custom_instructions
            try:
                events = self._m.add(
                    messages, user_id=user_id, prompt=FACT_EXTRACTION_INSTRUCTIONS if use_custom else None
                ).get("results", [])
            except AttributeError:
                # mem0 calls .get() on every proposed item, so a bare string in the model's "memory"
                # list crashes add() and nothing from that response is stored. Only swallow that case.
                items_probe, _ = _parse_extraction(self._captured[0] if self._captured else None)
                if all(isinstance(x, dict) for x in items_probe):
                    raise
                events, crashed = [], True
            raw = self._captured[0] if self._captured else None
            prompt = self._captured_prompts[0] if self._captured_prompts else None
        items, parse_error = _parse_extraction(raw)
        extracted = [x for x in items if _has_text(x)]
        # mem0 silently discards any proposed item without a "text" string (e.g. a model that writes
        # "memory": "..." instead), so surface those instead of losing facts without a trace.
        malformed = [x if isinstance(x, dict) else {"value": x} for x in items if not _has_text(x)]
        if parse_error:
            malformed.append({"error": parse_error})
        # An empty response is not "nothing worth storing" ({"memory": []} / {}); the model said nothing
        # at all (e.g. it ran out of output tokens while reasoning). Make that visible.
        if raw is not None and not raw.strip():
            malformed.append({"error": "extraction model returned an EMPTY response (no JSON at all)"})
        if raw is None:
            malformed.append({"error": "no extraction LLM call was captured for this turn"})
        if crashed:
            malformed.append({"error": "mem0 crashed on a non-object item; nothing from this response was stored"})
        stored = {e["memory"] for e in events}
        skipped = [] if crashed else [x for x in extracted if x["text"] not in stored]
        return RememberOutcome(events=events, extracted=extracted, skipped=skipped, malformed=malformed, raw=raw,
                               custom_instructions=use_custom, prompt=prompt)

    def recall(self, query: str, user_id: str, limit: int | None = None,
               threshold: float | None = None) -> list[dict[str, Any]]:
        """Most relevant memories for `query`. Defaults come from RETRIEVAL_TOP_K / RETRIEVAL_THRESHOLD."""
        limit = self.settings.retrieval_top_k if limit is None else limit
        threshold = self.settings.retrieval_threshold if threshold is None else threshold
        return self._m.search(query, top_k=limit, threshold=threshold, filters={"user_id": user_id}).get("results", [])

    def list_all(self, user_id: str) -> list[dict[str, Any]]:
        return self._m.get_all(filters={"user_id": user_id}, top_k=MAX_MEMORIES).get("results", [])

    def snapshot(self, user_id: str) -> list[dict[str, Any]]:
        """Slim, stably-ordered view of all memories (oldest first) for tracing."""
        return sorted(slim(self.list_all(user_id)), key=lambda m: m.get("created_at") or "")

    def update(self, memory_id: str, text: str) -> None:
        self._m.update(memory_id, data=text)

    def delete(self, memory_id: str) -> None:
        self._m.delete(memory_id)

    def reset(self, user_id: str) -> None:
        self._m.delete_all(user_id=user_id)


def _has_text(item: Any) -> bool:
    return isinstance(item, dict) and isinstance(item.get("text"), str) and bool(item["text"].strip())


def _parse_extraction(raw: str | None) -> tuple[list[Any], str | None]:
    """Parse mem0's extraction output the way mem0 does. Returns (items, error)."""
    if not raw or not raw.strip():
        return [], None
    text = remove_code_blocks(raw)
    try:
        data = json.loads(text, strict=False)
    except json.JSONDecodeError:
        try:
            data = json.loads(extract_json(text), strict=False)
        except Exception as e:
            return [], f"unparseable extraction output ({type(e).__name__})"
    if not isinstance(data, dict):
        return [], "extraction output is not a JSON object"
    if data and "memory" not in data:
        # e.g. {"memories": [...]}: mem0 reads only the "memory" key and ignores everything else, so facts
        # the model did produce are lost. (An empty {} just means "nothing to store" and is fine.)
        return [], f'response has no "memory" key (found: {sorted(data)}); mem0 ignores it, nothing was stored'
    items = data.get("memory", [])
    if not isinstance(items, list):
        return [], '"memory" is not a list'
    return items, None
