"""Per-turn flow: retrieve memories -> augment prompt -> LLM -> store new memories -> trace."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .llm import ChatLLM, make_chat_llm
from .memory import SemanticMemory
from .prompts import MEMORY_BLOCK_TEMPLATE, NO_MEMORY_BLOCK, SYSTEM_PROMPT
from .trace import Trace, TraceLog, diff_snapshots

HISTORY_WINDOW = 10  # recent messages sent to the LLM; older context comes via memory


@dataclass
class TurnResult:
    reply: str
    trace: Trace
    used: list[dict[str, Any]] = field(default_factory=list)


class TripPlannerBot:
    def __init__(self, memory: SemanticMemory, llm: ChatLLM | None = None, traces: TraceLog | None = None):
        self.memory = memory
        self.llm = llm or make_chat_llm()
        self.traces = traces or TraceLog(Settings().data_dir / "traces.jsonl")

    def respond(self, user_id: str, user_message: str, history: list[dict[str, str]]) -> TurnResult:
        before = self.memory.snapshot(user_id)
        used = self.memory.recall(user_message, user_id)
        block = (
            MEMORY_BLOCK_TEMPLATE.format(bullets="\n".join(f"- {m['memory']}" for m in used)) if used else NO_MEMORY_BLOCK
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(memory_block=block)},
            *history[-HISTORY_WINDOW:],
            {"role": "user", "content": user_message},
        ]
        reply = self.llm.chat(messages)  # a failure here propagates: nothing was answered, the UI offers a retry
        trace = self._save_turn(user_id, user_message, reply, used, before)
        return TurnResult(reply=reply, trace=trace, used=used)

    def _save_turn(self, user_id: str, user_message: str, reply: str, used: list[dict[str, Any]],
                   before: list[dict[str, Any]]) -> Trace:
        """Memory step of a turn. A failure here (rate limit, 503, ...) must NOT lose the reply that was
        already written: it is recorded on the trace so the UI can show it and offer a retry."""
        outcome, error = None, None
        try:
            outcome = self.memory.remember(
                [{"role": "user", "content": user_message}, {"role": "assistant", "content": reply}], user_id
            )
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        after = self.memory.snapshot(user_id)
        st = self.memory.settings
        trace = Trace(
            kind="turn", user_id=user_id, user_message=user_message, reply=reply,
            retrieved=[{"id": m["id"], "memory": m["memory"], "score": m.get("score")} for m in used],
            extracted=outcome.extracted if outcome else [], events=outcome.events if outcome else [],
            skipped=outcome.skipped if outcome else [], malformed=outcome.malformed if outcome else [],
            extraction_error=error, raw_extraction=outcome.raw if outcome else None,
            custom_instructions=outcome.custom_instructions if outcome else self.memory.use_custom_instructions,
            extraction_prompt=outcome.prompt if outcome else None,
            provider=st.llm_provider, chat_model=st.chat_model, extract_model=st.extract_model,
            top_k=st.retrieval_top_k, threshold=st.retrieval_threshold,
            before=before, after=after, diff=diff_snapshots(before, after),
        )
        self.traces.append(trace)
        return trace

    def retry_memory(self, user_id: str, user_message: str, reply: str) -> Trace:
        """Re-run only the memory step for a turn whose extraction failed (the reply is kept as is)."""
        return self._save_turn(user_id, user_message, reply, [], self.memory.snapshot(user_id))

    # ---- manual edits from the UI are traced too, so the timeline explains every change ----
    def _manual(self, user_id: str, action: str, fn) -> None:
        before = self.memory.snapshot(user_id)
        fn()
        after = self.memory.snapshot(user_id)
        self.traces.append(Trace(kind="manual", user_id=user_id, action=action, before=before, after=after,
                                 diff=diff_snapshots(before, after)))

    def edit_memory(self, user_id: str, memory_id: str, text: str) -> None:
        self._manual(user_id, "edit", lambda: self.memory.update(memory_id, text))

    def delete_memory(self, user_id: str, memory_id: str) -> None:
        self._manual(user_id, "delete", lambda: self.memory.delete(memory_id))

    def clear_memories(self, user_id: str) -> None:
        self._manual(user_id, "clear all", lambda: self.memory.reset(user_id))
