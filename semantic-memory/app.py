"""Streamlit UI. Run from semantic-memory/:  uv run streamlit run app.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from trip_planner.chatbot import TripPlannerBot  # noqa: E402
from trip_planner.memory import SemanticMemory  # noqa: E402

st.set_page_config(page_title="Trip Planner + mem0", page_icon="🧳", layout="wide")


@st.cache_resource
def get_bot() -> TripPlannerBot:
    # Local Qdrant allows one client per path, so build exactly once per process.
    return TripPlannerBot(SemanticMemory())


bot = get_bot()


def render_trace(t: dict) -> None:
    """One chat cycle (or manual edit): retrieved -> extracted -> stored/skipped -> memory set."""
    if t["kind"] == "manual":
        st.markdown(f"**Manual {t['action']}** from the UI")
    else:
        cfg = f" (top_k={t['top_k']}, threshold={t['threshold']})" if t.get("top_k") else ""
        st.markdown(f"**1. Retrieved & injected into the prompt**{cfg}")
        for r in t["retrieved"] or []:
            st.markdown(f"- {r['memory']}  _(score {r.get('score') or 0:.2f})_")
        if not t["retrieved"]:
            st.caption("nothing relevant yet")

        if t.get("extraction_error"):
            st.error(f"❌ Memory extraction FAILED: {t['extraction_error'][:400]}")
        flag = t.get("custom_instructions")
        flag_txt = "" if flag is None else f" · custom instructions **{'ON' if flag else 'OFF'}**"
        if t.get("provider"):
            flag_txt += f" · `{t['provider']}` extract `{t.get('extract_model')}`, chat `{t.get('chat_model')}`"
        st.markdown(f"**2. Extracted by mem0's LLM** (proposed memories){flag_txt}")
        for x in t["extracted"]:
            link = f"  _(linked to {len(x['linked_memory_ids'])} existing)_" if x.get("linked_memory_ids") else ""
            st.markdown(f"- {x.get('text')}{link}")
        if not t["extracted"]:
            st.caption("nothing worth remembering")

        st.markdown("**3. Outcome**")
        for e in t["events"]:
            st.markdown(f"- ✅ `{e['event']}` {e['memory']}")
        for x in t["skipped"]:
            st.markdown(f"- ⏭️ `SKIPPED (duplicate)` {x.get('text')}")
        for bad in t.get("malformed") or []:
            st.markdown(f"- ⚠️ `MALFORMED - dropped by mem0` {json.dumps(bad)[:300]}")
        if not t["events"] and not t["skipped"] and not t.get("malformed") and not t.get("extraction_error"):
            st.caption("no changes")

    d = t["diff"]
    for ch in d.get("changed", []):
        st.markdown(f"- ✏️ `UPDATED` ~~{ch['old']}~~ → {ch['new']}")
    for rm in d.get("removed", []):
        st.markdown(f"- 🗑️ `DELETED` {rm['memory']}")

    new_ids = {m["id"] for m in d.get("added", [])}
    st.markdown(f"**Memories after this step ({len(t['after'])})**")
    for m in t["after"]:
        st.markdown(f"- {'🆕 ' if m['id'] in new_ids else ''}{m['memory']}")
    if t["kind"] == "turn":
        raw = t.get("raw_extraction")
        with st.expander("Raw extraction LLM output" + ("  (EMPTY)" if raw is not None and not raw.strip() else "")):
            st.code("(no extraction call captured)" if raw is None else (raw if raw.strip() else "(empty response)"), language="json")
        if t.get("extraction_prompt"):
            with st.expander("Prompt the extraction LLM received (existing memories, messages, custom instructions)"):
                st.code(t["extraction_prompt"], language="markdown")


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("🧠 Session")
    user_id = st.text_input("User ID", value="alice", help="Memories and traces are isolated per user ID.").strip() or "alice"
    if st.session_state.get("_user") != user_id:
        st.session_state["_user"] = user_id
        st.session_state["messages"] = []
    cfg = bot.memory.settings
    st.caption(f"LLM: **{cfg.llm_provider}** · chat `{cfg.chat_model}` · extract `{cfg.extract_model}` · "
               f"embeddings: ollama `{cfg.embed_model}` · retrieval top_k {cfg.retrieval_top_k}, "
               f"threshold {cfg.retrieval_threshold}")
    st.metric("Stored memories", len(bot.memory.list_all(user_id)))
    if "use_custom" not in st.session_state:
        st.session_state["use_custom"] = bot.memory.use_custom_instructions
    bot.memory.use_custom_instructions = st.toggle(
        "Custom extraction instructions", key="use_custom",
        help="ON: send our trip-specific extraction instructions to mem0. OFF: mem0's built-in behaviour only. "
             "Applies to the next message (and to every session of this app process).",
    )
    if st.button("🆕 New chat (keeps memories)", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()
    if st.button("🗑️ Clear all memories", use_container_width=True):
        bot.clear_memories(user_id)
        st.session_state["messages"] = []
        st.rerun()

st.title("🧳 Trip Planner")
st.caption("Semantic memory with mem0 2.x · Ollama, Groq, Gemini or OpenAI LLM · local embeddings + Qdrant · no external integrations")
tab_chat, tab_trace, tab_mem = st.tabs(["💬 Chat", "🔍 Trace", "🧠 Memories"])

# ---------------- Chat ----------------
def run_turn(prompt: str) -> bool:
    """Run one chat turn. On success the exchange is added to the history; on failure NOTHING is added and
    the error is kept in `failed_turn` so the user can retry. (Never st.stop() inside a spinner: it leaves
    the spinner on screen.)"""
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state["messages"]]
    try:
        with st.spinner("Thinking..."):
            result = bot.respond(user_id, prompt, history)
    except Exception as e:  # chat model / embeddings / vector store failed before an answer existed
        st.session_state["failed_turn"] = {"prompt": prompt, "error": f"{type(e).__name__}: {e}"}
        return False
    st.session_state["failed_turn"] = None
    st.session_state["messages"] += [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": result.reply, "trace": result.trace.to_dict()},
    ]
    return True


with tab_chat:
    for i, msg in enumerate(st.session_state.setdefault("messages", [])):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("trace"):
                t = msg["trace"]
                warn = f" · ⚠️ {len(t['malformed'])} malformed" if t.get("malformed") else ""
                warn += " · ❌ memory not saved" if t.get("extraction_error") else ""
                with st.expander(f"Memory trace · +{len(t['diff']['added'])} new · {len(t['retrieved'])} used · {len(t['after'])} total{warn}"):
                    render_trace(t)
                if t.get("extraction_error"):
                    st.warning("The reply above is fine, but **memory was not saved** for this message:\n\n"
                               f"`{t['extraction_error'][:400]}`")
                    if st.button("🔄 Retry saving memory", key=f"retry_mem_{i}"):
                        with st.spinner("Saving memory..."):
                            msg["trace"] = bot.retry_memory(user_id, t["user_message"], t["reply"]).to_dict()
                        st.rerun()

    failed = st.session_state.get("failed_turn")
    if failed:  # the last message got no answer: show it with the error and a retry button
        with st.chat_message("user"):
            st.markdown(failed["prompt"])
        with st.chat_message("assistant"):
            st.error(f"Could not get a reply, and nothing was saved.\n\n`{failed['error'][:500]}`")
            c1, c2, _ = st.columns([1, 1, 6])
            if c1.button("🔄 Retry", key="retry_turn"):
                st.session_state["failed_turn"] = None
                run_turn(failed["prompt"])
                st.rerun()
            if c2.button("Dismiss", key="dismiss_turn"):
                st.session_state["failed_turn"] = None
                st.rerun()

    if prompt := st.chat_input("Where are you thinking of going?"):
        st.session_state["failed_turn"] = None
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            run_turn(prompt)
        st.rerun()

# ---------------- Trace timeline ----------------
with tab_trace:
    traces = bot.traces.load(user_id)
    c1, c2 = st.columns([4, 1])
    c1.caption(f"{len(traces)} trace entries for '{user_id}' (persisted in .data/traces.jsonl). Newest first.")
    if traces:
        c2.download_button("Download JSONL", "\n".join(json.dumps(t) for t in traces), "traces.jsonl")
    for i, t in enumerate(reversed(traces)):
        title = (t["user_message"] or f"manual {t['action']}")[:70] + (" ⚠️" if t.get("malformed") else "")
        icon = "💬" if t["kind"] == "turn" else "✋"
        with st.expander(f"{icon} {t['ts'][11:19]} · {title} · +{len(t['diff']['added'])} / ✏️{len(t['diff']['changed'])} / 🗑️{len(t['diff']['removed'])}", expanded=(i == 0)):
            render_trace(t)

# ---------------- Current memories ----------------
with tab_mem:
    memories = sorted(bot.memory.list_all(user_id), key=lambda m: m.get("created_at") or "")
    st.caption(f"{len(memories)} memories. mem0 2.x only adds — a contradiction becomes a second memory; "
               "delete or edit the stale one here.")
    for m in memories:
        with st.container(border=True):
            new_text = st.text_area("memory", m["memory"], key=f"edit_{m['id']}", label_visibility="collapsed")
            st.caption(f"created {m.get('created_at', '?')[:19]} · id {m['id'][:8]}")
            c1, c2, _ = st.columns([1, 1, 6])
            if c1.button("Save", key=f"save_{m['id']}", disabled=new_text.strip() == m["memory"]):
                bot.edit_memory(user_id, m["id"], new_text.strip())
                st.rerun()
            if c2.button("Delete", key=f"del_{m['id']}"):
                bot.delete_memory(user_id, m["id"])
                st.rerun()
