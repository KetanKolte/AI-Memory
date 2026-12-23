# Semantic Memory — Trip Planner (mem0)

A trip-planner chatbot used to learn **semantic memory** with [mem0](https://github.com/mem0ai/mem0).
The LLM is switchable: **Ollama** (fully local, default), **Groq**, **Gemini** or **OpenAI** (cloud). Embeddings are always local **Ollama** (`nomic-embed-text`) so stored vectors stay valid when you switch LLMs, and the vector store is **on-disk Qdrant**. No other external integrations.

## Concepts
- **Semantic memory** = durable facts about the user ("is vegetarian", "travels with two kids"), independent of any one conversation. It is *not* chat history.
- **mem0 2.x `add` is additive-only.** One LLM call sees the new messages plus the 10 most similar existing memories and proposes new memories (optionally linking to related ones). Proposals are embedded, **exact duplicates are dropped by MD5 hash**, the rest are inserted. It never UPDATEs or DELETEs on its own. (mem0 1.x used a second LLM call to decide ADD/UPDATE/DELETE/NONE.)
- **So a contradiction becomes a second memory** ("is vegetarian" + "now eats fish"). Search is hybrid (semantic + BM25 + entity boost) and has **no recency factor**, so nothing ranks the newer fact above the older one; both can be injected into the prompt together. Our instructions ask the extractor to phrase changes explicitly ("Now eats fish (previously vegetarian)"); stale memories can be deleted or edited in the UI.
- Per turn here: **recall** relevant memories → inject into the system prompt → LLM answers → **remember** the exchange → **trace** it.
- Custom extraction instructions (`FACT_EXTRACTION_INSTRUCTIONS` in `src/trip_planner/prompts.py`) steer *what* is worth remembering; mem0 owns the output format. They are sent per call through mem0's `add(prompt=...)` and can be switched with the **`USE_CUSTOM_INSTRUCTIONS`** flag (`.env`, default `true`) or the sidebar toggle in the app. Each trace records whether they were on, so you can A/B compare.

## Tracing (what happened this turn?)
Every chat cycle writes a trace to `.data/traces.jsonl` and shows it in the UI (a collapsible block under each reply, plus the **Trace** tab timeline):
1. **Retrieved** – memories injected into the prompt, with scores
2. **Extracted** – what mem0's LLM proposed (captured from its raw response; shown verbatim too)
3. **Outcome** – stored (`ADD`), `SKIPPED (duplicate)`, `MALFORMED` (the model returned items mem0 silently discards, e.g. `"memory"` instead of the required `"text"` key, or invalid JSON), plus `UPDATED`/`DELETED` when they happen (manual edits in the UI)
4. **Memories after this step** – the full current set, with 🆕 on new ones

Manual edits/deletes/clear from the **Memories** tab are traced as `manual` entries, so the timeline explains every change.

## Setup
```bash
brew install ollama
ollama serve                      # separate terminal
ollama pull qwen3:8b
ollama pull nomic-embed-text
cd semantic-memory
cp .env.example .env              # optional; defaults match the above
uv sync
```

## LLM provider: Ollama, Groq, Gemini or OpenAI
Set `LLM_PROVIDER` in `.env` (default `ollama`). Restart the app after changing it.

| | `ollama` (default) | `groq` | `gemini` | `openai` |
|---|---|---|---|---|
| Chat replies | `CHAT_MODEL`, else `LLM_MODEL` (`qwen3:8b`) | `CHAT_MODEL`, else `llama-3.1-8b-instant` | `CHAT_MODEL`, else `gemini-3.5-flash-lite` | `CHAT_MODEL`, else `gpt-4.1-mini` |
| mem0 extraction | `EXTRACT_MODEL`, else `LLM_MODEL` | `EXTRACT_MODEL`, else `llama-3.3-70b-versatile` | `EXTRACT_MODEL`, else `gemini-3.8-flash` | `EXTRACT_MODEL`, else `gpt-4.1` |
| Embeddings | Ollama `nomic-embed-text` | same (Ollama must be running) | same (Ollama must be running) | same (Ollama must be running) |
| Key in `.env` | none | `GROQ_API_KEY` ([create](https://console.groq.com/keys)) | `GEMINI_API_KEY` or `GOOGLE_API_KEY` ([create](https://aistudio.google.com/apikey)) | `OPENAI_API_KEY` ([create](https://platform.openai.com/api-keys)) |
| List usable models | - | `uv run python scripts/list_groq_models.py [--limits]` | `uv run python scripts/list_gemini_models.py` | `uv run python scripts/list_openai_models.py` |

- **Model ids are per account and change often.** The cloud defaults may not exist for your key (Groq returned 404 for one). Run the list script for your provider and set `CHAT_MODEL` / `EXTRACT_MODEL` explicitly.
- **Privacy:** with `groq`, `gemini` or `openai`, your messages, the extraction prompt (including stored memories) and the chat history are sent to that provider. With `ollama` nothing leaves your machine. Check the provider's terms on whether free-tier data may be used to improve their products.
- **Quota:** one memory extraction sends roughly 10k tokens, so the model's per-minute token limit must be above that or every extraction fails (Groq returned HTTP 413 at an 8,000 tokens/min cap).
- Each trace records the provider and models used, so you can compare runs. Changing the *embedding* model needs a new `EMBED_DIMS` and a cleared `.data/qdrant`.
- A missing key fails at startup with a clear message. Keys are read from the environment and are never written into mem0's config, traces or logs.

## Retrieval (which memories reach the chat prompt)
Each turn, `SemanticMemory.recall` searches with the user's message: mem0 embeds it, fetches the nearest candidates
from Qdrant, adds keyword (BM25) and entity boosts, drops anything whose **semantic** score is below the threshold,
and returns the best `RETRIEVAL_TOP_K`.

- `RETRIEVAL_TOP_K` (default `8`) and `RETRIEVAL_THRESHOLD` (default `0.3`, range 0-1) are set in `.env`; the sidebar shows them and every trace records them.
- Lower the threshold if relevant memories are missing; raise it if unrelated ones are injected. The Trace tab shows each retrieved memory with its score.
- mem0 has no recency or importance weighting, so a newer fact does not outrank an older contradictory one.
- Reranking is **off**: mem0 reranks only the already-cut top_k list, and with a small per-user store it adds cost without benefit. Revisit it when users have hundreds of memories or a measured test set shows poor precision.

## Run
```bash
uv run python scripts/demo_memory.py   # add / search / contradict / list, no UI
uv run streamlit run app.py            # chat UI with memory inspector
uv run pytest                          # skips if Ollama/models are unavailable
```

## Layout
```
src/trip_planner/
  config.py    env settings + mem0 config dict
  memory.py    SemanticMemory: thin wrapper over mem0; `remember` also captures the raw extraction output
  trace.py     Trace records, before/after diff, JSONL TraceLog
  prompts.py   persona prompt + fact-extraction instructions
  llm.py       chat clients (OllamaChat / GroqChat / GeminiChat / OpenAIChat) + make_chat_llm() from LLM_PROVIDER
  chatbot.py   per-turn recall -> prompt -> LLM -> remember -> trace
app.py         Streamlit UI: Chat / Trace / Memories tabs, per-user isolation
```
Data lives in `.data/` (git-ignored; qdrant, history, traces, and mem0's own `mem0/` dir). Delete it to reset everything.
`src/trip_planner/__init__.py` points `MEM0_DIR` there (mem0 otherwise uses `~/.mem0`, which breaks running two processes) and turns off mem0 telemetry.
The demo script uses a separate `.data_demo/`, so it can run while the app is open.
If you change `EMBED_MODEL`, update `EMBED_DIMS` and delete `.data/qdrant`.

## Tests
`uv run pytest` — offline tests (fake Ollama client, real mem0 + Qdrant + Streamlit `AppTest`) always run; `tests/test_memory.py` needs a live Ollama and skips otherwise.

## Notes / next
- Categories (custom tags per memory) are deferred; mem0 OSS has no built-in support, so it would be layered on via metadata or the extraction instructions.
- Only one `Memory` object per process/Qdrant folder (local Qdrant is single-client); the app caches one with `st.cache_resource`.
- mem0 2.x API: `search(query, top_k=, filters={"user_id": ...})`, `get_all` returns 20 by default (we pass 1000), and `custom_fact_extraction_prompt` is now `custom_instructions`.
- qwen3 is a *thinking* model: chat replies run with `think=False` and any `<think>` block is stripped; mem0's own extraction call still lets it think (slower but works; mem0 strips `<think>` from its JSON). Swap models via `LLM_MODEL` in `.env`.
- Not yet verified against a real model: how well `qwen3:8b` extracts and phrases memories. Run the demo script first.
