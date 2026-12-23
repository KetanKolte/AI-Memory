"""Env-driven settings and the mem0 config dict.

LLM provider is switchable (LLM_PROVIDER=ollama|groq|gemini|openai); embeddings and the vector store are always
local (Ollama embeddings + on-disk Qdrant) so stored vectors stay valid when you switch the chat/extraction LLM."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]  # semantic-memory/
load_dotenv(ROOT / ".env")

PROVIDERS = ("ollama", "groq", "gemini", "openai")
# Per-provider defaults used when CHAT_MODEL / EXTRACT_MODEL are not set: (chat model, extraction model).
# Ollama has none: it falls back to LLM_MODEL. Cloud model ids change and differ per account, so verify them
# with scripts/list_groq_models.py, list_gemini_models.py or list_openai_models.py and override in .env.
CLOUD_DEFAULTS = {
    # chat = fast/light on quota (writes replies); extract = stronger, follows mem0's long prompt + JSON format
    "groq": ("llama-3.1-8b-instant", "llama-3.3-70b-versatile"),
    "gemini": ("gemini-3.5-flash-lite", "gemini-3.8-flash"),  # stable ids per Google's model docs
    "openai": ("gpt-4.1-mini", "gpt-4.1"),
}
GROQ_CHAT_MODEL, GROQ_EXTRACT_MODEL = CLOUD_DEFAULTS["groq"]
GEMINI_CHAT_MODEL, GEMINI_EXTRACT_MODEL = CLOUD_DEFAULTS["gemini"]
OPENAI_CHAT_MODEL, OPENAI_EXTRACT_MODEL = CLOUD_DEFAULTS["openai"]


def _env_number(name: str, default: str, cast, lo: float, hi: float | None = None):
    raw = os.getenv(name, default)
    try:
        val = cast(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if val < lo or (hi is not None and val > hi):
        raise ValueError(f"{name} must be between {lo} and {hi if hi is not None else 'infinity'}, got {val}")
    return val


def _provider() -> str:
    p = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if p not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {PROVIDERS}, got {p!r}")
    return p


@dataclass(frozen=True)
class Settings:
    # Which service runs the chat model and mem0's extraction model. Embeddings are always Ollama.
    llm_provider: str = field(default_factory=_provider)
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    # Ollama model used for both chat and extraction unless CHAT_MODEL / EXTRACT_MODEL override it.
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "qwen3:8b"))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "nomic-embed-text"))
    embed_dims: int = field(default_factory=lambda: int(os.getenv("EMBED_DIMS", "768")))
    data_dir: Path = field(default_factory=lambda: ROOT / os.getenv("DATA_DIR", ".data"))
    collection: str = "trip_planner_semantic"
    # Output-token cap for mem0's extraction call (Ollama num_predict). qwen3 spends tokens reasoning before
    # it answers; with a small cap it can run out and return an EMPTY response. Note Ollama's context window
    # (OLLAMA_CONTEXT_LENGTH, default 4096 here) still bounds prompt + output together.
    extract_max_tokens: int = field(default_factory=lambda: int(os.getenv("EXTRACT_MAX_TOKENS", "8000")))
    # Retrieval of memories into the chat prompt. A memory is returned only if its semantic similarity to the
    # query is >= threshold (mem0 applies it before adding keyword/entity boosts), and at most top_k are kept.
    # threshold 0.3 keeps clearly unrelated memories out; mem0's default of 0.1 lets weak matches through.
    retrieval_top_k: int = field(default_factory=lambda: _env_number("RETRIEVAL_TOP_K", "8", int, 1))
    retrieval_threshold: float = field(default_factory=lambda: _env_number("RETRIEVAL_THRESHOLD", "0.3", float, 0.0, 1.0))
    # Flag: send our custom extraction instructions (prompts.FACT_EXTRACTION_INSTRUCTIONS) to mem0.
    # Off = mem0's built-in extraction behaviour only. Handy for A/B comparing what gets stored.
    use_custom_instructions: bool = field(
        default_factory=lambda: os.getenv("USE_CUSTOM_INSTRUCTIONS", "true").strip().lower() in ("1", "true", "yes", "on")
    )

    @property
    def chat_model(self) -> str:
        """Model that writes the chatbot's replies."""
        default = CLOUD_DEFAULTS[self.llm_provider][0] if self.llm_provider in CLOUD_DEFAULTS else self.llm_model
        return os.getenv("CHAT_MODEL") or default

    @property
    def extract_model(self) -> str:
        """Model that mem0 uses to extract memories."""
        default = CLOUD_DEFAULTS[self.llm_provider][1] if self.llm_provider in CLOUD_DEFAULTS else self.llm_model
        return os.getenv("EXTRACT_MODEL") or default

    # Keys are properties, not fields, so they never show up in repr()/asdict()/logs of Settings.
    @property
    def groq_api_key(self) -> str | None:
        return os.getenv("GROQ_API_KEY") or None

    @property
    def gemini_api_key(self) -> str | None:
        return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None

    @property
    def openai_api_key(self) -> str | None:
        return os.getenv("OPENAI_API_KEY") or None

    def require_groq_key(self) -> str:
        if not self.groq_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=groq but GROQ_API_KEY is not set. Add it to semantic-memory/.env "
                "(create a key at https://console.groq.com/keys) or switch back with LLM_PROVIDER=ollama."
            )
        return self.groq_api_key

    def require_gemini_key(self) -> str:
        if not self.gemini_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=gemini but GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Add it to semantic-memory/.env "
                "(create a key at https://aistudio.google.com/apikey) or switch back with LLM_PROVIDER=ollama."
            )
        return self.gemini_api_key

    def require_openai_key(self) -> str:
        if not self.openai_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=openai but OPENAI_API_KEY is not set. Add it to semantic-memory/.env "
                "(create a key at https://platform.openai.com/api-keys) or switch back with LLM_PROVIDER=ollama."
            )
        return self.openai_api_key


def _llm_block(s: Settings) -> dict:
    """mem0 `llm` section for the selected provider (this is the extraction model)."""
    base = {"model": s.extract_model, "temperature": 0.1, "max_tokens": s.extract_max_tokens}
    if s.llm_provider == "groq":
        s.require_groq_key()  # fail at startup with a clear message, not on the first chat turn
        # No api_key here: mem0's Groq client reads GROQ_API_KEY from the environment itself,
        # which keeps the secret out of this config dict.
        return {"provider": "groq", "config": base}
    if s.llm_provider == "gemini":
        # mem0's Gemini client reads GOOGLE_API_KEY from the environment; make our GEMINI_API_KEY visible
        # under that name for this process (the secret is still not put into the config dict).
        os.environ.setdefault("GOOGLE_API_KEY", s.require_gemini_key())
        return {"provider": "gemini", "config": base}
    if s.llm_provider == "openai":
        s.require_openai_key()  # mem0's OpenAI client reads OPENAI_API_KEY from the environment itself
        return {"provider": "openai", "config": base}
    return {"provider": "ollama", "config": {**base, "ollama_base_url": s.ollama_base_url}}


def build_mem0_config(s: Settings | None = None) -> dict:
    """mem0 OSS config. embedding dims MUST match the embedder model."""
    s = s or Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return {
        "llm": _llm_block(s),
        "embedder": {
            "provider": "ollama",
            "config": {
                "model": s.embed_model,
                "ollama_base_url": s.ollama_base_url,
                "embedding_dims": s.embed_dims,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": s.collection,
                "path": str(s.data_dir / "qdrant"),
                "embedding_model_dims": s.embed_dims,
                "on_disk": True,
            },
        },
        "history_db_path": str(s.data_dir / "history.db"),
        # Custom extraction instructions are NOT set here: SemanticMemory passes them per call via
        # add(prompt=...) (same slot in mem0) so they can be switched on/off at runtime.
    }
