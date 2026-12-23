"""Test isolation: a developer's real .env (loaded into os.environ when trip_planner.config is imported)
must never change test behaviour. Every test starts with all app settings unset; tests that need a value
set it explicitly with monkeypatch.setenv()."""
import pytest

APP_ENV_VARS = (
    "LLM_PROVIDER", "LLM_MODEL", "CHAT_MODEL", "EXTRACT_MODEL", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY",
    "OLLAMA_BASE_URL",
    "EMBED_MODEL", "EMBED_DIMS", "DATA_DIR", "USE_CUSTOM_INSTRUCTIONS", "EXTRACT_MAX_TOKENS", "RETRIEVAL_TOP_K", "RETRIEVAL_THRESHOLD",
)


@pytest.fixture(autouse=True)
def _isolate_app_env(monkeypatch):
    for var in APP_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
