"""List the Gemini models YOUR API key can use, and check the configured CHAT_MODEL / EXTRACT_MODEL.

Run from semantic-memory/:  uv run python scripts/list_gemini_models.py

Reads GEMINI_API_KEY (or GOOGLE_API_KEY) from .env / the environment. Prints model ids only, never the key.
Google renames and retires model ids often, so check here when a request fails with "model not found".
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from google import genai  # noqa: E402

from trip_planner.config import Settings  # noqa: E402


def main() -> None:
    s = Settings()
    client = genai.Client(api_key=s.require_gemini_key())
    models = sorted(client.models.list(), key=lambda m: m.name or "")
    ids = {(m.name or "").removeprefix("models/") for m in models}

    def actions(m):
        return set(getattr(m, "supported_actions", None) or [])

    chat = [m for m in models if "generateContent" in actions(m)]
    emb = [m for m in models if "embedContent" in actions(m)]
    print(f"{len(models)} models visible to this key.\n\nChat-capable (generateContent):")
    for m in chat:
        i, o = getattr(m, "input_token_limit", None), getattr(m, "output_token_limit", None)
        lim = f"in {i:,} / out {o:,}" if i and o else ""
        print(f"  {(m.name or '').removeprefix('models/'):45s} {lim}")
    print("\\nEmbedding-capable (embedContent):".replace("\\n", "\n"))
    for m in emb:
        print(f"  {(m.name or '').removeprefix('models/')}")
    print(f"\nConfigured (provider={s.llm_provider}):")
    for role, name in (("CHAT_MODEL", s.chat_model), ("EXTRACT_MODEL", s.extract_model)):
        print(f"  {role:14s} {name:40s} {'OK' if name in ids else 'NOT AVAILABLE to this key -> change it in .env'}")
    print("\nFree-tier quotas are per model and per project: check them in Google AI Studio (rate limits page).\n"
          "mem0's extraction call is ~10k prompt tokens, so the model's tokens-per-minute limit must exceed that.")


if __name__ == "__main__":
    main()
