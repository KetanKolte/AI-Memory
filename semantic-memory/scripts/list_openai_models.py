"""List the OpenAI models YOUR API key can use, and check the configured CHAT_MODEL / EXTRACT_MODEL.

Run from semantic-memory/:  uv run python scripts/list_openai_models.py

Reads OPENAI_API_KEY from .env / the environment. Prints model ids only, never the key.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import openai  # noqa: E402

from trip_planner.config import Settings  # noqa: E402

# not chat models: embeddings, speech, images, moderation, etc.
SKIP = ("embedding", "whisper", "tts", "dall-e", "image", "moderation", "audio", "realtime", "transcribe", "sora")


def main() -> None:
    s = Settings()
    client = openai.OpenAI(api_key=s.require_openai_key())
    models = sorted(client.models.list().data, key=lambda m: m.id)
    ids = {m.id for m in models}
    print(f"{len(models)} models available to this key. Chat-capable candidates:\n")
    for m in models:
        if not any(k in m.id.lower() for k in SKIP):
            print(f"  {m.id}")
    print(f"\nConfigured (provider={s.llm_provider}):")
    for role, name in (("CHAT_MODEL", s.chat_model), ("EXTRACT_MODEL", s.extract_model)):
        print(f"  {role:14s} {name:40s} {'OK' if name in ids else 'NOT AVAILABLE to this key -> change it in .env'}")


if __name__ == "__main__":
    main()
