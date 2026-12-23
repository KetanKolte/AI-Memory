"""List the Groq chat models YOUR API key can use, and check the configured CHAT_MODEL / EXTRACT_MODEL.

Run from semantic-memory/:
  uv run python scripts/list_groq_models.py            # list models + check CHAT_MODEL / EXTRACT_MODEL
  uv run python scripts/list_groq_models.py --limits   # also ask Groq for each model's per-minute token limit
                                                       # (sends one tiny 1-token request per model)

Reads GROQ_API_KEY from .env / the environment. Prints model ids only, never the key.
Groq returns 404 "model does not exist or you do not have access" both for retired model ids and for models
your organisation/project is not allowed to use, so this is the quickest way to find a working id.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import groq  # noqa: E402

from trip_planner.config import Settings  # noqa: E402

# not chat models: speech, safety classifiers, etc.
SKIP = ("whisper", "orpheus", "prompt-guard", "safeguard", "playai", "distil-whisper")


# mem0's extraction call is ~10k prompt tokens (its built-in prompt alone is ~8.4k) plus our instructions
# and the output; a model whose tokens-per-minute (TPM) limit is below this can NEVER run an extraction.
NEEDED_TPM = 12_000


def show_limits(client: "groq.Groq", model_ids: list[str]) -> None:
    print("\nPer-minute limits reported by Groq (one 1-token request per model):")
    print(f"  {'model':45s} {'tokens/min':>12s} {'requests/min':>13s}   fits one memory extraction?")
    for mid in model_ids:
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=mid, messages=[{"role": "user", "content": "hi"}], max_tokens=1
            )
            h = raw.headers
            tpm = h.get("x-ratelimit-limit-tokens")
            rpm = h.get("x-ratelimit-limit-requests")
            fit = "?" if not tpm else ("yes" if int(tpm) >= NEEDED_TPM else f"NO (needs ~{NEEDED_TPM:,})")
            print(f"  {mid:45s} {tpm or '?':>12s} {rpm or '?':>13s}   {fit}")
        except Exception as e:  # report and keep going
            print(f"  {mid:45s} {type(e).__name__}: {str(e)[:70]}")


def main() -> None:
    s = Settings()
    client = groq.Groq(api_key=s.require_groq_key())
    models = sorted(client.models.list().data, key=lambda m: m.id)
    ids = {m.id for m in models}
    print(f"{len(models)} models available to this key. Chat-capable candidates:\n")
    for m in models:
        if any(k in m.id.lower() for k in SKIP):
            continue
        ctx = getattr(m, "context_window", None)
        print(f"  {m.id:45s} {('ctx ' + format(ctx, ',')) if ctx else '':14s} {getattr(m, 'owned_by', '')}")
    if "--limits" in sys.argv:
        chat_ids = [m.id for m in models if not any(k in m.id.lower() for k in SKIP)]
        show_limits(client, chat_ids)
    print("\nConfigured (provider=%s):" % s.llm_provider)
    for role, name in (("CHAT_MODEL", s.chat_model), ("EXTRACT_MODEL", s.extract_model)):
        print(f"  {role:14s} {name:40s} {'OK' if name in ids else 'NOT AVAILABLE to this key -> change it in .env'}")


if __name__ == "__main__":
    main()
