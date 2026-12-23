"""Must run before `mem0` is imported anywhere: it pins mem0's global state into this project.

- MEM0_DIR: mem0 keeps a second "migrations" Qdrant store plus config under ~/.mem0 by default. Local Qdrant
  allows one client per folder, so that global path breaks a second process (e.g. demo script + app).
  Keeping it under our data dir makes everything self-contained and deletable.
- MEM0_TELEMETRY: opt out of mem0's anonymous usage telemetry; this is a local-only learning project.
"""
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]  # semantic-memory/
os.environ.setdefault("MEM0_TELEMETRY", "False")
os.environ.setdefault("MEM0_DIR", str(_ROOT / os.getenv("DATA_DIR", ".data") / "mem0"))
