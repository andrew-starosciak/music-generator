"""Session save/load for parameter snapshots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SESSION_DIR = Path("output/dashboard_sessions")


class SessionManager:
    def __init__(self) -> None:
        SESSION_DIR.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, state: dict[str, Any]) -> None:
        path = SESSION_DIR / f"{name}.json"
        path.write_text(json.dumps(state, indent=2))

    def load(self, name: str) -> dict[str, Any]:
        path = SESSION_DIR / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Session not found: {name}")
        return json.loads(path.read_text())

    def list_sessions(self) -> list[str]:
        return sorted(p.stem for p in SESSION_DIR.glob("*.json"))

    def delete(self, name: str) -> None:
        path = SESSION_DIR / f"{name}.json"
        path.unlink(missing_ok=True)
