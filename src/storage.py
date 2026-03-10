from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HISTORY_PATH = Path("data/history.json")
MAX_HISTORY = 10


def load_history() -> list[dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    try:
        return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def save_history(records: list[dict[str, Any]]) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(
        json.dumps(records[:MAX_HISTORY], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def add_history_record(record: dict[str, Any]) -> None:
    history = load_history()
    history.insert(0, record)
    save_history(history)
