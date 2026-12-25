"""A log of questions the documentation could not resolve."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from . import config


def record(question: str, summary: str, reason: str) -> None:
    entry = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reason": reason,
        "summary": summary,
        "question": question,
    }
    with config.ESCALATIONS_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_all() -> list[dict]:
    if not config.ESCALATIONS_FILE.exists():
        return []
    lines = config.ESCALATIONS_FILE.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]
