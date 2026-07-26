from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class EventMessage:
    behavior: str
    confidence: float
    duration_sec: float
    event: str = "slacking_detected"
    timestamp: int = 0
    type: str = "event"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not data["timestamp"]:
            data["timestamp"] = int(time.time())
        return data


def heartbeat_message(status: dict[str, Any] | None = None) -> dict[str, Any]:
    message = {"type": "heartbeat", "timestamp": int(time.time())}
    if status:
        message.update(status)
    return message


def state_message(state: str, since_sec: float) -> dict[str, Any]:
    return {
        "type": "state",
        "state": state,
        "since_sec": round(max(0.0, since_sec), 1),
        "timestamp": int(time.time()),
    }
