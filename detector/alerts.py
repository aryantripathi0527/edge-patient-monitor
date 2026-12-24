"""
Alert data structures and debouncing logic.
"""
import time
from dataclasses import dataclass, field
from enum import Enum
from config.settings import ALERT_DEBOUNCE_SECONDS, ALERT_PRIORITIES


class AlertPriority(str, Enum):
    ADVISORY = "advisory"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class Alert:
    patient_id: str
    priority: AlertPriority
    vital: str
    message: str
    value: float | None = None
    threshold: float | None = None
    timestamp: float = field(default_factory=time.time)
    medication_context: str | None = None  # if within observation window

    def to_dict(self) -> dict:
        return {
            "patient_id": self.patient_id,
            "priority": self.priority.value,
            "vital": self.vital,
            "message": self.message,
            "value": self.value,
            "threshold": self.threshold,
            "timestamp": self.timestamp,
            "medication_context": self.medication_context,
        }


class AlertDebouncer:
    """Prevents alarm fatigue by suppressing repeated alerts of the same type."""

    def __init__(self, debounce_seconds: float = ALERT_DEBOUNCE_SECONDS):
        self.debounce_seconds = debounce_seconds
        self._last_fired: dict[str, float] = {}  # key -> timestamp

    def should_fire(self, alert: Alert) -> bool:
        key = f"{alert.patient_id}:{alert.vital}:{alert.priority.value}"
        now = time.time()
        last = self._last_fired.get(key, 0)

        # Always fire critical alerts; debounce advisory/warning
        if alert.priority == AlertPriority.CRITICAL or (now - last) >= self.debounce_seconds:
            self._last_fired[key] = now
            return True
        return False

    def clear(self, patient_id: str | None = None) -> None:
        if patient_id:
            self._last_fired = {
                k: v for k, v in self._last_fired.items()
                if not k.startswith(f"{patient_id}:")
            }
        else:
            self._last_fired.clear()
