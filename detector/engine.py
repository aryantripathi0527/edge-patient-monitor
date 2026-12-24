"""
Hybrid Abnormality Detection Engine.

Three layers:
1. Medical limits (hard thresholds from clinical standards)
2. Patient baselines (adaptive, per-patient running stats)
3. Rate-of-change bounds (rapid deterioration detection)

Plus:
- Isolation Forest anomaly model (learned from multivariate vitals)
- Room temperature correlation (chills/rigors, hypothermia, heat stress)
- Medication observation windows
"""
import time
import logging
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import IsolationForest

from config.settings import (
    VITAL_LIMITS, RATE_OF_CHANGE,
    ROOM_TEMP_CHILLS, ROOM_TEMP_HYPOTHERMIA_ADVISORY, ROOM_TEMP_HEAT_STRESS,
    MED_OBSERVATION_WINDOW_MINUTES, MED_BASELINE_WINDOW_MINUTES,
)
from detector.alerts import Alert, AlertPriority, AlertDebouncer

logger = logging.getLogger(__name__)


@dataclass
class PatientBaseline:
    """Running statistics for a patient's vitals (adaptive baseline)."""
    window_size: int = 100  # samples
    _history: dict[str, deque] = field(default_factory=dict)

    def update(self, vital: str, value: float) -> None:
        if vital not in self._history:
            self._history[vital] = deque(maxlen=self.window_size)
        self._history[vital].append(value)

    def get_stats(self, vital: str) -> tuple[float, float] | None:
        """Return (mean, std) for a vital, or None if insufficient data."""
        hist = self._history.get(vital)
        if not hist or len(hist) < 10:
            return None
        arr = np.array(hist)
        return float(np.mean(arr)), float(np.std(arr))

    def is_anomalous(self, vital: str, value: float, z_threshold: float = 2.5) -> bool:
        stats = self.get_stats(vital)
        if stats is None:
            return False
        mean, std = stats
        if std < 1e-6:
            return False
        return abs(value - mean) / std > z_threshold


@dataclass
class MedicationEvent:
    """A medication administration event."""
    patient_id: str
    drug_name: str
    dosage: str
    route: str
    timestamp: float
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "patient_id": self.patient_id,
            "drug_name": self.drug_name,
            "dosage": self.dosage,
            "route": self.route,
            "timestamp": self.timestamp,
            "notes": self.notes,
        }


class DetectionEngine:
    """
    Hybrid abnormality detection with medication awareness.
    """

    def __init__(self, patient_id: str = "P001"):
        self.patient_id = patient_id
        self.baseline = PatientBaseline()
        self.debouncer = AlertDebouncer()

        # Rate-of-change tracking
        self._prev_values: dict[str, tuple[float, float]] = {}  # vital -> (value, time)

        # Room temperature history (for drop detection)
        self._room_temp_history: deque[tuple[float, float]] = deque(maxlen=600)

        # Medication events
        self._medications: list[MedicationEvent] = []

        # Isolation Forest (trained incrementally)
        self._anomaly_model: IsolationForest | None = None
        self._training_buffer: list[list[float]] = []
        self._model_trained = False
        self._train_threshold = 200  # samples before first fit

        # Loss-of-signal tracking
        self._last_data_time: float = time.time()
        self.signal_timeout_seconds: float = 15.0  # 5x the 3s interval

    # --- Medication Management ---

    def add_medication(self, event: MedicationEvent) -> None:
        self._medications.append(event)
        logger.info(f"Medication recorded: {event.drug_name} {event.dosage} for {event.patient_id}")

    def _get_active_medication_context(self) -> str | None:
        """Check if we're within a post-dose observation window."""
        now = time.time()
        window = MED_OBSERVATION_WINDOW_MINUTES * 60
        active = []
        for med in self._medications:
            if 0 < (now - med.timestamp) < window:
                active.append(f"{med.drug_name} {med.dosage} ({med.route})")
        return "; ".join(active) if active else None

    def get_medication_baseline_window(self) -> tuple[float, float] | None:
        """Get the time window for pre-dose baseline comparison."""
        if not self._medications:
            return None
        latest = max(self._medications, key=lambda m: m.timestamp)
        baseline_start = latest.timestamp - MED_BASELINE_WINDOW_MINUTES * 60
        return baseline_start, latest.timestamp

    # --- Core Detection ---

    def analyze(self, vitals: dict) -> list[Alert]:
        """
        Run all detection layers on a vitals sample.
        Returns list of alerts (may be empty).
        """
        alerts: list[Alert] = []
        now = time.time()
        self._last_data_time = now
        med_context = self._get_active_medication_context()

        vital_keys = ["heart_rate", "spo2", "systolic_bp", "diastolic_bp",
                       "temperature", "respiration_rate"]

        # Map 'body_temperature' to 'temperature' for threshold lookup
        sample = dict(vitals)
        if "body_temperature" in sample and "temperature" not in sample:
            sample["temperature"] = sample.pop("body_temperature")

        for vital in vital_keys:
            value = sample.get(vital)
            if value is None:
                continue

            # Layer 1: Medical limits
            limits = VITAL_LIMITS.get(vital, {})
            if "critical_high" in limits and value >= limits["critical_high"]:
                alerts.append(Alert(
                    patient_id=self.patient_id,
                    priority=AlertPriority.CRITICAL,
                    vital=vital,
                    message=f"CRITICAL: {vital} = {value} (≥ {limits['critical_high']})",
                    value=value,
                    threshold=limits["critical_high"],
                    medication_context=med_context,
                ))
            elif "critical_low" in limits and value <= limits["critical_low"]:
                alerts.append(Alert(
                    patient_id=self.patient_id,
                    priority=AlertPriority.CRITICAL,
                    vital=vital,
                    message=f"CRITICAL: {vital} = {value} (≤ {limits['critical_low']})",
                    value=value,
                    threshold=limits["critical_low"],
                    medication_context=med_context,
                ))
            elif "high" in limits and value >= limits["high"]:
                alerts.append(Alert(
                    patient_id=self.patient_id,
                    priority=AlertPriority.WARNING,
                    vital=vital,
                    message=f"WARNING: {vital} = {value} (≥ {limits['high']})",
                    value=value,
                    threshold=limits["high"],
                    medication_context=med_context,
                ))
            elif "low" in limits and value <= limits["low"]:
                alerts.append(Alert(
                    patient_id=self.patient_id,
                    priority=AlertPriority.WARNING,
                    vital=vital,
                    message=f"WARNING: {vital} = {value} (≤ {limits['low']})",
                    value=value,
                    threshold=limits["low"],
                    medication_context=med_context,
                ))

            # Layer 2: Patient baseline deviation
            if self.baseline.is_anomalous(vital, value):
                stats = self.baseline.get_stats(vital)
                if stats:
                    mean, std = stats
                    alerts.append(Alert(
                        patient_id=self.patient_id,
                        priority=AlertPriority.ADVISORY,
                        vital=vital,
                        message=(
                            f"BASELINE DEVIATION: {vital} = {value} "
                            f"(patient mean {mean:.1f} ± {std:.1f})"
                        ),
                        value=value,
                        medication_context=med_context,
                    ))

            # Layer 3: Rate of change
            roc_limit = RATE_OF_CHANGE.get(vital)
            if roc_limit and vital in self._prev_values:
                prev_val, prev_time = self._prev_values[vital]
                dt = now - prev_time
                if dt > 0:
                    rate = abs(value - prev_val) / (dt / 60)  # per minute
                    if rate > roc_limit:
                        alerts.append(Alert(
                            patient_id=self.patient_id,
                            priority=AlertPriority.WARNING,
                            vital=vital,
                            message=(
                                f"RAPID CHANGE: {vital} changed {abs(value - prev_val):.1f} "
                                f"in {dt:.0f}s (rate: {rate:.1f}/min, limit: {roc_limit}/min)"
                            ),
                            value=value,
                            threshold=roc_limit,
                            medication_context=med_context,
                        ))

            self._prev_values[vital] = (value, now)
            self.baseline.update(vital, value)

        # Room temperature correlation
        room_temp = sample.get("room_temperature")
        body_temp = sample.get("temperature")
        if room_temp is not None:
            self._room_temp_history.append((room_temp, now))
            room_alerts = self._check_room_temperature(room_temp, body_temp, now)
            alerts.extend(room_alerts)

        # Isolation Forest anomaly detection
        feature_vec = self._build_feature_vector(sample)
        if feature_vec is not None:
            self._training_buffer.append(feature_vec)
            if not self._model_trained and len(self._training_buffer) >= self._train_threshold:
                self._train_anomaly_model()
            if self._model_trained:
                anomaly_alerts = self._check_anomaly_model(feature_vec, med_context)
                alerts.extend(anomaly_alerts)

        # Debounce
        return [a for a in alerts if self.debouncer.should_fire(a)]

    def check_signal_loss(self) -> Alert | None:
        """Check for loss of signal (no data received)."""
        elapsed = time.time() - self._last_data_time
        if elapsed > self.signal_timeout_seconds:
            return Alert(
                patient_id=self.patient_id,
                priority=AlertPriority.CRITICAL,
                vital="signal",
                message=f"SIGNAL LOSS: No data for {elapsed:.0f}s",
            )
        return None

    # --- Room Temperature Rules ---

    def _check_room_temperature(
        self, room_temp: float, body_temp: float | None, now: float
    ) -> list[Alert]:
        alerts = []
        med_context = self._get_active_medication_context()

        # Rule 1: Fever + room temp drop → possible chills/rigors
        if body_temp is not None and body_temp >= ROOM_TEMP_CHILLS["fever_threshold"]:
            window = ROOM_TEMP_CHILLS["window_minutes"] * 60
            old_temps = [
                t for t, ts in self._room_temp_history
                if (now - ts) >= window * 0.8
            ]
            if old_temps:
                drop = max(old_temps) - room_temp
                if (drop >= ROOM_TEMP_CHILLS["room_drop_threshold"]
                        or room_temp <= ROOM_TEMP_CHILLS["room_cold_absolute"]):
                    alerts.append(Alert(
                        patient_id=self.patient_id,
                        priority=AlertPriority.WARNING,
                        vital="room_temperature",
                        message=(
                            f"Possible chills/rigors: body temp {body_temp}°C, "
                            f"room temp dropped to {room_temp}°C "
                            f"(Δ{drop:.1f}°C in {ROOM_TEMP_CHILLS['window_minutes']}min). "
                            f"Nurse review advised."
                        ),
                        value=room_temp,
                        medication_context=med_context,
                    ))

        # Rule 2: Hypothermia advisory (elderly/post-op)
        if room_temp <= ROOM_TEMP_HYPOTHERMIA_ADVISORY:
            alerts.append(Alert(
                patient_id=self.patient_id,
                priority=AlertPriority.ADVISORY,
                vital="room_temperature",
                message=(
                    f"Room temperature {room_temp}°C is below {ROOM_TEMP_HYPOTHERMIA_ADVISORY}°C. "
                    f"Hypothermia risk for vulnerable patients."
                ),
                value=room_temp,
                medication_context=med_context,
            ))

        # Rule 3: Heat stress
        hr = self._prev_values.get("heart_rate")
        if room_temp >= ROOM_TEMP_HEAT_STRESS and body_temp and body_temp > 37.5:
            alerts.append(Alert(
                patient_id=self.patient_id,
                priority=AlertPriority.WARNING,
                vital="room_temperature",
                message=(
                    f"Heat stress risk: room {room_temp}°C, body {body_temp}°C. "
                    f"Check cooling and hydration."
                ),
                value=room_temp,
                medication_context=med_context,
            ))

        return alerts

    # --- Isolation Forest ---

    def _build_feature_vector(self, sample: dict) -> list[float] | None:
        keys = ["heart_rate", "spo2", "systolic_bp", "diastolic_bp",
                "respiration_rate", "temperature"]
        vec = []
        for k in keys:
            v = sample.get(k)
            if v is None:
                return None
            vec.append(float(v))
        return vec

    def _train_anomaly_model(self) -> None:
        X = np.array(self._training_buffer)
        self._anomaly_model = IsolationForest(
            n_estimators=100, contamination=0.05, random_state=42
        )
        self._anomaly_model.fit(X)
        self._model_trained = True
        logger.info(f"Anomaly model trained on {len(X)} samples")

    def _check_anomaly_model(
        self, feature_vec: list[float], med_context: str | None
    ) -> list[Alert]:
        if self._anomaly_model is None:
            return []
        X = np.array([feature_vec])
        pred = self._anomaly_model.predict(X)[0]
        score = self._anomaly_model.score_samples(X)[0]
        if pred == -1:  # anomaly
            return [Alert(
                patient_id=self.patient_id,
                priority=AlertPriority.ADVISORY,
                vital="multivariate",
                message=(
                    f"Multivariate anomaly detected (score: {score:.3f}). "
                    f"Possible medication-associated changes."
                    if med_context else
                    f"Multivariate anomaly detected (score: {score:.3f}). "
                    f"Review patient condition."
                ),
                value=score,
                medication_context=med_context,
            )]
        return []
