"""
Central configuration for the Patient Monitoring System.
"""
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DB_PATH = DATA_DIR / "patient_monitor.db"

# --- MQTT ---
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC_VITALS = "patient/{patient_id}/vitals"
MQTT_TOPIC_ALERTS = "patient/{patient_id}/alerts"
MQTT_TOPIC_ROOM = "room/{room_id}/environment"

# --- Virtual Sensor ---
# Replay speed: 1.0 = real-time, 2.0 = 2x faster
REPLAY_SPEED = 1.0
ECG_SAMPLE_RATE = 360  # Hz (MIT-BIH standard)
VITALS_PUBLISH_INTERVAL = 3.0  # seconds for numeric vitals

# --- DSP ---
ECG_BANDPASS_LOW = 0.5  # Hz
ECG_BANDPASS_HIGH = 40.0  # Hz
POWERLINE_NOTCH_FREQ = 50.0  # Hz (India)
WAVELET_FAMILY = "db4"
WAVELET_LEVEL = 4

# --- Detection Thresholds ---
VITAL_LIMITS = {
    "heart_rate": {"low": 50, "high": 120, "critical_low": 40, "critical_high": 150},
    "spo2": {"low": 92, "critical_low": 88},
    "systolic_bp": {"low": 90, "high": 160, "critical_low": 70, "critical_high": 180},
    "diastolic_bp": {"low": 60, "high": 100, "critical_high": 110},
    "temperature": {"low": 36.0, "high": 38.0, "critical_low": 35.0, "critical_high": 39.5},
    "respiration_rate": {"low": 10, "high": 24, "critical_low": 8, "critical_high": 30},
}

# Rate-of-change bounds (per minute)
RATE_OF_CHANGE = {
    "heart_rate": 15,  # bpm/min
    "spo2": 3,  # %/min
    "systolic_bp": 20,  # mmHg/min
    "temperature": 0.5,  # °C/min
}

# --- Room Temperature Rules ---
ROOM_TEMP_CHILLS = {
    "fever_threshold": 38.0,  # °C body temp
    "room_drop_threshold": 2.0,  # °C drop in 30 min
    "room_cold_absolute": 20.0,  # °C
    "window_minutes": 30,
}
ROOM_TEMP_HYPOTHERMIA_ADVISORY = 18.0  # °C for elderly/post-op
ROOM_TEMP_HEAT_STRESS = 30.0  # °C

# --- Alert Debouncing ---
ALERT_DEBOUNCE_SECONDS = 60  # min gap between same-type alerts
ALERT_PRIORITIES = {"advisory": 1, "warning": 2, "critical": 3}

# --- Medication Observation ---
MED_OBSERVATION_WINDOW_MINUTES = 30  # post-dose monitoring
MED_BASELINE_WINDOW_MINUTES = 10  # pre-dose baseline

# --- API ---
API_HOST = "0.0.0.0"
API_PORT = 8000
