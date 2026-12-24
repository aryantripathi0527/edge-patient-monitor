"""
SQLite database layer for vitals, alerts, and medication events.
"""
import time
import json
import sqlite3
import logging
from pathlib import Path
from contextlib import contextmanager

from config.settings import DB_PATH

logger = logging.getLogger(__name__)


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables if they don't exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS vitals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                timestamp REAL NOT NULL,
                heart_rate REAL,
                spo2 REAL,
                systolic_bp REAL,
                diastolic_bp REAL,
                respiration_rate REAL,
                body_temperature REAL,
                room_temperature REAL,
                ecg_json TEXT,
                created_at REAL DEFAULT (strftime('%s','now'))
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                priority TEXT NOT NULL,
                vital TEXT NOT NULL,
                message TEXT NOT NULL,
                value REAL,
                threshold REAL,
                medication_context TEXT,
                timestamp REAL NOT NULL,
                acknowledged INTEGER DEFAULT 0,
                created_at REAL DEFAULT (strftime('%s','now'))
            );

            CREATE TABLE IF NOT EXISTS medications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                drug_name TEXT NOT NULL,
                dosage TEXT NOT NULL,
                route TEXT NOT NULL,
                timestamp REAL NOT NULL,
                notes TEXT DEFAULT '',
                created_at REAL DEFAULT (strftime('%s','now'))
            );

            CREATE INDEX IF NOT EXISTS idx_vitals_patient_ts
                ON vitals(patient_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_alerts_patient_ts
                ON alerts(patient_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_meds_patient_ts
                ON medications(patient_id, timestamp);
        """)
    logger.info(f"Database initialized at {db_path}")


@contextmanager
def _connect(db_path: Path = DB_PATH):
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def insert_vitals(patient_id: str, data: dict, db_path: Path = DB_PATH) -> None:
    ecg = data.get("ecg_samples")
    ecg_json = json.dumps(ecg) if ecg else None
    with _connect(db_path) as conn:
        conn.execute(
            """INSERT INTO vitals
               (patient_id, timestamp, heart_rate, spo2, systolic_bp,
                diastolic_bp, respiration_rate, body_temperature,
                room_temperature, ecg_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                patient_id,
                data.get("timestamp", time.time()),
                data.get("heart_rate"),
                data.get("spo2"),
                data.get("systolic_bp"),
                data.get("diastolic_bp"),
                data.get("respiration_rate"),
                data.get("body_temperature"),
                data.get("room_temperature"),
                ecg_json,
            ),
        )


def insert_alert(alert_dict: dict, db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """INSERT INTO alerts
               (patient_id, priority, vital, message, value, threshold,
                medication_context, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                alert_dict["patient_id"],
                alert_dict["priority"],
                alert_dict["vital"],
                alert_dict["message"],
                alert_dict.get("value"),
                alert_dict.get("threshold"),
                alert_dict.get("medication_context"),
                alert_dict["timestamp"],
            ),
        )


def insert_medication(med_dict: dict, db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """INSERT INTO medications
               (patient_id, drug_name, dosage, route, timestamp, notes)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                med_dict["patient_id"],
                med_dict["drug_name"],
                med_dict["dosage"],
                med_dict["route"],
                med_dict["timestamp"],
                med_dict.get("notes", ""),
            ),
        )


def get_vitals_history(
    patient_id: str, limit: int = 500, db_path: Path = DB_PATH
) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            """SELECT * FROM vitals WHERE patient_id = ?
               ORDER BY timestamp DESC LIMIT ?""",
            (patient_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def get_alerts_history(
    patient_id: str, limit: int = 100, db_path: Path = DB_PATH
) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            """SELECT * FROM alerts WHERE patient_id = ?
               ORDER BY timestamp DESC LIMIT ?""",
            (patient_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def get_medications(
    patient_id: str, limit: int = 100, db_path: Path = DB_PATH
) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            """SELECT * FROM medications WHERE patient_id = ?
               ORDER BY timestamp DESC LIMIT ?""",
            (patient_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def acknowledge_alert(alert_id: int, db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE alerts SET acknowledged = 1 WHERE id = ?",
            (alert_id,),
        )
