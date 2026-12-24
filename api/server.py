"""
FastAPI server: MQTT ingestion, REST API, WebSocket for live dashboard.
"""
import json
import time
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import paho.mqtt.client as mqtt
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request
from pydantic import BaseModel

from config.settings import (
    MQTT_BROKER, MQTT_PORT, MQTT_TOPIC_VITALS, MQTT_TOPIC_ROOM,
    API_HOST, API_PORT,
)
from api.database import (
    init_db, insert_vitals, insert_alert, insert_medication,
    get_vitals_history, get_alerts_history, get_medications, acknowledge_alert,
)
from detector.engine import DetectionEngine, MedicationEvent
from dsp.filters import ECGFilter

logger = logging.getLogger(__name__)

# --- Global state ---
detection_engines: dict[str, DetectionEngine] = {}
ecg_filter = ECGFilter()
ws_clients: list[WebSocket] = []
latest_vitals: dict[str, dict] = {}  # patient_id -> latest data


# --- Pydantic models ---

class MedicationInput(BaseModel):
    patient_id: str
    drug_name: str
    dosage: str
    route: str
    notes: str = ""


class AlertAck(BaseModel):
    alert_id: int


# --- MQTT Callbacks ---

def _get_engine(patient_id: str) -> DetectionEngine:
    if patient_id not in detection_engines:
        detection_engines[patient_id] = DetectionEngine(patient_id=patient_id)
    return detection_engines[patient_id]


def on_mqtt_message(client, userdata, msg):
    """Handle incoming MQTT vitals/room data."""
    try:
        payload = json.loads(msg.payload.decode())
        topic = msg.topic

        if "vitals" in topic:
            _process_vitals(payload)
        elif "environment" in topic or "room" in topic:
            _process_room(payload)
    except Exception as e:
        logger.error(f"MQTT message error: {e}")


def _process_vitals(data: dict) -> None:
    patient_id = data.get("patient_id", "P001")
    engine = _get_engine(patient_id)

    # DSP: filter ECG if present
    ecg_raw = data.get("ecg_samples")
    ecg_filtered = None
    dsp_metrics = None
    if ecg_raw and len(ecg_raw) > 50:
        raw_arr = np.array(ecg_raw)
        filtered_arr = ecg_filter.full_pipeline(raw_arr)
        ecg_filtered = filtered_arr.tolist()
        dsp_metrics = ecg_filter.compute_quality_metrics(raw_arr, filtered_arr)
        data["ecg_filtered"] = ecg_filtered
        data["dsp_metrics"] = dsp_metrics

    # Store in DB
    insert_vitals(patient_id, data)

    # Run detection
    alerts = engine.analyze(data)
    for alert in alerts:
        insert_alert(alert.to_dict())
        logger.warning(f"ALERT: {alert.message}")

    # Build dashboard payload
    dashboard_data = {
        "type": "vitals",
        "patient_id": patient_id,
        "timestamp": data.get("timestamp", time.time()),
        "heart_rate": data.get("heart_rate"),
        "spo2": data.get("spo2"),
        "systolic_bp": data.get("systolic_bp"),
        "diastolic_bp": data.get("diastolic_bp"),
        "respiration_rate": data.get("respiration_rate"),
        "body_temperature": data.get("body_temperature"),
        "room_temperature": data.get("room_temperature"),
        "ecg_filtered": ecg_filtered[-200:] if ecg_filtered else None,  # last ~0.5s for display
        "dsp_metrics": dsp_metrics,
        "alerts": [a.to_dict() for a in alerts],
    }
    latest_vitals[patient_id] = dashboard_data
    _broadcast(dashboard_data)


def _process_room(data: dict) -> None:
    """Update room temp in relevant patient engines."""
    room_temp = data.get("temperature")
    if room_temp is None:
        return
    # Apply to all patients in this room
    for pid, engine in detection_engines.items():
        engine._room_temp_history.append((room_temp, time.time()))


def _broadcast(data: dict) -> None:
    """Send data to all connected WebSocket clients."""
    message = json.dumps(data, default=str)
    disconnected = []
    for ws in ws_clients:
        try:
            asyncio.get_event_loop().call_soon_threadsafe(
                asyncio.create_task, ws.send_text(message)
            )
        except Exception:
            disconnected.append(ws)
    for ws in disconnected:
        ws_clients.remove(ws)


# --- App Lifecycle ---

mqtt_client: mqtt.Client | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global mqtt_client
    # Init DB
    init_db()
    # Connect MQTT
    mqtt_client = mqtt.Client(client_id="patient_monitor_api")
    mqtt_client.on_message = on_mqtt_message
    try:
        mqtt_client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        mqtt_client.subscribe("patient/+/vitals", qos=1)
        mqtt_client.subscribe("room/+/environment", qos=1)
        mqtt_client.loop_start()
        logger.info("MQTT connected and subscribed")
    except Exception as e:
        logger.warning(f"MQTT not available: {e}. Running in API-only mode.")

    yield

    if mqtt_client:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()


# --- FastAPI App ---

app = FastAPI(
    title="Patient Monitoring System",
    description="AI-Based Real-Time Patient Monitoring and Early Warning System",
    version="1.0.0",
    lifespan=lifespan,
)

# Static files and templates
from pathlib import Path
BASE = Path(__file__).resolve().parent.parent
app.mount("/static", StaticFiles(directory=BASE / "dashboard" / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "dashboard" / "templates")


# --- Routes ---

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    ws_clients.append(websocket)
    # Send latest vitals immediately
    for pid, data in latest_vitals.items():
        await websocket.send_text(json.dumps(data, default=str))
    try:
        while True:
            msg = await websocket.receive_text()
            # Client can send commands (future: acknowledge alerts, etc.)
    except WebSocketDisconnect:
        ws_clients.remove(websocket)


@app.post("/api/medication")
async def add_medication(med: MedicationInput):
    """Record a medication administration event."""
    event = MedicationEvent(
        patient_id=med.patient_id,
        drug_name=med.drug_name,
        dosage=med.dosage,
        route=med.route,
        timestamp=time.time(),
        notes=med.notes,
    )
    engine = _get_engine(med.patient_id)
    engine.add_medication(event)
    insert_medication(event.to_dict())
    return {"status": "recorded", "medication": event.to_dict()}


@app.get("/api/vitals/{patient_id}")
async def get_vitals(patient_id: str, limit: int = 500):
    return get_vitals_history(patient_id, limit)


@app.get("/api/alerts/{patient_id}")
async def get_alerts(patient_id: str, limit: int = 100):
    return get_alerts_history(patient_id, limit)


@app.get("/api/medications/{patient_id}")
async def get_meds(patient_id: str, limit: int = 100):
    return get_medications(patient_id, limit)


@app.post("/api/alerts/acknowledge")
async def ack_alert(ack: AlertAck):
    acknowledge_alert(ack.alert_id)
    return {"status": "acknowledged"}


@app.get("/api/latest/{patient_id}")
async def get_latest(patient_id: str):
    if patient_id in latest_vitals:
        return latest_vitals[patient_id]
    raise HTTPException(404, "No data yet for this patient")


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=API_HOST, port=API_PORT)
