# AI-Based Real-Time Patient Monitoring & Early Warning System

**Sensorless, dataset-driven prototype on Raspberry Pi 5**

A research prototype that replays public clinical datasets (MIT-BIH, MIMIC, VitalDB) as live patient vital streams, applies DSP noise reduction, runs hybrid abnormality detection (medical limits + patient baselines + rate-of-change + Isolation Forest), and displays everything on a real-time web dashboard — all running on a Raspberry Pi 5 over a local hospital network with no internet dependency.

> ⚠ **Decision support only** — not a replacement for clinical judgment. Not a certified medical device.

---

## Features

- **Virtual Sensor Module**: Replays public datasets via MQTT as if from real hardware sensors; includes a fully synthetic demo mode that works without any dataset files
- **DSP Noise Reduction**: Bandpass filter, 50 Hz notch filter, wavelet denoising on ECG signals; synthetic noise injection to demonstrate filtering effectiveness
- **Hybrid Detection Engine**:
  - Layer 1: Medical limit thresholds (advisory / warning / critical)
  - Layer 2: Adaptive patient baselines (z-score deviation)
  - Layer 3: Rate-of-change bounds (rapid deterioration)
  - Layer 4: Isolation Forest multivariate anomaly model (trains online)
  - Add-on: Room temperature correlation (chills/rigors, hypothermia, heat stress)
- **Mandatory Medication Events**: Drug name, dosage, route, patient ID, timestamp; marked on graphs with 30-min observation windows
- **Alert System**: Priority-based (advisory/warning/critical), debounced to reduce alarm fatigue, fail-safe loss-of-signal alerts, dispatched over local network
- **Live Dashboard**: WebSocket-driven, updates every 3 seconds, ECG waveform at native sample rate, medication markers, alert panel, historical views
- **Historical Records**: SQLite storage of all vitals, alerts, and medication events

## Architecture

```
Datasets/Demo → Virtual Sensor → MQTT (Mosquitto) → FastAPI Backend → SQLite
                                       ↓                    ↓
                                      DSP              Detection Engine
                                       ↓                    ↓
                                 Clean Signal → Dashboard (WebSocket)
                                                → Alerts (local network)
```

## Quick Start

### Prerequisites

```bash
# On Raspberry Pi 5 (or any Linux machine)
sudo apt update
sudo apt install -y python3-pip mosquitto mosquitto-clients

# Start MQTT broker
sudo systemctl enable mosquitto
sudo systemctl start mosquitto
```

### Install & Run

```bash
# Clone or copy the project
cd patient-monitor

# Install Python dependencies
pip3 install -r requirements.txt --break-system-packages

# Run everything (virtual sensor + API + dashboard)
python3 run.py
```

Open **http://<pi-ip>:8000** in a browser on the local network.

### Using Real Datasets

Download datasets and place them in `data/`:

| Dataset | URL | Use |
|---------|-----|-----|
| MIT-BIH Arrhythmia | [PhysioNet](https://physionet.org/content/mitdb/1.0.0/) | ECG waveforms |
| MIMIC-III/IV Waveform | [PhysioNet](https://physionet.org/content/mimic3wdb/) | Multi-parameter vitals |
| VitalDB | [vitaldb.net](https://vitaldb.net/) | Vitals + drug infusion data |
| BIDMC PPG & Respiration | [PhysioNet](https://physionet.org/content/bidmc/1.0.0/) | SpO₂, respiration |

Then run with a specific source:

```python
# In virtual_sensor/publisher.py or via CLI args
publisher = VirtualSensorPublisher(
    patient_id="P001",
    data_source="csv",           # or "mitbih"
    data_path=Path("data/mimic_record.csv"),
)
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Live dashboard |
| WS | `/ws` | WebSocket for real-time updates |
| POST | `/api/medication` | Record medication event |
| GET | `/api/vitals/{patient_id}` | Historical vitals |
| GET | `/api/alerts/{patient_id}` | Alert history |
| GET | `/api/medications/{patient_id}` | Medication log |
| POST | `/api/alerts/acknowledge` | Acknowledge an alert |
| GET | `/api/latest/{patient_id}` | Latest vital reading |

## Project Structure

```
patient-monitor/
├── run.py                     # Main entry point
├── requirements.txt
├── config/
│   └── settings.py            # All thresholds, MQTT config, DSP params
├── virtual_sensor/
│   ├── dataset_loader.py      # MIT-BIH, CSV, demo data loaders
│   ├── synthetic.py           # Synthetic temp, noise generators
│   └── publisher.py           # MQTT publisher
├── dsp/
│   └── filters.py             # Bandpass, notch, wavelet pipeline
├── detector/
│   ├── alerts.py              # Alert structures, debouncing
│   └── engine.py              # Hybrid detection + medication awareness
├── api/
│   ├── database.py            # SQLite layer
│   └── server.py              # FastAPI + MQTT subscriber + WebSocket
├── dashboard/
│   ├── templates/
│   │   └── dashboard.html     # Live monitoring dashboard
│   └── static/
├── data/                      # Dataset files (not in repo)
└── models/                    # Trained model artifacts
```

## Room Temperature Add-on

Uses the existing building temperature sensor to detect:
- **Chills/Rigors**: Body temp ≥ 38°C + room temp drop > 2°C in 30 min (or below 20°C)
- **Hypothermia risk**: Room below 18°C for vulnerable patients
- **Heat stress**: Room above 30°C with rising body temp

Alerts use cautious wording: *"Possible chills/rigors — nurse review advised."*

## Stack

- **MQTT**: Eclipse Mosquitto (local broker)
- **Backend**: FastAPI + Uvicorn
- **Database**: SQLite (file-based, no server needed)
- **Frontend**: Vanilla HTML/JS/CSS with WebSocket
- **ML**: scikit-learn (Isolation Forest), SciPy/PyWavelets (DSP)
- **Hardware**: Raspberry Pi 5 (8 GB recommended)
