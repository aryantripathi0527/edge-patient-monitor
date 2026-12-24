#!/usr/bin/env python3
"""
Main entry point: starts the virtual sensor, FastAPI server, and optionally
the MQTT broker check — all in one process for simplicity.

Usage:
  python run.py                              # demo mode (synthetic data)
  python run.py --source mimic               # MIMIC data from data/ folder
  python run.py --source csv --data my.csv   # any CSV file
  python run.py --source mitbih --data dir/  # MIT-BIH directory
"""
import sys
import time
import logging
import argparse
import threading
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("patient-monitor")


def check_mqtt_broker() -> bool:
    """Check if Mosquitto (or any MQTT broker) is running on localhost:1883."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(2)
        sock.connect(("localhost", 1883))
        sock.close()
        return True
    except (ConnectionRefusedError, OSError):
        return False


def start_virtual_sensor(args, delay: float = 3.0):
    """Start the virtual sensor publisher in a background thread."""
    time.sleep(delay)  # wait for MQTT + API to be ready
    from virtual_sensor.publisher import VirtualSensorPublisher

    data_path = None
    ecg_path = None

    if args.source == "mimic":
        data_dir = Path(args.data) if args.data else Path("data")
        # Auto-find MIMIC CSVs in data directory
        vitals_files = sorted(data_dir.glob("*_vitals.csv"))
        ecg_files = sorted(data_dir.glob("*_ecg.csv"))
        if vitals_files:
            data_path = vitals_files[0]
            ecg_path = ecg_files[0] if ecg_files else None
            logger.info(f"MIMIC data: vitals={data_path.name}, ecg={ecg_path.name if ecg_path else 'none'}")
        else:
            logger.warning("No MIMIC vitals CSV found in data/, falling back to demo")
            args.source = "demo"
    elif args.data:
        data_path = Path(args.data)

    publisher = VirtualSensorPublisher(
        patient_id=args.patient_id,
        room_id="R101",
        data_source=args.source,
        data_path=data_path,
        ecg_path=ecg_path,
    )
    logger.info(f"Starting virtual sensor ({args.source} mode)...")
    publisher.run()


def start_api():
    """Start the FastAPI server."""
    import uvicorn
    from api.server import app
    logger.info("Starting API server on http://0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")


def main():
    parser = argparse.ArgumentParser(description="Patient Monitoring System")
    parser.add_argument(
        "--source", choices=["demo", "mimic", "csv", "mitbih"],
        default="demo",
        help="Data source: demo (synthetic), mimic (MIMIC-III CSVs), csv (generic CSV), mitbih (MIT-BIH)"
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to data file or directory (auto-detected for mimic mode)"
    )
    parser.add_argument(
        "--patient-id", type=str, default="P001",
        help="Patient ID for the session"
    )
    args = parser.parse_args()

    # Check MQTT broker
    if not check_mqtt_broker():
        logger.error(
            "MQTT broker not found on localhost:1883.\n"
            "Install and start Mosquitto:\n"
            "  sudo apt install mosquitto mosquitto-clients\n"
            "  sudo systemctl start mosquitto\n"
            "\nOr run with Docker:\n"
            "  docker run -d -p 1883:1883 eclipse-mosquitto:2\n"
        )
        sys.exit(1)

    # Start virtual sensor in background thread
    sensor_thread = threading.Thread(
        target=start_virtual_sensor, args=(args,), daemon=True
    )
    sensor_thread.start()

    # Start API (blocking)
    start_api()


if __name__ == "__main__":
    main()
