"""
MQTT publisher that streams virtual sensor data as if it were live hardware.
Publishes vitals and room environment to MQTT topics.
"""
import json
import time
import asyncio
import logging
from pathlib import Path

import paho.mqtt.client as mqtt

from config.settings import (
    MQTT_BROKER, MQTT_PORT, MQTT_TOPIC_VITALS, MQTT_TOPIC_ROOM,
    REPLAY_SPEED, VITALS_PUBLISH_INTERVAL,
)
from virtual_sensor.dataset_loader import (
    MITBIHLoader, GenericCSVLoader, DemoDataGenerator, MIMICWaveformLoader, VitalSample,
)
from virtual_sensor.synthetic import SyntheticGenerator

logger = logging.getLogger(__name__)


class VirtualSensorPublisher:
    """
    Publishes dataset-replayed vitals over MQTT as if from real sensors.
    Fills in synthetic body/room temperature where the dataset lacks them.
    """

    def __init__(
        self,
        patient_id: str = "P001",
        room_id: str = "R101",
        data_source: str = "demo",
        data_path: Path | None = None,
        ecg_path: Path | None = None,
    ):
        self.patient_id = patient_id
        self.room_id = room_id
        self.data_source = data_source
        self.data_path = data_path
        self.ecg_path = ecg_path
        self.synth = SyntheticGenerator()

        # MQTT client
        self.client = mqtt.Client(client_id=f"virtual_sensor_{patient_id}")
        self.client.on_connect = self._on_connect
        self._connected = False

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            logger.info("Virtual sensor connected to MQTT broker")
            self._connected = True
        else:
            logger.error(f"MQTT connection failed with code {rc}")

    def _get_vitals_stream(self):
        """Get the appropriate data stream based on source."""
        if self.data_source == "demo":
            return DemoDataGenerator().stream_vitals(duration_seconds=7200)
        elif self.data_source == "mitbih" and self.data_path:
            loader = MITBIHLoader(self.data_path)
            records = loader.list_records()
            if records:
                return loader.stream_vitals(records[0])
        elif self.data_source == "mimic" and self.data_path:
            loader = MIMICWaveformLoader(self.data_path, self.ecg_path)
            return loader.stream_vitals()
        elif self.data_source == "csv" and self.data_path:
            loader = GenericCSVLoader(self.data_path)
            return loader.stream_vitals()

        # Fallback to demo
        logger.warning(f"Source '{self.data_source}' unavailable, falling back to demo")
        return DemoDataGenerator().stream_vitals()

    def _enrich_sample(self, sample: VitalSample) -> VitalSample:
        """Add synthetic body/room temp if missing."""
        if sample.body_temperature is None:
            sample.body_temperature = self.synth.next_body_temperature()
        if sample.room_temperature is None:
            sample.room_temperature = self.synth.next_room_temperature()
        return sample

    def _publish_vitals(self, sample: VitalSample) -> None:
        """Publish a vital sample to MQTT."""
        topic = MQTT_TOPIC_VITALS.format(patient_id=self.patient_id)
        payload = {
            "patient_id": self.patient_id,
            **sample.to_dict(),
        }
        self.client.publish(topic, json.dumps(payload), qos=1)

    def _publish_room(self, sample: VitalSample) -> None:
        """Publish room environment data."""
        if sample.room_temperature is not None:
            topic = MQTT_TOPIC_ROOM.format(room_id=self.room_id)
            payload = {
                "room_id": self.room_id,
                "temperature": sample.room_temperature,
                "timestamp": sample.timestamp,
            }
            self.client.publish(topic, json.dumps(payload), qos=1)

    def run(self) -> None:
        """Main loop: connect to MQTT and stream data."""
        self.client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        self.client.loop_start()

        # Wait for connection
        for _ in range(50):
            if self._connected:
                break
            time.sleep(0.1)

        if not self._connected:
            logger.error("Could not connect to MQTT broker")
            return

        logger.info(
            f"Starting virtual sensor for patient {self.patient_id}, "
            f"source={self.data_source}"
        )

        try:
            for sample in self._get_vitals_stream():
                sample = self._enrich_sample(sample)
                self._publish_vitals(sample)
                self._publish_room(sample)
                time.sleep(VITALS_PUBLISH_INTERVAL / REPLAY_SPEED)
        except KeyboardInterrupt:
            logger.info("Virtual sensor stopped")
        finally:
            self.client.loop_stop()
            self.client.disconnect()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    publisher = VirtualSensorPublisher()
    publisher.run()
