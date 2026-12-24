"""
Dataset loaders for public clinical datasets.
Loads and normalizes data from MIT-BIH, MIMIC, and VitalDB into
a uniform format for replay.
"""
import csv
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class VitalSample:
    """A single time-step of patient vitals."""
    timestamp: float  # seconds from start
    heart_rate: float | None = None
    spo2: float | None = None
    systolic_bp: float | None = None
    diastolic_bp: float | None = None
    respiration_rate: float | None = None
    ecg_samples: list[float] = field(default_factory=list)  # raw ECG at native Hz
    # These will be filled by synthetic generator when dataset lacks them
    body_temperature: float | None = None
    room_temperature: float | None = None

    def to_dict(self) -> dict:
        d = {
            "timestamp": self.timestamp,
            "heart_rate": self.heart_rate,
            "spo2": self.spo2,
            "systolic_bp": self.systolic_bp,
            "diastolic_bp": self.diastolic_bp,
            "respiration_rate": self.respiration_rate,
            "body_temperature": self.body_temperature,
            "room_temperature": self.room_temperature,
        }
        if self.ecg_samples:
            d["ecg_samples"] = self.ecg_samples
        return {k: v for k, v in d.items() if v is not None}


class MITBIHLoader:
    """
    Loads MIT-BIH Arrhythmia Database records.
    Expects .csv files with columns: elapsed_time, MLII (or similar lead).
    Download from PhysioNet: https://physionet.org/content/mitdb/1.0.0/
    """

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.sample_rate = 360  # Hz

    def list_records(self) -> list[str]:
        return sorted(
            p.stem for p in self.data_dir.glob("*.csv")
        )

    def load_ecg(self, record_id: str) -> np.ndarray:
        """Load ECG signal from a record."""
        path = self.data_dir / f"{record_id}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Record {record_id} not found at {path}")

        samples = []
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Try common column names
                for col in ["MLII", "V1", "V5", "ECG", "signal"]:
                    if col in row:
                        try:
                            samples.append(float(row[col]))
                        except (ValueError, TypeError):
                            pass
                        break
        return np.array(samples)

    def stream_vitals(self, record_id: str, chunk_seconds: float = 3.0) -> Iterator[VitalSample]:
        """Stream ECG in chunks, deriving HR from R-R intervals."""
        ecg = self.load_ecg(record_id)
        chunk_size = int(chunk_seconds * self.sample_rate)
        t = 0.0

        for i in range(0, len(ecg) - chunk_size, chunk_size):
            chunk = ecg[i: i + chunk_size]
            hr = self._estimate_hr(chunk)
            yield VitalSample(
                timestamp=t,
                heart_rate=hr,
                ecg_samples=chunk.tolist(),
            )
            t += chunk_seconds

    def _estimate_hr(self, ecg_chunk: np.ndarray) -> float | None:
        """Simple R-peak based HR estimation."""
        if len(ecg_chunk) < 100:
            return None
        # Threshold-based R-peak detection
        threshold = np.mean(ecg_chunk) + 0.6 * np.std(ecg_chunk)
        peaks = []
        for i in range(1, len(ecg_chunk) - 1):
            if (ecg_chunk[i] > threshold
                    and ecg_chunk[i] > ecg_chunk[i - 1]
                    and ecg_chunk[i] > ecg_chunk[i + 1]):
                if not peaks or (i - peaks[-1]) > self.sample_rate * 0.3:
                    peaks.append(i)

        if len(peaks) < 2:
            return None

        rr_intervals = np.diff(peaks) / self.sample_rate
        mean_rr = np.mean(rr_intervals)
        if mean_rr > 0:
            return round(60.0 / mean_rr, 1)
        return None


class GenericCSVLoader:
    """
    Loads vitals from any CSV with auto-detected column mapping.
    Supports MIMIC, VitalDB exports, or custom CSVs.
    """

    COLUMN_ALIASES = {
        "heart_rate": ["HR", "heart_rate", "HeartRate", "pulse", "Pulse", "hr"],
        "spo2": ["SpO2", "spo2", "SPO2", "O2Sat", "SaO2"],
        "systolic_bp": ["SBP", "systolic_bp", "SystolicBP", "ABPs", "NBPs", "sys_bp"],
        "diastolic_bp": ["DBP", "diastolic_bp", "DiastolicBP", "ABPd", "NBPd", "dia_bp"],
        "respiration_rate": ["RR", "respiration_rate", "Resp", "RESP", "resp_rate", "RespRate"],
        "temperature": ["Temp", "temperature", "Temperature", "TEMP", "body_temp"],
    }

    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self._column_map: dict[str, str] = {}

    def _detect_columns(self, headers: list[str]) -> None:
        """Auto-map CSV headers to standard vital names."""
        for vital, aliases in self.COLUMN_ALIASES.items():
            for alias in aliases:
                if alias in headers:
                    self._column_map[vital] = alias
                    break

    def stream_vitals(self, interval: float = 3.0) -> Iterator[VitalSample]:
        """Stream vitals from CSV."""
        with open(self.csv_path) as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                self._detect_columns(list(reader.fieldnames))

            t = 0.0
            for row in reader:
                sample = VitalSample(timestamp=t)
                for vital, col in self._column_map.items():
                    try:
                        val = float(row[col])
                        if vital == "temperature":
                            sample.body_temperature = val
                        else:
                            setattr(sample, vital, val)
                    except (ValueError, TypeError, KeyError):
                        pass
                yield sample
                t += interval


class MIMICWaveformLoader:
    """
    Loads MIMIC-III matched waveform data from pre-converted CSVs.
    Expects two files:
      - vitals CSV with columns: HR, SpO2, SBP, DBP, RR
      - ECG CSV with column: ECG_II (at 125 Hz)
    """

    ECG_SAMPLE_RATE = 125  # Hz

    def __init__(self, vitals_path: Path, ecg_path: Path | None = None):
        self.vitals_path = vitals_path
        self.ecg_path = ecg_path

    def stream_vitals(self, interval: float = 3.0) -> Iterator[VitalSample]:
        """Stream vitals with interleaved ECG chunks."""
        import pandas as pd

        # Load vitals
        vdf = pd.read_csv(self.vitals_path)
        # Load ECG if available
        ecg_data = None
        if self.ecg_path and self.ecg_path.exists():
            ecg_df = pd.read_csv(self.ecg_path)
            ecg_data = ecg_df["ECG_II"].values

        ecg_chunk_size = int(self.ECG_SAMPLE_RATE * interval)  # samples per interval
        ecg_offset = 0
        t = 0.0

        for _, row in vdf.iterrows():
            ecg_chunk = []
            if ecg_data is not None and ecg_offset + ecg_chunk_size <= len(ecg_data):
                ecg_chunk = ecg_data[ecg_offset:ecg_offset + ecg_chunk_size].tolist()
                ecg_offset += ecg_chunk_size

            sample = VitalSample(
                timestamp=t,
                heart_rate=row.get("HR") if pd.notna(row.get("HR")) else None,
                spo2=row.get("SpO2") if pd.notna(row.get("SpO2")) else None,
                systolic_bp=row.get("SBP") if pd.notna(row.get("SBP")) else None,
                diastolic_bp=row.get("DBP") if pd.notna(row.get("DBP")) else None,
                respiration_rate=row.get("RR") if pd.notna(row.get("RR")) else None,
                ecg_samples=ecg_chunk,
            )
            yield sample
            t += interval


class DemoDataGenerator:
    """
    Generates fully synthetic demo data when no real datasets are available.
    Produces realistic-looking vital sign streams with occasional abnormalities.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self._t = 0.0

    def stream_vitals(self, duration_seconds: float = 3600.0, interval: float = 3.0) -> Iterator[VitalSample]:
        """Generate a stream of synthetic but realistic vitals."""
        n_samples = int(duration_seconds / interval)

        # Base values with slow drift
        hr_base = 72 + self.rng.normal(0, 2)
        spo2_base = 97 + self.rng.normal(0, 0.5)
        sbp_base = 120 + self.rng.normal(0, 5)
        dbp_base = 80 + self.rng.normal(0, 3)
        rr_base = 16 + self.rng.normal(0, 1)

        for i in range(n_samples):
            # Add physiological variability
            hr = hr_base + self.rng.normal(0, 3) + 2 * np.sin(2 * np.pi * i / 200)
            spo2 = min(100, spo2_base + self.rng.normal(0, 0.3))
            sbp = sbp_base + self.rng.normal(0, 3)
            dbp = dbp_base + self.rng.normal(0, 2)
            rr = rr_base + self.rng.normal(0, 1)

            # Occasional abnormalities (5% chance)
            if self.rng.random() < 0.05:
                event = self.rng.choice(["tachy", "brady", "desat", "hyper"])
                if event == "tachy":
                    hr += 40
                elif event == "brady":
                    hr -= 25
                elif event == "desat":
                    spo2 -= 6
                elif event == "hyper":
                    sbp += 30

            # Simple synthetic ECG (one chunk of ~1080 samples at 360 Hz for 3s)
            ecg = self._synthetic_ecg_chunk(hr, 360, interval)

            yield VitalSample(
                timestamp=self._t,
                heart_rate=round(max(30, hr), 1),
                spo2=round(np.clip(spo2, 70, 100), 1),
                systolic_bp=round(max(60, sbp), 0),
                diastolic_bp=round(max(40, dbp), 0),
                respiration_rate=round(max(5, rr), 1),
                ecg_samples=ecg.tolist(),
            )
            self._t += interval

    def _synthetic_ecg_chunk(self, hr: float, fs: float, duration: float) -> np.ndarray:
        """Generate a synthetic ECG-like waveform."""
        n = int(fs * duration)
        t = np.arange(n) / fs
        beat_period = 60.0 / max(hr, 30)

        ecg = np.zeros(n)
        for beat_time in np.arange(0, duration, beat_period):
            # P wave
            p_center = beat_time
            ecg += 0.15 * np.exp(-((t - p_center) ** 2) / (2 * 0.01 ** 2))
            # QRS complex
            qrs_center = beat_time + 0.16
            ecg += 1.0 * np.exp(-((t - qrs_center) ** 2) / (2 * 0.004 ** 2))
            ecg -= 0.3 * np.exp(-((t - (qrs_center + 0.03)) ** 2) / (2 * 0.006 ** 2))
            # T wave
            t_center = beat_time + 0.35
            ecg += 0.3 * np.exp(-((t - t_center) ** 2) / (2 * 0.02 ** 2))

        return ecg
