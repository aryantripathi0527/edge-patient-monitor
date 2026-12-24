"""
Synthetic data generators for body temperature, room temperature,
and noise injection for DSP demonstration.
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class SyntheticVitalConfig:
    """Configuration for synthetic vital generation."""
    body_temp_mean: float = 37.0
    body_temp_std: float = 0.3
    room_temp_mean: float = 24.0
    room_temp_std: float = 1.5
    # Fever episode parameters
    fever_probability: float = 0.05  # per sample window
    fever_peak: float = 39.2
    fever_duration_samples: int = 60  # ~3 min at 3s intervals
    # Room temp drop (chills scenario)
    room_drop_probability: float = 0.03
    room_drop_magnitude: float = 4.0  # °C drop


class SyntheticGenerator:
    """Generates synthetic body temp, room temp, and signal noise."""

    def __init__(self, config: SyntheticVitalConfig | None = None, seed: int = 42):
        self.config = config or SyntheticVitalConfig()
        self.rng = np.random.default_rng(seed)
        self._fever_counter = 0
        self._room_drop_counter = 0
        self._body_temp = self.config.body_temp_mean
        self._room_temp = self.config.room_temp_mean

    def next_body_temperature(self) -> float:
        """Generate next body temperature sample with occasional fever episodes."""
        if self._fever_counter > 0:
            # During fever: ramp up then down
            mid = self.config.fever_duration_samples / 2
            if self._fever_counter > mid:
                progress = (self.config.fever_duration_samples - self._fever_counter) / mid
            else:
                progress = self._fever_counter / mid
            target = self.config.body_temp_mean + (
                self.config.fever_peak - self.config.body_temp_mean
            ) * progress
            self._body_temp += (target - self._body_temp) * 0.3
            self._fever_counter -= 1
        else:
            # Normal: slow mean reversion + noise
            self._body_temp += (
                (self.config.body_temp_mean - self._body_temp) * 0.05
                + self.rng.normal(0, 0.05)
            )
            if self.rng.random() < self.config.fever_probability:
                self._fever_counter = self.config.fever_duration_samples

        return round(float(np.clip(self._body_temp, 35.0, 42.0)), 1)

    def next_room_temperature(self) -> float:
        """Generate next room temperature with occasional drops (chills scenario)."""
        if self._room_drop_counter > 0:
            drop_progress = self._room_drop_counter / 20
            self._room_temp -= self.config.room_drop_magnitude * drop_progress * 0.1
            self._room_drop_counter -= 1
            if self._room_drop_counter == 0:
                pass  # will mean-revert naturally
        else:
            self._room_temp += (
                (self.config.room_temp_mean - self._room_temp) * 0.02
                + self.rng.normal(0, 0.2)
            )
            if self.rng.random() < self.config.room_drop_probability:
                self._room_drop_counter = 20

        return round(float(np.clip(self._room_temp, 10.0, 40.0)), 1)

    @staticmethod
    def add_ecg_noise(signal: np.ndarray, snr_db: float = 10.0, fs: float = 360.0) -> np.ndarray:
        """
        Add realistic noise to ECG signal for DSP demonstration.
        Includes: baseline wander, powerline interference (50 Hz), EMG noise.
        """
        n = len(signal)
        t = np.arange(n) / fs
        rng = np.random.default_rng(0)

        # Baseline wander (0.15-0.5 Hz)
        bw = 0.3 * np.sin(2 * np.pi * 0.2 * t) + 0.1 * np.sin(2 * np.pi * 0.4 * t)

        # 50 Hz powerline interference
        powerline = 0.2 * np.sin(2 * np.pi * 50 * t)

        # High-frequency EMG noise
        emg = rng.normal(0, 0.05, n)

        # Scale combined noise to target SNR
        noise = bw + powerline + emg
        signal_power = np.mean(signal ** 2)
        noise_power = np.mean(noise ** 2)
        if noise_power > 0:
            scale = np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))
            noise *= scale

        return signal + noise
