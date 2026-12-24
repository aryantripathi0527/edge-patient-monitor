"""
DSP noise reduction pipeline for ECG and PPG signals.
Implements: bandpass filter, powerline notch filter, wavelet denoising.
"""
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch
import pywt

from config.settings import (
    ECG_BANDPASS_LOW, ECG_BANDPASS_HIGH, ECG_SAMPLE_RATE,
    POWERLINE_NOTCH_FREQ, WAVELET_FAMILY, WAVELET_LEVEL,
)


class ECGFilter:
    """Multi-stage ECG noise reduction pipeline."""

    def __init__(self, fs: float = ECG_SAMPLE_RATE):
        self.fs = fs
        # Pre-compute filter coefficients
        self._bp_b, self._bp_a = butter(
            4, [ECG_BANDPASS_LOW, ECG_BANDPASS_HIGH],
            btype="bandpass", fs=fs,
        )
        self._notch_b, self._notch_a = iirnotch(
            POWERLINE_NOTCH_FREQ, Q=30.0, fs=fs,
        )

    def bandpass(self, signal: np.ndarray) -> np.ndarray:
        """Remove baseline wander and high-frequency noise."""
        if len(signal) < 27:  # min length for filtfilt with order 4
            return signal
        return filtfilt(self._bp_b, self._bp_a, signal)

    def notch_50hz(self, signal: np.ndarray) -> np.ndarray:
        """Remove 50 Hz powerline interference."""
        if len(signal) < 10:
            return signal
        return filtfilt(self._notch_b, self._notch_a, signal)

    def wavelet_denoise(self, signal: np.ndarray) -> np.ndarray:
        """Wavelet-based denoising using soft thresholding."""
        coeffs = pywt.wavedec(signal, WAVELET_FAMILY, level=WAVELET_LEVEL)
        # Estimate noise from finest detail coefficients
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(len(signal)))
        # Soft threshold all detail coefficients (keep approximation)
        denoised_coeffs = [coeffs[0]]
        for c in coeffs[1:]:
            denoised_coeffs.append(pywt.threshold(c, threshold, mode="soft"))
        return pywt.waverec(denoised_coeffs, WAVELET_FAMILY)[:len(signal)]

    def full_pipeline(self, signal: np.ndarray) -> np.ndarray:
        """Apply the complete filtering chain."""
        filtered = self.bandpass(signal)
        filtered = self.notch_50hz(filtered)
        filtered = self.wavelet_denoise(filtered)
        return filtered

    def compute_quality_metrics(
        self, raw: np.ndarray, filtered: np.ndarray
    ) -> dict:
        """Compute signal quality metrics before/after filtering."""
        raw_power = np.mean(raw ** 2)
        noise_est = np.mean((raw - filtered) ** 2)
        snr_improvement = 10 * np.log10(raw_power / noise_est) if noise_est > 0 else float("inf")
        return {
            "snr_improvement_db": round(snr_improvement, 2),
            "raw_rms": round(float(np.sqrt(raw_power)), 4),
            "filtered_rms": round(float(np.sqrt(np.mean(filtered ** 2))), 4),
            "noise_removed_rms": round(float(np.sqrt(noise_est)), 4),
        }
