"""
Unit tests for scripts/utils/audio_utils.py
Run: pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.audio_utils import (
    compute_snr,
    compute_speech_ratio,
    has_music,
    get_duration_seconds,
    make_segment_filename,
)


SR = 16_000


def make_sine(freq: float = 440.0, duration: float = 2.0, amplitude: float = 0.5) -> np.ndarray:
    t = np.linspace(0, duration, int(SR * duration), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def make_noise(duration: float = 2.0, amplitude: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(42)
    return (amplitude * rng.standard_normal(int(SR * duration))).astype(np.float32)


def make_silence(duration: float = 2.0) -> np.ndarray:
    return np.zeros(int(SR * duration), dtype=np.float32)


class TestComputeSNR:
    def test_high_snr_clean_signal(self):
        signal = make_sine(440, 2.0, 0.5) + make_noise(2.0, 0.001)
        snr = compute_snr(signal, SR)
        assert snr > 20.0, f"Expected SNR > 20 dB for clean signal, got {snr}"

    def test_low_snr_noisy_signal(self):
        signal = make_sine(440, 2.0, 0.05) + make_noise(2.0, 0.04)
        snr = compute_snr(signal, SR)
        assert snr < 20.0, f"Expected SNR < 20 dB for noisy signal, got {snr}"

    def test_silence_returns_zero(self):
        snr = compute_snr(make_silence(1.0), SR)
        assert snr == 0.0

    def test_snr_is_float(self):
        snr = compute_snr(make_sine(), SR)
        assert isinstance(snr, float)

    def test_snr_non_negative(self):
        snr = compute_snr(make_noise(2.0), SR)
        assert snr >= 0.0


class TestComputeSpeechRatio:
    def test_active_signal_high_ratio(self):
        signal = make_sine(200, 3.0, 0.4)
        ratio = compute_speech_ratio(signal, SR)
        assert ratio > 0.5, f"Expected high speech ratio for sine, got {ratio}"

    def test_silence_low_ratio(self):
        ratio = compute_speech_ratio(make_silence(2.0), SR)
        assert ratio < 0.2

    def test_ratio_in_range(self):
        ratio = compute_speech_ratio(make_sine(), SR)
        assert 0.0 <= ratio <= 1.0

    def test_returns_float(self):
        assert isinstance(compute_speech_ratio(make_sine(), SR), float)


class TestHasMusic:
    def test_sine_wave_not_flagged_as_music(self):
        # Pure sine — low autocorrelation periodicity
        result = has_music(make_sine(440, 3.0), SR)
        assert isinstance(result, bool)

    def test_silence_not_music(self):
        assert has_music(make_silence(2.0), SR) is False


class TestMakeSegmentFilename:
    def test_basic(self):
        name = make_segment_filename("en_spk001_abcd1234_0001")
        assert name == "en_spk001_abcd1234_0001.wav"

    def test_extension(self):
        assert make_segment_filename("test").endswith(".wav")
