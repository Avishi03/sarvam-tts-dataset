"""
Audio utility functions shared across pipeline stages.
All functions work on 16 kHz mono WAV files.
"""

from __future__ import annotations
import math
import subprocess
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf

from .logger import get_logger
log = get_logger(__name__)

TARGET_SR = 16_000
TARGET_CHANNELS = 1


def assert_canonical(path: Path) -> None:
    info = sf.info(str(path))
    if info.samplerate != TARGET_SR:
        raise ValueError(f"{path.name}: sample rate {info.samplerate} != {TARGET_SR}")
    if info.channels != TARGET_CHANNELS:
        raise ValueError(f"{path.name}: {info.channels} channels != {TARGET_CHANNELS}")


def convert_to_wav(input_path: Path, output_path: Path, *, sample_rate: int = TARGET_SR, channels: int = TARGET_CHANNELS) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-i", str(input_path), "-ac", str(channels), "-ar", str(sample_rate), "-acodec", "pcm_s16le", "-vn", str(output_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {input_path.name}:\n{result.stderr}")
    return output_path


def load_audio(path: Path) -> Tuple[np.ndarray, int]:
    samples, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return samples, sr


def save_audio(samples: np.ndarray, sr: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, sr, subtype="PCM_16")


def extract_segment(source_path: Path, output_path: Path, start_sec: float, end_sec: float) -> Path:
    duration = end_sec - start_sec
    if duration <= 0:
        raise ValueError(f"Invalid segment: start={start_sec} end={end_sec}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-ss", str(start_sec), "-i", str(source_path), "-t", str(duration), "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", "-vn", str(output_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Segment extraction failed: {result.stderr}")
    return output_path


def compute_snr(samples: np.ndarray, sr: int, noise_floor_sec: float = 0.5) -> float:
    if len(samples) == 0:
        return 0.0
    frame_size = int(sr * 0.02)
    hop_size = frame_size // 2
    frames = [samples[i: i + frame_size] for i in range(0, len(samples) - frame_size, hop_size)]
    if not frames:
        return 0.0
    rms_per_frame = np.array([np.sqrt(np.mean(f ** 2)) for f in frames])
    rms_per_frame = rms_per_frame[rms_per_frame > 1e-10]
    if len(rms_per_frame) == 0:
        return 0.0
    signal_rms = float(np.percentile(rms_per_frame, 90))
    noise_rms = float(np.percentile(rms_per_frame, 10))
    if noise_rms < 1e-10:
        return 60.0
    snr = 20 * math.log10(signal_rms / noise_rms)
    return round(float(max(snr, 0.0)), 2)


def compute_speech_ratio(samples: np.ndarray, sr: int) -> float:
    """
    Energy-based speech ratio. Uses absolute energy threshold to avoid
    the issue where very clean speech (low noise floor) gets miscounted.
    Returns fraction of frames above a minimum energy level.
    """
    if len(samples) == 0:
        return 0.0
    frame_size = int(sr * 0.02)   # 20ms frames
    hop_size = frame_size
    energy_frames = []
    for i in range(0, len(samples) - frame_size, hop_size):
        frame = samples[i: i + frame_size]
        energy = float(np.sum(frame ** 2) / frame_size)
        energy_frames.append(energy)
    if not energy_frames:
        return 0.0
    energies = np.array(energy_frames)
    # Use absolute minimum threshold (RMS ~= 0.001 = -60dBFS)
    # instead of relative noise floor which breaks on clean recordings
    abs_threshold = 1e-6
    # Also use adaptive: 5th percentile * 4 (gentler than 25th * 10)
    adaptive_threshold = float(np.percentile(energies, 5)) * 4
    threshold = max(abs_threshold, adaptive_threshold)
    speech_frames = int(np.sum(energies > threshold))
    return round(speech_frames / len(energies), 4)


def has_music(samples: np.ndarray, sr: int, threshold: float = 0.85) -> bool:
    """
    Conservative music detector. Returns False (not music) unless very
    confident. Threshold raised to 0.85 to avoid flagging speech as music.
    Segments from Sarvam diarization are already speaker-isolated so
    music detection is a secondary safety net only.
    """
    if len(samples) == 0:
        return False
    # Skip very short segments
    if len(samples) < sr * 2:
        return False
    try:
        import librosa
        hop_length = 512
        stft = np.abs(librosa.stft(samples, hop_length=hop_length))
        spectral_flux = np.sum(np.diff(stft, axis=1) ** 2, axis=0)
        flux_range = float(spectral_flux.ptp())
        if flux_range < 1e-10:
            return False
        sf_norm = (spectral_flux - spectral_flux.min()) / flux_range
        autocorr = np.correlate(sf_norm, sf_norm, mode="full")
        half = autocorr[len(autocorr) // 2:]
        if len(half) < 2:
            return False
        secondary_peak = float(np.max(half[1:])) / (float(half[0]) + 1e-10)
        return bool(secondary_peak > threshold)
    except ImportError:
        return False  # if librosa missing, assume not music


def get_duration_seconds(path: Path) -> float:
    info = sf.info(str(path))
    return round(float(info.duration), 4)


def make_segment_filename(segment_id: str) -> str:
    return f"{segment_id}.wav"


segment_filename = make_segment_filename