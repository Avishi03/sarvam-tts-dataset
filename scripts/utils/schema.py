"""
Canonical metadata schema for every audio segment in the dataset.
Every row in the final CSV/JSONL must validate against SegmentRecord.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class Language(str, Enum):
    ENGLISH = "en"
    HINDI = "hi"


class Emotion(str, Enum):
    NEUTRAL = "neutral"
    INFORMATIVE = "informative"
    EXPRESSIVE = "expressive"
    EMPHATIC = "emphatic"
    CALM = "calm"
    ENERGETIC = "energetic"
    FORMAL = "formal"
    CONVERSATIONAL = "conversational"


class ReviewStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    CORRECTED = "corrected"


class SegmentRecord(BaseModel):
    id: str = Field(..., description="Unique segment ID")
    audio_path: str = Field(..., description="Relative WAV path from dataset root")
    transcript: str = Field(..., min_length=1)
    language: Language
    emotion: str = Field(..., description="Primary[+secondary] emotion label")
    duration: float = Field(..., ge=10.0, le=65.0)
    sample_rate: int = Field(default=16000)
    confidence: float = Field(..., ge=0.0, le=1.0)
    snr_db: Optional[float] = None
    speech_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    quality_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    source_url: str = Field(..., pattern=r"^https?://")
    speaker_id: str = Field(default="")
    genre: str = Field(default="")
    accent: str = Field(default="")
    video_id: str = Field(default="")
    segment_index: int = Field(default=0, ge=0)
    start_time: float = Field(default=0.0, ge=0.0)
    end_time: float = Field(default=0.0, ge=0.0)
    human_reviewed: bool = Field(default=False)
    review_status: ReviewStatus = Field(default=ReviewStatus.PENDING)
    created_at: str = Field(default="")

    @field_validator("emotion")
    @classmethod
    def validate_emotion(cls, v: str) -> str:
        allowed = {e.value for e in Emotion}
        parts = v.split("+")
        if len(parts) > 2:
            raise ValueError(f"At most 2 emotion labels, got: {v!r}")
        for part in parts:
            if part not in allowed:
                raise ValueError(f"Unknown emotion: {part!r}. Allowed: {allowed}")
        return v

    @field_validator("audio_path")
    @classmethod
    def validate_wav(cls, v: str) -> str:
        if not v.lower().endswith(".wav"):
            raise ValueError(f"audio_path must end in .wav, got: {v!r}")
        return v

    @classmethod
    def make_id(cls, language: str, speaker_id: str, video_id: str, idx: int) -> str:
        h = hashlib.md5(video_id.encode()).hexdigest()[:8]
        spk_num = speaker_id.split("_")[-1]
        return f"{language}_spk{spk_num}_{h}_{idx:04d}"

    def to_hf_row(self) -> dict:
        return {
            "id": self.id,
            "audio": self.audio_path,
            "transcript": self.transcript,
            "language": self.language.value,
            "emotion": self.emotion,
            "duration": self.duration,
            "confidence": self.confidence,
            "source_url": self.source_url,
            "human_reviewed": self.human_reviewed,
        }


def validate_records(records: List[dict]) -> tuple[List[SegmentRecord], List[dict]]:
    valid, errors = [], []
    for raw in records:
        try:
            valid.append(SegmentRecord(**raw))
        except Exception as exc:
            raw["__validation_error"] = str(exc)
            errors.append(raw)
    return valid, errors
