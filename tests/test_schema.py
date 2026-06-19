"""
Unit tests for scripts/utils/schema.py
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.schema import SegmentRecord, validate_records, Language, ReviewStatus

VALID_BASE = {
    "id": "en_spk001_abcd1234_0001",
    "audio_path": "data/segments/en/en_spk001_abcd1234_0001.wav",
    "transcript": "This is a test transcript with enough words.",
    "language": "en",
    "emotion": "informative",
    "duration": 25.0,
    "confidence": 0.92,
    "source_url": "https://www.youtube.com/watch?v=HAnw168huqA",
    "start_time": 10.0,
    "end_time": 35.0,
    "created_at": "2025-06-18T00:00:00+00:00",
}


class TestSegmentRecord:
    def test_valid_record(self):
        rec = SegmentRecord(**VALID_BASE)
        assert rec.language == Language.ENGLISH
        assert rec.emotion == "informative"

    def test_hindi_language(self):
        rec = SegmentRecord(**{**VALID_BASE, "language": "hi",
                               "id": "hi_spk001_abcd1234_0001",
                               "audio_path": "data/segments/hi/hi_spk001_abcd1234_0001.wav"})
        assert rec.language == Language.HINDI

    def test_compound_emotion(self):
        rec = SegmentRecord(**{**VALID_BASE, "emotion": "informative+emphatic"})
        assert rec.emotion == "informative+emphatic"

    def test_invalid_emotion_raises(self):
        with pytest.raises(Exception):
            SegmentRecord(**{**VALID_BASE, "emotion": "angry"})

    def test_too_many_emotions_raises(self):
        with pytest.raises(Exception):
            SegmentRecord(**{**VALID_BASE, "emotion": "calm+energetic+formal"})

    def test_non_wav_path_raises(self):
        with pytest.raises(Exception):
            SegmentRecord(**{**VALID_BASE, "audio_path": "data/segments/en/test.mp3"})

    def test_invalid_url_raises(self):
        with pytest.raises(Exception):
            SegmentRecord(**{**VALID_BASE, "source_url": "not-a-url"})

    def test_confidence_out_of_range_raises(self):
        with pytest.raises(Exception):
            SegmentRecord(**{**VALID_BASE, "confidence": 1.5})

    def test_duration_too_short_raises(self):
        with pytest.raises(Exception):
            SegmentRecord(**{**VALID_BASE, "duration": 5.0})

    def test_make_id(self):
        seg_id = SegmentRecord.make_id("en", "spk_en_001", "HAnw168huqA", 0)
        assert seg_id.startswith("en_spk")
        assert "_0000" in seg_id

    def test_to_hf_row(self):
        rec = SegmentRecord(**VALID_BASE)
        row = rec.to_hf_row()
        required_keys = {"id", "audio", "transcript", "language",
                         "emotion", "duration", "confidence",
                         "source_url", "human_reviewed"}
        assert required_keys.issubset(set(row.keys()))

    def test_default_human_reviewed_false(self):
        rec = SegmentRecord(**VALID_BASE)
        assert rec.human_reviewed is False

    def test_default_review_status(self):
        rec = SegmentRecord(**VALID_BASE)
        assert rec.review_status == ReviewStatus.PENDING


class TestValidateRecords:
    def test_all_valid(self):
        valid, errors = validate_records([VALID_BASE, VALID_BASE])
        assert len(valid) == 2
        assert len(errors) == 0

    def test_mixed_valid_invalid(self):
        bad = {**VALID_BASE, "emotion": "invalid_label"}
        valid, errors = validate_records([VALID_BASE, bad])
        assert len(valid) == 1
        assert len(errors) == 1
        assert "__validation_error" in errors[0]

    def test_all_invalid(self):
        valid, errors = validate_records([{"id": "bad"}])
        assert len(valid) == 0
        assert len(errors) == 1

    def test_empty_input(self):
        valid, errors = validate_records([])
        assert valid == []
        assert errors == []
