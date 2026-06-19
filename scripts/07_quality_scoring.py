"""
Script 07 — Quality Scoring
============================
Computes a composite quality score (0–100) for each segment.
Writes metadata/segments_quality_scored.jsonl.

Score components (weighted):
  SNR (30%)             — signal-to-noise ratio
  Speech ratio (25%)    — fraction of segment that is speech
  ASR confidence (25%)  — Sarvam ASR confidence score
  Duration score (10%)  — bonus for segments in optimal 20–45s range
  Transcript length (10%) — penalise very short transcripts

Rejects any segment scoring below MIN_QUALITY_SCORE (default: 55).

Usage:
  python scripts/07_quality_scoring.py
  python scripts/07_quality_scoring.py --min-score 60
  python scripts/07_quality_scoring.py --dry-run     # score only, no rejection
"""

import json
import sys
from pathlib import Path

import click
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import get_logger

log = get_logger(__name__)

METADATA_DIR = PROJECT_ROOT / "metadata"
EMOTIONS_IN = METADATA_DIR / "segments_with_emotions.jsonl"
SCORED_OUT = METADATA_DIR / "segments_quality_scored.jsonl"

# Score thresholds
DEFAULT_MIN_SCORE = 55.0
OPTIMAL_MIN_DUR = 20.0
OPTIMAL_MAX_DUR = 45.0
MIN_WORDS = 5

# SNR scaling: 0 dB → 0 pts, 15 dB → 30 pts, 30+ dB → 30 pts
SNR_FLOOR = 0.0
SNR_TARGET = 30.0


def score_snr(snr_db: float) -> float:
    """Scale SNR to [0, 30] score."""
    snr = max(SNR_FLOOR, min(snr_db, SNR_TARGET))
    return round((snr / SNR_TARGET) * 30.0, 2)


def score_speech_ratio(ratio: float) -> float:
    """Scale speech ratio [0, 1] to [0, 25] score."""
    return round(min(ratio, 1.0) * 25.0, 2)


def score_confidence(conf: float) -> float:
    """Scale ASR confidence [0, 1] to [0, 25] score."""
    return round(min(conf, 1.0) * 25.0, 2)


def score_duration(duration_sec: float) -> float:
    """10 points for optimal range (20–45s), scaled otherwise."""
    if OPTIMAL_MIN_DUR <= duration_sec <= OPTIMAL_MAX_DUR:
        return 10.0
    elif duration_sec < OPTIMAL_MIN_DUR:
        return round((duration_sec / OPTIMAL_MIN_DUR) * 10.0, 2)
    else:  # > 45s but < 60s
        return round(max(0, 1 - (duration_sec - OPTIMAL_MAX_DUR) / 15.0) * 10.0, 2)


def score_transcript(transcript: str) -> float:
    """10 points for >= 10 words, scaled below."""
    words = len(transcript.split())
    if words == 0:
        return 0.0
    return round(min(words / 10.0, 1.0) * 10.0, 2)


def compute_quality_score(rec: dict) -> dict:
    """
    Compute composite quality score for a single segment record.
    Returns the record enriched with score components.
    """
    snr = rec.get("snr_db", 0.0) or 0.0
    speech_ratio = rec.get("speech_ratio", 0.0) or 0.0
    confidence = rec.get("confidence", 0.0) or 0.0
    duration = rec.get("duration", 0.0) or 0.0
    transcript = rec.get("transcript", "") or ""

    s_snr = score_snr(snr)
    s_speech = score_speech_ratio(speech_ratio)
    s_conf = score_confidence(confidence)
    s_dur = score_duration(duration)
    s_transcript = score_transcript(transcript)

    total = s_snr + s_speech + s_conf + s_dur + s_transcript

    # Hard penalties
    if rec.get("music_detected"):
        total *= 0.5
    if rec.get("asr_error"):
        total *= 0.3
    if rec.get("consistency_wer") and rec["consistency_wer"] > 0.15:
        total *= 0.85

    return {
        **rec,
        "quality_score": round(total, 2),
        "quality_components": {
            "snr": s_snr,
            "speech_ratio": s_speech,
            "asr_confidence": s_conf,
            "duration": s_dur,
            "transcript_length": s_transcript,
        },
    }


@click.command()
@click.option("--min-score", default=DEFAULT_MIN_SCORE, type=float,
              help="Minimum quality score to pass (0–100).")
@click.option("--dry-run", is_flag=True,
              help="Compute scores but do not reject segments.")
def main(min_score: float, dry_run: bool) -> None:
    log.info("═══ Script 07: Quality Scoring ═══")
    log.info("Minimum score threshold: %.1f", min_score)

    if not EMOTIONS_IN.exists():
        log.error("segments_with_emotions.jsonl not found. Run script 06 first.")
        sys.exit(1)

    records = []
    with open(EMOTIONS_IN, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line.strip()))

    log.info("Scoring %d segments…", len(records))
    scored = [compute_quality_score(r) for r in records]

    # Rejection
    passed, rejected = [], []
    for rec in scored:
        if not dry_run and rec["quality_score"] < min_score:
            rec["final_accepted"] = False
            rec["rejection_reason"] = rec.get("rejection_reason", "") or \
                f"quality_score:{rec['quality_score']:.1f}<{min_score}"
            rejected.append(rec)
        else:
            rec["final_accepted"] = True
            passed.append(rec)

    # Write all (with final_accepted flag)
    with open(SCORED_OUT, "w", encoding="utf-8") as f:
        for rec in passed + rejected:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Statistics summary
    scores = [r["quality_score"] for r in scored]
    df = pd.DataFrame({"score": scores})
    log.info("═══ Quality Score Distribution ═══")
    log.info("  Total segments  : %d", len(scored))
    log.info("  ✓ Passed        : %d", len(passed))
    log.info("  ✗ Rejected      : %d", len(rejected))
    log.info("  Mean score      : %.1f", df["score"].mean())
    log.info("  Median score    : %.1f", df["score"].median())
    log.info("  Min score       : %.1f", df["score"].min())
    log.info("  Max score       : %.1f", df["score"].max())

    en_passed = [r for r in passed if r.get("language") == "en"]
    hi_passed = [r for r in passed if r.get("language") == "hi"]
    en_dur = sum(r.get("duration", 0) for r in en_passed)
    hi_dur = sum(r.get("duration", 0) for r in hi_passed)
    log.info("  English passed  : %d segs (%.1f min)", len(en_passed), en_dur / 60)
    log.info("  Hindi passed    : %d segs (%.1f min)", len(hi_passed), hi_dur / 60)

    if dry_run:
        log.info("  [DRY-RUN] No segments were rejected based on scores.")
    log.info("  Output: %s", SCORED_OUT)


if __name__ == "__main__":
    main()
