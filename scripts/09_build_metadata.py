"""
Script 09 — Build Final Metadata CSV
======================================
Merges all pipeline stages into a single, validated metadata CSV.

Pipeline join order:
  segments_raw.jsonl
    → segments_transcribed.jsonl
    → segments_with_emotions.jsonl
    → segments_quality_scored.jsonl
    → review_queue.csv (apply human decisions)
    → final_dataset.csv

Also:
  - Validates every row against the SegmentRecord Pydantic schema
  - Computes relative WAV paths for HuggingFace upload
  - Writes separate en/hi JSONL splits for dataset card
  - Writes validation_errors.jsonl for any failed rows

Usage:
  python scripts/09_build_metadata.py
  python scripts/09_build_metadata.py --require-human-review
"""

import json
import sys
from pathlib import Path
from datetime import datetime, timezone

import click
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import get_logger
from scripts.utils.schema import validate_records

log = get_logger(__name__)

METADATA_DIR = PROJECT_ROOT / "metadata"
SCORED = METADATA_DIR / "segments_quality_scored.jsonl"
REVIEW_CSV = METADATA_DIR / "review_queue.csv"
FINAL_CSV = METADATA_DIR / "final_dataset.csv"
FINAL_EN_JSONL = METADATA_DIR / "segments_en.jsonl"
FINAL_HI_JSONL = METADATA_DIR / "segments_hi.jsonl"
ERRORS_JSONL = METADATA_DIR / "validation_errors.jsonl"
MANIFEST = PROJECT_ROOT / "data" / "raw" / "manifest.jsonl"

# HuggingFace dataset columns (order matters for dataset card)
HF_COLUMNS = [
    "id", "audio_path", "transcript", "language", "emotion",
    "duration", "confidence", "source_url", "human_reviewed",
    "snr_db", "speech_ratio", "quality_score",
    "speaker_id", "genre", "accent", "video_id",
    "segment_index", "start_time", "end_time", "sample_rate",
]


def load_scored() -> list[dict]:
    if not SCORED.exists():
        log.error("segments_quality_scored.jsonl not found. Run script 07 first.")
        sys.exit(1)
    records = []
    with open(SCORED, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line.strip())
            if r.get("final_accepted"):
                records.append(r)
    return records


def load_review_decisions() -> dict[str, dict]:
    """Load human review CSV into {wav_path: review_row} dict."""
    if not REVIEW_CSV.exists():
        return {}
    df = pd.read_csv(REVIEW_CSV, dtype=str)
    result = {}
    for _, row in df.iterrows():
        result[row["wav_path"]] = row.to_dict()
    return result


def load_manifest_index() -> dict[str, dict]:
    """Index download manifest by video_id."""
    idx = {}
    if MANIFEST.exists():
        with open(MANIFEST, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line.strip())
                idx[r["video_id"]] = r
    return idx


def make_relative_path(wav_path: str, language: str) -> str:
    """Convert absolute WAV path to relative path for dataset."""
    p = Path(wav_path)
    return f"data/segments/{language}/{p.name}"


def build_segment_id(rec: dict) -> str:
    """Generate or recover segment ID."""
    if "id" in rec and rec["id"]:
        return rec["id"]
    # Reconstruct from wav_path
    p = Path(rec.get("wav_path", "unknown.wav"))
    return p.stem


def apply_review_decisions(
    records: list[dict],
    reviews: dict[str, dict],
) -> list[dict]:
    """
    Merge human review decisions into records.
    - Corrected transcripts override ASR transcripts
    - Rejected segments are removed
    - All reviewed segments get human_reviewed=True
    """
    result = []
    for rec in records:
        wav_key = rec.get("wav_path", "")
        review = reviews.get(wav_key)

        if review:
            decision = review.get("decision", "")
            if decision == "rejected":
                log.debug("Human-rejected: %s", wav_key)
                continue
            if decision in ("approved", "corrected"):
                rec["human_reviewed"] = True
                rec["review_status"] = decision
                if decision == "corrected" and review.get("corrected_transcript"):
                    rec["transcript"] = review["corrected_transcript"]
                    rec["transcript_source"] = "human_corrected"
                rec["reviewer"] = review.get("reviewer", "anonymous")
                rec["reviewed_at"] = review.get("reviewed_at", "")
            # skipped — keep as-is, human_reviewed stays False
        else:
            rec["human_reviewed"] = False
            rec["review_status"] = "pending"

        result.append(rec)
    return result


def enrich_with_manifest(records: list[dict], manifest: dict[str, dict]) -> list[dict]:
    """Add source metadata fields from download manifest."""
    for rec in records:
        vid_id = rec.get("video_id", "")
        if vid_id in manifest:
            m = manifest[vid_id]
            rec.setdefault("source_url", m.get("url", ""))
            rec.setdefault("genre", m.get("genre", "unknown"))
            rec.setdefault("accent", m.get("accent", "unknown"))
            rec.setdefault("yt_title", m.get("yt_title", ""))
    return records


@click.command()
@click.option("--require-human-review", is_flag=True,
              help="Exclude segments that have not been human-reviewed.")
def main(require_human_review: bool) -> None:
    log.info("═══ Script 09: Build Metadata ═══")

    # Load scored segments
    records = load_scored()
    log.info("Loaded %d quality-scored segments", len(records))

    # Apply human review
    reviews = load_review_decisions()
    log.info("Loaded %d human review decisions", len(reviews))
    records = apply_review_decisions(records, reviews)
    log.info("After review merge: %d segments remain", len(records))

    if require_human_review:
        before = len(records)
        records = [r for r in records if r.get("human_reviewed")]
        log.info("--require-human-review: filtered to %d reviewed segments (removed %d)",
                 len(records), before - len(records))

    # Enrich with manifest metadata
    manifest = load_manifest_index()
    records = enrich_with_manifest(records, manifest)

    # Normalise field names to match HF schema
    now_iso = datetime.now(timezone.utc).isoformat()
    normalised = []
    for rec in records:
        seg_id = build_segment_id(rec)
        lang = rec.get("language", "en")
        rel_path = make_relative_path(rec.get("wav_path", ""), lang)

        norm = {
            "id":              seg_id,
            "audio_path":      rel_path,
            "transcript":      rec.get("transcript", ""),
            "language":        lang,
            "emotion":         rec.get("emotion", "neutral"),
            "duration":        round(float(rec.get("duration", 0)), 3),
            "confidence":      round(float(rec.get("confidence", 0)), 4),
            "source_url":      rec.get("source_url", ""),
            "human_reviewed":  bool(rec.get("human_reviewed", False)),
            "snr_db":          round(float(rec.get("snr_db", 0)), 2),
            "speech_ratio":    round(float(rec.get("speech_ratio", 0)), 4),
            "quality_score":   round(float(rec.get("quality_score", 0)), 2),
            "speaker_id":      rec.get("speaker_id", ""),
            "genre":           rec.get("genre", ""),
            "accent":          rec.get("accent", ""),
            "video_id":        rec.get("video_id", ""),
            "segment_index":   int(rec.get("segment_index", 0)),
            "start_time":      round(float(rec.get("start", 0)), 3),
            "end_time":        round(float(rec.get("end", 0)), 3),
            "sample_rate":     16000,
            "review_status":   rec.get("review_status", "pending"),
            "created_at":      rec.get("created_at", now_iso),
        }
        normalised.append(norm)

    # Schema validation
    valid, errors = validate_records(normalised)
    if errors:
        log.warning("%d records failed schema validation — see validation_errors.jsonl", len(errors))
        with open(ERRORS_JSONL, "w", encoding="utf-8") as f:
            for e in errors:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    log.info("%d records passed schema validation", len(valid))

    # Write final CSV
    df = pd.DataFrame([v.model_dump() for v in valid])
    df = df[[c for c in HF_COLUMNS if c in df.columns]]
    df.to_csv(FINAL_CSV, index=False, encoding="utf-8")
    log.info("Final CSV: %s (%d rows)", FINAL_CSV, len(df))

    # Write language splits
    for lang_code, out_path in [("en", FINAL_EN_JSONL), ("hi", FINAL_HI_JSONL)]:
        subset = [v.model_dump() for v in valid if v.language.value == lang_code]
        with open(out_path, "w", encoding="utf-8") as f:
            for row in subset:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        dur = sum(r["duration"] for r in subset)
        log.info("  %s split: %d segments, %.1f min → %s",
                 lang_code.upper(), len(subset), dur / 60, out_path.name)

    log.info("═══ Dataset Build Complete ═══")
    log.info("  Total segments: %d", len(valid))
    log.info("  Final CSV: %s", FINAL_CSV)
    log.info("Next: run python scripts/10_dataset_statistics.py")


if __name__ == "__main__":
    main()
