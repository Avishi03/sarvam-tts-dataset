"""
Script 03 — Speaker Diarization via Sarvam Batch ASR
======================================================
Uses Sarvam Batch ASR with with_diarization=True to identify speakers.

Real API used:
  sarvamai SDK → POST /speech-to-text/job/v1
  Model: saaras:v3
  Params: with_diarization=True, num_speakers=5

Key design decisions:
  - Full processed WAV is sent as ONE job (Batch API supports up to 60 min)
  - Dominant speaker is identified by total speech duration
  - Multi-speaker flag raised if dominant speaker < 60% of audio
  - Writes per-video *_diarization.json for script 04 to consume

Usage:
  python scripts/03_diarization.py
  python scripts/03_diarization.py --video-id HAnw168huqA
  python scripts/03_diarization.py --skip-api     # mock for dev/testing
  python scripts/03_diarization.py --lang hi
"""

import json
import sys
from pathlib import Path

import click
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import get_logger
from scripts.utils.api_client import (
    diarize_and_transcribe_file,
    DiarizationResult,
    SarvamAPIError,
)

log = get_logger(__name__)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_FILE = PROJECT_ROOT / "data" / "raw" / "manifest.jsonl"
DOMINANT_MIN_FRACTION = 0.60


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_manifest_index() -> dict[str, dict]:
    idx = {}
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line.strip())
                idx[r["video_id"]] = r
    return idx


def get_language_code(video_id: str, manifest: dict[str, dict]) -> str:
    rec = manifest.get(video_id, {})
    lang = rec.get("language", "en")
    return "hi-IN" if lang == "hi" else "en-IN"


def mock_diarize(wav_path: Path) -> DiarizationResult:
    """Synthetic single-speaker output — for testing without API key."""
    from scripts.utils.api_client import DiarizationEntry
    log.warning("MOCK diarization for %s", wav_path.name)
    info = sf.info(str(wav_path))
    total = info.duration
    entries = []
    t = 0.0
    while t + 20 < total:
        end = min(t + 28.0, total)
        entries.append(DiarizationEntry(
            transcript="Mock transcript text here.",
            start=round(t, 3),
            end=round(end, 3),
            speaker_id="0",
        ))
        t = end
    return DiarizationResult(
        full_transcript="Mock full transcript.",
        entries=entries,
        dominant_speaker="0",
        speaker_durations={"0": round(total, 2)},
    )


def save_diarization_result(
    video_id: str,
    result: DiarizationResult,
    language: str,
) -> Path:
    """Serialise DiarizationResult to JSON and write to processed dir."""
    total_dur = sum(result.speaker_durations.values())
    dominant_fraction = (
        result.speaker_durations.get(result.dominant_speaker, 0.0) / total_dur
        if total_dur > 0 else 0.0
    )
    multi_speaker_flag = dominant_fraction < DOMINANT_MIN_FRACTION

    # Build per-speaker segments list (dominant speaker only)
    dominant_segs = [
        {
            "start": e.start,
            "end": e.end,
            "speaker": e.speaker_id,
            "duration": round(e.end - e.start, 3),
            "transcript_hint": e.transcript,   # from diarization — used as ASR hint
        }
        for e in result.entries
        if e.speaker_id == result.dominant_speaker
    ]

    payload = {
        "video_id": video_id,
        "language": language,
        "full_transcript": result.full_transcript,
        "speakers_detected": list(result.speaker_durations.keys()),
        "speaker_time_seconds": result.speaker_durations,
        "dominant_speaker": result.dominant_speaker,
        "dominant_fraction": round(dominant_fraction, 4),
        "multi_speaker_flag": multi_speaker_flag,
        "filtered_segments_count": len(dominant_segs),
        "filtered_duration_sec": round(sum(s["duration"] for s in dominant_segs), 2),
        "filtered_duration_min": round(sum(s["duration"] for s in dominant_segs) / 60, 2),
        "segments": dominant_segs,
    }

    out_path = PROCESSED_DIR / f"{video_id}_diarization.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path


# ── Main ──────────────────────────────────────────────────────────────────────

@click.command()
@click.option("--video-id", default=None, help="Process only this video.")
@click.option("--lang", type=click.Choice(["en", "hi"]), default=None)
@click.option("--skip-api", is_flag=True, help="Use mock diarization (no API call).")
@click.option("--force", is_flag=True, help="Re-run even if output exists.")
def main(video_id: str | None, lang: str | None, skip_api: bool, force: bool) -> None:
    log.info("═══ Script 03: Diarization (Sarvam Batch ASR) ═══")

    manifest = load_manifest_index()
    wav_files = sorted(PROCESSED_DIR.glob("*.wav"))

    if video_id:
        wav_files = [f for f in wav_files if f.stem == video_id]
    if lang:
        wav_files = [
            f for f in wav_files
            if manifest.get(f.stem, {}).get("language", "en") == lang
        ]
    if not wav_files:
        log.error("No WAV files found in %s. Run script 02 first.", PROCESSED_DIR)
        sys.exit(1)

    log.info("Processing %d WAV file(s)", len(wav_files))

    for wav_path in wav_files:
        vid_id = wav_path.stem
        out_json = PROCESSED_DIR / f"{vid_id}_diarization.json"

        if out_json.exists() and not force:
            log.info("SKIP (already done): %s", vid_id)
            continue

        lang_code = get_language_code(vid_id, manifest)
        lang_short = "hi" if lang_code == "hi-IN" else "en"

        log.info("Diarizing %s (lang=%s) …", vid_id, lang_code)
        try:
            if skip_api:
                result = mock_diarize(wav_path)
            else:
                result = diarize_and_transcribe_file(wav_path, lang_code)
        except SarvamAPIError as e:
            log.error("Diarization failed for %s: %s", vid_id, e)
            continue

        out_path = save_diarization_result(vid_id, result, lang_short)
        frac = result.speaker_durations.get(result.dominant_speaker, 0)
        total = sum(result.speaker_durations.values())
        log.info(
            "  ✓ %s → dominant=%s (%.0f%%), %d segments → %s",
            vid_id,
            result.dominant_speaker,
            (frac / total * 100) if total else 0,
            sum(1 for e in result.entries if e.speaker_id == result.dominant_speaker),
            out_path.name,
        )

        if result.speaker_durations and len(result.speaker_durations) > 1:
            log.warning(
                "  ⚠ Multiple speakers detected: %s",
                {k: f"{v:.0f}s" for k, v in result.speaker_durations.items()}
            )

    log.info("═══ Diarization complete ═══")


if __name__ == "__main__":
    main()
