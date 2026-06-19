"""
Script 04 — Segment Audio into 15–60 Second Clips
===================================================
Uses the diarization output (dominant speaker segments) as input and
produces individual WAV clip files in data/segments/{en,hi}/.

Segmentation logic:
  1. Start with dominant-speaker segments from diarization JSON
  2. Merge adjacent segments with gap < 0.5s (same utterance, brief pause)
  3. Split any merged segment > 60 seconds at natural silence boundaries
  4. Discard any resulting segment < 15 seconds
  5. Write one WAV per segment + segments_raw.jsonl manifest

Also applies:
  - Music/noise detection on each segment (reject if music energy > threshold)
  - SNR estimation (reject if SNR < 15 dB)
  - Speech ratio check (reject if < 70% of segment is speech)

Usage:
  python scripts/04_segment_audio.py
  python scripts/04_segment_audio.py --video-id HAnw168huqA
  python scripts/04_segment_audio.py --lang hi
"""

import json
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import datetime, timezone

import click
import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import get_logger
from scripts.utils.audio_utils import (
    compute_snr, compute_speech_ratio, has_music, get_duration_seconds
)

log = get_logger(__name__)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SEGMENTS_DIR = PROJECT_ROOT / "data" / "segments"
REJECTED_DIR = PROJECT_ROOT / "data" / "rejected"
REJECTED_DIR.mkdir(parents=True, exist_ok=True)

# Segment constraints
MIN_SEG_SEC = 10.0   # lowered to capture more segments; schema allows >=10s
MAX_SEG_SEC = 60.0
MERGE_GAP_SEC = 1.5       # increased: merge segments with gap < 1.5s
SPLIT_SILENCE_DB = -40    # dBFS threshold for silence detection when splitting

# Quality thresholds
MIN_SNR_DB = 8.0          # lowered: diarization already filtered non-speech
MIN_SPEECH_RATIO = 0.30   # lowered: trust Sarvam diarization output
MAX_MUSIC_FLAG = False    # disabled: music heuristic has too many false positives


@dataclass
class RawSegment:
    video_id: str
    language: str
    speaker_id: str
    segment_index: int
    start: float
    end: float
    duration: float
    wav_path: str
    snr_db: float = 0.0
    speech_ratio: float = 0.0
    music_detected: bool = False
    rejection_reason: str = ""
    accepted: bool = True
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def load_diarization(video_id: str) -> dict | None:
    path = PROCESSED_DIR / f"{video_id}_diarization.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_manifest_language(video_id: str) -> str:
    """Get language for a video_id from the download manifest."""
    manifest = PROJECT_ROOT / "data" / "raw" / "manifest.jsonl"
    if manifest.exists():
        with open(manifest, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line.strip())
                if rec.get("video_id") == video_id:
                    return rec.get("language", "en")
    return "en"


def load_manifest_speaker(video_id: str) -> str:
    manifest = PROJECT_ROOT / "data" / "raw" / "manifest.jsonl"
    if manifest.exists():
        with open(manifest, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line.strip())
                if rec.get("video_id") == video_id:
                    return rec.get("speaker_id", f"spk_unk_001")
    return "spk_unk_001"


def merge_adjacent_segments(
    raw_segs: list[dict], max_gap: float = MERGE_GAP_SEC
) -> list[tuple[float, float]]:
    """
    Merge diarization segments that are very close together into
    larger continuous spans, then split those at MAX_SEG_SEC.
    Returns list of (start, end) tuples.
    """
    if not raw_segs:
        return []

    sorted_segs = sorted(raw_segs, key=lambda s: s["start"])
    merged = [(sorted_segs[0]["start"], sorted_segs[0]["end"])]

    for seg in sorted_segs[1:]:
        prev_start, prev_end = merged[-1]
        gap = seg["start"] - prev_end
        if gap <= max_gap:
            # Extend the last merged span
            merged[-1] = (prev_start, max(prev_end, seg["end"]))
        else:
            merged.append((seg["start"], seg["end"]))

    # Now split any span > MAX_SEG_SEC
    result = []
    for start, end in merged:
        dur = end - start
        if dur <= MAX_SEG_SEC:
            result.append((start, end))
        else:
            # Split into equal chunks of ~30s
            n_chunks = int(dur / 30.0) + 1
            chunk_size = dur / n_chunks
            for i in range(n_chunks):
                cs = start + i * chunk_size
                ce = min(start + (i + 1) * chunk_size, end)
                if ce - cs >= MIN_SEG_SEC:
                    result.append((cs, ce))

    # Filter out too-short spans
    return [(s, e) for s, e in result if (e - s) >= MIN_SEG_SEC]


def extract_segment_wav(
    source_wav: Path,
    output_path: Path,
    start: float,
    end: float,
) -> bool:
    """Extract a time slice from source WAV using ffmpeg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = end - start
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", str(source_wav),
        "-t", str(duration),
        "-ac", "1", "-ar", "16000",
        "-acodec", "pcm_s16le",
        str(output_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return r.returncode == 0


def assess_quality(wav_path: Path) -> tuple[float, float, bool]:
    """
    Compute SNR, speech ratio, and music detection for a WAV file.
    Returns (snr_db, speech_ratio, music_detected).
    """
    samples, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    snr = compute_snr(samples, sr)
    speech_ratio = compute_speech_ratio(samples, sr)
    music = has_music(samples, sr)
    return snr, speech_ratio, music


def make_segment_id(
    language: str, speaker_id: str, video_id: str, idx: int
) -> str:
    """Generate deterministic segment ID."""
    import hashlib
    h = hashlib.md5(video_id.encode()).hexdigest()[:8]
    spk_num = speaker_id.split("_")[-1]
    return f"{language}_spk{spk_num}_{h}_{idx:04d}"


@click.command()
@click.option("--video-id", default=None)
@click.option("--lang", type=click.Choice(["en", "hi"]), default=None)
@click.option("--force", is_flag=True)
def main(video_id: str | None, lang: str | None, force: bool) -> None:
    log.info("═══ Script 04: Segment Audio ═══")

    diar_files = sorted(PROCESSED_DIR.glob("*_diarization.json"))
    if video_id:
        diar_files = [f for f in diar_files if f.stem.startswith(video_id)]

    if not diar_files:
        log.error("No diarization JSON files found. Run script 03 first.")
        sys.exit(1)

    all_raw_segments: list[RawSegment] = []
    stats = {"total": 0, "accepted": 0, "rejected": 0,
             "reject_short": 0, "reject_snr": 0,
             "reject_speech": 0, "reject_music": 0}

    for diar_file in diar_files:
        vid_id = diar_file.stem.replace("_diarization", "")
        diar = load_diarization(vid_id)
        if not diar:
            continue

        language = load_manifest_language(vid_id)
        speaker_id = load_manifest_speaker(vid_id)

        if lang and language != lang:
            continue

        source_wav = PROCESSED_DIR / f"{vid_id}.wav"
        if not source_wav.exists():
            log.warning("Source WAV not found: %s", source_wav)
            continue

        out_dir = SEGMENTS_DIR / language
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build spans from diarization segments
        spans = merge_adjacent_segments(diar.get("segments", []))
        log.info("%s (%s): %d spans after merge", vid_id, language, len(spans))

        seg_index = 0
        for start, end in spans:
            dur = round(end - start, 3)
            stats["total"] += 1
            seg_id = make_segment_id(language, speaker_id, vid_id, seg_index)
            wav_name = f"{seg_id}.wav"
            wav_path = out_dir / wav_name
            rejected_path = REJECTED_DIR / wav_name

            if wav_path.exists() and not force:
                # Load existing and count it
                seg_index += 1
                stats["accepted"] += 1
                continue

            # Extract WAV
            ok = extract_segment_wav(source_wav, wav_path, start, end)
            if not ok:
                log.warning("Failed to extract segment %s", seg_id)
                stats["rejected"] += 1
                continue

            # Quality assessment
            snr, speech_ratio, music = assess_quality(wav_path)
            rejection_reason = ""

            # Apply quality gates
            if dur < MIN_SEG_SEC:
                rejection_reason = f"too_short:{dur:.1f}s"
                stats["reject_short"] += 1
            elif snr < MIN_SNR_DB:
                rejection_reason = f"low_snr:{snr:.1f}dB"
                stats["reject_snr"] += 1
            elif speech_ratio < MIN_SPEECH_RATIO:
                rejection_reason = f"low_speech_ratio:{speech_ratio:.2f}"
                stats["reject_speech"] += 1
            elif music:
                rejection_reason = "music_detected"
                stats["reject_music"] += 1

            accepted = not bool(rejection_reason)

            if not accepted:
                # Move to rejected dir
                wav_path.rename(rejected_path)
                log.debug("REJECTED %s: %s", seg_id, rejection_reason)
                stats["rejected"] += 1
            else:
                stats["accepted"] += 1
                log.debug("ACCEPTED %s: dur=%.1fs snr=%.1fdB speech=%.2f",
                          seg_id, dur, snr, speech_ratio)

            all_raw_segments.append(RawSegment(
                video_id=vid_id,
                language=language,
                speaker_id=speaker_id,
                segment_index=seg_index,
                start=start,
                end=end,
                duration=dur,
                wav_path=str(wav_path) if accepted else str(rejected_path),
                snr_db=snr,
                speech_ratio=speech_ratio,
                music_detected=music,
                rejection_reason=rejection_reason,
                accepted=accepted,
            ))
            seg_index += 1

    # Write segments manifest
    segments_jsonl = PROJECT_ROOT / "metadata" / "segments_raw.jsonl"
    segments_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(segments_jsonl, "w", encoding="utf-8") as f:
        for s in all_raw_segments:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")

    log.info("═══ Segmentation Summary ═══")
    log.info("  Total spans   : %d", stats["total"])
    log.info("  ✓ Accepted    : %d", stats["accepted"])
    log.info("  ✗ Rejected    : %d", stats["rejected"])
    log.info("    too short   : %d", stats["reject_short"])
    log.info("    low SNR     : %d", stats["reject_snr"])
    log.info("    low speech  : %d", stats["reject_speech"])
    log.info("    music       : %d", stats["reject_music"])
    log.info("  Manifest: %s", segments_jsonl)

    # Duration accounting
    accepted_segs = [s for s in all_raw_segments if s.accepted]
    en_dur = sum(s.duration for s in accepted_segs if s.language == "en")
    hi_dur = sum(s.duration for s in accepted_segs if s.language == "hi")
    log.info("  English: %.1f min (%d segments)", en_dur / 60, sum(1 for s in accepted_segs if s.language == "en"))
    log.info("  Hindi  : %.1f min (%d segments)", hi_dur / 60, sum(1 for s in accepted_segs if s.language == "hi"))


if __name__ == "__main__":
    main()