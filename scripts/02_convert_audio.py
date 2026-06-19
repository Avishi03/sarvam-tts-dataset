"""
Script 02 — Convert Audio to 16 kHz Mono WAV
=============================================
Reads every file from data/raw/ (using manifest.jsonl to know what exists),
converts to 16 kHz mono 16-bit PCM WAV, saves to data/processed/.

Special handling for known source issues:
  - HAnw168huqA (Matt Abrahams Stanford): trims first 8 seconds (music intro)
  - Any file with a known music intro window is handled via manifest metadata

Usage:
  python scripts/02_convert_audio.py
  python scripts/02_convert_audio.py --force    # re-convert existing WAVs
  python scripts/02_convert_audio.py --video-id HAnw168huqA   # single file
"""

import json
import subprocess
import sys
from pathlib import Path

import click
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import get_logger

log = get_logger(__name__)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_FILE = RAW_DIR / "manifest.jsonl"

TARGET_SR = 16_000
TARGET_CHANNELS = 1

# Known intro skip windows (video_id → seconds to skip at start)
INTRO_SKIP_WINDOWS: dict[str, float] = {
    "HAnw168huqA": 8.0,   # music intro in Matt Abrahams Stanford lecture
}


def load_manifest() -> list[dict]:
    if not MANIFEST_FILE.exists():
        log.error("manifest.jsonl not found. Run script 01 first.")
        sys.exit(1)
    records = []
    with open(MANIFEST_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    # Only process successfully downloaded files
    return [r for r in records if r.get("status") == "ok" and r.get("saved_path")]


def find_raw_file(video_id: str) -> Path | None:
    """Find the raw downloaded file for a video ID (any extension)."""
    matches = list(RAW_DIR.glob(f"{video_id}.*"))
    # Exclude already-converted WAVs in raw dir
    matches = [m for m in matches if m.suffix.lower() != ".wav"]
    return matches[0] if matches else None


def convert_to_wav(
    input_path: Path,
    output_path: Path,
    skip_start_sec: float = 0.0,
) -> bool:
    """
    Convert input audio file to 16 kHz mono WAV using ffmpeg.

    Args:
        input_path:      Source audio file.
        output_path:     Destination .wav file.
        skip_start_sec:  Seconds to skip at the start (for music intros).

    Returns:
        True on success.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-ac", str(TARGET_CHANNELS),
        "-ar", str(TARGET_SR),
        "-acodec", "pcm_s16le",
        "-vn",                        # strip video
    ]
    if skip_start_sec > 0:
        # Insert -ss BEFORE -i for fast keyframe seek (less accurate but fast)
        # For precise sample-level cut, insert -ss AFTER -i
        cmd = ["ffmpeg", "-y",
               "-i", str(input_path),
               "-ss", str(skip_start_sec),   # after -i = precise decode seek
               "-ac", str(TARGET_CHANNELS),
               "-ar", str(TARGET_SR),
               "-acodec", "pcm_s16le",
               "-vn",
               str(output_path)]
    else:
        cmd.append(str(output_path))

    log.debug("ffmpeg: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    if result.returncode != 0:
        log.error("ffmpeg failed for %s:\n%s", input_path.name, result.stderr[-400:])
        return False
    return True


def verify_wav(path: Path) -> dict:
    """Read WAV metadata and verify format compliance."""
    info = sf.info(str(path))
    ok = (info.samplerate == TARGET_SR and info.channels == TARGET_CHANNELS)
    return {
        "path": str(path),
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "duration_sec": round(info.duration, 2),
        "compliant": ok,
    }


@click.command()
@click.option("--force", is_flag=True, help="Re-convert even if WAV exists.")
@click.option("--video-id", default=None, help="Process only this video ID.")
def main(force: bool, video_id: str | None) -> None:
    log.info("═══ Script 02: Convert Audio ═══")
    records = load_manifest()
    if video_id:
        records = [r for r in records if r["video_id"] == video_id]
        if not records:
            log.error("No manifest entry for video_id=%s", video_id)
            sys.exit(1)

    log.info("Processing %d file(s)", len(records))
    results = {"ok": [], "skip": [], "fail": []}

    for rec in records:
        vid_id = rec["video_id"]
        output_wav = PROCESSED_DIR / f"{vid_id}.wav"

        if output_wav.exists() and not force:
            log.info("SKIP (already converted): %s", output_wav.name)
            results["skip"].append(vid_id)
            continue

        raw_path = find_raw_file(vid_id)
        if raw_path is None:
            # Try the saved_path from manifest
            if rec.get("saved_path") and Path(rec["saved_path"]).exists():
                raw_path = Path(rec["saved_path"])
            else:
                log.warning("Raw file not found for %s — skipping", vid_id)
                results["fail"].append(vid_id)
                continue

        skip_sec = INTRO_SKIP_WINDOWS.get(vid_id, 0.0)
        if skip_sec > 0:
            log.info("Applying %s-second intro skip for %s", skip_sec, vid_id)

        ok = convert_to_wav(raw_path, output_wav, skip_start_sec=skip_sec)
        if not ok:
            results["fail"].append(vid_id)
            continue

        # Verify output
        meta = verify_wav(output_wav)
        if not meta["compliant"]:
            log.error(
                "WAV compliance check FAILED for %s: sr=%d ch=%d",
                vid_id, meta["sample_rate"], meta["channels"]
            )
            results["fail"].append(vid_id)
            continue

        log.info(
            "  ✓ %s → %.1f min | %d Hz | %d ch",
            output_wav.name, meta["duration_sec"] / 60,
            meta["sample_rate"], meta["channels"]
        )
        results["ok"].append(vid_id)

    log.info("═══ Conversion Summary ═══")
    log.info("  ✓ Converted : %d", len(results["ok"]))
    log.info("  → Skipped   : %d", len(results["skip"]))
    log.info("  ✗ Failed    : %d", len(results["fail"]))

    if results["fail"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
