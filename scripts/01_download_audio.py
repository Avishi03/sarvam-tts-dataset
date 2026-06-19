"""
Script 01 — Download Audio from YouTube
========================================
Downloads audio from every source defined in configs/sources.yaml.

Key behaviours:
  - Pre-flight check: yt-dlp --dump-json to verify video is accessible
    before downloading (catches private/deleted videos gracefully)
  - Downloads best audio quality, stores in data/raw/<video_id>.<ext>
  - Writes a download manifest (data/raw/manifest.jsonl) for audit trail
  - Idempotent: skips already-downloaded files unless --force is passed
  - Respects fallback_on_error flag in sources.yaml
  - Logs every action with timestamps

Usage:
  python scripts/01_download_audio.py
  python scripts/01_download_audio.py --force          # re-download existing
  python scripts/01_download_audio.py --dry-run        # inspect only, no download
  python scripts/01_download_audio.py --lang en        # only English sources
  python scripts/01_download_audio.py --lang hi        # only Hindi sources
"""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import click
import yaml

# ── Path bootstrap ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import get_logger

log = get_logger(__name__)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_FILE = RAW_DIR / "manifest.jsonl"
CONFIG_FILE = PROJECT_ROOT / "configs" / "sources.yaml"


# ──────────────────────────────────────────────────────────────────────────────
def load_sources(lang_filter: str | None = None) -> list[dict]:
    with open(CONFIG_FILE, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sources = cfg.get("sources", [])
    if lang_filter:
        sources = [s for s in sources if s["language"] == lang_filter]
    # Skip fallback sources unless explicitly enabled
    sources = [s for s in sources if not s.get("fallback_enabled") is False
               or s.get("fallback_enabled", True)]
    return sources


def extract_video_id(url: str) -> str:
    """Extract 11-char YouTube video ID from URL."""
    if "v=" in url:
        vid = url.split("v=")[-1].split("&")[0]
    elif "youtu.be/" in url:
        vid = url.split("youtu.be/")[-1].split("?")[0]
    else:
        vid = url.split("/")[-1].split("?")[0]
    return vid[:11]


def preflight_check(url: str) -> dict | None:
    """
    Run yt-dlp --dump-json to verify the video exists and retrieve metadata.
    Returns None if the video is inaccessible (private, deleted, geo-blocked).
    """
    log.info("Pre-flight check: %s", url)
    cmd = [
        "yt-dlp",
        "--dump-json",
        "--no-playlist",
        "--quiet",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        log.warning("Pre-flight FAILED for %s:\n%s", url, result.stderr[:300])
        return None
    try:
        info = json.loads(result.stdout)
        log.info("  ✓ Title   : %s", info.get("title", "N/A"))
        log.info("  ✓ Duration: %s sec (~%.1f min)",
                 info.get("duration", "?"),
                 info.get("duration", 0) / 60)
        log.info("  ✓ Uploader: %s", info.get("uploader", "N/A"))
        return info
    except json.JSONDecodeError:
        log.error("Could not parse yt-dlp JSON for %s", url)
        return None


def download_audio(url: str, output_path: Path) -> bool:
    """
    Download best audio from YouTube URL to output_path.
    Uses yt-dlp with bestaudio format, no video stream.
    Returns True on success.
    """
    log.info("Downloading: %s → %s", url, output_path.name)
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--extract-audio",
        "--format", "bestaudio/best",
        "--output", str(output_path.with_suffix(".%(ext)s")),
        "--no-part",                # no .part files on interrupt
        "--retries", "3",
        "--fragment-retries", "3",
        "--no-overwrites",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        log.error("Download FAILED for %s:\n%s", url, result.stderr[:500])
        return False

    # yt-dlp may save with a different extension than we planned
    # Find the actual file that was created
    stem = output_path.stem
    parent = output_path.parent
    matches = list(parent.glob(f"{stem}.*"))
    if matches:
        actual = matches[0]
        log.info("  ✓ Saved: %s (%.1f MB)",
                 actual.name, actual.stat().st_size / 1_048_576)
        return True

    log.error("File not found after download for %s", url)
    return False


def append_manifest(record: dict) -> None:
    with open(MANIFEST_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ──────────────────────────────────────────────────────────────────────────────
@click.command()
@click.option("--force", is_flag=True, help="Re-download even if file exists.")
@click.option("--dry-run", is_flag=True, help="Inspect only; do not download.")
@click.option("--lang", type=click.Choice(["en", "hi"]), default=None,
              help="Filter by language.")
def main(force: bool, dry_run: bool, lang: str | None) -> None:
    log.info("═══ Script 01: Download Audio ═══")
    sources = load_sources(lang)
    log.info("Found %d source(s) to process", len(sources))

    results = {"ok": [], "skip": [], "fail": [], "preflight_fail": []}

    for src in sources:
        url = src["url"]
        vid_id = extract_video_id(url)
        lang_code = src["language"]
        speaker_id = src["speaker_id"]

        # Check if already downloaded (any extension)
        existing = list(RAW_DIR.glob(f"{vid_id}.*"))
        if existing and not force:
            log.info("SKIP (already exists): %s → %s", vid_id, existing[0].name)
            results["skip"].append(vid_id)
            continue

        # Pre-flight check
        meta = preflight_check(url)
        if meta is None:
            if src.get("fallback_on_error"):
                log.warning("PREFLIGHT FAIL (fallback_on_error=true): %s — skipping", vid_id)
                results["preflight_fail"].append(vid_id)
                append_manifest({
                    "video_id": vid_id,
                    "url": url,
                    "language": lang_code,
                    "speaker_id": speaker_id,
                    "status": "preflight_fail",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "error": "Video inaccessible (private/deleted/geo-blocked)",
                })
                continue
            else:
                log.error("PREFLIGHT FAIL: %s — aborting this source", vid_id)
                results["fail"].append(vid_id)
                continue

        if dry_run:
            log.info("[DRY-RUN] Would download: %s (%s)", vid_id, url)
            continue

        # Download
        output_stem = RAW_DIR / vid_id
        ok = download_audio(url, output_stem)

        # Find actual saved file
        saved_files = list(RAW_DIR.glob(f"{vid_id}.*"))
        saved_path = str(saved_files[0]) if saved_files else None

        manifest_record = {
            "video_id": vid_id,
            "url": url,
            "language": lang_code,
            "speaker_id": speaker_id,
            "genre": src.get("genre", "unknown"),
            "accent": src.get("accent", "unknown"),
            "audio_quality_declared": src.get("audio_quality", "unknown"),
            "yt_title": meta.get("title"),
            "yt_duration_sec": meta.get("duration"),
            "yt_uploader": meta.get("uploader"),
            "yt_upload_date": meta.get("upload_date"),
            "saved_path": saved_path,
            "status": "ok" if ok else "download_fail",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        append_manifest(manifest_record)

        if ok:
            results["ok"].append(vid_id)
        else:
            results["fail"].append(vid_id)

    # Summary
    log.info("═══ Download Summary ═══")
    log.info("  ✓ Downloaded : %d", len(results["ok"]))
    log.info("  → Skipped    : %d (already exist)", len(results["skip"]))
    log.info("  ✗ Failed     : %d", len(results["fail"]))
    log.info("  ✗ Preflight  : %d (inaccessible)", len(results["preflight_fail"]))

    if results["preflight_fail"]:
        log.warning(
            "Some videos were inaccessible: %s\n"
            "Add fallback sources to configs/sources.yaml and re-run.",
            results["preflight_fail"]
        )

    if results["fail"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
