"""
Script 05 — ASR Transcription via Sarvam REST API
===================================================
Uses POST https://api.sarvam.ai/speech-to-text (saaras:v3)
For segments >30s, falls back to Batch API automatically.

Usage:
  python scripts/05_asr_transcription.py
  python scripts/05_asr_transcription.py --lang hi
  python scripts/05_asr_transcription.py --skip-api
"""

import json
import sys
import time
from pathlib import Path

import click
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import get_logger
from scripts.utils.api_client import (
    transcribe_segment,
    transcribe_segment_batch,
    SarvamAPIError,
)

log = get_logger(__name__)

METADATA_DIR = PROJECT_ROOT / "metadata"
METADATA_DIR.mkdir(parents=True, exist_ok=True)
SEGMENTS_RAW = METADATA_DIR / "segments_raw.jsonl"
TRANSCRIBED_OUT = METADATA_DIR / "segments_transcribed.jsonl"

LANG_CODE = {"en": "en-IN", "hi": "hi-IN"}
REST_MAX_SEC = 30.0   # Use REST for <=30s, Batch for >30s


def load_accepted() -> list[dict]:
    if not SEGMENTS_RAW.exists():
        log.error("segments_raw.jsonl not found. Run script 04 first.")
        sys.exit(1)
    records = []
    with open(SEGMENTS_RAW, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line.strip())
            if r.get("accepted"):
                records.append(r)
    return records


def load_done() -> set[str]:
    done = set()
    if TRANSCRIBED_OUT.exists():
        with open(TRANSCRIBED_OUT, encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line.strip()).get("wav_path", ""))
    return done


def mock_transcribe(lang: str) -> dict:
    texts = {
        "en": "This is a sample English transcript for testing the pipeline.",
        "hi": "यह परीक्षण के लिए एक नमूना हिंदी प्रतिलेखन है।",
    }
    return {"transcript": texts.get(lang, "Mock transcript"), "confidence": 0.92, "words": []}


@click.command()
@click.option("--lang", type=click.Choice(["en", "hi"]), default=None)
@click.option("--skip-api", is_flag=True)
@click.option("--force", is_flag=True)
def main(lang, skip_api, force):
    log.info("═══ Script 05: ASR Transcription (Sarvam saaras:v3) ═══")
    segments = load_accepted()
    if lang:
        segments = [s for s in segments if s["language"] == lang]
    done = set() if force else load_done()
    todo = [s for s in segments if s["wav_path"] not in done]
    log.info("To transcribe: %d segments", len(todo))

    out = open(TRANSCRIBED_OUT, "a", encoding="utf-8")
    stats = {"ok": 0, "fail": 0, "batch": 0}
    try:
        with Progress(SpinnerColumn(), "[progress.description]{task.description}", TimeElapsedColumn()) as p:
            task = p.add_task("Transcribing…", total=len(todo))
            for seg in todo:
                wav = Path(seg["wav_path"])
                lc = LANG_CODE.get(seg["language"], "en-IN")
                result = {}
                if not wav.exists():
                    result = {"transcript": "", "confidence": 0.0, "asr_error": "file_not_found", "human_review_needed": True}
                    stats["fail"] += 1
                elif skip_api:
                    r = mock_transcribe(seg["language"])
                    result = {**r, "asr_model": "mock", "human_review_needed": False}
                    stats["ok"] += 1
                else:
                    try:
                        dur = seg.get("duration", 0.0)
                        if dur <= REST_MAX_SEC:
                            asr = transcribe_segment(wav, lc)
                        else:
                            asr = transcribe_segment_batch(wav, lc)
                            stats["batch"] += 1
                        result = {
                            "transcript": asr.transcript,
                            "confidence": asr.confidence,
                            "language_code": asr.language_code,
                            "words": asr.words,
                            "asr_model": "saaras:v3",
                            "human_review_needed": asr.confidence < 0.75 or not asr.transcript,
                        }
                        stats["ok"] += 1
                        time.sleep(0.3)   # respect rate limits
                    except SarvamAPIError as e:
                        log.error("ASR error %s: %s", wav.name, e)
                        result = {"transcript": "", "confidence": 0.0, "asr_error": str(e), "human_review_needed": True}
                        stats["fail"] += 1

                out.write(json.dumps({**seg, **result}, ensure_ascii=False) + "\n")
                out.flush()
                p.advance(task)
    finally:
        out.close()

    log.info("✓ Transcribed: %d | Batch fallback: %d | Failed: %d", stats["ok"], stats["batch"], stats["fail"])


if __name__ == "__main__":
    main()
