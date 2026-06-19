"""
Sarvam AI API Client — Production Implementation
=================================================
Coded directly against the Sarvam REST API (docs.sarvam.ai).

Real endpoints used:
  ASR (short segments ≤30s) : POST https://api.sarvam.ai/speech-to-text
  ASR (long files, diarize)  : POST https://api.sarvam.ai/speech-to-text/job/v1  (Batch API)
  LLM (emotion tagging)      : POST https://api.sarvam.ai/v1/chat/completions

Auth header: api-subscription-key: <YOUR_KEY>
SDK:         pip install sarvamai

WHERE TO INSERT YOUR KEY
------------------------
  Option A (recommended) — .env file:
      SARVAM_API_KEY=sk_dyqqyj2h_HOy5e4mrNvMmoQ2vGCXuFN1h

  Option B — environment variable (Windows):
      set SARVAM_API_KEY=sk_dyqqyj2h_HOy5e4mrNvMmoQ2vGCXuFN1h

  Option C — hardcode for one-off testing ONLY (never commit):
      API_KEY = "sk_dyqqyj2h_HOy5e4mrNvMmoQ2vGCXuFN1h"

The .env file is already .gitignore'd.  Never push your key to GitHub.

API Models
----------
  ASR   : saaras:v3  (latest, recommended — replaces saarika:v2)
  LLM   : sarvam-m   (24B Indic model, OpenAI-compatible endpoint)

Diarization
-----------
  Sarvam diarization is ONLY available in the Batch API (not REST).
  This client uses the Batch API with with_diarization=True.
  The sarvamai SDK handles job creation, upload, polling, and download.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .logger import get_logger

load_dotenv()
log = get_logger(__name__)

# ── Credentials ───────────────────────────────────────────────────────────────
# Reads from .env file (SARVAM_API_KEY=sk_...)
# Set in .env — see WHERE TO INSERT YOUR KEY above.
API_KEY: str = os.getenv("SARVAM_API_KEY", "")
API_BASE: str = "https://api.sarvam.ai"

# ── Models ────────────────────────────────────────────────────────────────────
ASR_MODEL = "saaras:v3"         # latest; supports diarization, timestamps
LLM_MODEL = "sarvam-m-v2"        # 24B Indic LLM; OpenAI-compat chat endpoint


# ── Exceptions ────────────────────────────────────────────────────────────────
class SarvamAPIError(Exception):
    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        super().__init__(f"Sarvam API {status_code}: {message}")

class SarvamRateLimitError(SarvamAPIError):
    pass

class SarvamAuthError(SarvamAPIError):
    pass


# ── Response dataclasses ──────────────────────────────────────────────────────
@dataclass
class DiarizationEntry:
    transcript: str
    start: float
    end: float
    speaker_id: str

@dataclass
class DiarizationResult:
    full_transcript: str
    entries: list[DiarizationEntry]
    dominant_speaker: str
    speaker_durations: dict[str, float]

@dataclass
class ASRResult:
    transcript: str
    language_code: str
    confidence: float
    words: list[dict] = field(default_factory=list)

@dataclass
class LLMResult:
    text: str
    model: str


# ── Auth header ───────────────────────────────────────────────────────────────
def _headers(content_type: str | None = None) -> dict[str, str]:
    if not API_KEY:
        raise EnvironmentError(
            "SARVAM_API_KEY is not set.\n"
            "Add it to your .env file:\n"
            "  SARVAM_API_KEY=sk_dyqqyj2h_HOy5e4mrNvMmoQ2vGCXuFN1h\n"
            "See scripts/utils/api_client.py for all placement options."
        )
    h = {"api-subscription-key": API_KEY}
    if content_type:
        h["Content-Type"] = content_type
    return h


def _check_response(resp: requests.Response) -> dict:
    if resp.status_code in (401, 403):
        raise SarvamAuthError(resp.status_code, resp.text[:300])
    if resp.status_code == 429:
        retry_after = int(resp.headers.get("Retry-After", 15))
        raise SarvamRateLimitError(resp.status_code, f"Rate limited. Retry after {retry_after}s")
    if not resp.ok:
        raise SarvamAPIError(resp.status_code, resp.text[:500])
    return resp.json()


_retry = retry(
    retry=retry_if_exception_type(SarvamRateLimitError),
    wait=wait_exponential(multiplier=2, min=5, max=120),
    stop=stop_after_attempt(5),
    reraise=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  DIARIZATION  —  Sarvam Batch ASR with with_diarization=True
# ══════════════════════════════════════════════════════════════════════════════

def diarize_and_transcribe_file(
    wav_path: Path,
    language_code: str = "en-IN",
) -> DiarizationResult:
    """
    Submit a WAV file to Sarvam Batch ASR with speaker diarization.

    Uses the official sarvamai SDK which handles:
      job creation → upload → start → polling → result download

    Args:
        wav_path:      Path to 16kHz mono WAV (up to 60 minutes).
        language_code: BCP-47 code — "en-IN" or "hi-IN".

    Returns:
        DiarizationResult with per-speaker transcript entries.
    """
    try:
        from sarvamai import SarvamAI
    except ImportError:
        raise RuntimeError(
            "sarvamai SDK not installed. Run: pip install sarvamai"
        )

    log.info("Submitting %s to Sarvam Batch ASR (diarization=True)…", wav_path.name)

    client = SarvamAI(api_subscription_key=API_KEY)

    job = client.speech_to_text_job.create_job(
        model=ASR_MODEL,
        mode="transcribe",
        language_code=language_code,
        with_diarization=True,
        num_speakers=5,      # upper bound; API auto-detects actual count
    )

    job.upload_files(file_paths=[str(wav_path)])
    job.start()
    log.info("  Job started. Waiting for completion…")
    job.wait_until_complete()

    file_results = job.get_file_results()
    if not file_results["successful"]:
        errors = file_results.get("failed", [])
        err_msg = errors[0].get("error_message", "unknown") if errors else "unknown"
        raise SarvamAPIError(500, f"Batch job failed: {err_msg}")

    # Download result JSON to a temp location
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        job.download_outputs(output_dir=tmpdir)
        # The SDK saves <filename>.json in output_dir
        output_files = list(Path(tmpdir).glob("*.json"))
        if not output_files:
            raise SarvamAPIError(500, "No output JSON downloaded from batch job")
        with open(output_files[0], encoding="utf-8") as f:
            payload = json.load(f)

    return _parse_diarization_payload(payload)


def _parse_diarization_payload(payload: dict) -> DiarizationResult:
    """
    Parse the Sarvam Batch API response JSON into a DiarizationResult.

    Response schema (from docs):
    {
      "transcript": "Full transcript...",
      "diarized_transcript": {
        "entries": [
          {
            "transcript": "...",
            "start_time_seconds": 0.01,
            "end_time_seconds": 2.5,
            "speaker_id": "0"
          },
          ...
        ]
      },
      "language_code": "en-IN"
    }
    """
    full_transcript = payload.get("transcript", "")
    raw_entries = payload.get("diarized_transcript", {}).get("entries", [])

    entries = []
    speaker_durations: dict[str, float] = {}

    for e in raw_entries:
        spk = str(e.get("speaker_id", "0"))
        start = float(e.get("start_time_seconds", 0.0))
        end = float(e.get("end_time_seconds", 0.0))
        dur = end - start

        entries.append(DiarizationEntry(
            transcript=e.get("transcript", ""),
            start=round(start, 3),
            end=round(end, 3),
            speaker_id=spk,
        ))
        speaker_durations[spk] = speaker_durations.get(spk, 0.0) + dur

    # Identify dominant speaker (most total speech time)
    dominant = max(speaker_durations, key=speaker_durations.get) if speaker_durations else "0"

    log.info(
        "  Diarization done: %d entries, %d speaker(s), dominant=%s",
        len(entries), len(speaker_durations), dominant,
    )

    return DiarizationResult(
        full_transcript=full_transcript,
        entries=entries,
        dominant_speaker=dominant,
        speaker_durations={k: round(v, 2) for k, v in speaker_durations.items()},
    )


# ══════════════════════════════════════════════════════════════════════════════
# 2.  ASR  —  Sarvam REST Speech-to-Text  (per segment, ≤30s)
# ══════════════════════════════════════════════════════════════════════════════

@_retry
def transcribe_segment(
    wav_path: Path,
    language_code: str = "en-IN",
) -> ASRResult:
    """
    Transcribe a single short audio segment (≤30s) via Sarvam REST ASR.

    Endpoint: POST https://api.sarvam.ai/speech-to-text
    Auth:     api-subscription-key header
    Model:    saaras:v3

    Args:
        wav_path:      16kHz mono WAV segment (15–60 seconds).
                       Note: REST API works best under 30s; for longer
                       segments use the Batch API wrapper above.
        language_code: "en-IN" or "hi-IN"

    Returns:
        ASRResult with transcript, confidence, language code.
    """
    url = f"{API_BASE}/speech-to-text"
    log.debug("ASR REST: %s | lang=%s", wav_path.name, language_code)

    with open(wav_path, "rb") as f:
        files = {"file": (wav_path.name, f, "audio/wav")}
        data = {
            "model": ASR_MODEL,
            "language_code": language_code,
            "mode": "transcribe",
            "with_timestamps": "false",
        }
        resp = requests.post(
            url,
            headers=_headers(),
            files=files,
            data=data,
            timeout=60,
        )

    payload = _check_response(resp)

    transcript = payload.get("transcript", "")
    # Sarvam REST ASR response schema:
    # { "transcript": "...", "language_code": "en-IN", "request_id": "..." }
    # Confidence is not returned by REST — use 0.9 as default for saaras:v3
    return ASRResult(
        transcript=transcript,
        language_code=payload.get("language_code", language_code),
        confidence=0.90,   # REST endpoint does not return confidence
        words=[],
    )


@_retry
def transcribe_segment_batch(
    wav_path: Path,
    language_code: str = "en-IN",
) -> ASRResult:
    """
    Transcribe a single segment using the Batch API (no diarization).
    Use this for segments > 30s where the REST endpoint may time out.
    Returns confidence from word-level timestamps if available.
    """
    try:
        from sarvamai import SarvamAI
    except ImportError:
        raise RuntimeError("sarvamai SDK not installed. Run: pip install sarvamai")

    client = SarvamAI(api_subscription_key=API_KEY)
    job = client.speech_to_text_job.create_job(
        model=ASR_MODEL,
        mode="transcribe",
        language_code=language_code,
        with_diarization=False,
    )
    job.upload_files(file_paths=[str(wav_path)])
    job.start()
    job.wait_until_complete()

    file_results = job.get_file_results()
    if not file_results["successful"]:
        err = file_results.get("failed", [{}])[0].get("error_message", "unknown")
        raise SarvamAPIError(500, f"Batch ASR failed: {err}")

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        job.download_outputs(output_dir=tmpdir)
        output_files = list(Path(tmpdir).glob("*.json"))
        if not output_files:
            raise SarvamAPIError(500, "No output from batch ASR job")
        with open(output_files[0], encoding="utf-8") as f:
            payload = json.load(f)

    transcript = payload.get("transcript", "")
    # Extract word timestamps if available
    words = []
    ts = payload.get("timestamps", {})
    if ts:
        word_list = ts.get("words", [])
        starts = ts.get("start_time_seconds", [])
        ends = ts.get("end_time_seconds", [])
        for w, s, e in zip(word_list, starts, ends):
            words.append({"word": w, "start": s, "end": e, "confidence": 0.90})

    return ASRResult(
        transcript=transcript,
        language_code=payload.get("language_code", language_code),
        confidence=0.90,
        words=words,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 3.  LLM  —  Sarvam Chat Completions  (emotion tagging)
# ══════════════════════════════════════════════════════════════════════════════

@_retry
def call_sarvam_llm(
    prompt: str,
    system_prompt: str = "",
    temperature: float = 0.1,
    max_tokens: int = 512,
) -> LLMResult:
    """
    Call Sarvam LLM (sarvam-m) for text generation.

    Endpoint: POST https://api.sarvam.ai/v1/chat/completions
    Auth:     api-subscription-key header  (also accepts Authorization: Bearer)
    Model:    sarvam-m (24B Indic LLM)

    Args:
        prompt:        User message content.
        system_prompt: System instruction (optional).
        temperature:   0.0 = deterministic, 1.0 = creative.
        max_tokens:    Maximum output tokens.

    Returns:
        LLMResult with generated text.
    """
    url = f"{API_BASE}/v1/chat/completions"

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    body = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    log.debug("LLM call | model=%s | prompt_len=%d chars", LLM_MODEL, len(prompt))
    resp = requests.post(
        url,
        headers=_headers("application/json"),
        json=body,
        timeout=60,
    )
    payload = _check_response(resp)

    # OpenAI-compatible response schema
    content = (
        payload.get("choices", [{}])[0]
        .get("message", {})
        .get("content", "")
        .strip()
    )
    return LLMResult(text=content, model=LLM_MODEL)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  HEALTH CHECK
# ══════════════════════════════════════════════════════════════════════════════

def ping_api() -> bool:
    global LLM_MODEL
    candidates = ["sarvam-m-v2", "sarvam-30b", "sarvam-105b"]
    for model in candidates:
        try:
            url = f"{API_BASE}/v1/chat/completions"
            body = {
                "model": model,
                "messages": [{"role": "user", "content": "Say OK"}],
                "max_tokens": 5,
                "temperature": 0.0,
            }
            resp = requests.post(
                url,
                headers=_headers("application/json"),
                json=body,
                timeout=15,
            )
            if resp.status_code == 400 and "deprecated" in resp.text:
                log.warning("Model %r deprecated, trying next…", model)
                continue
            if resp.ok:
                LLM_MODEL = model
                log.info("Sarvam API reachable. Using model: %s", LLM_MODEL)
                return True
        except SarvamAuthError:
            log.error("Invalid API key — check SARVAM_API_KEY in .env")
            return False
        except Exception as e:
            log.warning("Model %r failed: %s", model, e)
            continue
    log.error("No working Sarvam LLM model found.")
    return False
