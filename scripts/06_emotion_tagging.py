"""
Script 06 — Emotion Tagging via Sarvam LLM (sarvam-m)
=======================================================
Real endpoint: POST https://api.sarvam.ai/v1/chat/completions
Model: sarvam-m (24B Indic LLM, OpenAI-compatible)

Batches 10 transcripts per call, expects JSON output.

Usage:
  python scripts/06_emotion_tagging.py
  python scripts/06_emotion_tagging.py --skip-api     # rule-based fallback
  python scripts/06_emotion_tagging.py --batch-size 5
"""

import json
import sys
import time
from pathlib import Path

import click

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import get_logger
from scripts.utils.api_client import call_sarvam_llm, SarvamAPIError

log = get_logger(__name__)

METADATA_DIR = PROJECT_ROOT / "metadata"
TRANSCRIBED = METADATA_DIR / "segments_transcribed.jsonl"
EMOTIONS_OUT = METADATA_DIR / "segments_with_emotions.jsonl"

ALLOWED = {"neutral","informative","expressive","emphatic","calm","energetic","formal","conversational"}

SYSTEM_PROMPT = """You are a speech prosody annotator for a Text-to-Speech dataset.
Assign emotion/style labels to speech transcripts.
Respond ONLY with valid JSON. No markdown. No explanation."""

USER_TEMPLATE = """Label each transcript with 1 or 2 styles (joined by "+", primary first).

ALLOWED LABELS:
neutral | informative | expressive | emphatic | calm | energetic | formal | conversational

Return exactly:
{{"results": [{{"id": 0, "emotion": "label"}}, ...]}}

TRANSCRIPTS:
{block}"""


def load_transcribed() -> list[dict]:
    if not TRANSCRIBED.exists():
        log.error("segments_transcribed.jsonl not found. Run script 05 first.")
        sys.exit(1)
    out = []
    with open(TRANSCRIBED, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line.strip())
            if r.get("transcript"):
                out.append(r)
    return out


def load_done() -> set[str]:
    done = set()
    if EMOTIONS_OUT.exists():
        with open(EMOTIONS_OUT, encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line.strip()).get("wav_path", ""))
    return done


def validate_emotion(v: str) -> str:
    parts = [p.strip() for p in v.lower().split("+")]
    valid = [p for p in parts if p in ALLOWED]
    return "+".join(valid[:2]) if valid else "neutral"


def rule_based(transcript: str, language: str) -> str:
    t = transcript.lower()
    w = len(t.split())
    if w < 8:
        return "neutral"
    emphatic_words = ["must","critical","never","always","absolutely","ज़रूरी","बिल्कुल"]
    if any(x in t for x in emphatic_words):
        return "emphatic"
    formal_words = ["therefore","furthermore","according to","research","इसलिए","अनुसार"]
    if any(x in t for x in formal_words):
        return "informative"
    energetic_words = ["amazing","incredible","fantastic","शानदार","अद्भुत","जबरदस्त"]
    if any(x in t for x in energetic_words):
        return "energetic"
    return "conversational" if w < 25 else "informative"


def parse_llm(raw: str, n: int) -> dict[int, str]:
    try:
        cleaned = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        data = json.loads(cleaned)
        return {item["id"]: validate_emotion(item.get("emotion", "neutral"))
                for item in data.get("results", [])}
    except Exception as e:
        log.warning("LLM parse error: %s | raw=%s", e, raw[:150])
        return {}


@click.command()
@click.option("--batch-size", default=10)
@click.option("--skip-api", is_flag=True)
@click.option("--force", is_flag=True)
def main(batch_size, skip_api, force):
    log.info("═══ Script 06: Emotion Tagging (sarvam-m) ═══")
    records = load_transcribed()
    done = set() if force else load_done()
    todo = [r for r in records if r.get("wav_path", "") not in done]
    log.info("To tag: %d segments", len(todo))

    batches = [todo[i:i+batch_size] for i in range(0, len(todo), batch_size)]
    stats = {"llm": 0, "fallback": 0}
    out = open(EMOTIONS_OUT, "a", encoding="utf-8")

    try:
        for bi, batch in enumerate(batches):
            log.info("Batch %d/%d", bi+1, len(batches))
            emotion_map: dict[int, str] = {}

            if not skip_api:
                lines = [f'[{i}] ({("Hindi" if r["language"]=="hi" else "English")}): "{r["transcript"]}"'
                         for i, r in enumerate(batch)]
                prompt = USER_TEMPLATE.format(block="\n".join(lines))
                try:
                    result = call_sarvam_llm(prompt, system_prompt=SYSTEM_PROMPT, temperature=0.05)
                    emotion_map = parse_llm(result.text, len(batch))
                except SarvamAPIError as e:
                    log.warning("LLM error on batch %d: %s — using rule-based", bi, e)

            for i, rec in enumerate(batch):
                if i in emotion_map and not skip_api:
                    emotion = emotion_map[i]
                    src = "llm"
                    stats["llm"] += 1
                else:
                    emotion = rule_based(rec.get("transcript", ""), rec.get("language", "en"))
                    src = "rule_based"
                    stats["fallback"] += 1
                out.write(json.dumps({**rec, "emotion": emotion, "emotion_source": src}, ensure_ascii=False) + "\n")
                out.flush()

            if not skip_api and bi < len(batches) - 1:
                time.sleep(1.0)
    finally:
        out.close()

    log.info("✓ LLM-tagged: %d | Rule-based: %d", stats["llm"], stats["fallback"])


if __name__ == "__main__":
    main()
