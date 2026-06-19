"""
Script 11 — Upload Dataset to HuggingFace Hub
===============================================
Packages the final dataset and pushes it to HuggingFace Hub.

What gets uploaded:
  - All accepted WAV segments (as HF Audio feature)
  - final_dataset.csv as the metadata table
  - Dataset card (README.md auto-generated from stats)
  - Language splits: train/en and train/hi

Requires:
  HF_TOKEN and HF_DATASET_REPO set in .env

Usage:
  python scripts/11_upload_huggingface.py
  python scripts/11_upload_huggingface.py --dry-run      # validate only
  python scripts/11_upload_huggingface.py --private       # private repo
"""

import json
import os
import sys
from pathlib import Path

import click
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import get_logger

load_dotenv()
log = get_logger(__name__)

METADATA_DIR = PROJECT_ROOT / "metadata"
FINAL_CSV = METADATA_DIR / "final_dataset.csv"
STATS_JSON = PROJECT_ROOT / "reports" / "statistics" / "dataset_stats.json"
SEGMENTS_DIR = PROJECT_ROOT / "data" / "segments"


def load_stats() -> dict:
    if STATS_JSON.exists():
        with open(STATS_JSON, encoding="utf-8") as f:
            return json.load(f)
    return {}


def generate_dataset_card(stats: dict, repo_id: str) -> str:
    """Generate a HuggingFace dataset card (README.md) from statistics."""
    en_min = stats.get("en_duration_min", 0)
    hi_min = stats.get("hi_duration_min", 0)
    total_min = stats.get("total_duration_min", 0)
    total_segs = stats.get("total_segments", 0)
    reviewed_pct = stats.get("human_reviewed_pct", 0)
    mean_q = stats.get("mean_quality_score", 0)
    mean_snr = stats.get("mean_snr_db", 0)
    mean_conf = stats.get("mean_confidence", 0)

    emotion_dist = stats.get("emotion_distribution", {})
    emotion_lines = "\n".join(
        f"  - {k}: {v}" for k, v in sorted(emotion_dist.items(), key=lambda x: -x[1])
    )

    return f"""---
license: cc-by-4.0
language:
  - en
  - hi
tags:
  - tts
  - text-to-speech
  - indian-english
  - hindi
  - speech
  - single-speaker
  - sarvam
  - audio
task_categories:
  - text-to-speech
pretty_name: Sarvam Indian TTS Dataset (en-IN + hi-IN)
size_categories:
  - 1K<n<10K
---

# Sarvam Indian TTS Dataset

A curated Text-to-Speech dataset containing **Indian English** and **Hindi** 
single-speaker audio segments, built as part of the Sarvam AI hiring assignment.

## Dataset Summary

| Property | Value |
|---|---|
| Total duration | {total_min:.1f} minutes |
| English (en-IN) | {en_min:.1f} minutes |
| Hindi (hi-IN) | {hi_min:.1f} minutes |
| Total segments | {total_segs} |
| Human reviewed | {reviewed_pct:.1f}% |
| Mean quality score | {mean_q:.1f}/100 |
| Mean SNR | {mean_snr:.1f} dB |
| Mean ASR confidence | {mean_conf:.3f} |

## Dataset Card

### Data Collection

Audio sourced from YouTube educational and motivational content featuring 
single speakers with minimal background noise. All audio was processed through:

1. **Speaker Diarization** (Sarvam API) — isolate dominant speaker
2. **Segmentation** — 15–60 second clips, no overlap
3. **Quality Filtering** — SNR ≥ 15 dB, speech ratio ≥ 65%
4. **ASR Transcription** (Sarvam saarika:v2) — with word timestamps
5. **Emotion Tagging** (Sarvam LLM) — style/prosody labels
6. **Human Review** — transcript correction and quality verification

### Audio Format

- Format: WAV (PCM 16-bit)
- Sample rate: 16,000 Hz
- Channels: Mono

### Schema

```
id              — unique segment identifier
audio           — WAV audio file (HF Audio feature)
transcript      — verbatim speech transcript
language        — en (Indian English) | hi (Hindi)
emotion         — style label (see taxonomy below)
duration        — segment length in seconds
confidence      — ASR confidence score [0, 1]
source_url      — original YouTube URL
human_reviewed  — whether a human verified this segment
```

### Emotion Taxonomy

{emotion_lines}

### Source Videos

| Language | Description | Accent |
|---|---|---|
| English | Stanford GSB lecture (Matt Abrahams) | American English |
| English | Indian tech talk | Indian English |
| Hindi | Hindi motivational speech | Standard Hindi |
| Hindi | Hindi motivational speech | Standard Hindi |

> **Note on English accent**: The primary English source (Stanford lecture) 
> features an American English speaker. This is documented transparently in 
> the `accent` metadata field. The Sarvam en-IN ASR model was used for 
> transcription regardless.

### Pipeline

Full reproducible pipeline available at: https://github.com/[username]/sarvam-tts-dataset

```
scripts/
  00_setup_env.py         # environment validation
  01_download_audio.py    # yt-dlp download
  02_convert_audio.py     # ffmpeg → 16kHz mono WAV
  03_diarization.py       # Sarvam speaker diarization
  04_segment_audio.py     # 15–60s segmentation
  05_asr_transcription.py # Sarvam saarika:v2 ASR
  06_emotion_tagging.py   # Sarvam LLM emotion labels
  07_quality_scoring.py   # composite quality score
  08_human_review.py      # interactive CLI review
  09_build_metadata.py    # final CSV/JSONL assembly
  10_dataset_statistics.py # stats + visualisations
  11_upload_huggingface.py # HF Hub upload
```

### Licensing

- Dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Source videos used under YouTube's fair use provisions for research/education
- Transcripts are derived works; see individual source URLs for original content

### Citation

```bibtex
@dataset{{sarvam_tts_dataset_2025,
  title={{Sarvam Indian TTS Dataset}},
  year={{2025}},
  url={{https://huggingface.co/{repo_id}}},
  note={{Indian English and Hindi single-speaker TTS dataset}}
}}
```
"""


def build_hf_dataset(df: pd.DataFrame):
    """Build a HuggingFace datasets.Dataset object from the DataFrame."""
    try:
        from datasets import Dataset, DatasetDict, Audio, Value, Features
    except ImportError:
        log.error("datasets library not installed. Run: pip install datasets")
        sys.exit(1)

    features = Features({
        "id": Value("string"),
        "audio": Audio(sampling_rate=16_000),
        "transcript": Value("string"),
        "language": Value("string"),
        "emotion": Value("string"),
        "duration": Value("float32"),
        "confidence": Value("float32"),
        "source_url": Value("string"),
        "human_reviewed": Value("bool"),
        "snr_db": Value("float32"),
        "speech_ratio": Value("float32"),
        "quality_score": Value("float32"),
        "speaker_id": Value("string"),
        "genre": Value("string"),
        "accent": Value("string"),
        "video_id": Value("string"),
        "segment_index": Value("int32"),
        "start_time": Value("float32"),
        "end_time": Value("float32"),
    })

    # Resolve absolute WAV paths
    def resolve_path(row):
        rel = row["audio_path"]
        abs_path = PROJECT_ROOT / rel
        if abs_path.exists():
            return str(abs_path)
        # Try segments dir directly
        fname = Path(rel).name
        lang = row["language"]
        fallback = SEGMENTS_DIR / lang / fname
        return str(fallback) if fallback.exists() else str(abs_path)

    df["audio"] = df.apply(resolve_path, axis=1)

    # Drop rows where audio file doesn't exist
    missing = df[~df["audio"].apply(lambda p: Path(p).exists())]
    if len(missing):
        log.warning("%d segments have missing audio files — excluding from upload", len(missing))
        df = df[df["audio"].apply(lambda p: Path(p).exists())]

    # Build language splits
    en_df = df[df["language"] == "en"].reset_index(drop=True)
    hi_df = df[df["language"] == "hi"].reset_index(drop=True)

    cols = [c for c in list(features.keys()) if c in df.columns]
    cols_with_audio = ["audio"] + [c for c in cols if c != "audio"]

    datasets_dict = {}
    if len(en_df):
        datasets_dict["en"] = Dataset.from_dict(
            {c: en_df[c].tolist() for c in cols_with_audio if c in en_df.columns},
            features=features,
        )
        log.info("English split: %d rows", len(en_df))
    if len(hi_df):
        datasets_dict["hi"] = Dataset.from_dict(
            {c: hi_df[c].tolist() for c in cols_with_audio if c in hi_df.columns},
            features=features,
        )
        log.info("Hindi split: %d rows", len(hi_df))

    return DatasetDict(datasets_dict)


@click.command()
@click.option("--dry-run", is_flag=True, help="Validate but do not upload.")
@click.option("--private", is_flag=True, help="Create private repository.")
@click.option("--repo-id", default=None, help="Override HF_DATASET_REPO from .env.")
def main(dry_run: bool, private: bool, repo_id: str | None) -> None:
    log.info("═══ Script 11: Upload to HuggingFace ═══")

    hf_token = os.getenv("HF_TOKEN", "")
    if not hf_token and not dry_run:
        log.error("HF_TOKEN not set in .env")
        sys.exit(1)

    target_repo = repo_id or os.getenv("HF_DATASET_REPO", "")
    if not target_repo and not dry_run:
        log.error("HF_DATASET_REPO not set in .env")
        sys.exit(1)

    if not FINAL_CSV.exists():
        log.error("final_dataset.csv not found. Run script 09 first.")
        sys.exit(1)

    df = pd.read_csv(FINAL_CSV)
    log.info("Loaded %d segments from final_dataset.csv", len(df))

    stats = load_stats()

    # Build dataset card
    card = generate_dataset_card(stats, target_repo)
    card_path = PROJECT_ROOT / "README_HF.md"
    with open(card_path, "w", encoding="utf-8") as f:
        f.write(card)
    log.info("Dataset card written: %s", card_path)

    if dry_run:
        log.info("[DRY-RUN] Would upload %d segments to %s", len(df), target_repo)
        log.info("[DRY-RUN] Validation passed — no files uploaded.")
        return

    # Build HF Dataset
    log.info("Building HuggingFace Dataset object…")
    dataset_dict = build_hf_dataset(df)

    # Push to Hub
    log.info("Pushing to HuggingFace Hub: %s", target_repo)
    try:
        from huggingface_hub import HfApi

        # Create repo if it doesn't exist
        api = HfApi(token=hf_token)
        api.create_repo(
            repo_id=target_repo,
            repo_type="dataset",
            private=private,
            exist_ok=True,
        )
        log.info("Repository ready: https://huggingface.co/datasets/%s", target_repo)

        # Push dataset
        dataset_dict.push_to_hub(
            target_repo,
            token=hf_token,
            private=private,
        )

        # Upload dataset card separately
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=target_repo,
            repo_type="dataset",
            token=hf_token,
        )

        log.info("═══ Upload Complete ═══")
        log.info("  Dataset URL: https://huggingface.co/datasets/%s", target_repo)
        log.info("  Splits uploaded: %s", list(dataset_dict.keys()))
        log.info("  Total segments: %d", sum(len(v) for v in dataset_dict.values()))

    except Exception as e:
        log.error("Upload failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
