# Sarvam Indian TTS Dataset Pipeline

A production-quality pipeline for building a 60-minute (30 min Indian English +
30 min Hindi) single-speaker Text-to-Speech dataset using YouTube audio,
Sarvam AI APIs, and a human review workflow.

Built as part of the **Sarvam AI Data Engineering hiring assignment**.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

---

## Quick Start

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/sarvam-tts-dataset
cd sarvam-tts-dataset

# Install dependencies
pip install -r requirements.txt

# Configure credentials
copy .env.example .env      # Windows
# Edit .env: add SARVAM_API_KEY, HF_TOKEN, HF_DATASET_REPO

# Validate environment
python scripts/00_setup_env.py

# Run full pipeline (see Pipeline section below)
```

---

## Project Structure

```
sarvam-tts-dataset/
├── scripts/
│   ├── 00_setup_env.py             # Environment validation
│   ├── 01_download_audio.py        # yt-dlp YouTube download
│   ├── 02_convert_audio.py         # ffmpeg → 16kHz mono WAV
│   ├── 03_diarization.py           # Sarvam speaker diarization
│   ├── 04_segment_audio.py         # 15–60s segmentation + quality gates
│   ├── 05_asr_transcription.py     # Sarvam saarika:v2 ASR
│   ├── 06_emotion_tagging.py       # Sarvam LLM emotion labels
│   ├── 07_quality_scoring.py       # Composite quality score (0–100)
│   ├── 08_human_review.py          # Interactive CLI review workflow
│   ├── 09_build_metadata.py        # Final CSV + JSONL assembly
│   ├── 10_dataset_statistics.py    # Stats + visualisations
│   ├── 11_upload_huggingface.py    # HuggingFace Hub upload
│   └── utils/
│       ├── api_client.py           # Sarvam API wrapper (retry, typed)
│       ├── audio_utils.py          # SNR, VAD, music detection
│       ├── logger.py               # Rich console + file logging
│       └── schema.py               # Pydantic metadata schema
├── configs/
│   ├── sources.yaml                # YouTube source list + analysis
│   ├── pipeline.yaml               # All pipeline parameters
│   └── emotion_labels.yaml         # Emotion taxonomy definitions
├── data/
│   ├── raw/                        # Downloaded audio + manifest.jsonl
│   ├── processed/                  # 16kHz mono WAVs + diarization JSON
│   ├── segments/
│   │   ├── en/                     # English WAV segments
│   │   └── hi/                     # Hindi WAV segments
│   └── rejected/                   # Rejected segments (audit trail)
├── metadata/
│   ├── segments_raw.jsonl          # Post-segmentation
│   ├── segments_transcribed.jsonl  # Post-ASR
│   ├── segments_with_emotions.jsonl# Post-emotion tagging
│   ├── segments_quality_scored.jsonl # Post-scoring
│   ├── review_queue.csv            # Human review decisions
│   └── final_dataset.csv          # ← Final dataset metadata
├── reports/
│   ├── dataset_report_template.md  # Fill in and export as PDF
│   └── statistics/                 # Auto-generated plots + stats.json
├── tests/
│   ├── test_audio_utils.py
│   └── test_schema.py
├── docs/
│   └── SOURCE_ANALYSIS.md          # Pre-pipeline source video analysis
├── .env.example
├── requirements.txt
└── README.md
```

---

## Pipeline — Step by Step

### Prerequisites

| Tool | Install |
|------|---------|
| Python 3.10+ | https://www.python.org/downloads/ |
| ffmpeg | https://ffmpeg.org/download.html (add to PATH) |
| yt-dlp | `pip install yt-dlp` |
| Sarvam API key | https://sarvam.ai |
| HuggingFace token | https://huggingface.co/settings/tokens |

### Step 0 — Environment Check

```bash
python scripts/00_setup_env.py
```

Validates Python version, all packages, ffmpeg, yt-dlp, API keys, and
creates all required directories. Fix any ✗ items before continuing.

---

### Step 1 — Download Audio

```bash
python scripts/01_download_audio.py
```

Downloads best-quality audio from every source in `configs/sources.yaml`.
Writes `data/raw/manifest.jsonl` with download metadata.

**Options:**
```bash
python scripts/01_download_audio.py --dry-run          # inspect only
python scripts/01_download_audio.py --lang hi           # Hindi only
python scripts/01_download_audio.py --force            # re-download
```

**What to check:** Look for `preflight_fail` entries in the log. If the Hindi
videos are inaccessible, add fallback sources to `configs/sources.yaml`
and re-run.

---

### Step 2 — Convert to WAV

```bash
python scripts/02_convert_audio.py
```

Converts all downloaded audio to **16 kHz mono 16-bit PCM WAV**.
Automatically trims 8-second music intro from `HAnw168huqA`.

**Options:**
```bash
python scripts/02_convert_audio.py --force
python scripts/02_convert_audio.py --video-id HAnw168huqA
```

---

### Step 3 — Speaker Diarization

```bash
python scripts/03_diarization.py
```

Identifies all speakers in each WAV using the Sarvam API. Retains only the
**dominant speaker's segments**. Flags files where the dominant speaker
has < 60% of the audio (these are marked `multi_speaker_flag: true`).

**Options:**
```bash
python scripts/03_diarization.py --skip-api    # mock output for testing
python scripts/03_diarization.py --video-id HAnw168huqA
```

**What to check:** For `HAnw168huqA`, the Q&A section (~35–40 min) should be
filtered out here. Review `data/processed/HAnw168huqA_diarization.json`.

---

### Step 4 — Segment Audio

```bash
python scripts/04_segment_audio.py
```

Produces individual **15–60 second WAV clips** from dominant-speaker segments.
Applies quality gates:
- SNR ≥ 15 dB
- Speech ratio ≥ 65%
- Music detection (rejected if flagged)
- Duration [15s, 60s]

Saves accepted clips to `data/segments/{en,hi}/`.
Rejected clips go to `data/rejected/` (preserved for audit).

---

### Step 5 — ASR Transcription

```bash
python scripts/05_asr_transcription.py
```

Transcribes every accepted segment using **Sarvam saarika:v2**.
- `en-IN` for English segments
- `hi-IN` for Hindi segments

Runs self-consistency check on 10% of segments (runs ASR twice, flags
if WER between runs > 15%).

**Options:**
```bash
python scripts/05_asr_transcription.py --skip-api    # mock transcripts
python scripts/05_asr_transcription.py --lang hi
```

---

### Step 6 — Emotion Tagging

```bash
python scripts/06_emotion_tagging.py
```

Batches 10 transcripts per LLM call to **Sarvam sarvam-2b-it**.
Assigns labels from the 8-label taxonomy:
`neutral | informative | expressive | emphatic | calm | energetic | formal | conversational`

Falls back to rule-based tagger if the LLM call fails.

**Options:**
```bash
python scripts/06_emotion_tagging.py --skip-api       # rule-based only
python scripts/06_emotion_tagging.py --batch-size 5
```

---

### Step 7 — Quality Scoring

```bash
python scripts/07_quality_scoring.py
```

Computes a **0–100 composite score** for every segment.
Rejects segments below the minimum threshold (default: 55).

**Options:**
```bash
python scripts/07_quality_scoring.py --min-score 60
python scripts/07_quality_scoring.py --dry-run    # score without rejection
```

---

### Step 8 — Human Review

```bash
python scripts/08_human_review.py --reviewer YOUR_NAME
```

Interactive CLI review. For each segment:
1. Displays metadata (duration, SNR, confidence, emotion)
2. Shows transcript
3. Plays WAV (Windows default media player)
4. You choose: **[A]pprove | [E]dit transcript | [R]eject | [S]kip**

Review **low-quality segments first** (default sort order) to maximise impact.

**Options:**
```bash
python scripts/08_human_review.py --lang hi --max-segments 50
python scripts/08_human_review.py --sort score_desc    # high quality first
```

**Tip:** Review at least 30% of segments for a credible `human_reviewed` rate.

---

### Step 9 — Build Final Metadata

```bash
python scripts/09_build_metadata.py
```

Merges all pipeline stages → `metadata/final_dataset.csv`.
- Applies human review decisions (corrections override ASR transcripts)
- Validates every row against the Pydantic schema
- Writes `metadata/segments_en.jsonl` and `metadata/segments_hi.jsonl`

---

### Step 10 — Generate Statistics

```bash
python scripts/10_dataset_statistics.py
```

Produces:
- Console statistics table
- `reports/statistics/duration_distribution.png`
- `reports/statistics/emotion_distribution.png`
- `reports/statistics/quality_score_distribution.png`
- `reports/statistics/language_breakdown.png`
- `reports/statistics/dataset_stats.json`

**Check target compliance output** — warns if English or Hindi is below 30 min.

---

### Step 11 — Upload to HuggingFace

```bash
python scripts/11_upload_huggingface.py
```

Pushes the dataset (WAV files + metadata) to HuggingFace Hub.
Auto-generates the dataset card from statistics.

**Options:**
```bash
python scripts/11_upload_huggingface.py --dry-run    # validate only
python scripts/11_upload_huggingface.py --private    # private repo
```

---

## Source Videos

| # | URL | Language | Speaker | Notes |
|---|-----|----------|---------|-------|
| 1 | [HAnw168huqA](https://youtube.com/watch?v=HAnw168huqA) | English | Matt Abrahams (Stanford) | American English accent; see `docs/SOURCE_ANALYSIS.md` |
| 2 | [FQxXL41WlyU](https://youtube.com/watch?v=FQxXL41WlyU) | Hindi | TBD | Verify accessibility before running |
| 3 | [2KSXUJmC6YU](https://youtube.com/watch?v=2KSXUJmC6YU) | Hindi | TBD | Verify accessibility before running |

> See `docs/SOURCE_ANALYSIS.md` for full pre-pipeline source analysis including
> known issues, section recommendations, and fallback options.

---

## Metadata Schema

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{lang}_spk{N}_{hash}_{idx}` |
| `audio_path` | string | Relative WAV path |
| `transcript` | string | Verbatim (human-corrected if reviewed) |
| `language` | enum | `en` or `hi` |
| `emotion` | string | e.g. `informative+emphatic` |
| `duration` | float | Seconds [15, 60] |
| `confidence` | float | ASR confidence [0, 1] |
| `source_url` | string | YouTube URL |
| `human_reviewed` | bool | Human-verified flag |
| `snr_db` | float | Signal-to-noise ratio (dB) |
| `speech_ratio` | float | VAD speech fraction [0, 1] |
| `quality_score` | float | Composite score [0, 100] |
| `speaker_id` | string | Opaque speaker ID |
| `genre` | string | lecture / speech / podcast |
| `accent` | string | indian_english / american_english / hindi_standard |

---

## Configuration

All pipeline parameters are in `configs/pipeline.yaml`. Key settings:

```yaml
segmentation:
  min_duration_sec: 15.0
  max_duration_sec: 60.0

quality:
  min_snr_db: 15.0
  min_confidence: 0.75
  min_speech_ratio: 0.65

targets:
  english_minutes: 30
  hindi_minutes: 30
```

---

## Testing

```bash
pytest tests/ -v
pytest tests/ -v --cov=scripts/utils --cov-report=term-missing
```

---

## Environment Variables

Copy `.env.example` to `.env` and fill in:

```
SARVAM_API_KEY=your_sarvam_api_key
HF_TOKEN=your_huggingface_write_token
HF_DATASET_REPO=your-username/sarvam-tts-dataset
```

---

## License

- Code: MIT
- Dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
