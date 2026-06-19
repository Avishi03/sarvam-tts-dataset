# Complete Pipeline Run Commands
# Sarvam TTS Dataset — Windows Environment

## One-Time Setup

```bat
REM 1. Clone repo
git clone https://github.com/YOUR_USERNAME/sarvam-tts-dataset
cd sarvam-tts-dataset

REM 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

REM 3. Install all dependencies
pip install -r requirements.txt

REM 4. Install ffmpeg (if not already installed)
REM    Download from https://ffmpeg.org/download.html
REM    Extract and add bin\ folder to Windows PATH

REM 5. Configure credentials — EDIT THIS FILE
copy .env.example .env
notepad .env
```

### What to put in .env

```
SARVAM_API_KEY=sk_dyqqyj2h_HOy5e4mrNvMmoQ2vGCXuFN1h
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
HF_DATASET_REPO=your-huggingface-username/sarvam-tts-dataset
LOG_LEVEL=INFO
LOG_DIR=logs
```

Your Sarvam key is already filled in above. Only HF_TOKEN and HF_DATASET_REPO need to be added.

---

## Step-by-Step Commands

### Step 0 — Validate Environment
```bat
python scripts/00_setup_env.py
```
All items must show ✓. Fix any ✗ before continuing.

---

### Step 1 — Download Audio
```bat
python scripts/01_download_audio.py
```
Downloads HAnw168huqA (English), FQxXL41WlyU (Hindi), 2KSXUJmC6YU (Hindi).

If a Hindi video fails (preflight_fail in logs):
```bat
REM Edit configs/sources.yaml, set fallback_enabled: true for spk_hi_003
REM Then re-run:
python scripts/01_download_audio.py
```

Check output:
```bat
type data\raw\manifest.jsonl
```

---

### Step 2 — Convert to WAV
```bat
python scripts/02_convert_audio.py
```
Produces 16kHz mono WAV in data\processed\
Auto-skips 8s music intro on HAnw168huqA.

Verify:
```bat
dir data\processed\*.wav
```

---

### Step 3 — Diarization (Sarvam Batch API)
```bat
python scripts/03_diarization.py
```
Calls Sarvam Batch ASR (saaras:v3, with_diarization=True).
Each video is one API job. Jobs poll every ~30s. Expect 5-15 min per video.

For faster testing without API:
```bat
python scripts/03_diarization.py --skip-api
```

Check output:
```bat
type data\processed\HAnw168huqA_diarization.json
```

---

### Step 4 — Segment Audio
```bat
python scripts/04_segment_audio.py
```
Produces 15-60s WAV clips in data\segments\en\ and data\segments\hi\

Check counts:
```bat
dir data\segments\en\*.wav | find /c ".wav"
dir data\segments\hi\*.wav | find /c ".wav"
```

---

### Step 5 — ASR Transcription (Sarvam saaras:v3)
```bat
python scripts/05_asr_transcription.py
```
- Segments <=30s → REST API (fast)
- Segments >30s  → Batch API (automatic fallback)

For Hindi only:
```bat
python scripts/05_asr_transcription.py --lang hi
```

For testing without API:
```bat
python scripts/05_asr_transcription.py --skip-api
```

---

### Step 6 — Emotion Tagging (sarvam-m LLM)
```bat
python scripts/06_emotion_tagging.py
```
Sends 10 transcripts per LLM call. Expects JSON output.
Falls back to rule-based tagger if LLM fails.

---

### Step 7 — Quality Scoring
```bat
python scripts/07_quality_scoring.py
```
Default threshold: 55/100. Raise it for higher quality:
```bat
python scripts/07_quality_scoring.py --min-score 65
```

---

### Step 8 — Human Review (Interactive)
```bat
python scripts/08_human_review.py --reviewer YOUR_NAME
```
Review at least 30-40 segments.
Controls: A=Approve, E=Edit transcript, R=Reject, S=Skip, Q=Quit

Hindi first:
```bat
python scripts/08_human_review.py --lang hi --reviewer YOUR_NAME --max-segments 40
```

---

### Step 9 — Build Final Metadata
```bat
python scripts/09_build_metadata.py
```
Produces metadata\final_dataset.csv — the master dataset file.

---

### Step 10 — Statistics
```bat
python scripts/10_dataset_statistics.py
```
Produces plots in reports\statistics\ and prints compliance table.
Must show: English ≥30 min, Hindi ≥30 min.

---

### Step 11 — Upload to HuggingFace
```bat
REM Dry run first
python scripts/11_upload_huggingface.py --dry-run

REM Then real upload
python scripts/11_upload_huggingface.py
```

---

### Run Tests
```bat
pytest tests/ -v
```

---

## Full Pipeline (One Block)
```bat
python scripts/00_setup_env.py && ^
python scripts/01_download_audio.py && ^
python scripts/02_convert_audio.py && ^
python scripts/03_diarization.py && ^
python scripts/04_segment_audio.py && ^
python scripts/05_asr_transcription.py && ^
python scripts/06_emotion_tagging.py && ^
python scripts/07_quality_scoring.py && ^
python scripts/08_human_review.py --reviewer YOUR_NAME && ^
python scripts/09_build_metadata.py && ^
python scripts/10_dataset_statistics.py && ^
python scripts/11_upload_huggingface.py
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `SARVAM_API_KEY not set` | Check .env file exists and key is filled in |
| `preflight_fail` for Hindi videos | Set fallback_enabled: true in configs/sources.yaml |
| `sarvamai not found` | Run: pip install sarvamai |
| `ffmpeg not found` | Add ffmpeg\bin to Windows PATH, restart terminal |
| Batch job stuck polling | Check Sarvam dashboard for job status |
| English < 30 min | Fallback source ZoqgAy3h4OM already in sources.yaml |
| Hindi < 30 min | Enable spk_hi_003 fallback in sources.yaml |
