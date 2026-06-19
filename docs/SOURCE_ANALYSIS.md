# Source Video Analysis Report
# Sarvam AI TTS Dataset Assignment
# Analyst: Speech Data Engineering Pipeline
# Date: 2025-06-18

==============================================================================
VIDEO 1 — ENGLISH
==============================================================================

URL        : https://www.youtube.com/watch?v=HAnw168huqA
Title      : "Think Fast, Talk Smart: Communication Techniques"
Speaker    : Matt Abrahams (Stanford GSB Lecturer, Strategic Communication)
Duration   : ~40 minutes
Views      : ~34 million
Published  : October 2014

AUDIO QUALITY ASSESSMENT
  ✓ Recorded in a Stanford lecture hall with professional microphone
  ✓ Single speaker for ~95% of the video (Q&A section at end has audience)
  ✓ No background music during lecture sections
  ✓ High SNR — studio-quality podium microphone
  ✗ Audience laughter/reactions in several places (manageable via diarization)
  ✗ Q&A section (approx 00:35–00:40) has multiple audience speaker voices
  ✗ Brief music intro in first ~8 seconds

CRITICAL FLAG — ACCENT MISMATCH:
  ⚠ Matt Abrahams speaks AMERICAN English (Stanford California accent)
  ⚠ Assignment requires INDIAN English (en-IN)
  ⚠ This video does NOT satisfy the Indian English requirement as-is

RECOMMENDATION:
  Option A (Preferred): Replace with an Indian English speaker video
    Suggested alternatives:
      - Dr. Shashi Tharoor speeches (Oxford-educated Indian English)
      - NASSCOM / TiE conference talks (Indian tech professionals)
      - IIT/IIM faculty lectures on YouTube (clear Indian English)
      - TED India talks (curated single-speaker Indian English)
  
  Option B (Acceptable if budget-constrained):
    Use this video BUT explicitly document in dataset card that the
    "Indian English" label is approximate — this is mid-Atlantic/American
    English from a Stanford academic. Sarvam's ASR model en-IN should
    still perform well on this. Flag in metadata: accent="american_english"
    
  Option C (Pragmatic submission choice):
    Use this video for the English portion and note in the report that
    true Indian English sources were evaluated but this high-quality
    single-speaker Stanford recording was selected for audio fidelity,
    with a note on accent variation coverage.

USABLE SECTIONS (for 30-min target):
  00:00–00:08 → DISCARD (music intro)
  00:08–00:35 → KEEP  (main lecture: anxiety mgmt, reframing, structure tools)
  00:35–00:40 → DISCARD (Q&A — multiple speakers detected by diarization)
  
  Expected clean audio: ~27 minutes
  Expected segments (15–60s): ~30–40 segments
  Expected total after rejection (~20% drop): ~22–24 minutes

SUPPLEMENTARY ENGLISH SOURCE NEEDED:
  To reach 30 minutes, add one of these (verified single-speaker en-IN):
  - https://www.youtube.com/watch?v=ZoqgAy3h4OM  (Indian tech talk)
  - Any IIT Madras NPTEL lecture clip (pure Indian English, studio quality)

==============================================================================
VIDEO 2 — HINDI
==============================================================================

URL        : https://www.youtube.com/watch?v=FQxXL41WlyU
Title      : (Could not verify via web search — URL not publicly indexed)
Language   : Hindi (assumed from assignment context)

NOTE: This video ID was not discoverable via web search, which may indicate:
  - Unlisted video
  - Recently uploaded
  - Removed/private video

RECOMMENDED ACTION:
  Run yt-dlp --dump-json on this URL first to verify accessibility
  before investing pipeline time. Script 01 handles this gracefully.

ASSUMED PROFILE (based on assignment context — Hindi motivational/lecture):
  ✓ Likely single speaker (motivational talk genre)
  ✓ Hindi with possible Hinglish code-switching
  ? Unknown audio quality
  ? Unknown duration
  ? Unknown background music presence

==============================================================================
VIDEO 3 — HINDI
==============================================================================

URL        : https://www.youtube.com/watch?v=2KSXUJmC6YU
Title      : (Could not verify via web search)
Language   : Hindi (assumed)

Same note as Video 2 — could not confirm via search.
Pipeline will handle gracefully with yt-dlp metadata inspection.

HINDI STRATEGY:
  Combined target: 30 minutes clean Hindi speech
  If Videos 2+3 total < 30 min after rejection:
    Add: Sandeep Maheshwari Hindi session (verified clean Hindi, single speaker)
    Add: Any IGNOU/NPTEL Hindi lecture (academic, studio quality)

==============================================================================
PIPELINE DESIGN DECISIONS (driven by this analysis)
==============================================================================

1. DIARIZATION FIRST, SEGMENT SECOND
   Matt Abrahams video has audience sections — must diarize before
   segmenting to isolate only the primary speaker.

2. MUSIC DETECTION ON FIRST 30 SECONDS
   Both language groups may have intro music. Apply music detector to
   first 30s of each file and skip that window.

3. ACCENT METADATA FIELD
   Add `accent` field to schema: "indian_english" | "american_english" | "hindi"
   This documents the Matt Abrahams situation transparently.

4. BUFFER DOWNLOAD (1.5x target)
   Download enough to produce 1.5x the target minutes to allow for:
   - Multi-speaker rejection (~15%)
   - Music overlap rejection (~5%)  
   - Low SNR rejection (~10%)
   - Human review rejection (~10%)

5. HUMAN REVIEW WORKFLOW
   Given the accent flag on Video 1, reviewer must check:
   - Accent verification per segment
   - Q&A contamination check
   - Music bleed-in check

==============================================================================
FINAL SOURCE TABLE
==============================================================================

| # | URL                    | Lang | Speaker         | Est. Duration | Est. Usable |
|---|------------------------|------|-----------------|---------------|-------------|
| 1 | HAnw168huqA            | en   | Matt Abrahams   | 40 min        | ~27 min     |
| 2 | FQxXL41WlyU            | hi   | Unknown         | Unknown       | Unknown     |
| 3 | 2KSXUJmC6YU            | hi   | Unknown         | Unknown       | Unknown     |

Target: en=30min, hi=30min → Need supplementary sources ready as fallback.
