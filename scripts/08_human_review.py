"""
Script 08 — Human Review Workflow (Interactive CLI)
=====================================================
Presents segments to a human reviewer one-by-one via the terminal.
The reviewer listens to each clip (Windows: plays via default media player),
reads the transcript, and makes a decision:

  [A] Approve     — segment is clean, transcript is correct
  [E] Edit        — fix the transcript, then approve
  [R] Reject      — segment fails quality (specify reason)
  [S] Skip        — defer to next reviewer
  [Q] Quit        — save progress and exit

Reviewer decisions are written to metadata/review_queue.csv and
merged back into the quality-scored JSONL.

Prioritisation: segments are reviewed in ascending quality score order
(most uncertain first), then by language.

Usage:
  python scripts/08_human_review.py
  python scripts/08_human_review.py --lang hi          # Hindi first
  python scripts/08_human_review.py --min-score 50     # review low-score only
  python scripts/08_human_review.py --max-segments 50  # review N segments
  python scripts/08_human_review.py --reviewer alice   # tag reviewer name
"""

import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import get_logger

log = get_logger(__name__)
console = Console()

METADATA_DIR = PROJECT_ROOT / "metadata"
SCORED_IN = METADATA_DIR / "segments_quality_scored.jsonl"
REVIEW_CSV = METADATA_DIR / "review_queue.csv"
REVIEWED_OUT = METADATA_DIR / "segments_reviewed.jsonl"

REVIEW_CSV_HEADERS = [
    "segment_id", "wav_path", "language", "transcript",
    "quality_score", "emotion", "decision", "corrected_transcript",
    "rejection_reason", "reviewer", "reviewed_at",
]

REJECT_REASONS = [
    "audio_noise",
    "music_bleed",
    "multiple_speakers",
    "inaudible_speech",
    "wrong_language",
    "incorrect_transcript_unfixable",
    "too_short_in_practice",
    "other",
]


def play_audio_windows(wav_path: Path) -> None:
    """Play WAV file using Windows default media player (non-blocking)."""
    try:
        os.startfile(str(wav_path))
    except AttributeError:
        # Linux/Mac fallback
        try:
            subprocess.Popen(["aplay", str(wav_path)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            console.print("[yellow]Could not auto-play audio. Play manually: "
                          f"{wav_path}[/yellow]")


def load_scored_segments(min_score: float | None) -> list[dict]:
    if not SCORED_IN.exists():
        log.error("segments_quality_scored.jsonl not found. Run script 07 first.")
        sys.exit(1)
    records = []
    with open(SCORED_IN, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line.strip())
            if r.get("final_accepted"):
                records.append(r)
    if min_score is not None:
        records = [r for r in records if r.get("quality_score", 100) >= min_score]
    return records


def load_already_reviewed() -> set[str]:
    reviewed = set()
    if REVIEW_CSV.exists():
        with open(REVIEW_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                reviewed.add(row["wav_path"])
    return reviewed


def append_review(row: dict) -> None:
    write_header = not REVIEW_CSV.exists()
    with open(REVIEW_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_CSV_HEADERS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def show_segment_panel(rec: dict, index: int, total: int) -> None:
    lang_label = "🇬🇧 English" if rec.get("language") == "en" else "🇮🇳 Hindi"
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_row("[dim]Segment ID[/dim]",   rec.get("id", rec.get("wav_path", "?")[-40:]))
    table.add_row("[dim]Language[/dim]",     lang_label)
    table.add_row("[dim]Duration[/dim]",     f"{rec.get('duration', 0):.1f}s")
    table.add_row("[dim]Quality Score[/dim]", f"{rec.get('quality_score', 0):.1f}/100")
    table.add_row("[dim]SNR[/dim]",          f"{rec.get('snr_db', 0):.1f} dB")
    table.add_row("[dim]ASR Confidence[/dim]", f"{rec.get('confidence', 0):.2f}")
    table.add_row("[dim]Emotion[/dim]",      rec.get("emotion", "N/A"))
    table.add_row("[dim]Source URL[/dim]",   rec.get("source_url", "N/A")[:60])

    console.print(Panel(
        table,
        title=f"[bold cyan]Segment {index}/{total}[/bold cyan]",
        border_style="cyan"
    ))
    console.print(Panel(
        f"[bold yellow]{rec.get('transcript', '(no transcript)')}[/bold yellow]",
        title="Transcript",
        border_style="yellow"
    ))


def get_decision(wav_path: Path) -> tuple[str, str, str]:
    """
    Prompt reviewer for a decision.
    Returns (decision, corrected_transcript, rejection_reason).
    """
    console.print("\n[bold]Actions:[/bold] "
                  "[green][A]pprove[/green]  "
                  "[yellow][E]dit transcript[/yellow]  "
                  "[red][R]eject[/red]  "
                  "[dim][S]kip  [Q]uit[/dim]")
    console.print("[dim]Press Enter to play audio first[/dim]", end="")
    input()
    play_audio_windows(wav_path)

    while True:
        action = console.input("\nDecision [A/E/R/S/Q]: ").strip().upper()

        if action == "A":
            return "approved", "", ""

        elif action == "E":
            new_transcript = console.input("Enter corrected transcript:\n> ").strip()
            if new_transcript:
                return "corrected", new_transcript, ""
            console.print("[red]Empty transcript — try again[/red]")

        elif action == "R":
            console.print("Rejection reasons:")
            for i, r in enumerate(REJECT_REASONS, 1):
                console.print(f"  {i}. {r}")
            choice = console.input("Choose reason number (or type custom): ").strip()
            try:
                reason = REJECT_REASONS[int(choice) - 1]
            except (ValueError, IndexError):
                reason = choice or "other"
            return "rejected", "", reason

        elif action == "S":
            return "skipped", "", ""

        elif action == "Q":
            return "quit", "", ""

        else:
            console.print("[red]Invalid choice[/red]")


@click.command()
@click.option("--lang", type=click.Choice(["en", "hi"]), default=None)
@click.option("--min-score", type=float, default=None,
              help="Only review segments with score >= this.")
@click.option("--max-segments", type=int, default=200)
@click.option("--reviewer", default="anonymous", help="Reviewer name for audit.")
@click.option("--sort", type=click.Choice(["score_asc", "score_desc", "random"]),
              default="score_asc", help="Review order.")
def main(lang, min_score, max_segments, reviewer, sort) -> None:
    console.print("\n[bold cyan]══ Sarvam TTS Dataset — Human Review ══[/bold cyan]")
    console.print(f"Reviewer: [green]{reviewer}[/green]\n")

    records = load_scored_segments(min_score)
    if lang:
        records = [r for r in records if r.get("language") == lang]

    already_reviewed = load_already_reviewed()
    pending = [r for r in records if r.get("wav_path", "") not in already_reviewed]

    # Sort
    if sort == "score_asc":
        pending.sort(key=lambda r: r.get("quality_score", 100))
    elif sort == "score_desc":
        pending.sort(key=lambda r: r.get("quality_score", 0), reverse=True)
    elif sort == "random":
        import random; random.shuffle(pending)

    pending = pending[:max_segments]
    console.print(f"Pending review: [bold]{len(pending)}[/bold] segments\n")

    if not pending:
        console.print("[green]All segments already reviewed![/green]")
        return

    stats = {"approved": 0, "corrected": 0, "rejected": 0, "skipped": 0}

    for i, rec in enumerate(pending, 1):
        show_segment_panel(rec, i, len(pending))

        wav_path = Path(rec.get("wav_path", ""))
        if not wav_path.exists():
            console.print(f"[red]WAV file not found: {wav_path}[/red]")
            continue

        decision, corrected_transcript, rejection_reason = get_decision(wav_path)

        if decision == "quit":
            console.print("[yellow]Saving and quitting…[/yellow]")
            break

        if decision == "skipped":
            stats["skipped"] += 1
            continue

        # Record review
        seg_id = rec.get("id", Path(rec["wav_path"]).stem)
        append_review({
            "segment_id": seg_id,
            "wav_path": rec.get("wav_path", ""),
            "language": rec.get("language", ""),
            "transcript": rec.get("transcript", ""),
            "quality_score": rec.get("quality_score", ""),
            "emotion": rec.get("emotion", ""),
            "decision": decision,
            "corrected_transcript": corrected_transcript,
            "rejection_reason": rejection_reason,
            "reviewer": reviewer,
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
        })
        stats[decision] = stats.get(decision, 0) + 1

        # Visual feedback
        colour = {"approved": "green", "corrected": "yellow", "rejected": "red"}.get(decision, "white")
        console.print(f"  [{colour}]→ {decision.upper()}[/{colour}]\n")

    console.print("\n[bold]Review Session Summary[/bold]")
    for k, v in stats.items():
        console.print(f"  {k}: {v}")
    console.print(f"\nResults saved to: [cyan]{REVIEW_CSV}[/cyan]")
    console.print("Next: run [bold]python scripts/09_build_metadata.py[/bold]")


if __name__ == "__main__":
    main()
