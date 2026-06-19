"""
Script 10 — Dataset Statistics & Visualisations
================================================
Reads final_dataset.csv and produces:
  - Console statistics table
  - reports/statistics/duration_distribution.png
  - reports/statistics/emotion_distribution.png
  - reports/statistics/quality_score_distribution.png
  - reports/statistics/language_breakdown.png
  - reports/statistics/dataset_stats.json  (machine-readable for report)

Usage:
  python scripts/10_dataset_statistics.py
  python scripts/10_dataset_statistics.py --no-plots   # stats only
"""

import json
import sys
from pathlib import Path

import click
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import get_logger

log = get_logger(__name__)

METADATA_DIR = PROJECT_ROOT / "metadata"
FINAL_CSV = METADATA_DIR / "final_dataset.csv"
STATS_DIR = PROJECT_ROOT / "reports" / "statistics"
STATS_DIR.mkdir(parents=True, exist_ok=True)


def compute_stats(df: pd.DataFrame) -> dict:
    stats = {}

    # Overall
    stats["total_segments"] = len(df)
    stats["total_duration_sec"] = round(df["duration"].sum(), 2)
    stats["total_duration_min"] = round(df["duration"].sum() / 60, 2)

    # Per language
    for lang in ["en", "hi"]:
        sub = df[df["language"] == lang]
        stats[f"{lang}_segments"] = len(sub)
        stats[f"{lang}_duration_sec"] = round(sub["duration"].sum(), 2)
        stats[f"{lang}_duration_min"] = round(sub["duration"].sum() / 60, 2)
        stats[f"{lang}_mean_duration_sec"] = round(sub["duration"].mean(), 2) if len(sub) else 0
        stats[f"{lang}_mean_quality_score"] = round(sub["quality_score"].mean(), 2) if len(sub) else 0
        stats[f"{lang}_mean_confidence"] = round(sub["confidence"].mean(), 4) if len(sub) else 0
        stats[f"{lang}_human_reviewed_count"] = int(sub["human_reviewed"].sum())
        stats[f"{lang}_human_reviewed_pct"] = round(
            sub["human_reviewed"].sum() / max(1, len(sub)) * 100, 1)

    # Quality
    stats["mean_quality_score"] = round(df["quality_score"].mean(), 2)
    stats["median_quality_score"] = round(df["quality_score"].median(), 2)
    stats["mean_snr_db"] = round(df["snr_db"].mean(), 2)
    stats["mean_confidence"] = round(df["confidence"].mean(), 4)

    # Duration
    stats["min_duration_sec"] = round(df["duration"].min(), 2)
    stats["max_duration_sec"] = round(df["duration"].max(), 2)
    stats["mean_duration_sec"] = round(df["duration"].mean(), 2)

    # Emotion distribution
    stats["emotion_distribution"] = df["emotion"].value_counts().to_dict()

    # Human review
    stats["human_reviewed_total"] = int(df["human_reviewed"].sum())
    stats["human_reviewed_pct"] = round(df["human_reviewed"].mean() * 100, 1)

    # Sources
    stats["unique_videos"] = int(df["video_id"].nunique())
    stats["unique_speakers"] = int(df["speaker_id"].nunique())

    return stats


def print_stats_table(stats: dict) -> None:
    from rich.console import Console
    from rich.table import Table

    c = Console()
    t = Table(title="Dataset Statistics", show_header=True, header_style="bold magenta")
    t.add_column("Metric", style="cyan")
    t.add_column("English", justify="right")
    t.add_column("Hindi", justify="right")
    t.add_column("Total", justify="right", style="bold")

    rows = [
        ("Segments",
         str(stats["en_segments"]), str(stats["hi_segments"]),
         str(stats["total_segments"])),
        ("Duration (min)",
         f"{stats['en_duration_min']:.1f}", f"{stats['hi_duration_min']:.1f}",
         f"{stats['total_duration_min']:.1f}"),
        ("Mean duration (s)",
         f"{stats['en_mean_duration_sec']:.1f}", f"{stats['hi_mean_duration_sec']:.1f}",
         f"{stats['mean_duration_sec']:.1f}"),
        ("Mean quality score",
         f"{stats['en_mean_quality_score']:.1f}", f"{stats['hi_mean_quality_score']:.1f}",
         f"{stats['mean_quality_score']:.1f}"),
        ("Mean ASR confidence",
         f"{stats['en_mean_confidence']:.3f}", f"{stats['hi_mean_confidence']:.3f}",
         f"{stats['mean_confidence']:.3f}"),
        ("Mean SNR (dB)", "—", "—", f"{stats['mean_snr_db']:.1f}"),
        ("Human reviewed",
         f"{stats['en_human_reviewed_count']} ({stats['en_human_reviewed_pct']}%)",
         f"{stats['hi_human_reviewed_count']} ({stats['hi_human_reviewed_pct']}%)",
         f"{stats['human_reviewed_total']} ({stats['human_reviewed_pct']}%)"),
    ]
    for row in rows:
        t.add_row(*row)
    c.print(t)


def make_plots(df: pd.DataFrame) -> None:
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        sns.set_theme(style="whitegrid")
        plt.rcParams["figure.dpi"] = 150
    except ImportError:
        log.warning("matplotlib/seaborn not installed — skipping plots")
        return

    # 1. Duration distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, lang in zip(axes, ["en", "hi"]):
        sub = df[df["language"] == lang]["duration"]
        sub.hist(bins=20, ax=ax, color="#4CAF50" if lang == "en" else "#2196F3",
                 edgecolor="white")
        ax.set_title(f"Duration Distribution — {'English' if lang == 'en' else 'Hindi'}")
        ax.set_xlabel("Duration (seconds)")
        ax.set_ylabel("Count")
        ax.axvline(sub.mean(), color="red", linestyle="--",
                   label=f"Mean: {sub.mean():.1f}s")
        ax.legend()
    plt.tight_layout()
    plt.savefig(STATS_DIR / "duration_distribution.png")
    plt.close()
    log.info("Saved: duration_distribution.png")

    # 2. Emotion distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    emotion_counts = df["emotion"].value_counts()
    emotion_counts.plot(kind="bar", ax=ax, color="#9C27B0", edgecolor="white")
    ax.set_title("Emotion Label Distribution")
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(STATS_DIR / "emotion_distribution.png")
    plt.close()
    log.info("Saved: emotion_distribution.png")

    # 3. Quality score distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    df["quality_score"].hist(bins=25, ax=ax, color="#FF5722", edgecolor="white")
    ax.axvline(df["quality_score"].mean(), color="navy", linestyle="--",
               label=f"Mean: {df['quality_score'].mean():.1f}")
    ax.set_title("Quality Score Distribution")
    ax.set_xlabel("Quality Score (0–100)")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(STATS_DIR / "quality_score_distribution.png")
    plt.close()
    log.info("Saved: quality_score_distribution.png")

    # 4. Language breakdown pie
    fig, ax = plt.subplots(figsize=(6, 6))
    lang_dur = df.groupby("language")["duration"].sum() / 60
    ax.pie(lang_dur, labels=[f"English\n{lang_dur.get('en', 0):.1f} min",
                              f"Hindi\n{lang_dur.get('hi', 0):.1f} min"],
           colors=["#4CAF50", "#2196F3"], autopct="%1.1f%%", startangle=90)
    ax.set_title("Language Duration Split")
    plt.tight_layout()
    plt.savefig(STATS_DIR / "language_breakdown.png")
    plt.close()
    log.info("Saved: language_breakdown.png")


@click.command()
@click.option("--no-plots", is_flag=True, help="Skip plot generation.")
def main(no_plots: bool) -> None:
    log.info("═══ Script 10: Dataset Statistics ═══")

    if not FINAL_CSV.exists():
        log.error("final_dataset.csv not found. Run script 09 first.")
        sys.exit(1)

    df = pd.read_csv(FINAL_CSV)
    log.info("Loaded %d rows from %s", len(df), FINAL_CSV.name)

    stats = compute_stats(df)
    print_stats_table(stats)

    # Save machine-readable stats
    stats_json = STATS_DIR / "dataset_stats.json"
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    log.info("Stats JSON: %s", stats_json)

    if not no_plots:
        make_plots(df)

    # Target compliance check
    log.info("═══ Target Compliance ═══")
    en_min = stats["en_duration_min"]
    hi_min = stats["hi_duration_min"]
    en_ok = en_min >= 30.0
    hi_ok = hi_min >= 30.0
    log.info("  English: %.1f min (target: 30) %s", en_min, "✓" if en_ok else "✗ BELOW TARGET")
    log.info("  Hindi  : %.1f min (target: 30) %s", hi_min, "✓" if hi_ok else "✗ BELOW TARGET")

    if not en_ok or not hi_ok:
        log.warning(
            "Dataset is below 30-minute target for one or more languages. "
            "Add more sources to configs/sources.yaml and re-run the pipeline."
        )

    log.info("Next: run python scripts/11_upload_huggingface.py")


if __name__ == "__main__":
    main()
