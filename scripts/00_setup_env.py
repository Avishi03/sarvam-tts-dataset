"""
Script 00 — Environment Setup & Validation
==========================================
Run FIRST before any other script.

Checks:
  1. Python version (≥ 3.10)
  2. All required packages are importable
  3. ffmpeg is on PATH
  4. yt-dlp is on PATH
  5. .env file exists and has required keys
  6. Sarvam API key is valid (pings /health)
  7. HuggingFace token is valid
  8. Output directories exist (creates them if not)

Usage:
  python scripts/00_setup_env.py

Exit codes:
  0 — all checks passed
  1 — one or more checks failed
"""

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

# ─── Bootstrap: add project root to sys.path ──────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import get_logger

load_dotenv()
log = get_logger(__name__)
console = Console()

# ─── Required packages ────────────────────────────────────────────────────────
REQUIRED_PACKAGES = [
    "yt_dlp",
    "ffmpeg",
    "soundfile",
    "librosa",
    "numpy",
    "requests",
    "tenacity",
    "pandas",
    "pyarrow",
    "pydantic",
    "datasets",
    "huggingface_hub",
    "yaml",
    "rich",
    "click",
    "jiwer",
    "matplotlib",
    "seaborn",
]

# ─── Required env vars ────────────────────────────────────────────────────────
REQUIRED_ENV_VARS = [
    "SARVAM_API_KEY",
    "HF_TOKEN",
    "HF_DATASET_REPO",
]

# ─── Required directories ─────────────────────────────────────────────────────
REQUIRED_DIRS = [
    "data/raw",
    "data/processed",
    "data/segments/en",
    "data/segments/hi",
    "data/rejected",
    "metadata",
    "reports/statistics",
    "logs",
]


def check_python_version() -> bool:
    major, minor = sys.version_info[:2]
    ok = (major, minor) >= (3, 10)
    status = "[green]✓[/green]" if ok else "[red]✗[/red]"
    console.print(f"  {status} Python {major}.{minor} (need ≥ 3.10)")
    return ok


def check_packages() -> bool:
    all_ok = True
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
            console.print(f"  [green]✓[/green] {pkg}")
        except ImportError:
            console.print(f"  [red]✗[/red] {pkg} — run: pip install -r requirements.txt")
            all_ok = False
    return all_ok


def check_cli_tool(name: str, version_flag: str = "--version") -> bool:
    path = shutil.which(name)
    if path is None:
        console.print(f"  [red]✗[/red] {name} not found on PATH")
        return False
    result = subprocess.run([name, version_flag], capture_output=True, text=True)
    ver = (result.stdout + result.stderr).splitlines()[0][:80]
    console.print(f"  [green]✓[/green] {name}: {ver}")
    return True


def check_env_vars() -> bool:
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        console.print(
            f"  [yellow]![/yellow] .env not found at {env_file}. "
            "Copy .env.example → .env and fill in your credentials."
        )
        return False

    all_ok = True
    for var in REQUIRED_ENV_VARS:
        val = os.getenv(var, "")
        if not val or val.startswith("your_"):
            console.print(f"  [red]✗[/red] {var} is not set or still has placeholder value")
            all_ok = False
        else:
            masked = val[:4] + "****" + val[-4:] if len(val) > 8 else "****"
            console.print(f"  [green]✓[/green] {var} = {masked}")
    return all_ok


def check_api_connectivity() -> bool:
    """Ping Sarvam API."""
    try:
        from scripts.utils.api_client import ping_api
        ok = ping_api()
        status = "[green]✓[/green]" if ok else "[red]✗[/red]"
        console.print(f"  {status} Sarvam API reachable")
        return ok
    except Exception as exc:
        console.print(f"  [red]✗[/red] Sarvam API check failed: {exc}")
        return False


def check_hf_token() -> bool:
    """Validate HuggingFace token by calling whoami."""
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=os.getenv("HF_TOKEN"))
        info = api.whoami()
        console.print(f"  [green]✓[/green] HuggingFace token valid (user: {info['name']})")
        return True
    except Exception as exc:
        console.print(f"  [red]✗[/red] HuggingFace token invalid: {exc}")
        return False


def create_directories() -> bool:
    for rel_dir in REQUIRED_DIRS:
        d = PROJECT_ROOT / rel_dir
        d.mkdir(parents=True, exist_ok=True)
        console.print(f"  [green]✓[/green] {rel_dir}")
    return True


def main() -> int:
    console.print("\n[bold cyan]══ Sarvam TTS Dataset — Environment Check ══[/bold cyan]\n")

    results: dict[str, bool] = {}

    console.print("[bold]1. Python version[/bold]")
    results["python"] = check_python_version()

    console.print("\n[bold]2. Required packages[/bold]")
    results["packages"] = check_packages()

    console.print("\n[bold]3. CLI tools[/bold]")
    ff_ok = check_cli_tool("ffmpeg")
    ytdlp_ok = check_cli_tool("yt-dlp")
    results["cli_tools"] = ff_ok and ytdlp_ok

    console.print("\n[bold]4. Environment variables (.env)[/bold]")
    results["env"] = check_env_vars()

    console.print("\n[bold]5. Sarvam API connectivity[/bold]")
    results["sarvam_api"] = check_api_connectivity()

    console.print("\n[bold]6. HuggingFace token[/bold]")
    results["hf_token"] = check_hf_token()

    console.print("\n[bold]7. Output directories[/bold]")
    results["dirs"] = create_directories()

    # ── Summary table ──────────────────────────────────────────────────────────
    console.print()
    table = Table(title="Setup Summary", show_header=True, header_style="bold magenta")
    table.add_column("Check", style="cyan")
    table.add_column("Status", justify="center")

    all_passed = True
    for check, passed in results.items():
        icon = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        table.add_row(check.replace("_", " ").title(), icon)
        if not passed:
            all_passed = False

    console.print(table)

    if all_passed:
        console.print("\n[bold green]✓ All checks passed. Ready to run the pipeline.[/bold green]")
        console.print(
            "Next: [bold]python scripts/01_download_audio.py --config configs/sources.yaml[/bold]\n"
        )
        return 0
    else:
        console.print(
            "\n[bold red]✗ Some checks failed. Fix the issues above before proceeding.[/bold red]\n"
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
