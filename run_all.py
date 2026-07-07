#!/usr/bin/env python3
"""
run_all.py — Run the full Panjapur solar study pipeline in order.

Usage:
    python run_all.py            # run all 4 stages
    python run_all.py --skip 1   # skip data fetch (use cached data)
"""

import sys
import subprocess
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# Auto-detect venv Python
VENV_PYTHON = PROJECT_DIR / "venv" / "bin" / "python"
PYTHON = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

SCRIPTS = [
    ("01_fetch_data.py", "Fetch data (NASA POWER + PVGIS)"),
    ("02_process.py", "Process & compute aggregates"),
    ("03_visualize.py", "Generate plots"),
    ("04_models.py", "ML models & PV yield"),
]


def run_script(script_name, description):
    print("\n" + "=" * 65)
    print(f"  ▶ {script_name} — {description}")
    print("=" * 65)
    start = time.time()
    result = subprocess.run(
        [PYTHON, str(PROJECT_DIR / script_name)],
        cwd=str(PROJECT_DIR),
        capture_output=False,
        text=True,
    )
    elapsed = time.time() - start
    if result.returncode != 0:
        print(f"\n  ✗ {script_name} FAILED (exit code {result.returncode})")
        return False
    else:
        print(f"\n  ✓ {script_name} completed in {elapsed:.1f}s")
        return True


def main():
    skip = set()
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--skip" and i + 1 < len(args):
            skip.add(int(args[i + 1]))
            i += 2
        else:
            i += 1

    print("╔" + "═" * 63 + "╗")
    print("║  PANJAPUR SOLAR IRRADIANCE STUDY — Full Pipeline           ║")
    print("║  Saranathan College of Engineering, Trichy, Tamil Nadu      ║")
    print("╚" + "═" * 63 + "╝")

    total_start = time.time()
    results = {}

    for idx, (script, desc) in enumerate(SCRIPTS, 1):
        if idx in skip:
            print(f"\n  ⏭ Skipping stage {idx}: {script}")
            results[idx] = "skipped"
            continue
        ok = run_script(script, desc)
        results[idx] = "pass" if ok else "fail"
        if not ok:
            print("\n⚠ Pipeline stopped due to error. Fix and re-run.")
            break

    total_elapsed = time.time() - total_start
    print("\n" + "─" * 65)
    print("  Pipeline summary:")
    for idx, (script, desc) in enumerate(SCRIPTS, 1):
        status = results.get(idx, "not_run")
        icon = {"pass": "✓", "fail": "✗", "skipped": "⏭", "not_run": "·"}[status]
        print(f"    {icon} Stage {idx}: {script} — {status}")
    print(f"\n  Total time: {total_elapsed:.1f}s")
    print("─" * 65)


if __name__ == "__main__":
    main()
