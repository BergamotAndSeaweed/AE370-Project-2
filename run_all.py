# run_all.py
# Regenerates every figure and printed number in the report, in order.
# Scripts 06-09 (resolution study, sweeps, envelope) are added as they are written.
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
scripts = sorted((ROOT / "scripts").glob("[0-9][0-9]_*.py"))
for s in scripts:
    print(f"\n===== {s.name} =====", flush=True)
    subprocess.run([sys.executable, str(s)], check=True, cwd=ROOT)
print("\nAll scripts finished; figures are in figures/.")
