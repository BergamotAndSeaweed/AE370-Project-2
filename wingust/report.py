# report.py
# Numbers quoted in the LaTeX report, written by the scripts that compute them.
#
# Each script records its headline numbers (already formatted as strings) with
#     nums = ReportNumbers("07")
#     nums["Hstar"] = f"{H:.0f}"
#     nums.save()
# which writes results/numbers/07.json. scripts/10_report_numbers.py then
# collects every file into report/numbers.tex as LaTeX macros (\Hstar, ...).
# So when params.py changes, `python run_all.py` updates every number in the
# report text as well as every figure; nothing is typed in by hand.

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NUM_DIR = ROOT / "results" / "numbers"

_NAME = re.compile(r"^[A-Za-z]+$")   # LaTeX macro names: letters only


class ReportNumbers(dict):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag

    def __setitem__(self, key, value):
        if not _NAME.match(key):
            raise ValueError(f"report number name {key!r} must be letters only (LaTeX macro)")
        super().__setitem__(key, str(value))

    def save(self):
        NUM_DIR.mkdir(parents=True, exist_ok=True)
        path = NUM_DIR / f"{self.tag}.json"
        path.write_text(json.dumps(dict(self), indent=1) + "\n")
        print(f"saved {path.relative_to(ROOT)} ({len(self)} report numbers)")


def sci_tex(x, digits=1):
    """3.2e-08 -> '3.2\\times10^{-8}' (for use inside $...$)."""
    m, e = f"{x:.{digits}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"
