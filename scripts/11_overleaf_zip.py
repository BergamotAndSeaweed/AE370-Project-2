# 11_overleaf_zip.py  (report)
# Packs the report into report/AE370-Project-2-overleaf.zip for upload to Overleaf
# (New Project > Upload Project). The zip is self-contained:
#   main.tex       at the top level (Overleaf's default main file)
#   numbers.tex    every computed number, already written out as LaTeX macros,
#                  so Overleaf needs no Python
#   figures/*.pdf  only the figures main.tex includes
# main.tex looks in figures/ first and ../figures/ second, so the same file
# compiles both in the zip and in the repository.
#
# To push new numbers into an Overleaf project later, rerun run_all.py and
# re-upload just numbers.tex (and any changed figure); the text stays as edited.
import _path  # noqa: F401

import re
import zipfile

from wingust.report import ROOT

REPORT = ROOT / "report"
FIGS = ROOT / "figures"
OUT = REPORT / "AE370-Project-2-overleaf.zip"

tex = (REPORT / "main.tex").read_text()
body = "\n".join(line.split("%", 1)[0] if not line.lstrip().startswith("\\%") else line
                 for line in tex.splitlines())
names = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)))
missing = [n for n in names if not (FIGS / f"{n}.pdf").exists()]
if missing:
    raise SystemExit(f"figures missing (run run_all.py first): {missing}")

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(REPORT / "main.tex", "main.tex")
    z.write(REPORT / "numbers.tex", "numbers.tex")
    for n in names:
        z.write(FIGS / f"{n}.pdf", f"figures/{n}.pdf")
print(f"wrote {OUT.relative_to(ROOT)}: main.tex, numbers.tex and {len(names)} figures")
