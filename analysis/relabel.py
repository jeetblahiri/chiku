"""Copy the tables that are kept as typeset results, then give the regenerated result tables the vocabulary of the article. Changes labels and minus signs only, never a number; safe to run twice."""
import re, shutil
from pathlib import Path
T = Path(__file__).resolve().parents[1] / "tables"
R = [(r"Chiku-Multi (t3|S|M|L)", r"Chiku-\1"), (r"Chiku-Multi", "Multi-site Chiku"), (r"Chiku-Distill ", "Distilled "), (r"Dual-NLL|Dual NLL", "Dual target"), (r"\(Dual, ", "(dual, "), (r"\(Spectral, ", "(spectral, "), (r"Rand-MSE, ", ""),
     (r"\bCriss-cross attention", "Factorized attention"), (r"criss-cross", "factorized"), (r"CrissCross-S", "size S"), (r"Peak\+A", "Site + spectra"), (r"Site LP", "Site"), (r"\bLP\b", "Site"), (r"G\.M\+X\+A", "global max + spectra"), (r"M\+X\+A", "Global max + sp."), (r"M\+X", "Global max"),
     (r"Glob\.\+A", "Global + sp."), (r"Glob\.", "Global"), (r"neural peak", "learned"), (r"& P3 &", "& P300 &"), (r"^Analytic &", "Spectral features &"), (r"Analytic spectral baseline", "Spectral features"), (r"\bSpec (?=[SMLtx])", "Spectral "), (r"& Spec &", "& Band power &"), (r"& Wave &", "& Waveform &"),
     (r"\bC(0\.25|1|4|16) &", r"$C_{\1}$ &"), (r"Phase-1 arm", "Objective"), (r"Phase 1b &", "Target screen, part 2 &"), (r"Phase 1 &", "Target screen, part 1 &"), (r"& Sup\. &", "& Span &"), (r"clean public TUH models", "public TUH models"), (r", r(\d)\)", r", seed \1)"), (r"\bcln\b", "quiet"), (r"\bseiz\b", "seizure"),
     (r"SIENA", "Siena"), (r"(?<!&) --- (?!&|\\\\)", ", "), (r"unfiltered W\)", "unfiltered for Flat-Wave)")]
def minus(s): return "$".join(p if i % 2 else re.sub(r"(?<![\w\-.)}])-(?=\d)", "$-$", p) for i, p in enumerate(s.split("$")))
for f in (Path(__file__).parent / "fixed_tables").glob("*.tex"): shutil.copy(f, T)
for f in sorted(T.glob("*.tex")):
    a = f.read_text(); num = lambda s: re.findall(r"\d+\.\d+", s); b = a
    for x, y in R: b = re.sub(x, y, b, flags=re.M)
    b = "\n".join(l if l.startswith((r"\begin", r"\end", r"\toprule")) and "&" not in l else minus(l) for l in b.split("\n"))
    assert num(a) == num(b), f.name
    if a != b: f.write_text(b); print(f.name)
