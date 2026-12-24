"""Tables that are new to this article: the design atlas, the equal-terms comparison and the third stage. Writes tables/*.tex."""
import csv, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
sys.path.insert(0, str(Path(__file__).parent)); import atlas as A
R = Path(__file__).resolve().parents[1]; I = R / "analysis/inputs"
rd = lambda n: list(csv.DictReader(open(I / f"{n}.csv")))
T = ["tuab", "tusz", "siena", "tusl", "sleepedf", "bcic2a", "physiomi", "erpcore_p3", "erpcore_lrp", "erpcore_n2pc"]
H = ["TUAB", "TUSZ", "Siena", "TUSL", "Sleep", "BCI", "Physio", "P300", "LRP", "N2pc"]
sg = lambda v, n=2: f"${v:+.{n}f}$"
def out(name, cols, head, body, width=r"\linewidth"):
    (R / f"tables/{name}.tex").write_text("\\begin{tabular*}{%s}{@{\\extracolsep{\\fill}}%s@{}}\n\\toprule\\rowcolor{tblHead}%s \\\\\n\\midrule\n%s\n\\bottomrule\\end{tabular*}\n" % (width, cols, head, "\n".join(body))); print(name)
def best(rows, skip=()):
    """bold the largest displayed value in each column"""
    n = len(rows[0][1]); m = [max(round(v[j], 2) for l, v in rows if l not in skip) for j in range(n)]
    return [(l, [(r"\textbf{%.2f}" if round(x, 2) == m[j] and l not in skip else "%.2f") % x for j, x in enumerate(v)]) for l, v in rows]
Z = {(r["model"], r["update"], r["features"], r["task"]): (float(r["score"]), [float(x) for x in r["folds"].split()]) for r in rd("stage3_transfer")}
def row(m, f, u=""): v = [Z[m, u, f, t][0] for t in T]; return v + [mean(v)]
M = ["Chiku-L", "Flat-Wave M", "AXON", "PRATIBHA-2", "UBM base"]; F = "signal + both views"; TB = "Chiku-3S"

# main text: equal terms
G = [("Signal features, no encoder", [("", row("signal features", "S+E+L"))]), ("Encoder alone, both views", [(m, row(m, "both views")) for m in M]), ("Encoder and signal features", [(m, row(m, F)) for m in M]), ("Three-branch encoder", [("Learned features alone", row(TB, "three branches", "12500")), ("With signal features", row(TB, "signal + three branches", "12500"))])]
allr = [((g, l), v) for g, rs in G for l, v in rs]; b = dict(best(allr)); body = []
for k, (g, rs) in enumerate(G):
    if k: body.append(r"\addlinespace[3pt]")
    if len(rs) == 1: body.append(f"\\textit{{{g}}} & " + " & ".join(b[g, ""]) + r" \\"); continue
    body.append(f"\\multicolumn{{12}}{{@{{}}l}}{{\\textit{{{g}}}}} \\\\"); body += [f"\\quad {l} & " + " & ".join(b[g, l]) + r" \\" for l, _ in rs]
out("equal_terms", "l" + "r" * 11, " & " + " & ".join(H) + " & Mean", body)

# supplement: views and feature blocks
body = [f"{l} & " + " & ".join(f"{x:.2f}" for x in row("signal features", f)) + r" \\" for l, f in (("State", "S"), ("Event", "E"), ("Location", "L"), ("Event + location", "E+L"), ("All three", "S+E+L"))]
for m in M: body += [r"\addlinespace[2pt]"] + [f"{m}, {l} & " + " & ".join(f"{x:.2f}" for x in row(m, f)) + r" \\" for l, f in (("original", "original"), ("aligned", "aligned"), ("both", "both views"), ("signal + original", "signal + original"), ("signal + both", F))]
out("views_full", "l" + "r" * 11, " & " + " & ".join(H) + " & Mean", body)

# supplement: fold-level differences
def diff(a, b): return [(Z[(*a, t)][0] - Z[(*b, t)][0], sum(x > y for x, y in zip(Z[(*a, t)][1], Z[(*b, t)][1])), len(Z[(*a, t)][1])) for t in T]
def two(l, d): return [f"{l} & " + " & ".join(sg(x[0]) for x in d) + " & " + sg(mean(x[0] for x in d)) + r" \\", " & " + " & ".join(f"{x[1]}/{x[2]}" for x in d) + r" & \\"]
body = []
for u, (n, a) in enumerate((("Chiku-L", ("Chiku-L", "", F)), ("Three-branch", (TB, "12500", "signal + three branches")), ("Three-branch, avg. ref.", (TB + ", average reference", "12500", "signal + three branches")))):
    if u: body.append(r"\addlinespace[3pt]")
    for m in (["AXON", "PRATIBHA-2", "UBM base", "Flat-Wave M"] if n == "Chiku-L" else ["Chiku-L", "AXON", "PRATIBHA-2", "UBM base"]): body += two(f"{n} $-$ {m}", diff(a, (m, "", F)))
out("fold_differences", "l" + "r" * 11, " & " + " & ".join(H) + " & Mean", body)

# supplement: checkpoints and EEG-ness
# Chiku-L minus each larger encoder on the clinical and sleep tasks, in every setting of the comparison with equal readouts
body = []
for n, k in (("Original recording", "original"), ("Two views", "both views"), ("Original and signal features", "signal + original"), ("Two views and signal features", "signal + both views")):
    if body: body.append(r"\addlinespace[3pt]")
    body.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{n}}}}} \\")
    for m in ("PRATIBHA-2", "UBM base", "AXON"):
        c = []
        for t in ("tuab", "tusz", "siena", "tusl", "sleepedf"):
            (x, p), (y, q) = Z["Chiku-L", "", k, t], Z[m, "", k, t]; c.append(f"${x - y:+.2f}$ ({sum(a > b for a, b in zip(p, q))}/{len(p)})")
            assert x > y or t in ("siena", "tusl")
        body.append(rf"\quad {m} & " + " & ".join(c) + r" \\")
out("lead_settings", "lrrrrr", "Chiku-L minus & TUAB & TUSZ & Siena & TUSL & Sleep", body)
E = {r["checkpoint"]: r for r in rd("stage3_eta")}; body = []
for m, k in ((TB, "a4_Mcarfalse"), (TB + ", average reference", "a5m_car")):
    for u in (3125, 6250, 9375, 12500):
        e = E[k if u == 12500 else f"{k}_snap{u}"]
        body.append(f"{'Three-branch' if m == TB else 'Three-branch, avg. ref.'} & {u:,} & " + " & ".join(e[c][:5] for c in ("eta", "state", "event", "location")) + f" & {row(m, 'three branches', str(u))[-1]:.2f} & {row(m, 'signal + three branches', str(u))[-1]:.2f}" + r" \\")
    if m == TB: body.append(r"\addlinespace[3pt]")
out("stage3_eta", "lrrrrrrr", r"Encoder & Updates & $\etadev$ & State & Event & Location & Learned & With signal", body)

# supplement: size-S screen of round one and its size-M confirmation
S = defaultdict(dict)
for r in rd("stage3_designs"): S[r["design"], r["task"]][r["seed"]] = float(r["score"])
D = [("q1_base", "Dual target, three streams (reference)"), ("q1_vis", "+ reconstruct visible patches"), ("q1_crop", "+ variable window length"), ("q1_viscrop", "+ both of the above"), ("q2_ccw4", r"+ waveform weight $\times4$"), ("q2_ccraw", "+ one raw stream"), ("q2_tfraw", "+ one raw stream, joint attention"), ("q2_w", "Waveform target only"), None, ("v2_tuh_dual_m_muon_w800k", "Size M, three streams"), ("q3_ccraw_m", "Size M, one raw stream")]
body = [r"\midrule" if d is None else f"{d[1]} & " + " & ".join(f"{mean(S[d[0], t].values()):.1f}" if S[d[0], t] else "--" for t in T) + r" \\" for d in D]
out("stage3_screen", "l" + "r" * 10, "Design & " + " & ".join(H), body)

# supplement: atlas in full
body = []
for g, ks in (("Target and input", ["Add waveform to a band-power target", "Add band power to a waveform target", "Learn the error variance (waveform)", "Learn the error variance (band power)", "Hide time blocks, not random patches", "Three derived streams, not one signal"]), ("Budget", ["Learn from a large teacher", "Muon instead of AdamW", "Train twice as long", "9.5 times the parameters (S to L)", "Eight times the archive (TUH to multi-site)"]), ("Readout", ["Keep scalp sites in the readout", "Append simple spectral features"])):
    if body: body.append(r"\addlinespace[3pt]")
    body.append(f"\\multicolumn{{12}}{{@{{}}l}}{{\\textit{{{g}}}}} \\\\")
    for k in ks:
        v = A.C[k]; c = [[p[A.TASKS.index(t)] for p in v] for t in T]; o = [mean(p) for p in v]; s = (sum((x - mean(o)) ** 2 for x in o) / (len(o) - 1) / len(o)) ** .5
        body += [f"{k} & " + " & ".join(sg(mean(x), 1) for x in c) + f" & ${mean(o):+.2f}\\pm{s:.2f}$" + r" \\", r"\quad pairs that rose & " + " & ".join(f"{sum(q > 0 for q in x)}/{len(x)}" for x in c) + f" & {sum(q > 0 for q in o)}/{len(o)}" + r" \\"]
out("atlas_full", "l" + "r" * 11, "Choice & " + " & ".join(H) + " & Mean", body)

# supplement: raw channels
N = {"native": "Native channels", "native_filtered": "Native channels, 0.5--45 Hz", "shared_filtered": "Shared channels, 0.5--45 Hz", "field19": "Field at 19 sites"}; Q = {(r["task"], r["input"]): r for r in rd("raw_channels")}
ts = [("erpcore_p3", "P300"), ("erpcore_lrp", "LRP"), ("erpcore_n2pc", "N2pc"), ("bcic2a", "BCI-IV-2a")]
out("raw_channels", "lrrrr", "Input to the classifier & " + " & ".join(n for _, n in ts), [f"{l} & " + " & ".join(f"{float(Q[t, k]['all']):.2f}" for t, _ in ts) + r" \\" for k, l in N.items()], r".8\linewidth")
print([(t, Q[t, "native"]["channels"], Q[t, "native"]["shared"]) for t, _ in ts])
