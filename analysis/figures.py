"""Draw every data figure of the article from the aggregate inputs. usage: python analysis/figures.py [name ...]"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).parent)); import atlas as A
R = Path(__file__).resolve().parents[1]; I = R / "analysis/inputs"; (R / "figures").mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, VIOLET, INK, MID, PALE, GRID = "#257de0", "#f47230", "#00b894", "#7a4bc8", "#1b2733", "#5c6873", "#a9b2ba", "#e3e7ea"
mpl.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.6, "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#8b959e",
    "xtick.color": MID, "ytick.color": MID, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.2, "axes.labelsize": 7.8, "mathtext.fontset": "dejavusans"})
W = 6.5; NAME = dict(tuab="TUAB", tusz="TUSZ", siena="Siena", tusl="TUSL", sleepedf="Sleep", bcic2a="BCI-IV-2a", physiomi="PhysioMI", erpcore_p3="P300", erpcore_lrp="LRP", erpcore_n2pc="N2pc")
TEN = A.TASKS; DIV = LinearSegmentedColormap.from_list("d", ["#b8480f", "#f2a27a", "#f5f5f3", "#8fbcee", "#1458a8"])
rd = lambda n: list(csv.DictReader(open(I / f"{n}.csv")))
def head(ax, l, t, pad=7): ax.set_title(f"{l}  {t}", loc="left", fontsize=8.4, fontweight="bold", color=INK, pad=pad)
def grid(ax, a="y"): ax.grid(axis=a, color=GRID, lw=.6)
def save(f, n): f.savefig(R / f"figures/{n}.pdf", metadata={"CreationDate": None}); plt.close(f); print(n)
def tint(v, m): return "white" if abs(v) > .68 * m else INK
se = lambda x: np.std(x, ddof=1) / len(x) ** .5
ETA = {(r["run"], r["readout"], r["split"]): r for r in rd("eta")}
RUN = A.RUNS

def target():
    f, ax = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw=dict(width_ratios=[1.12, 1], left=.075, right=.985, top=.87, bottom=.17, wspace=.33))
    a = ax[0]; P = [("v2_p1_raw_mse_sec_s_w400k", "Waveform, MSE", ORANGE, "s", (.02, -.02, "left")), ("v2_p1_raw_nll_sec_s_w400k", "Waveform, NLL", ORANGE, "o", (-.005, .72, "center")),
        ("v2_p1_state_mse_sec_s_w400k", "Band power, MSE", BLUE, "s", (-.02, .95, "right")), ("v2_p1_state_nll_sec_s_w400k", "Band power, NLL", BLUE, "o", (-.022, -.05, "right")), ("v2_p1b_dual_nll_patch_s_w400k", "Both, NLL", AQUA, "D", (-.02, .35, "right"))]
    for k, l, c, m, (dx, dy, ha) in P:
        x = [float(ETA[f"{k}_r{i}", "learned_peak", "dev"]["state"]) for i in range(3)]; y = [np.mean([A.S[f"{k}_r{i}", A.LP][t] for t in TEN[-3:]]) for i in range(3)]
        a.errorbar(np.mean(x), np.mean(y), xerr=se(x), yerr=se(y), fmt=m, color=c, ms=6, mec="white", mew=.7, elinewidth=.9, zorder=3); a.text(np.mean(x) + dx, np.mean(y) + dy, l, ha=ha, va="center", fontsize=7.4)
    grid(a); a.set(xlim=(.12, .56), ylim=(49.8, 58), xlabel="Sensitivity to brain state", ylabel="Evoked responses, mean AUROC"); a.axhline(50, color=PALE, lw=.8, ls=(0, (3, 2))); a.text(.125, 50.12, "chance", fontsize=6.8, color=MID, va="bottom")
    head(a, "A", "The target sets the trade")
    b = ax[1]; V = {(r["run"], r["task"]): float(r["site_time_detail"]) for r in rd("validation_readouts")}; grid(b, "x")
    for j, t in enumerate(["erpcore_p3", "erpcore_lrp", "erpcore_n2pc", "bcic2a"]):
        d = [V[f"v2_p1b_raw_nll_patch_s_w400k_r{i}", t] - V[f"v2_p1b_dual_nll_patch_s_w400k_r{i}", t] for i in range(3)]
        b.plot([min(d), max(d)], [j, j], color=PALE, lw=1.4, zorder=1); b.scatter(d, [j] * 3, s=20, color=ORANGE, ec="white", lw=.6, zorder=2); b.scatter(np.mean(d), j, marker="D", s=34, color=INK, ec="white", lw=.7, zorder=3); b.text(7.5, j, f"{np.mean(d):+.1f}", va="center", ha="right", fontsize=7.6)
    b.axvline(0, color=INK, lw=.8); b.set(yticks=range(4), yticklabels=["P300", "LRP", "N2pc", "BCI-IV-2a"], ylim=(3.6, -.6), xlim=(-1.6, 7.6), xlabel="Change when band power is left out (points)"); b.tick_params(axis="y", length=0); head(b, "B", "What band power costs")
    save(f, "target")

def budget():
    f, ax = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw=dict(left=.088, right=.985, top=.86, bottom=.2, wspace=.34)); g = lambda k: float(ETA[k, "learned_peak", "dev"]["eta"])
    G = defaultdict(list)
    for k, r in RUN.items():
        p = k.split("_")
        if p[1] == "msf" and p[2] == "state": G[p[4], int(r["parameters"])].append(g(k))
    C = {"c0.25": ("1.2", "#b9d5f6"), "c1": ("4.8", "#7fb2ee"), "c4": ("19", "#2f7fd6"), "c16": ("76 PFLOP", "#0f4a8a")}; a = ax[0]
    for c, (l, col) in C.items():
        q = sorted((n, np.mean(v)) for (b, n), v in G.items() if b == c); x, y = zip(*q); a.plot(np.array(x) / 1e6, y, "-o", color=col, lw=1.6, ms=3.6); j = int(np.argmax(y)); a.scatter(x[j] / 1e6, y[j], s=62, fc="none", ec=INK, lw=1, zorder=4)
        X, Yt, ha = {"c0.25": (.95, .2335, "left"), "c1": (.78, .2575, "left"), "c4": (2.5, .273, "center"), "c16": (36, .284, "left")}[c]; a.text(X, Yt, l, fontsize=6.9, va="center", ha=ha)
    a.set_xscale("log"); a.set_xlim(.5, 200); a.set(xlabel="Training parameters (millions)", ylabel=r"Development EEG-ness, $\eta_{\rm dev}$", ylim=(.14, .3)); a.set_xticks([1, 10, 100], ["1", "10", "100"]); a.minorticks_off(); grid(a); head(a, "A", "Fixed compute")
    a = ax[1]; U = defaultdict(list); Z = {}
    for k, r in RUN.items():
        p = k.split("_")
        if p[1] == "msu" and p[2] == "state": (Z.__setitem__(int(r["parameters"]), g(k)) if "twin" in k else U[int(r["parameters"])].append(g(k)))
    U[int(RUN["v2_msd_state_m_full_r0"]["parameters"])] = [g(f"v2_msd_state_m_full_r{i}") for i in range(3)]
    x = sorted(U); a.errorbar(np.array(x) / 1e6, [np.mean(U[n]) for n in x], yerr=[se(U[n]) for n in x], fmt="-o", color=BLUE, lw=1.6, ms=3.8, elinewidth=.9); z = sorted(Z); a.plot(np.array(z) / 1e6, [Z[n] for n in z], "--s", color=PALE, lw=1.2, ms=3.2)
    a.text(3, .272, "3,125 updates", fontsize=7.2, ha="center"); a.text(3, .127, "untrained", fontsize=7.2, ha="center", color=MID); a.set_xscale("log"); a.set(xlabel="Training parameters (millions)", ylim=(.08, .3), xlim=(.2, 200)); a.set_xticks([1, 10, 100], ["1", "10", "100"]); a.minorticks_off(); grid(a); head(a, "B", "Fixed updates")
    a = ax[2]; H = defaultdict(list)
    for k, r in RUN.items():
        p = k.split("_")
        if p[1] == "msd": H[p[2], float(r["hours"])].append(g(k))
    for o, c, l, yy in (("state", BLUE, "band power", .262), ("rawsec", ORANGE, "waveform", .151)):
        x = sorted(h for (q, h) in H if q == o); a.errorbar(x, [np.mean(H[o, h]) for h in x], yerr=[se(H[o, h]) for h in x], fmt="-o", color=c, lw=1.6, ms=3.6, elinewidth=.9); a.text(11, yy if o == "state" else .165, l, fontsize=7.2)
    a.axvspan(1111, 9000, color="#f1f3f5", zorder=0, lw=0); a.text(8300, .186, "more than\na run can visit", fontsize=6.6, color=MID, ha="right", va="center"); a.set_xscale("log"); a.set(xlabel="Archive size (hours)", ylim=(.08, .3), xlim=(7, 9000)); a.set_xticks([10, 100, 1000], ["10", "100", "1,000"]); a.minorticks_off(); grid(a); head(a, "C", "Fixed draws")
    save(f, "budget")

def loss():
    T = defaultdict(dict); [T[r["run"]].__setitem__(int(r["updates"]), float(r["val_loss"])) for r in rd("validation")]
    f, ax = plt.subplots(1, 3, figsize=(W, 2.5), gridspec_kw=dict(left=.077, right=.99, top=.86, bottom=.215, wspace=.42, width_ratios=[1.35, 1, .95])); a = ax[0]; K = [(z, o, s) for z in "sml" for o in ("adamw", "muon") for s in range(3)]; g = lambda z, o, s, w: T[f"v2_ms_chiku_{z}_{o}_w{w}k_r{s}"]
    for w, c, l in ((1600, BLUE, "12,500 updates"), (800, ORANGE, "6,250 updates")):
        u = sorted(g("s", "muon", 0, w)); y = [np.mean([g(*k, w)[n] for k in K]) for n in u]; a.plot(u, y, "-o", color=c, lw=1.6, ms=3)
    a.text(8000, 1.198, "12,500 updates", fontsize=7.2); a.text(5000, 1.183, "6,250 updates", fontsize=7.2, ha="right"); a.axvline(6000, color=PALE, lw=.9, ls=(0, (3, 2)), zorder=0); a.set(xlabel="Completed updates", ylabel="Validation loss", xticks=[1000, 6000, 12500], ylim=(1.15, 1.345)); a.set_xticklabels(["1,000", "6,000", "12,500"]); grid(a); head(a, "A", "Two planned lengths")
    a = ax[1]; e = [g(*k, 1600)[6000] - g(*k, 800)[6000] for k in K]; d = [g(*k, 1600)[12500] - g(*k, 800)[6250] for k in K]
    for p, q in zip(e, d): a.plot([0, 1], [p, q], "-o", color=PALE, lw=.8, ms=2.6)
    a.plot([0, 1], [np.mean(e), np.mean(d)], "-D", color=INK, lw=1.8, ms=4.6, mec="white", mew=.6); a.axhline(0, color=INK, lw=.7); a.set(xlim=(-.3, 1.3), xticks=[0, 1], ylabel="Loss, long minus short"); a.set_xticklabels(["at 6,000\nupdates", "both\nfinished"]); a.text(-.27, .036, "short looks better", fontsize=6.8, color=MID); a.text(-.27, -.055, "long is better", fontsize=6.8, color=MID); a.set_ylim(-.062, .045); grid(a); head(a, "B", "The sign flips")
    a = ax[2]; sc = lambda k, w: np.mean(list(A.S[f"v2_ms_chiku_{k[0]}_{k[1]}_w{w}k_r{k[2]}", A.LP][t] for t in TEN)); G = [sc(k, 1600) - sc(k, 800) for k in K]; n1 = sum((x < 0) == (q > 0) for x, q in zip(e, G)); n2 = sum((x < 0) == (q > 0) for x, q in zip(d, G)); assert (n1, n2) == (6, 16), (n1, n2)
    a.bar([0, 1], [n1, n2], width=.52, color=[ORANGE, BLUE]); a.axhline(9, color=INK, lw=.8, ls=(0, (3, 2))); a.text(-.4, 9.3, "coin toss", fontsize=6.8, color=MID)
    for x, v in ((0, n1), (1, n2)): a.text(x, v + .35, f"{v} of 18", ha="center", fontsize=7.6)
    a.set(ylim=(0, 18.5), yticks=[0, 6, 12, 18], xticks=[0, 1], xlim=(-.45, 1.45), ylabel="Better encoder chosen"); a.set_xticklabels(["at 6,000\nupdates", "both\nfinished"]); a.tick_params(axis="x", length=0); grid(a); head(a, "C", "Choosing by loss")
    save(f, "loss")

def within():
    T = list(csv.DictReader(open(R / "analysis/inputs/tracking.csv"))); f, ax = plt.subplots(1, 3, figsize=(W, 2.35), gridspec_kw=dict(left=.07, right=.985, top=.85, bottom=.2, wspace=.33)); us = sorted({int(r["update"]) for r in T})
    for a, (k, t, l) in zip(ax, (("loss", "Pretraining loss", "A"), ("tusz_auc", "Seizures, AUROC", "B"), ("tuar_auc", "Artifacts, AUROC", "C"))):
        for v, c, ls in (("learn", BLUE, "-"), ("fixed", ORANGE, "--")):
            q = [r for r in T if r["run"].split("_", 1)[1].startswith(v)]
            if not q: q = [r for r in T if not r["run"].endswith("_learn")] if v == "fixed" else q
            assert len(q) == 24, (v, len(q), {r["run"] for r in T})
            for n in sorted({r["run"] for r in q}): a.plot(range(8), [float(r[k]) for r in sorted((r for r in q if r["run"] == n), key=lambda r: int(r["update"]))], color=c, lw=.7, alpha=.38, ls=ls)
            a.plot(range(8), [np.mean([float(r[k]) for r in q if int(r["update"]) == u]) for u in us], color=c, lw=2, ls=ls, marker="o", ms=3.2)
        a.set_xticks(range(8), ["0", "50", "100", "200", "400", "800", "1,200", "1,600"], rotation=45, ha="right", fontsize=6.6); a.set_xlabel("Updates"); grid(a); head(a, l, t)
    ax[0].text(3.1, 1.86, "fixed variance", fontsize=7.2); ax[0].text(.6, 1.18, "learned variance", fontsize=7.2); save(f, "within")

def sites():
    D = defaultdict(dict); [D[r["run"], r["readout"]].__setitem__(r["task"], float(r["score"])) for r in rd("spatial")]; f, ax = plt.subplots(1, 2, figsize=(W, 2.65), gridspec_kw=dict(left=.075, right=.985, top=.87, bottom=.165, wspace=.4, width_ratios=[1, 1.35])); a = ax[0]; SIX = ["tuab", "tusz", "siena", "sleepedf", "bcic2a", "physiomi"]; Y = {}
    for o, c, l in (("dual_nll", BLUE, "both targets"), ("state", ORANGE, "band power")):
        ks = sorted({k for k, _ in D if RUN[k]["loss"] == o}); assert len(ks) == 18; Z = np.array([[[D[k, "global_peak"][t] for t in SIX], [D[k, "site"][t] for t in SIX], [np.mean([D[k, f"perm_110{i}"][t] for i in (1, 2, 3)]) for t in SIX]] for k in ks]); Y[o] = Z
        for z in Z.mean(2): a.plot(range(3), z, color=c, lw=.6, alpha=.3)
        a.plot(range(3), Z.mean((0, 2)), "-o", color=c, lw=2, ms=4.4, mec="white", mew=.6, label=l)
    a.set(xlim=(-.25, 2.25), xticks=range(3), ylabel="Mean of six tasks", ylim=(62, 73)); a.set_xticklabels(["averaged\nover scalp", "sites\nkept", "sites\nshuffled"]); grid(a); a.legend(loc="upper right", handlelength=1.4, borderpad=0); head(a, "A", "Same 128 inputs")
    b = ax[1]; grid(b, "x")
    for i, t in enumerate(SIX):
        for o, c, dy in (("dual_nll", BLUE, -.16), ("state", ORANGE, .16)): d = Y[o][:, 1, i] - Y[o][:, 0, i]; b.scatter(d, [i + dy] * 18, s=7, color=c, alpha=.35, lw=0); b.scatter(d.mean(), i + dy, s=36, marker="D", color=c, ec="white", lw=.7, zorder=3)
    b.axvline(0, color=INK, lw=.8); b.set(yticks=range(6), yticklabels=[NAME[t] for t in SIX], ylim=(5.6, -.6), xlabel="Gain from keeping sites (points)"); b.tick_params(axis="y", length=0); head(b, "B", "Who benefits"); save(f, "sites")

def readout():
    X = [l for l in open(R / "tables/time_validation.tex") if "&" in l and l.split("&")[0].strip() in ("Chiku-L", "AXON", "PRATIBHA-2", "UBM base", "CBraMod", "Raw voltage", "Flat-Wave M")]; import re
    V = {l.split("&")[0].strip(): [float(m) if (m := re.search(r"[\d.]+", c.replace("--", "")).group() if re.search(r"\d", c) else None) else np.nan for c in l.split(r"\\")[0].split("&")[1:]] for l in X}
    f, ax = plt.subplots(1, 3, figsize=(W, 2.5), sharey=True, gridspec_kw=dict(left=.07, right=.86, top=.87, bottom=.17, wspace=.1)); st = {"Chiku-L": (BLUE, "-", 2.2), "AXON": (ORANGE, "-", 2.2), "PRATIBHA-2": (PALE, "-", 1.2), "CBraMod": (PALE, "-", 1.2), "UBM base": (VIOLET, "-", 2.2)}
    for j, (a, t) in enumerate(zip(ax, ("P300", "LRP", "N2pc"))):
        for n, (c, s, w) in st.items(): a.plot(range(3), V[n][3 * j:3 * j + 3], s, marker="o", color=c, lw=w, ms=4 if w > 2 else 3, zorder=3 if w > 2 else 2)
        a.axhline(V["Raw voltage"][3 * j + 2], color=INK, lw=.9, ls=(0, (3, 2))); a.set(xlim=(-.2, 2.2), xticks=range(3), ylim=(48, 91)); a.set_xticklabels(["sites", "+ time", "+ detail"]); grid(a); head(a, "ABC"[j], t)
    ax[0].set_ylabel("Validation AUROC")
    for n, y in (("no encoder", 74.6), ("AXON", 71.7), ("UBM base", 68.8), ("PRATIBHA-2", 65.9), ("Chiku-L", 63.0), ("CBraMod", 58.2)):
        ax[2].plot([2.28, 2.42], [y, y], color=st[n][0] if n in st else INK, lw=min(st[n][2], 2) if n in st else .9, ls="-" if n in st else (0, (2.2, 1.4)), clip_on=False); ax[2].text(2.48, y, n, fontsize=7.1, va="center", clip_on=False)
    save(f, "readout")

def screening():
    D = list(csv.DictReader(open(R / "derived/configurations.csv"))); assert len(D) == 87; f, ax = plt.subplots(1, 3, figsize=(W, 2.3), gridspec_kw=dict(left=.07, right=.99, top=.85, bottom=.19, wspace=.34))
    for a, t, l, n in zip(ax, ("sleepedf", "tusl", "erpcore_p3"), "ABC", ("Sleep staging", "Pathological slowing", "P300")):
        x, y = np.array([[float(r["state"]), float(r[t])] for r in D]).T; a.scatter(x, y, s=15, color=BLUE, ec="white", lw=.5, alpha=.85); a.text(.97, .05, rf"$\rho$ = {spearmanr(x, y).statistic:.2f}".replace("-", "−"), transform=a.transAxes, ha="right", fontsize=8); a.set(xlabel="Sensitivity to brain state", ylabel="AUROC" if t[0] == "e" else "Balanced accuracy (%)"); grid(a); head(a, l, n)
    save(f, "screening")

def heat(a, M, rows, cols, m, fmt="{:+.1f}", fs=7):
    a.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -m, m), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): a.text(j, i, fmt.format(M[i, j]).replace("-", "−"), ha="center", va="center", fontsize=fs, color=tint(np.clip(M[i, j], -m, m), m))
    a.set_xticks(range(len(cols)), cols); a.set_yticks(range(len(rows)), rows); a.tick_params(length=0, colors=INK); a.xaxis.tick_top(); [s.set_visible(False) for s in a.spines.values()]; a.set_xticks(np.arange(len(cols) + 1) - .5, minor=True); a.set_yticks(np.arange(len(rows) + 1) - .5, minor=True); a.grid(which="minor", color="white", lw=1.6); a.tick_params(which="minor", length=0)

def atlas():
    O = [("TARGET", ["Add waveform to a band-power target", "Add band power to a waveform target", "Learn the error variance (waveform)", "Learn the error variance (band power)", "Hide time blocks, not random patches", "Three derived streams, not one signal"]),
         ("BUDGET", ["Learn from a large teacher", "Muon instead of AdamW", "Train twice as long", "9.5 times the parameters (S to L)", "Eight times the archive (TUH to multi-site)"]), ("READOUT", ["Keep scalp sites in the readout", "Append simple spectral features"])]
    T = ["tuab", "tusz", "siena", "tusl", "sleepedf", "bcic2a", "physiomi", "erpcore_p3", "erpcore_lrp", "erpcore_n2pc"]; f = plt.figure(figsize=(W, 4.15)); h = [len(v) for _, v in O]; gs = f.add_gridspec(3, 2, height_ratios=h, width_ratios=[10, 2.75], left=.325, right=.985, top=.9, bottom=.075, hspace=.13, wspace=.03)
    for g, (n, ks) in enumerate(O):
        a, b = f.add_subplot(gs[g, 0]), f.add_subplot(gs[g, 1]); M = np.array([[np.mean([p[A.TASKS.index(t)] for p in A.C[k]]) for t in T] for k in ks]); heat(a, M, ks, [NAME[t].replace("BCI-IV-2a", "BCI-2a").replace("PhysioMI", "Physio") for t in T], 6, fs=6.7); a.tick_params(axis="y", labelsize=7.2); a.tick_params(axis="x", labelsize=6.9)
        if g: a.set_xticklabels([])
        for i, k in enumerate(ks):
            o = [np.mean(p) for p in A.C[k]]; s = 1.96 * se(o); b.plot([np.mean(o) - s, np.mean(o) + s], [i, i], color=INK, lw=1.1); b.scatter(np.mean(o), i, s=20, color=INK, zorder=3, ec="white", lw=.5); b.text(7.3, i, f"{sum(x > 0 for x in o)}/{len(o)}", fontsize=6.6, ha="right", va="center", color=MID)
        b.axvline(0, color=INK, lw=.7); b.set(ylim=(len(ks) - .5, -.5), xlim=(-1.7, 7.4), yticks=[]); b.spines["left"].set_visible(False)
        if g < 2: b.set_xticks([0, 2]); b.set_xticklabels([]); b.spines["bottom"].set_visible(False); b.tick_params(length=0)
        else: b.set_xticks([0, 2]); b.set_xlabel("mean change", fontsize=7)
        if not g: b.set_title("Ten-task mean", fontsize=7, pad=5)
        a.text(-.53, 1.0, n, transform=a.transAxes, fontsize=6.6, color=MID, va="bottom" if g else "bottom", fontweight="bold")
    save(f, "atlas")

def dev():
    Z = {(r["model"], r["update"], r["features"], r["task"]): (float(r["score"]), [float(x) for x in r["folds"].split()]) for r in rd("stage3_transfer")}; return Z
ORD = ["tuab", "tusz", "siena", "tusl", "sleepedf", "bcic2a", "physiomi", "erpcore_p3", "erpcore_lrp", "erpcore_n2pc"]
def fair():
    Z = dev(); f, ax = plt.subplots(2, 5, figsize=(W, 3.35), gridspec_kw=dict(left=.055, right=.99, top=.9, bottom=.13, wspace=.42, hspace=.5)); MO = [("Chiku-L", BLUE), ("AXON", ORANGE), ("PRATIBHA-2", AQUA), ("UBM base", VIOLET)]
    for a, t in zip(ax.flat, ORD):
        b = Z["signal features", "", "S+E+L", t][0]; a.axhline(b, color=INK, lw=.9, ls=(0, (3, 2)))
        for m, c in MO: y = [max(Z[m, "", k, t][0] for k in ("both views",)), Z[m, "", "signal + both views", t][0]]; a.plot([0, 1], y, "-o", color=c, lw=1.7, ms=4, mec="white", mew=.5)
        v = [b] + [Z[m, "", k, t][0] for m, _ in MO for k in ("both views", "signal + both views")]; r = max(v) - min(v); a.set(xlim=(-.3, 1.3), xticks=[0, 1], ylim=(min(v) - .15 * r - .1, max(v) + .15 * r + .1)); a.set_xticklabels(["alone", "+ signal"]); a.set_title(NAME[t], fontsize=8, fontweight="bold", loc="left", pad=4); grid(a); a.tick_params(labelsize=6.7)
    h = [plt.Line2D([], [], color=c, marker="o", ms=4, lw=1.7, label=m) for m, c in MO] + [plt.Line2D([], [], color=INK, lw=.9, ls=(0, (3, 2)), label="signal features, no encoder")]; f.legend(handles=h, loc="lower center", ncol=5, fontsize=7.3, handlelength=1.8, columnspacing=1.6); save(f, "fair")

def lead():
    """Encoders alone on the original recording with the same full readout: group means against size, and Chiku-L minus each rival."""
    Z = dev(); g = lambda m, t: Z[m, "", "original", t][0]; ex = json.load(open(I / "external_counts.json")); MO = [("Chiku-L", BLUE, 23.73888), ("PRATIBHA-2", MID, ex["ext_pratibha2"] / 1e6), ("UBM base", MID, ex["ext_ubm"] / 1e6), ("AXON", MID, ex["ext_axon"] / 1e6)]
    f = plt.figure(figsize=(W, 3.75)); gs = f.add_gridspec(2, 2, left=.155, right=.99, top=.93, bottom=.03, hspace=.62, wspace=.3, height_ratios=[1.25, 1]); G = (("A", "Clinical and sleep tasks", ORD[:5], (79.3, 86.3)), ("B", "Movement and evoked responses", ORD[5:], (63.6, 70.6)))
    for i, (l, n, T, y) in enumerate(G):
        a = f.add_subplot(gs[0, i]); grid(a)
        for m, c, p in MO:
            v = np.mean([g(m, t) for t in T]); a.scatter(p, v, s=46 if m == "Chiku-L" else 34, color=c, marker="o" if m == "Chiku-L" else "s", ec="white", lw=.6, zorder=3); dx, dy, ha = {("Chiku-L", 0): (0, .55, "center"), ("Chiku-L", 1): (0, -.6, "center"), ("PRATIBHA-2", 1): (0, -.6, "center"), ("UBM base", 1): (4, .55, "right"), ("AXON", 1): (0, .55, "center")}.get((m, i), (0, .55, "center")); a.text(p + dx, v + dy, f"{m}  {v:.1f}", fontsize=7.1, ha=ha, va="center", fontweight="bold" if m == "Chiku-L" else "normal")
        a.set(xlim=(0, 138), ylim=y, xlabel="Encoder parameters (millions)", ylabel="Mean score of five tasks"); head(a, l, n)
    a = f.add_subplot(gs[1, :]); M = np.array([[g("Chiku-L", t) - g(m, t) for t in ORD] for m, _, _ in MO[1:]]); M = np.c_[M, M.mean(1)]; heat(a, M, [f"minus {m}" for m, _, _ in MO[1:]], [NAME[t].replace("BCI-IV-2a", "BCI-2a") for t in ORD] + ["Mean"], 6); a.axvline(4.5, color=INK, lw=.8); a.axvline(9.5, color=INK, lw=.8); a.tick_params(labelsize=7); a.text(-.18, 1.27, "C  Chiku-L minus each published encoder", transform=a.transAxes, fontsize=8.4, fontweight="bold"); save(f, "lead")
    assert (M[:, :5] > 0).all() and (M[:, 5:9] < 0).all(); print(M.round(2))

def three():
    Z = dev(); g = lambda m, u, k, t: Z[m, u, k, t][0]; T = ["erpcore_p3", "erpcore_lrp", "erpcore_n2pc", "bcic2a", "physiomi", "tuab", "tusz", "siena", "tusl", "sleepedf"]; f, a = plt.subplots(figsize=(W, 1.8), gridspec_kw=dict(left=.155, right=.99, top=.77, bottom=.04)); r = [("Chiku-L", "signal + both views"), ("AXON", "signal + both views"), ("PRATIBHA-2", "signal + both views"), ("UBM base", "signal + both views")]
    M = np.array([[g("Chiku-3S", "12500", "signal + three branches", t) - g(m, "", k, t) for t in T] for m, k in r]); M = np.c_[M, M.mean(1)]; heat(a, M, [f"minus {m}" for m, _ in r], [NAME[t].replace("BCI-IV-2a", "BCI-2a") for t in T] + ["Mean"], 5); a.axvline(4.5, color=INK, lw=.8); a.axvline(9.5, color=INK, lw=.8); a.tick_params(labelsize=7)
    a.text(2, -1.13, "events and movement", ha="center", fontsize=7, color=MID); a.text(7, -1.13, "clinical state and sleep", ha="center", fontsize=7, color=MID); save(f, "three")

def size():
    H = json.load(open(I / "hardware_profile_cpu.json"))["models"]; f, ax = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(left=.08, right=.985, top=.87, bottom=.17, wspace=.28)); g = lambda k, n, t=None: [np.mean([A.S[f"{k}_r{i}", A.PA][q] for q in ([t] if t else TEN)]) for i in range(n)]
    ex = {"PRATIBHA-2": ("ext_pratibha2", 92.879746), "AXON": ("ext_axon", 118.62985), "REVE": ("ext_reve", 69.18912), "CBraMod": ("ext_cbramod", 4.924), "LUNA": ("ext_luna", 6.572857), "UBM base": ("ext_ubm", 85.37152)}; hw = lambda z: H[z]["enc_params"] / 1e6
    for a, t, l, ti in ((ax[0], None, "A", "Ten-task mean"), (ax[1], "tusl", "B", "Pathological slowing")):
        Dz = ["t1", "t2", "t3", "xs", "s"]
        for k, c, z in (("v2_msd4_direct_{}_w400k", PALE, Dz), ("v2_msd4_distill_{}_w400k", AQUA, Dz)): v = [g(k.format(s), 5, t) for s in z]; a.errorbar([hw(s) for s in z], [np.mean(q) for q in v], yerr=[se(q) for q in v], fmt="-o", color=c, lw=1.6, ms=4, elinewidth=.8)
        v = [g(f"v2_ms_chiku_{s}_muon_w1600k", 3, t) for s in "sml"]; a.errorbar([hw(s) for s in "sml"], [np.mean(q) for q in v], yerr=[se(q) for q in v], fmt="-o", color=BLUE, lw=1.6, ms=4, elinewidth=.8)
        for n, (k, p) in ex.items(): y = np.mean([A.S[k, "peak_analytic"][q] for q in ([t] if t else TEN)]); a.scatter(p, y, s=24, marker="s", color=ORANGE, ec="white", lw=.5, zorder=3); dx, dy, ha = {("AXON", None): (.8, 0, "right"), ("REVE", None): (.8, 0, "right"), ("PRATIBHA-2", None): (.85, .22, "center"), ("UBM base", None): (.95, -.24, "center"), ("AXON", "tusl"): (.8, 0, "right"), ("REVE", "tusl"): (1, .75, "center"), ("PRATIBHA-2", "tusl"): (.8, 0, "right"), ("UBM base", "tusl"): (.8, 0, "right")}.get((n, t), (1.2, 0, "left")); a.text(p * dx, y + dy, n, fontsize=6.7, ha=ha, va="center")
        a.set_xscale("log"); a.set_xlim(.025, 230); a.set_xticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"]); a.minorticks_off(); a.set_xlabel("Encoder parameters (millions)"); grid(a); head(a, l, ti)
    ax[0].set_ylabel("Frozen transfer score"); ax[1].set_ylabel("Balanced accuracy (%)"); ax[0].text(.034, 67.6, "distilled", fontsize=7.2, va="center"); ax[0].text(.16, 66.12, "trained directly", fontsize=7.2, va="center", ha="center"); ax[0].text(9, 68.32, "Chiku S, M, L", fontsize=7.2, ha="left"); ax[1].text(12, 84.4, "Chiku S, M, L", fontsize=7.2); save(f, "size")

def neural():
    D = {(r["name"], r["protocol"][:4]): float(r["all"]) for r in csv.DictReader(open(R / "analysis/inputs/overlap.csv"))}; N = sorted({n for n, _ in D}, key=lambda n: -D[n, "lpft"]); f, ax = plt.subplots(1, 2, figsize=(W, 3.35), gridspec_kw=dict(left=.115, right=.99, top=.875, bottom=.115, wspace=.36, width_ratios=[1, 1.25])); a = ax[0]
    for i, n in enumerate(N):
        c = BLUE if n.startswith("Chiku") or n.startswith("Distilled") else MID; a.plot([D[n, "froz"], D[n, "lpft"]], [i, i], color=c, lw=1.4, alpha=.55, zorder=1); a.scatter(D[n, "froz"], i, s=20, fc="white", ec=c, lw=1.1, zorder=2); a.scatter(D[n, "lpft"], i, s=22, color=c, zorder=2)
    a.set(yticks=range(len(N)), ylim=(len(N) - .4, -.7), xlim=(0, 46), xlabel="NeuralBench score, nine tasks"); a.set_yticklabels([n.replace("Universal Brain Model", "UBM") for n in N]); a.tick_params(axis="y", length=0, labelsize=7); grid(a, "x"); head(a, "A", "Frozen (open) and tuned (filled)", pad=6); a.title.set_x(-.22)
    meta = json.load(open(I / "neuralbench_meta.json")); B = meta["scores"]["lpft_no-agg_attentive"]["Universal Brain Model"]; K = ["dementia_diagnosis", "audiovisual_stimulus", "mismatch_negativity", "mental_arithmetic", "p3", "n170", "ssvep", "lrp", "perception_imagination"]; V = defaultdict(list)
    for r in rd("neuralbench"):
        if r["axis"] == "fixed" and r["protocol"][:4] == "lpft": V[{"l": "Chiku-L", "m": "Chiku-M"}.get(r["run"].split("_")[3]) if r["run"].startswith("v2_ms_chiku") else "Chiku-TUH M" if "tuh" in r["run"] else "t3", r["task"]].append(100 * float(r["balanced_accuracy"]))
    for r in csv.DictReader(open(R / "analysis/inputs/local_comparators.csv")):
        if r["protocol"][:4] == "lpft": V[r["model"], r["task"]].append(100 * float(r["score"]))
    ub = [B[t][1] if isinstance(B[t], list) else B[t] for t in K]; T = {m: [np.mean(V[m, t]) for t in K] for m in ("Chiku-L", "Chiku-M", "Chiku-TUH M", "AXON", "PRATIBHA-2")}; assert all(len(V[m, t]) == 3 for m in T for t in K); T["UBM"] = ub
    C = ["Chiku-L", "Chiku-M", "Chiku-TUH M", "AXON", "PRATIBHA-2"]; Q = ["Dementia", "Audiovisual", "Mismatch neg.", "Arithmetic", "P300", "N170", "SSVEP", "LRP", "Perception"]; o = [6, 3, 8, 4, 7, 5, 2, 1, 0]; M = np.array([[T[c][i] - T["UBM"][i] for c in C] for i in o]); heat(ax[1], M, [Q[i] for i in o], ["Chiku-L", "Chiku-M", "TUH M", "AXON", "PRATIBHA-2"], 15); ax[1].tick_params(labelsize=7); ax[1].set_title("B  Tuned accuracy minus UBM", loc="left", fontsize=8.4, fontweight="bold", x=-.27, pad=6); a.title.set_position((-.22, 1)); a.set_title(a.get_title(loc="left"), loc="left", fontsize=8.4, fontweight="bold", pad=19, x=-.24); save(f, "neural")

def views():
    f, ax = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True, gridspec_kw=dict(left=.17, right=.985, top=.86, bottom=.17, wspace=.08)); P = [(f"{l}", f"{p}_chiku_{z}_{o}_w800k" if p == "v2_ms" else f"v2_tuh_dual_{z}_{o}_w800k", f"{p}_state_{z}_{o}_w800k" if p == "v2_ms" else f"v2_tuh_chiku_{z}_{o}_w800k") for l, p, z, o in (("Multi-site S, Muon", "v2_ms", "s", "muon"), ("Multi-site S, AdamW", "v2_ms", "s", "adamw"), ("Multi-site M, Muon", "v2_ms", "m", "muon"), ("Multi-site M, AdamW", "v2_ms", "m", "adamw"), ("TUH S, Muon", "v2_tuh", "s", "muon"), ("TUH M, Muon", "v2_tuh", "m", "muon"))]
    for a, ro, l, t in zip(ax, (A.LP, "global"), "AB", ("Scalp sites kept", "Averaged over the scalp")):
        for i, (n, x, y) in enumerate(P): d = [np.mean(q) for q in A.pairs(x + "_r%d", y + "_r%d", range(3), ro, ro)]; assert len(d) == 3, n; a.plot([min(d), max(d)], [i, i], color=PALE, lw=1.3); a.scatter(d, [i] * 3, s=16, color=BLUE, ec="white", lw=.5, zorder=2); a.scatter(np.mean(d), i, s=34, marker="D", color=INK, ec="white", lw=.6, zorder=3)
        a.axvline(0, color=INK, lw=.8); a.set(yticks=range(6), ylim=(5.6, -.6), xlim=(-2.4, 2.4), xlabel="Effect of adding the waveform target (points)"); a.set_yticklabels([p[0] for p in P]); a.tick_params(axis="y", length=0); grid(a, "x"); head(a, l, t)
    save(f, "views")

def pools():
    f, ax = plt.subplots(1, 2, figsize=(W, 3), sharey=True, gridspec_kw=dict(left=.1, right=.985, top=.89, bottom=.14, wspace=.07))
    for a, z, l in zip(ax, "sm", "AB"):
        d = np.array(A.pairs(f"v2_ms_chiku_{z}_muon_w800k_r%d", f"v2_tuh_dual_{z}_muon_w800k_r%d", range(3), A.PA, A.PA)); d = np.c_[d, d.mean(1)]
        for i in range(11): a.plot([d[:, i].min(), d[:, i].max()], [i, i], color=PALE, lw=1.3); a.scatter(d[:, i], [i] * 3, s=16, color=BLUE, ec="white", lw=.5, zorder=2); a.scatter(d[:, i].mean(), i, s=34, marker="D", color=INK, ec="white", lw=.6, zorder=3)
        a.axvline(0, color=INK, lw=.8); a.axhline(9.5, color=PALE, lw=.8); a.set(yticks=range(11), ylim=(10.6, -.6), xlabel="Multi-site minus TUH only (points)"); a.set_yticklabels([NAME[t] for t in TEN] + ["Mean"]); a.tick_params(axis="y", length=0); grid(a, "x"); head(a, l, f"Chiku-{z.upper()}")
    save(f, "pools")

def identifiers():
    f, a = plt.subplots(figsize=(3.6, 2.5), gridspec_kw=dict(left=.15, right=.97, top=.95, bottom=.18)); H = defaultdict(list)
    for k in RUN:
        if k.startswith("v2_msp_"): p = k.split("_"); H[p[2], int(p[5][1:])].append(ETA[k, "learned_peak", "dev"])
    for o, q, c, l, m, y in (("state", "eta", BLUE, "band power, overall", "o", .243), ("rawsec", "eta", ORANGE, "waveform, overall", "s", .137), ("state", "location", AQUA, "band power, location only", "D", .049)):
        x = sorted(n for (z, n) in H if z == o); v = [[float(r[q]) for r in H[o, n]] for n in x]; assert all(len(z) == 3 for z in v); a.errorbar(x, [np.mean(z) for z in v], yerr=[se(z) for z in v], fmt="-" + m, color=c, lw=1.6, ms=4, elinewidth=.9); a.text(900 if y > .06 else 260, y, l, fontsize=7.2, ha="center" if y > .06 else "left")
    a.set_xscale("log"); a.set(xlabel="Archive identifiers sharing 25 hours", ylabel=r"Development score", ylim=(.03, .27)); a.set_xticks([100, 300, 1000, 3000], ["100", "300", "1,000", "3,000"]); a.minorticks_off(); grid(a); save(f, "identifiers")

def depth():
    f, ax = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(left=.08, right=.985, top=.87, bottom=.17, wspace=.27)); a = ax[0]; H = json.load(open(I / "hardware_profile_cpu.json"))["models"]; Z = ["t1", "t2", "t3", "xs", "s"]; x = [H[s]["b1_e2e_ms"] for s in Z]
    for k, c in (("direct", PALE), ("distill", AQUA)): v = [[float(ETA[f"v2_msd4_{k}_{s}_w400k_r{i}", "learned_peak", "dev"]["eta"]) for i in range(5)] for s in Z]; a.errorbar(x, [np.mean(q) for q in v], yerr=[se(q) for q in v], fmt="-o", color=c, lw=1.6, ms=4, elinewidth=.9)
    a.axhline(float(ETA["v2_ms_chiku_l_adamw_w1600k_r0", "learned_peak", "dev"]["eta"]), color=INK, lw=.9, ls=(0, (3, 2))); a.text(7.3, .3035, "teacher, 36 ms", fontsize=7.2, ha="right"); a.text(5.2, .273, "distilled", fontsize=7.2); a.text(5.2, .233, "trained directly", fontsize=7.2); a.set(xlabel="Time per ten-second window (ms)", ylabel=r"Development EEG-ness, $\eta_{\rm dev}$", ylim=(.15, .315)); grid(a); head(a, "A", "Imitation against direct training")
    a = ax[1]; L = defaultdict(list); [L[r["run"]].append(float(r["transient_r2"])) for r in rd("layers")]
    for k, c, ls, l, y in (("v2_ms_chiku_l_adamw_w1600k_r0", BLUE, "-", "Chiku-L, AdamW", .262), ("v2_ms_chiku_l_muon_w1600k_r2", BLUE, "--", "Chiku-L, Muon", .204), ("v2_ms_state_m_adamw_w800k_r0", AQUA, "-", "Spectral M", .235), ("v2_ms_W_m_adamw_w800k_r0", ORANGE, "-", "Flat-Wave M", .082)): v = L[k]; a.plot(np.linspace(0, 1, len(v)), v, color=c, ls=ls, marker="o", ms=3.2, lw=1.6); a.text(1.03, y, l, fontsize=7.1, va="center")
    a.set(xlim=(-.03, 1.42), xticks=[0, .5, 1], xlabel="Depth in the encoder", ylabel="Transient activity explained, $R^2$", ylim=(.02, .29)); a.set_xticklabels(["first", "middle", "last"]); grid(a); head(a, "B", "Where transients are readable"); save(f, "depth")

if __name__ == "__main__":
    F = dict(identifiers=identifiers, depth=depth, neural=neural, views=views, pools=pools, target=target, budget=budget, loss=loss, within=within, sites=sites, readout=readout, screening=screening, atlas=atlas, fair=fair, lead=lead, three=three, size=size)
    for n in sys.argv[1:] or F: F[n]()
