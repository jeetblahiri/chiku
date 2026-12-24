"""Every design choice on one scale: paired changes in frozen transfer, learned site features, ten fixed test sets."""
import csv, json, re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
R = Path(__file__).resolve().parents[1]
TASKS = ["tuab", "tusz", "siena", "tusl", "sleepedf", "bcic2a", "physiomi", "erpcore_p3", "erpcore_lrp", "erpcore_n2pc"]
S = defaultdict(dict)
for r in csv.DictReader(open(R / "analysis/inputs/transfer.csv")):
    S[r["run"], r["readout"]][r["task"]] = float(r["score"])
RUNS = {r["run"]: r for r in csv.DictReader(open(R / "analysis/inputs/runs.csv"))}
LP, GP, PA = "learned_peak", "global_peak", "chiku_peak"
full = lambda k, ro: all(t in S.get((k, ro), {}) for t in TASKS)

def pairs(a, b, seeds, ra=LP, rb=LP):
    """a minus b for every seed present in both"""
    out = []
    for s in seeds:
        x, y = a % s, b % s
        if full(x, ra) and full(y, rb):
            out.append([S[x, ra][t] - S[y, rb][t] for t in TASKS])
    return out

C, K = {}, "v2_ms_chiku_{}_{}_w{}k_r%d"
P1, P1B = "v2_p1_{}_s_w400k_r%d", "v2_p1b_{}_s_w400k_r%d"
r3 = range(3)
# target
C["Add band power to a waveform target"] = pairs(P1B.format("dual_nll_patch"), P1B.format("raw_nll_patch"), r3)
C["Add waveform to a band-power target"] = sum([pairs(f"v2_ms_chiku_{z}_{o}_w800k_r%d", f"v2_ms_state_{z}_{o}_w800k_r%d", r3) for z in "sm" for o in ("muon", "adamw")], []) \
    + sum([pairs(f"v2_tuh_dual_{z}_muon_w800k_r%d", f"v2_tuh_chiku_{z}_muon_w800k_r%d", r3) for z in "sm"], [])
C["Learn the error variance (waveform)"] = pairs(P1.format("raw_nll_sec"), P1.format("raw_mse_sec"), r3)
C["Learn the error variance (band power)"] = pairs(P1.format("state_nll_sec"), P1.format("state_mse_sec"), r3)
C["Hide time blocks, not random patches"] = pairs(P1.format("raw_mse_patch"), P1.format("mae_rand_phys"), r3)
C["Three derived streams, not one signal"] = pairs(P1.format("mae_rand_phys"), P1.format("mae_rand_raw"), r3)
# budget
C["Muon instead of AdamW"] = sum([pairs(K.format(z, "muon", w), K.format(z, "adamw", w), r3) for z in "sml" for w in (800, 1600)], [])
C["Train twice as long"] = sum([pairs(K.format(z, o, 1600), K.format(z, o, 800), r3) for z in "sml" for o in ("muon", "adamw")], [])
C["9.5 times the parameters (S to L)"] = sum([pairs(K.format("l", o, w), K.format("s", o, w), r3) for o in ("muon", "adamw") for w in (800, 1600)], [])
C["Eight times the archive (TUH to multi-site)"] = sum([pairs(K.format(z, "muon", 800), f"v2_tuh_dual_{z}_muon_w800k_r%d", r3) for z in "sm"], [])
C["Learn from a large teacher"] = sum([pairs(f"v2_msd4_distill_{z}_w400k_r%d", f"v2_msd4_direct_{z}_w400k_r%d", range(5)) for z in ("t1", "t2", "t3", "xs", "s")], [])
# readout: all encoders with a complete battery
allr = [k for k in RUNS if full(k, LP) and full(k, GP) and full(k, PA)]
C["Keep scalp sites in the readout"] = [[S[k, LP][t] - S[k, GP][t] for t in TASKS] for k in allr]
C["Append simple spectral features"] = [[S[k, PA][t] - S[k, LP][t] for t in TASKS] for k in allr]

if __name__ == "__main__":
    rows = []
    print(f"{'':46s} n  " + " ".join(f"{t[-6:]:>6s}" for t in TASKS) + "   mean  se  up")
    for k, v in C.items():
        assert v, k
        m = [mean(c) for c in zip(*v)]; o = [mean(x) for x in v]
        print(f"{k:46s}{len(v):3d} " + " ".join(f"{x:+6.2f}" for x in m) + f"  {mean(o):+.2f} {stdev(o)/len(o)**.5:.2f} {sum(x>0 for x in o)}/{len(o)}")
        rows.append([k, len(v), *[f"{x:.4f}" for x in m], *[sum(x > 0 for x in c) for c in zip(*v)], f"{mean(o):.4f}", f"{stdev(o)/len(o)**.5:.4f}", sum(x > 0 for x in o)])
    with open(R / "derived/atlas.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["choice", "pairs", *TASKS, *[f"up_{t}" for t in TASKS], "overall", "se", "up_overall"]); w.writerows(rows)
