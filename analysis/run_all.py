"""Rebuild every derived file, table and figure from the aggregate results. Run from any directory."""
import subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
for d in ("tables", "figures", "derived"): (R / d).mkdir(exist_ok=True)
for s in ("reproduce", "overall", "trajectories", "alignment", "pooling", "relabel", "atlas", "tables", "figures"):
    print("==", s, flush=True); subprocess.run([sys.executable, "-B", str(R / "analysis" / f"{s}.py")], check=True, stdout=subprocess.DEVNULL)
print("tables, figures and derived are up to date")
