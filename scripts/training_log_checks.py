"""Training-log checks reported in the paper.

Usage:
    python scripts/training_log_checks.py logs        # released logs
    python scripts/training_log_checks.py <project_root>/runs

1. Discussion (limitations): gain in validation Dice from selecting the best epoch
   (best val_dice minus val_dice at the last logged epoch), per training set.
2. Appendix A (cascade): maximum and final gate_mean (or omega_mean) (and final omega_std if logged)
   for every cascade run.
"""
import sys
from pathlib import Path
import pandas as pd

runs = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
logs = sorted(runs.glob("*/*/seed*/train_log.csv"))
print(f"{len(logs)} train_log.csv files found under {runs.resolve()}")

rows = []
for f in logs:
    d = pd.read_csv(f)
    seed_dir, exp_dir, dom_dir = f.parent, f.parent.parent, f.parent.parent.parent
    r = {"train": dom_dir.name, "arch": exp_dir.name, "seed": seed_dir.name,
         "epochs": len(d), "gain_pp": 100 * (d["val_dice"].max() - d["val_dice"].iloc[-1])}
    gcol = next((c for c in ("gate_mean", "omega_mean") if c in d
                 and pd.to_numeric(d[c], errors="coerce").notna().any()), None)
    if gcol:
        om = pd.to_numeric(d[gcol], errors="coerce")
        r["epoch_max"] = int(d["epoch"].iloc[om.idxmax()])
        r["omega_max"] = om.max()
        r["omega_last"] = om.dropna().iloc[-1]
        if "omega_std" in d:
            os_ = pd.to_numeric(d["omega_std"], errors="coerce").dropna()
            r["omega_std_last"] = os_.iloc[-1] if len(os_) else float("nan")
    rows.append(r)
t = pd.DataFrame(rows)

print("\n1) Best-epoch gain in validation Dice (pp), per training set")
print(t.groupby("train")["gain_pp"].agg(["count", "median", "max"]).round(2).to_string())
print(f"   median across training sets: {t.groupby('train')['gain_pp'].median().min():.2f}"
      f"--{t.groupby('train')['gain_pp'].median().max():.2f} pp; max {t['gain_pp'].max():.2f} pp")

if "omega_max" in t:
    c = t.dropna(subset=["omega_max"])
    print(f"\n2) Cascade gate ({len(c)} runs)")
    cols = [k for k in ["train", "arch", "seed", "epochs", "epoch_max", "omega_max", "omega_last", "omega_std_last"] if k in c]
    print(c[cols].round(4).to_string(index=False))
    print(f"   max range {c['omega_max'].min():.2f}--{c['omega_max'].max():.2f}; "
          f"final range {c['omega_last'].min():.2f}--{c['omega_last'].max():.2f}")
