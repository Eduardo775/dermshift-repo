"""Builds training_summary.csv (one row per run) from DONE.json and train_log.csv.

Usage (from the project folder):
    python scripts/make_training_summary.py <project_root>/runs logs/training_summary.csv

Columns
    train, arch, seed       run identifiers
    status                  early_stop or max_epochs (DONE.json)
    epochs                  number of logged epochs
    best_epoch              epoch of the selected checkpoint (0-based)
    best_val_dice           validation Dice at best_epoch
    last_val_dice           validation Dice at the last logged epoch
    best_epoch_gain_pp      100 * (best_val_dice - last_val_dice)
    train_hours             training time without validation (DONE.json)
    train_hours_per_100ep   train_hours / epochs * 100
    peak_mem_gb             peak GPU memory (max over epochs)
    gate_mean_max, gate_mean_last   cascade only
"""
import json
import sys
from pathlib import Path

import pandas as pd

runs = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "training_summary.csv")

rows = []
for log in sorted(runs.glob("*/*/seed*/train_log.csv")):
    d = pd.read_csv(log)
    done_f = log.parent / "DONE.json"
    done = json.loads(done_f.read_text()) if done_f.exists() else {}
    r = {"train": log.parent.parent.parent.name, "arch": log.parent.parent.name,
         "seed": int(log.parent.name.replace("seed", "")),
         "status": done.get("status", "NOT_DONE"), "epochs": len(d),
         "best_epoch": int(d.loc[d["val_dice"].idxmax(), "epoch"]),
         "best_val_dice": d["val_dice"].max(), "last_val_dice": d["val_dice"].iloc[-1]}
    r["best_epoch_gain_pp"] = 100 * (r["best_val_dice"] - r["last_val_dice"])
    if "best_epoch" in done and int(done["best_epoch"]) != r["best_epoch"]:
        print(f"WARNING {log.parent}: best_epoch in DONE.json ({done['best_epoch']}) != log ({r['best_epoch']})")
    th = done.get("train_hours")
    r["train_hours"] = th
    r["train_hours_per_100ep"] = th / len(d) * 100 if th is not None else None
    if "peak_mem_gb" in d:
        r["peak_mem_gb"] = pd.to_numeric(d["peak_mem_gb"], errors="coerce").max()
    for col in ("gate_mean", "omega_mean"):
        if col in d and pd.to_numeric(d[col], errors="coerce").notna().any():
            g = pd.to_numeric(d[col], errors="coerce").dropna()
            r["gate_mean_max"], r["gate_mean_last"] = g.max(), g.iloc[-1]
            break
    rows.append(r)

t = pd.DataFrame(rows).round(4)
t.to_csv(out, index=False)
print(f"{len(t)} runs written to {out}")
print(f"status: {t['status'].value_counts().to_dict()}")
print(t.groupby("train")[["epochs", "train_hours", "train_hours_per_100ep", "best_epoch_gain_pp"]]
      .agg(["min", "max"]).round(2).to_string())
