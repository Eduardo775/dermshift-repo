"""Label-free failure indicators as two separate figures (paper Figs. failure-a and failure-b).

Usage:  python scripts/fig_failure_split.py --results <project_root>/results/analysis --out <project_root>/results/figures
Writes failure_aurc.pdf/.png and bcn_expected_dice.pdf/.png.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from dermshift.figures import (DOMAINS, DOM_COLOR, DOM_MARK, DOUBLE, GRID, INK, MUTED, IND,
                               _save, _xgrid)

SHORT_DOM = {"ham": "HAM full", "ham_matched": "HAM matched", "isic2018": "ISIC train"}
SHORT_SET = {"isic2018_test": "ISIC test", "ph2": "PH2", "ham10000_val": "HAM val", "isic2018_val": "ISIC val"}


def fig_aurc(fp: pd.DataFrame, out: Path):
    combos = fp[["train_domain", "set"]].drop_duplicates()
    combos = combos.assign(k=combos.train_domain.map(DOMAINS.index)).sort_values(["k", "set"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.62, 2.3))
    for i, r in combos.iterrows():
        s = fp[(fp.train_domain == r.train_domain) & (fp["set"] == r["set"])]
        o, rnd = s.aurc_oracle.iloc[0], s.aurc_random.iloc[0]
        ax.plot([o, rnd], [i, i], color=GRID, lw=3, solid_capstyle="butt", zorder=1)
        ax.plot([o], [i], marker="|", ms=9, mew=1.4, color=INK, zorder=2)
        ax.plot([rnd], [i], marker="|", ms=9, mew=1.4, color=MUTED, zorder=2)
        for j, (k, (lab, c, mk)) in enumerate(IND.items()):
            v = s[s.indicator == k]
            if len(v):
                ax.scatter(v.aurc, [i + (j - 1) * 0.2], marker=mk, s=24, color=c, edgecolor="white", lw=0.6, zorder=3)
    ax.set_yticks(range(len(combos)), [f"{SHORT_DOM[r.train_domain]} → {SHORT_SET[r['set']]}" for _, r in combos.iterrows()])
    ax.set_ylim(len(combos) - 0.5, -0.5)
    ax.set_xlabel("AURC (lower is better)")
    _xgrid(ax)
    h = [Line2D([], [], ls="", marker=mk, ms=4.5, mfc=c, mec="white", label=lab) for lab, c, mk in IND.values()]
    h += [Line2D([], [], ls="", marker="|", ms=8, mew=1.4, color=INK, label="Oracle"),
          Line2D([], [], ls="", marker="|", ms=8, mew=1.4, color=MUTED, label="Random")]
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, columnspacing=0.9, handletextpad=0.2,
               fontsize=6.3)
    fig.tight_layout()
    return _save(fig, out)


def fig_bcn(bcn: pd.DataFrame, out: Path):
    b = bcn[bcn.variable == "anatom_site"].copy()
    b["stratum"] = b["stratum"].fillna("Not recorded")
    order = b[b.train_domain == "ham"].sort_values("mean")["stratum"].tolist()
    off = {"ham": -0.2, "ham_matched": 0.0, "isic2018": 0.2}
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.62, 2.1))
    for d in DOMAINS:
        s = b[b.train_domain == d].set_index("stratum")
        for i, st in enumerate(order):
            if st in s.index:
                ax.scatter([s.loc[st, "mean"]], [i + off[d]], marker=DOM_MARK[d], s=24, color=DOM_COLOR[d],
                           edgecolor="white", lw=0.6, zorder=3)
        allv = bcn[(bcn.variable == "all") & (bcn.train_domain == d)]
        if len(allv):
            ax.axvline(allv["mean"].iloc[0], color=DOM_COLOR[d], lw=0.8, ls=(0, (3, 2)), zorder=1)
    n = b.drop_duplicates("stratum").set_index("stratum")["count"]
    ax.set_yticks(range(len(order)), [f"{st} (n={int(n[st]):,})" for st in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlabel("Expected Dice on BCN20000")
    _xgrid(ax)
    h = [Line2D([], [], ls="", marker=DOM_MARK[d], ms=4.5, mfc=DOM_COLOR[d], mec="white", label=SHORT_DOM[d]) for d in DOMAINS]
    h += [Line2D([], [], color=MUTED, lw=0.8, ls=(0, (3, 2)), label="All images")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=0.9, handletextpad=0.2,
               fontsize=6.3)
    fig.tight_layout()
    return _save(fig, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    files = fig_aurc(pd.read_csv(res / "G6_failure_prediction.csv"), out / "failure_aurc")
    files += fig_bcn(pd.read_csv(res / "G6_bcn_expected_dice.csv"), out / "bcn_expected_dice")
    print("\n".join(str(f) for f in files))
