"""Fréchet distance between datasets (ImageNet ResNet-50 features, 64 principal components).

Reads domain_map.csv written by `python scripts/run.py analyze` and draws the lower triangle of the
distance matrix.

Usage:  python scripts/fig_domain_distance.py --results <project_root>/results/analysis --out <project_root>/results/figures
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402

from dermshift.figures import INK, SINGLE, _save  # noqa: E402  (also applies the shared style)

ORDER = ["ham10000", "isic2018_test", "isic2018_pool", "ph2", "bcn20000"]
LABEL = {"ham10000": "HAM10000", "isic2018_test": "ISIC test", "isic2018_pool": "ISIC train", "ph2": "PH2",
         "bcn20000": "BCN20000"}


def main(results: Path, out: Path):
    dm = pd.read_csv(results / "domain_map.csv")
    M = pd.DataFrame(np.nan, index=ORDER, columns=ORDER)
    for r in dm.itertuples():
        M.loc[r.set_a, r.set_b] = M.loc[r.set_b, r.set_a] = r.fid_pca
    v = M.to_numpy(float)
    vmax = np.nanmax(v)
    shown = np.where(np.triu(np.ones_like(v, bool)), np.nan, v)
    fig = plt.figure(figsize=(SINGLE, 2.35))
    ax = fig.add_axes([0.24, 0.24, 0.62, 0.72])
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
    ax.imshow(shown, cmap=ramp, vmin=0, vmax=vmax)
    for i in range(len(ORDER)):
        for j in range(i):
            ax.text(j, i, f"{v[i, j]:.0f}", ha="center", va="center", fontsize=6.6,
                    color="white" if v[i, j] > 0.55 * vmax else INK)
    ax.set_xticks(range(len(ORDER)), [LABEL[o] for o in ORDER], rotation=35, ha="right", fontsize=6.2)
    ax.set_yticks(range(len(ORDER)), [LABEL[o] for o in ORDER], fontsize=6.2)
    ax.set_xlim(-0.5, len(ORDER) - 1.5)
    ax.set_ylim(len(ORDER) - 0.5, 0.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    out.mkdir(parents=True, exist_ok=True)
    for f in _save(fig, out / "domain_distance"):
        print(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.results, a.out)
