"""Seed-based post hoc analyses of the paper: S6 (between-seed null for boundary concentration,
Table 6 and Appendix Table A3) and the seed-pair sensitivity of the paired gap (Appendix Table A4).

Input: per_image_long.csv written by `python scripts/run.py analyze`.

Usage:
    python scripts/seed_analyses.py results/per_image_long.csv results/

Outputs:
    S6_seed_null.csv    tau, direction, architecture, ratio, R0, excess and 95% bootstrap CI
    seed_pair_sensitivity.csv   gap per in-domain/out-of-domain seed combination with 95% bootstrap CI

Definitions (Appendix B of the paper)
    Paired gap      mean over images of (in-domain - out-of-domain), per-image values averaged over seeds, in pp.
    R0              mean|dNSD| / mean|dDice| over images and the three seed pairs of the in-domain model.
    Excess          NSD gap - R0 * Dice gap. CI: 10,000 bootstrap resamples of images, R0 re-estimated in each.
    Seed pairs      gap computed for each of the 3 x 3 in-domain/out-of-domain seed combinations;
                    CI: 10,000 bootstrap resamples of images.
Bootstrap intervals depend on the random seed (RNG_SEED); the last digit may differ from the paper.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RNG_SEED = 2026
ARCH = ["unet", "resnet50_unet", "deeplabv3plus", "attention_unet", "transunet", "swin_unet", "cascade"]
# direction: (in-domain training set, out-of-domain training set, evaluation set)
DIRS = {"HAM->ISIC test": ("isic2018", "ham_matched", "isic2018_test"),
        "ISIC->HAM val": ("ham_matched", "isic2018", "ham10000_val"),
        "HAM->ISIC val": ("isic2018", "ham_matched", "isic2018_val")}
TAUS = ["nsd_0.5pct", "nsd_1pct", "nsd_2pct"]


def load(path):
    cols = ["image_id", "experiment", "domain", "seed", "set", "dice"] + TAUS
    return pd.read_csv(path, usecols=cols)


def wide(L, arch, dom, st, metric):
    """images x seeds matrix (aligned on image_id)."""
    return (L[(L.experiment == arch) & (L.domain == dom) & (L.set == st)]
            .pivot_table(index="image_id", columns="seed", values=metric).sort_index())


def s6(L, rng, n_boot=10000):
    rows = []
    for tau in TAUS:
        for name in ("HAM->ISIC test", "ISIC->HAM val"):
            ind, outd, st = DIRS[name]
            for a in ARCH:
                ID, OD = wide(L, a, ind, st, "dice"), wide(L, a, outd, st, "dice")
                IN, ON = wide(L, a, ind, st, tau), wide(L, a, outd, st, tau)
                idx = ID.index.intersection(OD.index)
                ID, OD, IN, ON = (m.loc[idx].to_numpy() for m in (ID, OD, IN, ON))
                dD = (ID.mean(1) - OD.mean(1)) * 100
                dN = (IN.mean(1) - ON.mean(1)) * 100
                pairs = list(itertools.combinations(range(ID.shape[1]), 2))
                aD = np.stack([np.abs(ID[:, s] - ID[:, t]) for s, t in pairs], 1).mean(1)  # per image
                aN = np.stack([np.abs(IN[:, s] - IN[:, t]) for s, t in pairs], 1).mean(1)
                R0 = aN.mean() / aD.mean()
                exc = dN.mean() - R0 * dD.mean()
                b = rng.integers(0, len(dD), size=(n_boot, len(dD)))
                R0b = aN[b].mean(1) / aD[b].mean(1)
                excb = dN[b].mean(1) - R0b * dD[b].mean(1)
                lo, hi = np.percentile(excb, [2.5, 97.5])
                rows.append(dict(tau=tau, direction=name, arch=a, n=len(dD), ratio=dN.mean() / dD.mean(),
                                 R0=R0, excess=exc, excess_ci95_low=lo, excess_ci95_high=hi))
    return pd.DataFrame(rows)


def seed_pairs(L, rng, n_boot=10000):
    rows = []
    for name, (ind, outd, st) in DIRS.items():
        for a in ARCH:
            for metric in ("dice", "nsd_1pct"):
                I, O = wide(L, a, ind, st, metric), wide(L, a, outd, st, metric)
                idx = I.index.intersection(O.index)
                I, O = I.loc[idx], O.loc[idx]
                b = rng.integers(0, len(idx), size=(n_boot, len(idx)))
                for si, so in itertools.product(I.columns, O.columns):
                    d = (I[si].to_numpy() - O[so].to_numpy()) * 100
                    lo, hi = np.percentile(d[b].mean(1), [2.5, 97.5])
                    rows.append(dict(direction=name, arch=a, metric=metric, seed_in=si, seed_out=so,
                                     n=len(d), gap=d.mean(), ci95_low=lo, ci95_high=hi))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/per_image_long.csv")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else src.parent)
    rng = np.random.default_rng(RNG_SEED)
    L = load(src)
    t6 = s6(L, rng)
    t6.round(4).to_csv(out / "S6_seed_null.csv", index=False)
    print(t6.round(2).to_string(index=False))
    sp = seed_pairs(L, rng)
    sp.round(4).to_csv(out / "seed_pair_sensitivity.csv", index=False)
    g = sp.groupby(["direction", "arch", "metric"]).agg(
        gap_min=("gap", "min"), gap_max=("gap", "max"),
        ci_excl_zero=("ci95_low", lambda s: int((s > 0).sum())))
    print(g.round(1).to_string())
    print(f"positive gaps: {(sp.gap > 0).sum()} of {len(sp)}")
