"""BCN20000 expected Dice per stratum with 95% bootstrap confidence intervals (Supplementary Table).

Reproduces G6_bcn_expected_dice.csv (pooled isotonic map of architecture disagreement, fitted on the six
labelled out-of-domain pairs) and adds, per stratum and training set, a percentile bootstrap CI of the mean
over images (10,000 resamples, seed 2026). Images without anatomical site are reported as "Unknown".

Requires G6_indicators_per_image.csv (written by scripts/isotonic_lodo.py) for the labelled pairs.

Usage:
    python scripts/bcn_strata_ci.py --runs <project_root>/runs --manifests <project_root>/manifests --analysis <project_root>/results/analysis

Outputs (in --analysis):
    G6_bcn_indicators_per_image.csv   per-image BCN20000 disagreement and expected Dice (cache; reused if present)
    G6_bcn_strata_ci.csv              n, mean, 95% CI per stratum and training set
    G6_bcn_strata_ci.tex              rows for the supplementary table
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dermshift.analysis import indicators  # noqa: E402

EXPERIMENTS = ["unet", "resnet50_unet", "deeplabv3plus", "attention_unet", "transunet", "swin_unet", "cascade"]
SEEDS = (42, 43, 44)
DOMAINS = ["ham", "ham_matched", "isic2018"]
IND = "arch_disagreement"
N_BOOT, RNG_SEED = 10_000, 2026
VARS = [("anatom_site", "Anatomical site"), ("diagnosis_1", "Diagnosis (class)"), ("dx", "Diagnosis")]


def main(a):
    lab = pd.read_csv(a.analysis / "G6_indicators_per_image.csv")
    v = lab[[IND, "dice"]].dropna()
    imap = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(v[IND], v["dice"])

    cache = a.analysis / "G6_bcn_indicators_per_image.csv"
    if cache.exists():
        B = pd.read_csv(cache, keep_default_na=False)
        print(f"read {cache}")
    else:
        man = pd.read_csv(a.manifests / "bcn20000.csv", keep_default_na=False)
        ex_f = a.manifests / "bcn20000_excluded.csv"
        excl = set(pd.read_csv(ex_f)["image_id"].astype(str)) if ex_f.exists() else set()
        parts = []
        for dom in DOMAINS:
            ind = indicators(a.runs, dom, EXPERIMENTS, SEEDS, "bcn20000")
            ind = ind[~ind["image_id"].isin(excl)]
            t = ind.merge(man[["image_id", "diagnosis_1", "anatom_site", "dx"]], on="image_id")
            t["expected_dice"] = imap.predict(t[IND].fillna(t[IND].median()))
            parts.append(t.assign(train_domain=dom))
            print(f"{dom:12s} n={len(t)}")
        B = pd.concat(parts, ignore_index=True)
        B.to_csv(cache, index=False)
    B["anatom_site"] = B["anatom_site"].replace("", "Unknown")

    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for dom in DOMAINS:
        d = B[B["train_domain"] == dom]
        groups = [("All images", "All images", d)]
        for col, label in VARS:
            for s, g in d.groupby(col):
                if s == "":
                    continue
                groups.append((label, s, g))
        for var, s, g in groups:
            x = g["expected_dice"].to_numpy()
            idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
            lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
            rows.append({"variable": var, "stratum": s, "train_domain": dom, "n": len(x),
                         "mean": x.mean(), "ci95_low": lo, "ci95_high": hi})
    R = pd.DataFrame(rows)
    R.round(4).to_csv(a.analysis / "G6_bcn_strata_ci.csv", index=False)

    W = R.pivot_table(index=["variable", "stratum", "n"], columns="train_domain",
                      values=["mean", "ci95_low", "ci95_high"], sort=False)
    lines, prev = [], None
    rename = {"Benign soft tissue proliferations - Vascular": "Vascular proliferation (benign)"}
    for (var, s, n), r in W.iterrows():
        cells = [f"{r[('mean', d)]:.2f} [{r[('ci95_low', d)]:.2f}, {r[('ci95_high', d)]:.2f}]" for d in DOMAINS]
        if prev is not None and var != prev:
            lines.append(r"\midrule")
        lines.append(f"{var if var != prev else ''} & {rename.get(s, s)} & {n:,} & " + " & ".join(cells) + r" \\")
        prev = var
    (a.analysis / "G6_bcn_strata_ci.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--manifests", type=Path, required=True)
    p.add_argument("--analysis", type=Path, required=True)
    main(p.parse_args())
