"""Leave-one-dataset-out validation of the isotonic map (disagreement -> expected Dice) used for BCN20000.

The paper fits one isotonic map on all labelled out-of-domain pairs pooled
(ham_matched, ham -> ISIC 2018 test and PH2; isic2018 -> HAM10000 val and PH2) and applies it to BCN20000.
Here the map is refitted with one labelled target dataset left out and evaluated on that dataset.

Usage (from the code folder, with the project's venv):
    python scripts/isotonic_lodo.py --runs <project_root>/runs --avg <project_root>/results/analysis/per_image_seed_avg.csv --out <project_root>/results/analysis

Outputs:
    G6_indicators_per_image.csv  per-image indicators and observed Dice (cache; reused if present)
    G6_isotonic_lodo.csv         per held-out dataset, training set and indicator: observed and expected
                                 mean Dice, mean error (expected - observed), per-image MAE, and the same
                                 quantities for the in-sample map (fitted on all pairs) for comparison
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dermshift.analysis import indicators  # noqa: E402

EXPERIMENTS = ["unet", "resnet50_unet", "deeplabv3plus", "attention_unet", "transunet", "swin_unet", "cascade"]
SEEDS = (42, 43, 44)
PAIRS = [("ham_matched", "isic2018_test"), ("ham_matched", "ph2"), ("isic2018", "ham10000_val"),
         ("isic2018", "ph2"), ("ham", "isic2018_test"), ("ham", "ph2")]
INDICATORS = ["arch_disagreement", "seed_disagreement"]


def build_table(runs: Path, avg: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for dom, ds in PAIRS:
        ind = indicators(runs, dom, EXPERIMENTS, SEEDS, ds)
        y = avg[(avg.domain == dom) & (avg.set == ds)].groupby("image_id")["dice"].mean()  # mean over architectures
        t = ind.merge(y.rename("dice"), left_on="image_id", right_index=True)
        parts.append(t.assign(train_domain=dom, set=ds))
        print(f"{dom:12s} {ds:14s} n={len(t)}")
    return pd.concat(parts, ignore_index=True)


def fit(df, c):
    v = df[[c, "dice"]].dropna()
    return IsotonicRegression(increasing=False, out_of_bounds="clip").fit(v[c], v["dice"])


def summarise(df, pred, tag):
    err = pred - df["dice"].to_numpy()
    return {f"expected_mean_{tag}": pred.mean(), f"mean_error_{tag}": err.mean(), f"mae_{tag}": np.abs(err).mean()}


def main(a):
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.out / "G6_indicators_per_image.csv"
    if cache.exists():
        T = pd.read_csv(cache)
        print(f"read {cache}")
    else:
        T = build_table(a.runs, pd.read_csv(a.avg))
        T.to_csv(cache, index=False)
    rows = []
    for c in INDICATORS:
        full = fit(T, c)
        for held in sorted(T["set"].unique()):
            m = fit(T[T["set"] != held], c)
            for dom in sorted(T.loc[T["set"] == held, "train_domain"].unique()):
                d = T[(T["set"] == held) & (T["train_domain"] == dom)].dropna(subset=[c, "dice"])
                x = d[c].to_numpy()
                r = {"indicator": c, "held_out_set": held, "train_domain": dom, "n": len(d),
                     "observed_mean": d["dice"].mean(),
                     "spearman_rho": st.spearmanr(x, d["dice"])[0]}
                r.update(summarise(d, m.predict(x), "lodo"))
                r.update(summarise(d, full.predict(x), "insample"))
                rows.append(r)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(a.out / "G6_isotonic_lodo.csv", index=False)
    with pd.option_context("display.width", 200):
        print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--avg", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
