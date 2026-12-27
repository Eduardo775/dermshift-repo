Analysis outputs of the 63 models (seven architectures x three training sets x seeds 42-44), i.e. every
number reported in the paper. Produced by `python scripts/run.py analyze`, `duplicate-masks`,
`scripts/seed_analyses.py`, `scripts/s6val.py`, `scripts/isotonic_lodo.py` and `scripts/bcn_strata_ci.py`. File prefixes follow
Table 2 of the paper (G: pre-specified, S: secondary or post hoc).

| Files | Analysis |
|---|---|
| `G1_gap_tests.csv` | paired in-domain vs out-of-domain gap, all metrics (mean, bootstrap CI, Wilcoxon, Holm, rank-biserial `r_rb`) |
| `G2_gap_vs_tolerance.csv`, `G2_area_bias.csv`, `G2_sign_reversal.csv` | boundary tolerance, area bias and sign reversal |
| `G3G4_mixed_model_coefficients.csv`, `G3G4_dominance.csv` | mixed-effects model of out-of-domain Dice and dominance analysis |
| `G3_interventions.csv` | test-time colour normalisation and hair removal |
| `G4_reweighting.csv` | population reweighting |
| `G6_failure_prediction.csv`, `G6_bcn_expected_dice.csv` | label-free failure indicators (AURC) and BCN20000 expected Dice |
| `G6_indicators_per_image.csv` | per-image seed and architecture disagreement, entropy and observed Dice on the labelled out-of-domain sets |
| `G6_isotonic_lodo.csv` | leave-one-dataset-out validation of the isotonic map (`scripts/isotonic_lodo.py`) |
| `G6_bcn_indicators_per_image.csv` | per-image disagreement, expected Dice and metadata (diagnosis, anatomical site) of BCN20000 |
| `G6_bcn_strata_ci.csv` | BCN20000 expected Dice per stratum with 95% bootstrap CI (`scripts/bcn_strata_ci.py`) |
| `S1_*.csv` | mixed model of the paired gap |
| `S2_*.csv` | evaluation on the ISIC 2018 validation partition |
| `S3_*.csv`, `gt_shape_descriptors.csv` | reference-mask descriptors and tightness |
| `S4_*.csv` | area bias after removing gross failures |
| `S5_*.csv` | training vs test masks of the same photograph (61 duplicate pairs) |
| `S6_seed_null.csv` | between-seed null for boundary concentration (`scripts/seed_analyses.py`) |
| `S6_isic_val_10000.csv` | between-seed null on the ISIC 2018 validation partition, at tolerances of 0.5%, 1% and 2% (`scripts/s6val.py`) |
| `seed_pair_sensitivity.csv` | paired gap for each of the 3 x 3 seed combinations (`scripts/seed_analyses.py`) |
| `domain_map.csv` | Fréchet distance and MMD between datasets |
| `descriptors_*.csv` | per-image acquisition and population descriptors |
| `per_image_long.csv.gz` | per-image metrics of every model and seed (gzip; read directly with pandas) |
| `per_image_seed_avg.csv` | per-image metrics averaged over seeds (input of all tests) |
| `summary.json` | counts of excluded images and dominance shares |

In `G2_area_bias.csv` and `S2_area_bias_isic_val.csv`, `ci95_low`/`ci95_high` are the bootstrap interval of the
mean log area ratio, not of the median. `S6_seed_null.csv`, `S6_isic_val_10000.csv`,
`seed_pair_sensitivity.csv` and `G6_bcn_strata_ci.csv` use 10,000 bootstrap resamples with seed 2026.

To reproduce `S6_isic_val_10000.csv`, run from the repository root (`results/` is this folder):

```
python scripts/s6val.py results/per_image_long.csv.gz results/S6_isic_val_10000.csv
```

The BCN20000 expected Dice values are estimates from an isotonic map of architecture disagreement, not
measurements; `G6_isotonic_lodo.csv` reports how far the map's level was off on held-out labelled datasets.
In `G6_bcn_strata_ci.csv`, the diagnostic class "Indeterminate" contains the same 1,088 images as the diagnosis
"Solar or actinic keratosis"; the two rows differ only by bootstrap noise.

The full-HAM10000 runs with seeds 42 and 43 (13 runs) were retrained with the released partition after the
analyses had been specified (Appendix of the paper, pre-specification timeline); all files here use the
retrained runs.
