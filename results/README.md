# Results

Analysis outputs of the 63 models (seven architectures x three training sets x seeds 42-44), for the
analyses listed below. Produced by `python scripts/run.py analyze`, `duplicate-masks`,
`scripts/seed_analyses.py`, `scripts/s6val.py`, `scripts/isotonic_lodo.py` and `scripts/bcn_strata_ci.py`. File prefixes follow
Table 2 of the paper (G: pre-specified, S: secondary or post hoc).

| Files | Analysis |
|---|---|
| `G1_gap_tests.csv` | paired in-domain vs out-of-domain gap, all metrics (mean, bootstrap CI, Wilcoxon, Holm, rank-biserial `r_rb`) |
| `G2_area_bias.csv`, `G2_sign_reversal.csv` | area bias and sign reversal |
| `G6_failure_prediction.csv`, `G6_bcn_expected_dice.csv` | label-free failure indicators (AURC) and BCN20000 expected Dice |
| `G6_indicators_per_image.csv` | per-image seed and architecture disagreement, entropy and observed Dice on the labelled out-of-domain sets |
| `G6_isotonic_lodo.csv` | leave-one-dataset-out validation of the isotonic map (`scripts/isotonic_lodo.py`) |
| `G6_bcn_indicators_per_image.csv` | per-image disagreement, expected Dice and metadata (diagnosis, anatomical site) of BCN20000 |
| `G6_bcn_strata_ci.csv` | BCN20000 expected Dice per stratum with 95% bootstrap CI (`scripts/bcn_strata_ci.py`) |
| `S1_gap_model_coefficients_dice.csv` | mixed model of the paired gap in Dice |
| `S1_gap_dominance_nsd_1pct.csv` | dominance analysis of the paired gap in NSD at 1% |
| `S3_gt_annotation_descriptors.csv` | per-image reference-mask descriptors and tightness |
| `S4_area_bias_no_failures.csv`, `S4_failure_rate.csv`, `S4_summary.csv` | area bias after removing gross failures |
| `S6_seed_null.csv` | between-seed null for boundary concentration (`scripts/seed_analyses.py`) |
| `S6_isic_val_10000.csv` | between-seed null on the ISIC 2018 validation partition, at tolerances of 0.5%, 1% and 2% (`scripts/s6val.py`) |
| `seed_null_control.csv` | earlier run of the between-seed null with 2,000 resamples, superseded by `S6_seed_null.csv` and `S6_isic_val_10000.csv` |
| `seed_pair_sensitivity.csv` | paired gap for each of the 3 x 3 seed combinations (`scripts/seed_analyses.py`) |
| `descriptors_ham10000_val.csv`, `descriptors_isic2018_test.csv`, `descriptors_bcn20000.csv` | per-image acquisition and population descriptors |
| `summary.json` | counts of excluded images and dominance shares |

In `G2_area_bias.csv`, `ci95_low`/`ci95_high` are the bootstrap interval of the
mean log area ratio, not of the median. `S6_seed_null.csv`, `S6_isic_val_10000.csv`,
`seed_pair_sensitivity.csv` and `G6_bcn_strata_ci.csv` use 10,000 bootstrap resamples with seed 2026.

`S6_isic_val_10000.csv` is computed from the per-image metrics of every model and seed, which are not included in
this folder because of their size.

The BCN20000 expected Dice values are estimates from an isotonic map of architecture disagreement, not
measurements; `G6_isotonic_lodo.csv` reports how far the map's level was off on held-out labelled datasets.
In `G6_bcn_strata_ci.csv`, the diagnostic class "Indeterminate" contains the same 1,088 images as the diagnosis
"Solar or actinic keratosis"; the two rows differ only by bootstrap noise.
 
