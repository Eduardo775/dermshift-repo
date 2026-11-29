# DermShift

Code, training logs and analysis outputs for *Where the Boundary Is Drawn: Annotation Differences and Cross-Dataset Error in Dermoscopic Lesion Segmentation*.

The study trains seven segmentation architectures on HAM10000, on a size-matched HAM10000 subset and on
ISIC 2018 (three seeds each, 63 models), evaluates them on HAM10000, ISIC 2018 and PH2 with paired per-image
statistics, and estimates label-free risk on BCN20000. The repository reproduces every number, table and
figure of the paper.

## Layout

```
configs/      base.yaml (shared protocol), models/*.yaml (one file per architecture), local.example.yaml
dermshift/    package: data, models, training, evaluation, analysis, figures
scripts/      run.py (command-line interface) and stand-alone scripts (see below)
data/         released partitions and duplicate reviews (installed by `prepare`)
logs/         per-epoch training logs of the 63 models and training_summary.csv
results/      analysis outputs of the paper (CSV)
tests/        unit tests and an end-to-end test on synthetic data
```

## Installation

Python 3.10 or newer. Install PyTorch for your CUDA version first, then the remaining dependencies:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m pytest -q tests          # about 6 minutes on CPU
```

The models of the paper were trained with Python 3.12.10, PyTorch 2.11.0 (CUDA 12.8, cuDNN 9.19),
segmentation-models-pytorch 0.5.0, timm 1.0.30 and Albumentations 2.0.8 on one NVIDIA RTX 5060 Ti (16 GB).

## Data

Download the datasets and place them under one folder (`datasets_root`):

| Dataset | Source | Folder |
|---|---|---|
| HAM10000 images, metadata and lesion masks | Harvard Dataverse, doi:10.7910/DVN/DBW86T | `HAM10000/` |
| ISIC 2018 Task 1 (training, validation, test) | ISIC Challenge 2018 data page | `ISIC2018/` |
| PH2 | PH2 database (Mendonça et al., 2013) | `PH2Dataset/` |
| BCN20000 (optional, no masks) | ISIC Archive, collection 249: `isic image download --collections 249 BCN20000/images` | `BCN20000/` |

The expected file layout is documented in `dermshift/paths.py`. Copy `configs/local.example.yaml` to
`configs/local.yaml` and set `datasets_root` and `project_root` (where caches, runs and results are written).
No images or masks are distributed in this repository.

## Reproducing the study

```bash
python scripts/run.py env                 # check PyTorch, GPU and paths
python scripts/run.py prepare             # manifests, caches, duplicate screening, partitions
python scripts/run.py verify-duplicates   # NCC of cross-set candidates, exclusion lists
python scripts/run.py queue               # 63 training runs + evaluations (resumable)
python scripts/run.py analyze             # results/analysis/*.csv
python scripts/run.py duplicate-masks     # analysis S5
python scripts/run.py figures             # figures and tables -> results/figures
python scripts/run.py panel --mode typical
```

Stand-alone scripts, run after `analyze` (`<A>` = `<project_root>/results/analysis`,
`<F>` = `<project_root>/results/figures`):

```bash
python scripts/fig_failure_split.py   --results <A> --out <F>   # failure_aurc, bcn_expected_dice
python scripts/fig_domain_distance.py --results <A> --out <F>   # domain_distance
python scripts/seed_analyses.py <A>/per_image_long.csv <A>      # S6 and seed-pair sensitivity
python scripts/isotonic_lodo.py --runs <project_root>/runs --avg <A>/per_image_seed_avg.csv --out <A>
python scripts/bcn_strata_ci.py --runs <project_root>/runs --manifests <project_root>/manifests --analysis <A>
```

`isotonic_lodo.py` validates the isotonic map from disagreement to expected Dice by leaving out one labelled
dataset at a time; `bcn_strata_ci.py` reports the BCN20000 expected Dice per stratum with bootstrap confidence
intervals (run `isotonic_lodo.py` first). Both cache their per-image indicators, which are released in `results/`.

`prepare` installs the partitions released in `data/`, so the same images are used in every set. `queue` can be
stopped at any time and resumes from the last checkpoint. Single runs can be launched with `train` and
`evaluate` (see `python scripts/run.py -h`); any configuration value can be overridden with `--set key=value`.

Training time, excluding validation, was 0.2–1.4 h per run on the size-matched and ISIC 2018 training sets
and 1.2–5.5 h per run on the full HAM10000 set (per-run values in `logs/training_summary.csv`).

## HAM10000 partition

`data/ham10000_split.csv` is the partition used for all 63 models (train 9,013 / val 1,002 images;
`StratifiedGroupKFold` grouped by lesion, seed 2026, 10 folds, fold 0 as val).

SHA-256: `942090B72C13F67E9A0ED413E2A9EEC8681951E1B0BA36D302A9D9784F56DF2F`

```
Windows:      Get-FileHash data\ham10000_split.csv -Algorithm SHA256
Linux/macOS:  sha256sum data/ham10000_split.csv
```

`.gitattributes` keeps CSV files byte-identical across operating systems, so the hash matches after cloning.

## Training logs

`logs/<training set>/<architecture>/seed<NN>/train_log.csv` holds one row per epoch for each of the 63 models;
`logs/training_summary.csv` has one row per run (columns in `logs/README.md`).

```bash
python scripts/training_log_checks.py logs     # best-epoch gain in validation Dice; cascade gate
python scripts/make_training_summary.py <project_root>/runs logs/training_summary.csv
```

## Outputs and the paper

| Paper item | Output |
|---|---|
| Study design | `design` |
| Paired gap vs boundary tolerance | `gap_vs_tolerance`, table `table_gaps` |
| Area bias per evaluation set | `area_bias`, table `table_area_bias` |
| Typical cases | `typical_cases` (`panel --mode typical`) |
| Reference-mask descriptors (S3) | `annotation_descriptors` |
| Same photograph, two masks (S5) | `duplicate_pairs`, `duplicate_masks_*` (`duplicate-masks`) |
| Domain distances | `domain_distance` (`fig_domain_distance.py`) |
| Test-time interventions | `interventions` |
| Factor attribution and reweighting | tables `table_dominance`, `table_reweighting` |
| Label-free failure indicators | `failure_aurc` (`fig_failure_split.py`) |
| BCN20000 expected Dice | `bcn_expected_dice` (`fig_failure_split.py`); per stratum with CIs: `results/G6_bcn_strata_ci.csv` |
| Leave-one-dataset-out validation of the isotonic map | `results/G6_isotonic_lodo.csv` (`isotonic_lodo.py`) |
| Robustness to gross failures (S4) | `area_bias_no_failures`, table `table_robustness` |
| Between-seed null (S6), seed-pair sensitivity | `results/S6_seed_null.csv`, `results/seed_pair_sensitivity.csv` |
| Best-epoch gain, cascade gate | `scripts/training_log_checks.py logs` |

Figures are written to `<project_root>/results/figures`. `typical_cases` and `duplicate_masks_*` show dataset
images and are not distributed; they are generated locally from the datasets. The CSV files behind all outputs
are in `results/` (see `results/README.md`).

## Citation

See `CITATION.cff`. The code is released under the MIT license; the datasets keep their own licenses.
