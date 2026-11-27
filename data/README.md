# Released partitions and duplicate reviews

`prepare` copies these files into `<project_root>/manifests/` before building the caches, so the study is
reproduced with exactly the same images in every partition. The files list image identifiers only.

| File | Content |
|---|---|
| `ham10000_split.csv` | HAM10000 train / val fold (grouped by lesion; train 9,013 / val 1,002). SHA-256 `942090B72C13F67E9A0ED413E2A9EEC8681951E1B0BA36D302A9D9784F56DF2F` |
| `isic2018_split.csv` | ISIC 2018 training-pool partition (train / val) after removing near-duplicates of the evaluation sets |
| `ham10000_matched.csv` | size-matched HAM10000 training subset (2,182 images) |
| `eval_excluded.csv` | evaluation images excluded as duplicates of training images (empty in this study) |
| `bcn20000_excluded.csv` | BCN20000 images excluded as duplicates of labelled images |
| `isic2018_train_test_review.csv` | ISIC 2018 train-test candidate pairs with the visual decision (`same` / `different`) used in analysis S5 |
