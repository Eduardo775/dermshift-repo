# Training logs

`<training set>/<architecture>/seed<NN>/train_log.csv`: one row per epoch for each of the 63 models.
Training sets: `ham` (full HAM10000), `ham_matched` (size-matched HAM10000), `isic2018`.

| Column | Content |
|---|---|
| `epoch` | epoch index (0-based) |
| `train_loss` (and loss components) | mean training loss |
| `val_dice`, `val_loss` | validation Dice and loss (HAM10000 val or ISIC val) |
| `lr_*` | learning rate |
| `grad_norm_mean`, `grad_norm_max`, `frac_clipped` | gradient norms and fraction of clipped steps |
| `gate_mean` | cascade only: mean channel-gate weight |
| `epoch_seconds` | wall time of the epoch, including validation |
| `peak_mem_gb` | peak GPU memory |
| `best_so_far` | best validation Dice up to this epoch |

`training_summary.csv` (one row per run; `scripts/make_training_summary.py`):

| Column | Content |
|---|---|
| `train`, `arch`, `seed` | run |
| `status` | `early_stopped` or `max_epochs` |
| `epochs`, `best_epoch` | logged epochs and epoch of the selected checkpoint |
| `best_val_dice`, `last_val_dice`, `best_epoch_gain_pp` | validation Dice at the best and last epoch, and their difference (pp) |
| `train_hours`, `train_hours_per_100ep` | training time without validation |
| `peak_mem_gb` | peak GPU memory |
| `gate_mean_max`, `gate_mean_last` | cascade only |

All runs were trained on one NVIDIA RTX 5060 Ti (16 GB). Check the values reported in the paper with
`python scripts/training_log_checks.py logs`.
