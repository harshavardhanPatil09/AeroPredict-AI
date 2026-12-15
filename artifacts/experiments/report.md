# AeroPredict development experiments

These are validation trajectory scores in cycles. No official test rows were used for selection.
The training sampler uses every fifth endpoint for FD001/003 and every twelfth for FD002/004.
Each history still uses consecutive readings. Validation includes every cycle.
Seeds 42, 123 and 456 change initialization and training order. Engine assignments are fixed.
± indicates sample standard deviation across seeds. It does not measure uncertainty across new fleets.

## Selected hybrid

Optuna selected trial_4 by full FD001 validation RMSE (43.66) from 8 trials of up to six epochs each, with capped training labels.
Window 50, GRU width 32, 32 filters per path, kernels 3 and 5, batch 32, learning rate 0.004604, dropout 0.102.
The selected configuration was retrained separately for each subset, for up to 12 epochs. The same validation engines select the checkpoint and supply these scores.

| Dataset | Train / validation / reserved | Windows scored | Full RMSE | Capped RMSE | Full MAE | Equal-engine MAE |
|---|---|---:|---:|---:|---:|---:|
| FD001 | 70 / 15 / 15 | 3160 | 42.55 ± 0.47 | 11.09 ± 0.69 | 27.71 | 25.27 |
| FD002 | 182 / 39 / 39 | 8166 | 44.21 ± 1.06 | 13.60 ± 1.19 | 28.89 | 26.33 |
| FD003 | 70 / 15 / 15 | 3688 | 99.57 ± 0.12 | 14.41 ± 0.39 | 58.91 | 42.21 |
| FD004 | 174 / 37 / 38 | 8652 | 63.22 ± 0.70 | 16.64 ± 2.98 | 41.74 | 36.54 |

## Paired target comparison

The 30-cycle reference hybrid is identical across each pair except for its training labels. Full and capped columns use different references for the same predictions. The capped reference is min(RUL, 125).

| Dataset | Capped training, full RMSE | Uncapped training, full RMSE | Capped training, capped RMSE | Uncapped training, capped RMSE |
|---|---:|---:|---:|---:|
| FD001 | 44.68 ± 0.20 | 32.73 ± 1.31 | 13.73 ± 1.57 | 36.18 ± 2.54 |
| FD002 | 46.57 ± 0.63 | 34.59 ± 0.09 | 14.63 ± 0.11 | 35.03 ± 1.11 |
| FD003 | 102.13 ± 0.19 | 57.75 ± 0.53 | 16.52 ± 1.13 | 78.85 ± 1.64 |
| FD004 | 66.01 ± 1.15 | 51.13 ± 1.10 | 17.05 ± 1.63 | 52.54 ± 4.50 |

![Comparison by target](targets.png)

## Controlled comparisons

Seed 42 only. Compare each row with its subset reference, except gru_only versus cnn_gru which isolates convolution. S4 outage replaces that standardized channel with zero. Sensor dropout randomly masks whole channels during training.

| Dataset | Variant | Full RMSE | Capped RMSE | Full RMSE without S4 |
|---|---|---:|---:|---:|
| FD001 | reference | 44.84 | 15.51 | 45.20 |
| FD001 | full_target | 31.63 | 38.77 | 33.74 |
| FD001 | short | 46.54 | 16.92 | 46.99 |
| FD001 | long | 43.32 | 13.94 | 43.17 |
| FD001 | all_channels | 45.43 | 15.55 | 45.48 |
| FD001 | sensor_dropout | 44.01 | 15.52 | 44.43 |
| FD001 | no_attention | 44.98 | 15.42 | 45.66 |
| FD001 | no_skip | 44.99 | 15.47 | 45.31 |
| FD001 | single_scale | 45.53 | 15.55 | 45.76 |
| FD001 | gru_only | 46.92 | 16.14 | 47.04 |
| FD001 | cnn_gru | 44.64 | 15.36 | 44.85 |
| FD002 | reference | 45.91 | 14.76 | 46.39 |
| FD002 | global | 50.66 | 19.52 | 69.37 |
| FD002 | no_context | 49.54 | 18.64 | 50.65 |

## CPU cost of selected checkpoints

Single-thread CPU inference, one window, 10 warmups and 100 timed passes per checkpoint. Values are averaged across seeds. Timing excludes preprocessing and HTTP. RSS includes the full Python process and data. Training time includes validation and may reflect concurrent jobs.

| Subset | Parameters | Checkpoint KiB | Training seconds | Median ms | P95 ms | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| FD001 | 14789 | 64.3 | 27.6 | 3.00 | 4.97 | 281.1 |
| FD002 | 15077 | 65.9 | 34.1 | 2.32 | 4.41 | 310.8 |
| FD003 | 14789 | 64.3 | 25.4 | 2.80 | 4.75 | 316.8 |
| FD004 | 15077 | 65.9 | 24.1 | 3.09 | 4.61 | 354.1 |

The auxiliary quantiles in the CSVs are uncalibrated and use the corresponding training target. The dashboard still uses its original calibrated checkpoint. No deployment selection is made here.