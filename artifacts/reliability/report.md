# FD001 reliability study

Target: remaining cycles capped at 125. Nominal coverage: 90%.
Symmetric correction before clipping: 2.16 cycles. Clean raw coverage: 60.9%.
With 15 calibration engines the conformal rank is 15, so the largest sampled miss sets the margin.
These intervals describe the capped target. Distribution shifts can change coverage.

## All validation cycles

| Condition | RMSE | MAE | Coverage | Mean width |
|---|---:|---:|---:|---:|
| Clean | 15.70 | 9.58 | 91.7% | 34.77 |
| Random loss 10% | 16.29 | 9.83 | 91.6% | 35.82 |
| Random loss 30% | 17.02 | 10.28 | 92.3% | 38.77 |
| S4 offline | 16.35 | 10.72 | 90.6% | 37.99 |
| 10 cycles offline per 50 | 16.55 | 9.94 | 90.8% | 35.90 |
| Noise (0.2 SD) | 16.68 | 10.23 | 90.0% | 35.00 |

## One sampled cycle per validation engine

| Condition | RMSE | MAE | Coverage | Mean width |
|---|---:|---:|---:|---:|
| Clean | 15.78 | 10.00 | 86.7% | 31.43 |
| Random loss 10% | 18.03 | 11.23 | 86.7% | 33.37 |
| Random loss 30% | 12.52 | 8.28 | 93.3% | 35.75 |
| S4 offline | 16.22 | 11.10 | 86.7% | 34.13 |
| 10 cycles offline per 50 | 18.15 | 11.42 | 86.7% | 30.35 |
| Noise (0.2 SD) | 10.91 | 8.22 | 93.3% | 30.86 |

All-cycle results weight longer engines more heavily. Sampled endpoints follow the calibration sampling rule.
Each outage affects all channels for the last ten cycles of each 50-cycle block. Noise is in training standard deviations.