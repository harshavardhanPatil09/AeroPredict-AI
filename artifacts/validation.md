# AeroPredict | FD001 validation

All models learned capped targets. All validation cycles are included.
Errors are measured in cycles. Bias is predicted minus actual. PHM is a sum across windows.
This is a model selection comparison on complete trajectories, separate from official endpoint testing.

| Reference | Model | RMSE | MAE | Bias | PHM |
|---|---|---:|---:|---:|---:|
| Capped | XGBoost | 12.70 | 9.34 | -0.17 | 8,703.97 |
| Capped | LSTM | 12.54 | 8.29 | 0.19 | 9,133.70 |
| Capped | GRU | 17.10 | 13.04 | -0.22 | 25,892.67 |
| Capped | CNN-GRU | 16.63 | 13.31 | 0.42 | 19,966.49 |
| Capped | CNN-GRU + attention | 18.10 | 13.60 | -2.20 | 27,408.82 |
| Uncapped | XGBoost | 45.95 | 30.62 | -21.71 | 9,439,969.35 |
| Uncapped | LSTM | 45.22 | 29.80 | -21.34 | 12,487,612.89 |
| Uncapped | GRU | 49.33 | 34.57 | -21.75 | 21,204,407.46 |
| Uncapped | CNN-GRU | 49.95 | 34.84 | -21.11 | 16,766,450.73 |
| Uncapped | CNN-GRU + attention | 50.31 | 35.13 | -23.74 | 13,894,002.09 |

## Best validation checkpoints
- XGBoost | 111 of 136 rounds or epochs
- LSTM | 7 of 14 rounds or epochs
- GRU | 8 of 15 rounds or epochs
- CNN-GRU | 2 of 9 rounds or epochs
- CNN-GRU + attention | 5 of 12 rounds or epochs