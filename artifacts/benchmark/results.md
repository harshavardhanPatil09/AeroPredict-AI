# AeroPredict | C-MAPSS test endpoints

One prediction per truncated test engine from the final observed window. Frozen checkpoints.
Full scores use the supplied remaining cycles. Capped scores limit only the references to 125 cycles.
RMSE, MAE and signed bias are in cycles. Positive bias means overestimation.
PHM sums asymmetric penalties. Compare models within one subset and target.
FD002 rows compare scaling methods with the same context-aware CNN-GRU architecture.

## FD001

100 engines, 13,096 observed cycles, 0 padded histories.
25 engines have at most 30 remaining cycles. 11 exceed the cap.

| Target | Model | RMSE | MAE | Bias | PHM sum | MAE at RUL <=30 |
|---|---|---:|---:|---:|---:|---:|
| Full | XGBoost | 14.42 | 11.18 | +1.79 | 297.32 | 5.23 |
| Full | LSTM | 16.54 | 12.12 | +3.69 | 662.03 | 3.15 |
| Full | GRU | 19.85 | 14.49 | +3.33 | 1,094.09 | 10.36 |
| Full | CNN-GRU | 19.65 | 13.80 | +4.14 | 1,755.32 | 13.14 |
| Full | CNN-GRU + attention | 20.23 | 14.56 | +1.40 | 1,360.82 | 9.33 |
| Full | Quantile GRU | 17.14 | 12.37 | -3.89 | 497.39 | 2.69 |
| Capped | XGBoost | 13.36 | 10.16 | +2.86 | 271.12 | 5.23 |
| Capped | LSTM | 15.67 | 11.05 | +4.76 | 636.61 | 3.15 |
| Capped | GRU | 18.89 | 13.42 | +4.40 | 1,058.41 | 10.36 |
| Capped | CNN-GRU | 18.65 | 12.73 | +5.21 | 1,719.16 | 13.14 |
| Capped | CNN-GRU + attention | 19.28 | 13.49 | +2.47 | 1,326.69 | 9.33 |
| Capped | Quantile GRU | 16.17 | 11.30 | -2.82 | 447.26 | 2.69 |

Nominal 90% interval for capped RUL: 91/100 covered (91.0%), mean width 40.92 cycles.
Calibration used random cycles from complete histories. Test truncation may differ.

## FD002

259 engines, 33,991 observed cycles, 6 padded histories.
61 engines have at most 30 remaining cycles. 57 exceed the cap.

| Target | Model | RMSE | MAE | Bias | PHM sum | MAE at RUL <=30 |
|---|---|---:|---:|---:|---:|---:|
| Full | global | 54.04 | 45.57 | +5.80 | 154,249.76 | 73.74 |
| Full | regime | 28.62 | 20.36 | -8.79 | 9,488.57 | 6.28 |
| Full | whitened | 31.81 | 23.40 | -8.33 | 19,403.42 | 9.29 |
| Capped | global | 44.92 | 38.07 | +13.29 | 117,360.86 | 73.74 |
| Capped | regime | 17.12 | 12.87 | -1.30 | 1,959.56 | 6.28 |
| Capped | whitened | 20.57 | 15.90 | -0.83 | 2,839.99 | 9.29 |