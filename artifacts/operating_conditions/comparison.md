# FD002 operating conditions

182 training engines, 39 validation engines and 39 reserved for calibration.
Training uses every fifth window per engine. Validation uses every cycle.
All models receive standardized current settings. Targets are capped at 125 cycles.
Global uses training z-scores. Whitened adds global ZCA decorrelation. Regime uses six separate scalers.

| Group | Training rows | Validation rows | Mean settings |
|---|---:|---:|---|
| 1 | 5599 | 1245 | [35.003, 0.8405, 100.0] |
| 2 | 5621 | 1211 | [0.0015, 0.0005, 100.0] |
| 3 | 5618 | 1202 | [25.003, 0.6205, 60.0] |
| 4 | 5641 | 1246 | [20.003, 0.7005, 100.0] |
| 5 | 5679 | 1216 | [10.003, 0.2505, 100.0] |
| 6 | 9365 | 2046 | [42.003, 0.8405, 100.0] |

| Scaling | Best epoch | RMSE | MAE | Bias | PHM |
|---|---:|---:|---:|---:|---:|
| global | 18 | 41.657 | 36.990 | -0.516 | 2536461.146 |
| regime | 15 | 17.626 | 12.659 | -1.933 | 113652.116 |
| whitened | 5 | 19.380 | 15.025 | -2.826 | 110658.111 |