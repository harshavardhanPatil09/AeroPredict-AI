<div align="center">

# AeroPredict AI

**Estimating the remaining useful life of simulated turbofan engines**

![Python 3.11](https://img.shields.io/badge/Python-3.11-306998)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-CC442A)
![XGBoost 3.0.2](https://img.shields.io/badge/XGBoost-3.0.2-086B63)
![NASA C-MAPSS](https://img.shields.io/badge/NASA_C--MAPSS-FD001_to_FD004-243B64)

[Quick start](#quick-start) · [Dashboard](#fleet-dashboard) · [Model CLI](#model-cli) · [Results](#results) · [Model guide](docs/model-guide.md)

</div>

AeroPredict turns sensor readings into an estimate of **remaining useful life (RUL)** in operating cycles. Replay 106 simulated engines across NASA C-MAPSS FD001–FD004, upload a sensor history or simulate a sensor outage and see how the prediction changes.

## Quick start

Use Python 3.11 and Node.js 24. Run these commands in PowerShell from the project root. The saved checkpoints are included. The first setup needs internet access for dependencies and missing development data.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B pipeline.py prepare
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

Start the dashboard after setup. On later visits, only this command is needed. Press Ctrl+C to stop.

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Rebuild after frontend changes. For development, run `npm.cmd --prefix frontend run dev` in a second terminal with FastAPI running. Vite proxies API and WebSocket requests to port 8000.

## Fleet dashboard

Open [AeroPredict](http://127.0.0.1:8000) after starting the local server. FastAPI serves the built React app and [interactive API documentation](http://127.0.0.1:8000/docs) on the same port. The dashboard opens on 15 FD001 validation engines with the calibrated CNN-GRU. Select FD001 through FD004 to replay the saved capped or full-life hybrid models. Only the calibrated FD001 model displays a prediction interval.

### Try the dashboard

- **Overview** ranks the simulated engines at their individual replay positions. Search or select an engine to compare predicted and actual life, then play or scrub through its history. Select the engine ID above the estimate to open **Fleet monitor**.
- **CSV prediction** runs a sample or accepts a UTF-8 file up to 512 KB. Use one engine with 1–500 consecutive cycles starting at 1. The columns must be `unit`, `cycle`, `setting1` through `setting3` and `s1` through `s21` in order. Use raw readings for the chosen dataset. The server processes uploads in memory.
- **Diagnostics** compares predictions with known remaining life through the selected cycle. The reference uses a 125-cycle cap for capped models. Explore sensor groups and missing readings alongside the chart.
- **What-if lab** compares clean playback with repeatable noise, random gaps and simultaneous sensor outages over the selected duration. Choose **Reset to clean** to restore the baseline.
- **Models** compares validation errors for the selected dataset and target. **Reports** lets you revisit snapshots saved locally in SQLite.

**Try it** — On FD001, choose the calibrated model and open ENG-007 at cycle 240. The engine has 19 recorded cycles left. The model estimates **26.14 cycles** with a nominal 90% interval of **14.61–38.05**. Switch S4 offline to see the estimate rise to **31.29**.

## How it works

```mermaid
flowchart LR
    A[Engine histories] --> B[Split by engine]
    B --> C[Train and validate]
    C --> D[Saved models]
    D --> E[Shared predictor]
    F[Replay or CSV] --> E
    E --> G[FastAPI]
    G --> H[React dashboard]
    E --> I[Command line]
```

Training and validation use separate engines. The CLI and dashboard share the same sensor preprocessing and model loading. Capped models estimate up to 125 cycles of remaining life. Full-life models use uncapped targets. Only the calibrated FD001 model shows a prediction interval in the dashboard.

## Model CLI

Use [pipeline.py](pipeline.py) for day-to-day work. These commands run without a web server.

```powershell
.\.venv\Scripts\python.exe pipeline.py --help
.\.venv\Scripts\python.exe pipeline.py list
.\.venv\Scripts\python.exe pipeline.py evaluate --dataset FD001 --model cnn_gru
.\.venv\Scripts\python.exe pipeline.py compare --dataset FD004 --target full
.\.venv\Scripts\python.exe -B pipeline.py test
.\.venv\Scripts\python.exe -B pipeline.py verify
```



Download the sample from **CSV prediction** as `sample.csv` to try a custom prediction. The second example trains and evaluates a new model in a separate folder under `artifacts/runs/` and leaves dashboard models unchanged.

```powershell
.\.venv\Scripts\python.exe pipeline.py predict --model quantile --input sample.csv
.\.venv\Scripts\python.exe pipeline.py run --dataset FD004 --model hybrid --epochs 1
```

## Results

The independent endpoint benchmark scores one prediction per test engine. Lower errors are better. The table shows the best full-life RMSE among the models evaluated on each subset. FD003 and FD004 have validation results only.

| Subset | Engines | Lowest full RUL RMSE | Full RMSE | Full MAE | Capped RMSE |
|---|---:|---|---:|---:|---:|
| FD001 | 100 | XGBoost | 14.42 | 11.18 | 13.36 |
| FD002 | 259 | Condition-specific CNN-GRU | 28.62 | 20.36 | 17.12 |

![Test endpoint predictions against full remaining cycles](artifacts/benchmark/endpoints.png)

[Endpoint results](artifacts/benchmark/results.md) · [Hybrid comparisons](artifacts/experiments/report.md) · [Sensor outage tests](artifacts/reliability/report.md)

## Project layout

| Location | Purpose |
|---|---|
| [pipeline.py](pipeline.py) | Prepare data, train, evaluate, compare, predict and verify |
| [src/](src/) | Shared data, model, training and inference code |
| [backend/](backend/) | FastAPI routes, WebSocket replay and local snapshots |
| [frontend/](frontend/) | React dashboard and interactive charts |
| [configs/](configs/) and [data/](data/) | Model settings, dataset checksums and engine splits |
| [artifacts/](artifacts/) | Saved checkpoints, scalers, reference predictions and reports |
| [tests/](tests/) | Automated model, data and API checks |
| [scripts/](scripts/) | Specialist tools for rebuilding published results |

See the [model guide](docs/model-guide.md) for architecture diagrams, training commands, metrics and reproducibility. Run specialist tools from the project root with `python -m scripts.<name>`. Some regenerate saved outputs.

## Data and attribution

The benchmark comes from Saxena and Goebel's [NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). The FD001 and FD002 experiments used files from a [public C-MAPSS mirror](https://github.com/hankroark/Turbofan-Engine-Degradation/tree/master/CMAPSSData). Recorded SHA-256 hashes identify the downloaded snapshot. All numeric values in the FD001 and FD002 training, test and RUL files matched the [NASA archive](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) on 15 December 2026. Archive SHA-256: 74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f.

**Limitations** — All results concern simulated engines. A cycle has no fixed conversion to flight hours or days. These estimates cannot determine airworthiness or guide operational maintenance.

Maintained by [Harshavardhan Patil](https://github.com/harshavardhanPatil09) · [Questions and feedback](https://github.com/harshavardhanPatil09/AeroPredict-AI/issues) · [Back to top](#aeropredict-ai)
