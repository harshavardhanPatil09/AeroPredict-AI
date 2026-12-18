# AeroPredict AI

**A predictive maintenance dashboard that estimates how many cycles a turbofan engine has left and shows how sensor failures change that estimate.**

AeroPredict replays simulated engines from all four NASA C-MAPSS datasets. You can rotate a 3D turbofan, compare predictions with actual remaining life, upload a sensor history and test what happens when readings go missing. A React dashboard and a Python CLI share the same prediction pipeline.

![ENG-007 rotating through a full turn in the 3D viewer while the fan spins](docs/demos/engine-rotation.gif)

Drag the engine to inspect it from any angle. Double-click to reset the view. [Watch playback, engine switching and sensor simulations](#demo-walkthrough).

<details>
<summary>View full dashboard screenshots</summary>

<table>
  <tr>
    <td width="50%"><a href="docs/screenshots/overview.jpg"><img src="docs/screenshots/overview.jpg" width="460" alt="Ranked engines and actual versus predicted life" /></a></td>
    <td width="50%"><a href="docs/screenshots/monitor.jpg"><img src="docs/screenshots/monitor.jpg" width="460" alt="Interactive turbofan, replay and sensor readings in dark mode" /></a></td>
  </tr>
  <tr>
    <td align="center"><sub>Fleet overview</sub></td>
    <td align="center"><sub>Fleet monitor</sub></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/screenshots/csv.jpg"><img src="docs/screenshots/csv.jpg" width="460" alt="Sample prediction with sensor contributions" /></a></td>
    <td width="50%"><a href="docs/screenshots/what-if.jpg"><img src="docs/screenshots/what-if.jpg" width="460" alt="Effect of taking sensor S4 offline" /></a></td>
  </tr>
  <tr>
    <td align="center"><sub>CSV prediction</sub></td>
    <td align="center"><sub>What-if lab</sub></td>
  </tr>
</table>

> Screenshots from the local dashboard using **FD001 · ENG-007 · cycle 240**. Select any image to view it at full size.

</details>

---

## Contents

- [Features](#features)
- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Data and models](#data-and-models)
- [Benchmarks](#benchmarks)
- [Getting started](#getting-started)
- [Demo walkthrough](#demo-walkthrough)
- [CSV and API](#csv-and-api)
- [Training and testing](#training-and-testing)
- [Storage and privacy](#storage-and-privacy)
- [Known limitations](#known-limitations)
- [Contributing](#contributing)
- [License and credits](#license-and-credits)

## Features

- **Fleet overview** ranks engines by estimated remaining life. Search by engine ID, compare predictions with recorded outcomes and open the selected engine in Fleet monitor.
- **Fleet monitor** replays individual cycles at 1×, 2× or 4×. Drag the Three.js turbofan to rotate it and double-click to reset. The fan responds to sensor readings and playback speed.
- **CSV prediction** accepts one engine history and shows the estimated life, prediction trend and largest sensor contributions.
- **Diagnostics** plots errors over time and lets you inspect sensor groups and gaps in the readings.
- **What-if lab** compares a clean history with repeatable noise, random missing values or simultaneous sensor outages.
- **Models** compares validation errors for the selected dataset and target.
- **Reports** reopens saved snapshots and provides downloadable experiment reports. You can also export the selected replay history as CSV.

---

## Tech stack

| Layer | Implementation |
|---|---|
| Data and training | NumPy, PyTorch, XGBoost and Optuna. Training and validation use separate engines. |
| Inference | Shared preprocessing and checkpoint loading for the CLI and dashboard. Capped and full-life hybrid models cover all four subsets. The calibrated FD001 CNN-GRU also returns a prediction interval. |
| Service | FastAPI and Uvicorn serve predictions, reports and WebSocket playback. SQLite stores snapshots in `artifacts/replays.sqlite3`. |
| Interface | React, TypeScript and Vite, with Plotly charts and a Three.js turbofan. Overview and Fleet monitor share the 3D renderer. |

---

## Architecture

```mermaid
flowchart TD
    A[NASA C-MAPSS FD001–FD004] --> B[Split histories by engine]
    B --> C[Fit preprocessing and train models]
    C --> D[Saved checkpoints and scalers]
    B --> E[Validation engine replay]
    D --> F[Shared Python predictor]
    E --> F
    G[Single-engine CSV] --> F
    F --> H[FastAPI]
    F --> I[Model CLI]
    H -->|HTTP and WebSocket| J[React dashboard]
    J -->|Save or reopen snapshot| H
    H <--> K[(SQLite)]
```

---

## Project structure

```text
AeroPredict-AI/
├── pipeline.py         # Unified command-line interface
├── configs/            # Model and experiment settings
├── data/splits/        # Engine assignments for each dataset
├── src/                # Shared training and inference code
│   ├── preprocessing.py
│   ├── model_factory.py
│   ├── training.py
│   ├── evaluation.py
│   ├── checkpoints.py
│   └── inference.py
├── backend/            # FastAPI routes, scenarios and replay
├── frontend/           # React dashboard
│   ├── src/            # Pages, charts and Three.js renderer
│   └── public/models/  # Optimized turbofan and attribution
├── artifacts/          # Saved models, scalers and reports
├── scripts/            # Experiment and benchmark tools
├── tests/              # Data, model and API checks
└── docs/               # Model guide, screenshots and animated demos
```

---

## Data and models

NASA C-MAPSS records three operating settings and 21 sensor readings per cycle. Each training trajectory follows one simulated engine to its failure threshold. At cycle 240 of a 259-cycle trajectory, the recorded remaining useful life (RUL) is **19 cycles**.

Training and validation use different engines. The dashboard offers capped and full-life hybrid models for FD001 through FD004. Capped targets stop at 125 cycles. The calibrated CNN-GRU on FD001 also reports a nominal 90% prediction interval.

The [model guide](docs/model-guide.md) covers the architectures, engine splits, calibration and reproducibility. The [training workflow](src/workflows.py) and [inference code](src/inference.py) show how the saved models are used.

---

## Benchmarks

The endpoint benchmark makes **one prediction per held-out test engine**, using the final available window. The table shows the lowest full-life root mean squared error (RMSE) among the evaluated models on each subset. Mean absolute error (MAE) and RMSE are measured in cycles. Lower is better.

| Subset | Test engines | Model | Full RMSE | Full MAE | Capped RMSE |
|---|---:|---|---:|---:|---:|
| FD001 | 100 | XGBoost | 14.42 | 11.18 | 13.36 |
| FD002 | 259 | CNN-GRU with condition-specific scaling | 28.62 | 20.36 | 17.12 |

Full-life scoring uses the supplied remaining cycles. Capped scoring limits the reference to 125 cycles. The dashboard replays validation engines, so its per-cycle errors answer a different question from these endpoint scores. FD003 and FD004 have validation results only.

<details>
<summary>View predictions against recorded remaining life</summary>

![Test endpoint predictions against full remaining life in cycles](artifacts/benchmark/endpoints.png)

</details>

[Endpoint scores and bias](artifacts/benchmark/results.md) · [Hybrid model comparisons](artifacts/experiments/report.md) · [Sensor outage tests](artifacts/reliability/report.md)

---

## Getting started

Use **Python 3.11**, **Node.js 24** with npm, and Git. The examples use Windows PowerShell. Saved checkpoints are included, so you can explore the dashboard without training. The first setup needs internet access for dependencies and missing data.

```powershell
git clone https://github.com/harshavardhanPatil09/AeroPredict-AI.git
cd AeroPredict-AI
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -B pipeline.py prepare
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

Start the server from the repository root. On subsequent visits, run just this command.

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open the [dashboard](http://127.0.0.1:8000/) or [interactive API docs](http://127.0.0.1:8000/docs). The default view lists 15 FD001 validation engines. Press **Ctrl+C** to stop the server.

<details>
<summary>Development and troubleshooting</summary>

- **Frontend development** — Keep FastAPI running and use `npm.cmd --prefix frontend run dev` in a second terminal. Open the URL printed by Vite. It forwards `/api` and `/ws` traffic to port 8000.
- **Dashboard missing or outdated** — Run `npm.cmd --prefix frontend run build` and restart FastAPI. It mounts `frontend/dist` at startup.
- **Missing engine histories** — Run `pipeline.py prepare` with the project interpreter from the repository root. Check the [model guide](docs/model-guide.md) for data preparation and split details.
- **Static illustration instead of 3D** — Check WebGL 2 availability and that the [turbofan asset](frontend/public/models/turbofan.glb) was included in the build.

</details>

---

## Demo walkthrough

### Switch engines

Select an engine in the fleet ranking to see its estimate and prediction history. Each engine opens at its own point in the recording.

![Switching between ENG-007, ENG-050, ENG-089, ENG-091 and ENG-099 updates the selected row, remaining life and chart](docs/demos/engine-switching.gif)

### Replay an engine history

Watch ENG-007 approach its final recorded cycle at 4× speed. The slider, sensor readings and remaining-life estimate update together.

![Fleet Monitor replaying ENG-007 from cycle 240 toward cycle 259 in dark mode](docs/demos/playback.gif)

### Simulate a sensor outage

The recording below starts with clean readings, takes S4 offline, adds an S8 outage, restores S4 and finally resets both sensors. Follow the steps below to reproduce the first change.

![What-if lab comparing the clean prediction with S4 offline, both S4 and S8 offline, and S8 offline alone](docs/demos/what-if.gif)

1. **Overview** — Choose **FD001 → Calibrated CNN-GRU → ENG-007**. At cycle **240** the engine has 19 recorded cycles left. The estimate is **26.14 cycles**, an overestimate of 7.14. The nominal 90% prediction interval is 14.61–38.05 cycles.
2. **Fleet monitor** — Select the engine ID to open its history. Step through individual cycles or replay at 1×, 2× or 4×. Drag the 3D engine to rotate it and double-click to reset. The rotor responds to fan speed and playback, with temperature and fault cues on the engine.
3. **What-if lab** — Return to cycle 240. Set noise and random loss to zero, choose 30 cycles and take only **S4** (low-pressure turbine temperature) offline. Compare the two curves, then select **Reset to clean**.

**What changed?** Removing 30 S4 readings raised the estimate from **26.14 to 31.29 cycles**. The recorded outcome stayed at 19. The missing signal made this prediction more optimistic and moved it across the dashboard’s 30-cycle review threshold. This example measures the model’s sensitivity to missing data.

---

## CSV and API

Use **CSV prediction → Run sample prediction** for a quick check, or download the sample as a template. The server processes uploads in memory.

**Input format** — One engine per UTF-8 CSV, at most 512 KB and 1–500 consecutive cycles starting at 1. Use raw readings from the selected dataset and keep these 26 columns in order.

```csv
unit,cycle,setting1,setting2,setting3,s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,s13,s14,s15,s16,s17,s18,s19,s20,s21
```

With the server running, reproduce the sample prediction from PowerShell. The prediction endpoint accepts the CSV bytes directly.

```powershell
$api = "http://127.0.0.1:8000/api"
$query = "dataset=FD001&variant=quantile"
Invoke-WebRequest "$api/sample.csv?$query" -OutFile sample.csv
Invoke-RestMethod "$api/predict?$query" -Method Post -ContentType "text/csv" -InFile sample.csv
```

| Route | Purpose |
|---|---|
| `GET /api/engines` | List engines for the selected model and dataset |
| `GET /api/engines/{unit}/explanation` | Inspect sensor contributions |
| `GET /api/scenario` | Compare clean and altered sensor histories |
| `GET /api/models/metrics` | Retrieve validation metrics |
| `WS /ws/telemetry` | Stream engine replay |

---

## Training and testing

Run these from the project root after setup. The CLI works independently of the web server. The prediction command uses the sample from the previous section.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py pipeline.py list
& $py pipeline.py predict --model quantile --input sample.csv
& $py pipeline.py evaluate --dataset FD001 --model cnn_gru
& $py pipeline.py compare --dataset FD004 --target full
& $py -B pipeline.py test
& $py -B pipeline.py verify
```

For a short training run, use the command below. It writes a separate run under `artifacts/runs/` and preserves the dashboard checkpoints.

```powershell
& $py pipeline.py run --dataset FD004 --model hybrid --epochs 1
```

---

## Storage and privacy

The dashboard runs locally. The server reads uploaded CSV files in memory. Selecting **Save snapshot** writes the current prediction and replay context to the `snapshots` table in `artifacts/replays.sqlite3`. Each row has an integer ID, a creation timestamp and a JSON payload. [View the storage code](backend/app.py#L134-L144).

The server has no login or access controls. Keep it on the loopback address and use simulated or non-sensitive data.

---

## Known limitations

- C-MAPSS contains simulated degradation histories. A cycle has no fixed conversion to flight hours or days. The review bands are illustrative and cannot determine airworthiness or maintenance schedules.
- The rotor animation illustrates sensor changes. Its speed is scaled for visibility and does not represent physical RPM.
- Integrated Gradients describe model influence. They cannot establish a mechanical cause. Clean-data interval calibration may be unreliable under sensor faults.

---

## Contributing

For a bug report, [open an issue](https://github.com/harshavardhanPatil09/AeroPredict-AI/issues) with the dataset, model, engine ID, cycle and steps to reproduce. For code changes, run the relevant pipeline tests and build the frontend. Include before-and-after screenshots for visible changes.

---

## License and credits

- **Data** — Saxena and Goebel’s [NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). FD001 and FD002 used a [public mirror](https://github.com/hankroark/Turbofan-Engine-Degradation/tree/master/CMAPSSData). The project verified the numeric values against the [NASA archive](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) on 15 December 2026.
- **3D model** — [Turbine | Turbofan Engine | Jet Engine](https://sketchfab.com/3d-models/turbine-turbofan-engine-jet-engine-74c6aceed86b4a41aaad3b93afc3e262) by [blenderbirb](https://sketchfab.com/blenderbirb), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The adaptation separates the rotor and simplifies the casing. See [asset credits](frontend/public/models/credits.md).
- **Code** — This repository currently has no project-wide license file. Contact the maintainer for reuse permissions.

Maintained by [Harshavardhan Patil](https://github.com/harshavardhanPatil09) · [Back to top](#aeropredict-ai)
