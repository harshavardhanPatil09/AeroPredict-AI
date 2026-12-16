<div align="center">

# AeroPredict AI

**Estimating the remaining useful life of simulated turbofan engines**

![Python 3.11](https://img.shields.io/badge/Python-3.11-306998)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-CC442A)
![XGBoost 3.0.2](https://img.shields.io/badge/XGBoost-3.0.2-086B63)
![NASA C-MAPSS](https://img.shields.io/badge/NASA_C--MAPSS-FD001_%C2%B7_FD002-243B64)

[Overview](#overview) · [Dashboard](#fleet-dashboard) · [Prediction example](#prediction-example) · [Architecture](#architecture) · [Results](#results) · [Reproducibility](#reproducibility) · [Roadmap](#roadmap)

</div>

## Overview

How many operating cycles does an engine have left? AeroPredict AI uses the latest 30 cycles of sensor measurements to estimate **remaining useful life (RUL)**. The project investigates how well models generalize to unseen engines and how changes in operating conditions affect their predictions.

On FD001, the LSTM had the lowest mean absolute error at **8.29 cycles** against a 125-cycle capped target. On FD002, a single global transformation using ZCA whitening achieved **19.38 cycles RMSE**. Scaling sensors separately for six operating conditions performed best at **17.63 cycles RMSE**.

> [!NOTE]
> The workspace includes code and saved model outputs. Raw files and processed training arrays are excluded from Git. Follow the dashboard setup below to prepare all four datasets before running the checks.

<p align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/7/75/Turbofan_operation.svg" width="570" alt="Cross-section of a high-bypass turbofan showing airflow through the fan, compressor, combustion chamber and turbines">
</p>

<p align="center"><em>High-bypass turbofan schematic for conceptual reference.</em><br>
<a href="https://commons.wikimedia.org/wiki/File:Turbofan_operation.svg">Turbofan operation</a> by K. Aainsqatsi via Wikimedia Commons · <a href="https://creativecommons.org/licenses/by/2.5/">CC BY 2.5</a> · Unmodified</p>

Changes in temperature, pressure and shaft speed can reflect both degradation and operating conditions. AeroPredict compares sensor histories across engines and tests whether accounting for the operating environment helps separate these effects.

## Fleet dashboard

Open [AeroPredict](http://127.0.0.1:8000) after starting the local server. FastAPI serves the built React app and [interactive API documentation](http://127.0.0.1:8000/docs) on the same port. The dashboard opens on 15 FD001 validation engines with the calibrated CNN-GRU. Select FD001 through FD004 to replay the saved capped or full-life hybrid models. Only the calibrated FD001 model displays a prediction interval.

### Try the dashboard

- **Overview** ranks the simulated engines at their individual replay positions. Select an engine to open **Fleet monitor**.
- **CSV prediction** runs a sample or accepts a UTF-8 file up to 512 KB. Use one engine with 1–500 consecutive cycles starting at 1. The columns must be `unit`, `cycle`, `setting1` through `setting3` and `s1` through `s21` in order. Use raw readings for the chosen dataset. The server processes uploads in memory.
- **Diagnostics** compares predictions with known remaining life through the selected cycle. The reference uses a 125-cycle cap for capped models. Explore sensor groups and missing readings alongside the chart.
- **What-if lab** compares clean playback with repeatable noise, random gaps and simultaneous sensor outages over the selected duration. Choose **Reset to clean** to restore the baseline.

### Start on Windows

From the project root, run the following command in PowerShell after setup. Keep the terminal open. Press Ctrl+C to stop.

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

<details>
<summary>First installation or a fresh checkout</summary>

Use Python 3.11 and Node.js 24 with npm. Data preparation requires internet access if the raw files are missing. The existing model artifacts are sufficient for the dashboard.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B prepare_data.py
.\.venv\Scripts\python.exe -B -c "from src.experiment_data import development_files; development_files()"
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

Rebuild after frontend changes. For development, run `npm.cmd --prefix frontend run dev` in a second terminal with FastAPI running. Vite proxies API and WebSocket requests to port 8000.

</details>

### Demo walkthrough

1. Open ENG-007 at cycle 240. The median is 26.14 cycles with a nominal 90% interval of 14.61–38.05.
2. Select **S4 offline** under Sensors. The median changes to 31.29 cycles. This removes S4 for the entire trajectory. Select S4 under **Chart signal** to inspect availability. Other simulations include 10% or 30% random gaps, recurring ten-cycle blackouts and added noise. Return to **None** for the original history.
3. Select **AI explanation** to inspect signed Integrated Gradients contributions in cycles. The missing sensor is held unavailable in the reference. Attribution measures model influence, not a cause of failure.
4. Play, pause, step or seek through the recording. The API caches predictions for independent windows. WebSocket replay reveals one cycle at a time. Engine rows start at illustrative positions in each recording and reset when switching engines.
5. **Save snapshot** stores a local SQLite record in `artifacts/replays.sqlite3`. **Reports** reopens a saved position with its saved dataset, model selection and fault. Research downloads include experiment results, robustness checks and ablations. **Export CSV** downloads the selected prediction history through the displayed cycle.
6. **Models** compares clean validation errors for the selected dataset and target. Fault selection only changes the fleet view. The review bands are illustrative UI settings, with priority at 30 cycles or below and watch through 60. They have no operational aviation meaning.
7. Open **Review queue** and change capacity to see which simulated engines have the shortest estimated remaining lives at their displayed cycles.

The server is for local research use on loopback. It has no login or public deployment configuration. Restart it after updating model checkpoints.

## Prediction example

FD001 validation engine **007** reached its simulated failure threshold at cycle **259**. At cycle 240, the LSTM saw readings from cycles 211–240 and predicted **22.05 cycles** remaining. The recorded trajectory gives **19 cycles**, an overestimate of **3.05 cycles**.

```mermaid
xychart-beta
    title "Engine 007 | Recorded target and LSTM prediction"
    x-axis "Observed cycle" [30, 60, 90, 120, 150, 180, 210, 240]
    y-axis "Remaining cycles" 0 --> 140
    bar [125, 125, 125, 125, 109, 79, 49, 19]
    line [122.36, 122.68, 114.02, 111.61, 83.46, 62.81, 62.52, 22.05]
```

**Bars** show the capped reference. **The line** shows LSTM predictions sampled every 30 cycles. The model underestimated remaining life at cycle 150 and overestimated it at cycle 210.

<details>
<summary>View the observations behind the chart</summary>

| Observed cycle | Full RUL | Capped RUL | LSTM estimate |
|---:|---:|---:|---:|
| 30 | 229 | 125 | 122.36 |
| 60 | 199 | 125 | 122.68 |
| 90 | 169 | 125 | 114.02 |
| 120 | 139 | 125 | 111.61 |
| 150 | 109 | 109 | 83.46 |
| 180 | 79 | 79 | 62.81 |
| 210 | 49 | 49 | 62.52 |
| 240 | 19 | 19 | 22.05 |

</details>

## Architecture

### From telemetry to validation

```mermaid
flowchart TD
    A["NASA C-MAPSS development trajectories"] --> B["Check file hashes, 26 columns and cycle order"]
    B --> C{"Split by engine ID"}
    C --> D["Training engines"]
    C --> E["Validation engines"]
    C --> F["Calibration engines held in reserve"]
    D --> G["Fit sensor scaling on training rows"]
    G --> H["Transform training and validation histories"]
    E --> H
    H --> I["Build masked 30-cycle windows within each engine"]
    I --> J["70 statistical features"]
    I --> K["30 × 14 sensor sequence"]
    J --> L["XGBoost"]
    K --> M["LSTM or GRU variants"]
    L --> N["Compare validation errors"]
    M --> N
    classDef input fill:#153455,color:#fff,stroke:#153455
    classDef result fill:#086B63,color:#fff,stroke:#086B63
    class A input
    class N result
```

Each row contains an engine ID, a cycle index, three operating settings and 21 sensor readings. The model inputs use 14 channels selected for the baseline comparison.

| Signal group | Sensor IDs |
|---|---|
| Temperature | S2, S3, S4 |
| Pressure | S7, S11 |
| Shaft speed | S8, S9, S13, S14 |
| Fuel flow, bypass and bleed | S12, S15, S17, S20, S21 |

The full target equals the final recorded failure cycle minus the current cycle. Training uses the smaller of that value and 125. The failure cycle is available only for labeling and evaluation. A validity mask excludes padding when fewer than 30 observations are available.

### Operating-condition-aware CNN-GRU

```mermaid
flowchart LR
    A["Sensor history"] --> B["Causal 1D CNN"]
    B --> C["48-unit GRU"]
    C --> D["Masked temporal attention"]
    E["3 current settings"] --> F["8-unit context encoder"]
    D --> G["Concatenate"]
    F --> G
    G --> H["Dense layer + Softplus"]
    H --> I["RUL in cycles"]
    classDef output fill:#086B63,color:#fff,stroke:#086B63
    class I output
```

The convolution detects patterns across three successive cycles. The GRU tracks how those patterns evolve. Attention combines valid time steps, and the context encoder adds the current operating settings. Only the FD002 experiment uses the context branch.

## Results

### Independent test endpoints

Each frozen model receives the final 30 observed cycles of each test engine. Six FD002 histories are shorter and use masked left padding. The evaluator reads reference labels after inference and scores the same predictions against both the supplied RUL and a reference capped at 125 cycles.

| Subset | Engines | Lowest full RUL RMSE | Full RMSE | Full MAE | Capped RMSE |
|---|---:|---|---:|---:|---:|
| FD001 | 100 | XGBoost | 14.42 | 11.18 | 13.36 |
| FD002 | 259 | Condition-specific CNN-GRU | 28.62 | 20.36 | 17.12 |

![Test endpoint predictions against full remaining cycles](artifacts/benchmark/endpoints.png)

On FD001 the quantile model achieved **2.69 cycles MAE** on the 25 engines with at most 30 cycles left. Its nominal 90% interval covered **91 of 100 capped targets**, with mean width 40.92 cycles. This interval is calibrated for capped remaining life only. Long remaining lives are difficult to estimate, especially on FD002 where 57 engines exceed the training cap.

[Full results](artifacts/benchmark/results.md) · [FD001 predictions](artifacts/benchmark/FD001.csv) · [FD002 predictions](artifacts/benchmark/FD002.csv) · [Input hashes](artifacts/benchmark/inputs.json)

To reproduce the endpoint study with the saved models, run the command below from the project root. It downloads missing benchmark files, checks their recorded hashes and regenerates the reports without training. Preserve the original checkpoints and these scores before any further experiments. Future model selection should use development engines only. Both reported test sets have now been inspected.

```powershell
.\.venv\Scripts\python.exe -B evaluate_endpoints.py
```

### Validation histories

The following experiments use complete development trajectories, with one score per observed cycle. Their results describe validation performance and use different weighting from the endpoint benchmark.


### FD001 · One operating condition

The comparison covers **3,160 validation windows from 15 engines**. All five models learned the same capped target. The final column scores those same predictions against full remaining life.

| Model | Capped RMSE ↓ | Capped MAE ↓ | Signed bias | PHM sum ↓ | Full RUL RMSE ↓ |
|---|---:|---:|---:|---:|---:|
| XGBoost | 12.70 | 9.34 | −0.17 | **8,703.97** | 45.95 |
| LSTM | **12.54** | **8.29** | +0.19 | 9,133.70 | **45.22** |
| GRU | 17.10 | 13.04 | −0.22 | 25,892.67 | 49.33 |
| CNN-GRU | 16.63 | 13.31 | +0.42 | 19,966.49 | 49.95 |
| CNN-GRU + attention | 18.10 | 13.60 | −2.20 | 27,408.82 | 50.31 |

The LSTM led on average error. XGBoost had the lowest asymmetric penalty. Convolution improved GRU RMSE by 0.47 cycles, while adding attention increased it. The gap between capped and full RUL errors shows how much the target definition matters early in an engine's life.

### FD002 · Six operating conditions

The experiment kept the CNN-GRU, attention mechanism, context encoder and engine assignments fixed. It changed how each sensor reading was standardized.

| Scaling method | RMSE ↓ | MAE ↓ | Signed bias |
|---|---:|---:|---:|
| One mean and standard deviation per sensor | 41.66 | 36.99 | −0.52 |
| Global standardization + ZCA whitening | 19.38 | 15.03 | −2.83 |
| Separate statistics for each operating condition | **17.63** | **12.66** | −1.93 |

The original global model predicted only **85.03–90.01 cycles** across 8,166 validation windows. ZCA whitening uses the training sensors’ covariance to reduce correlations after standardization. The new model predicted **4.37–121.23 cycles** and reduced RMSE by **53.5%** compared with the original global model. Error fell on all 39 validation engines.

Condition-specific scaling reduced RMSE by another 1.75 cycles compared with whitening. These results come from one seed and the same validation split used to select checkpoints. Repeated runs across seeds are still pending.

<details>
<summary>How to interpret the metrics</summary>

- **RMSE** gives larger errors more weight. **MAE** reports the average absolute error. Both use operating cycles.
- **Signed bias** is mean predicted RUL minus observed RUL. Positive values indicate overestimation.
- **PHM** penalizes overestimation more heavily. For error *d*, the penalty is `exp(-d/13) - 1` for negative errors and `exp(d/10) - 1` otherwise. The table sums penalties across validation windows.
- Each cycle contributes equally, giving longer histories more weight. These sums cannot be compared directly with official one-prediction-per-engine scores.

</details>

## Prediction intervals and sensor outages

A separate FD001 CNN-GRU estimates the 5th, 50th and 95th percentiles of remaining life capped at 125 cycles. Its 24-filter causal convolution and 32-unit GRU use attention and ordered quantiles. Training runs for 16 epochs with pinball loss, AdamW at 0.002 and batches of 128. Random gaps, channel loss, block outages and noise are simulated during training. Each window carries a sensor availability mask. Gaps use the last observed reading in the window or the training mean when no earlier reading exists.

Split conformal calibration used one uniformly sampled observed cycle per reserved engine. With only 15 calibration engines, the largest sampled miss set the correction at 2.16 cycles per side before clipping to [0, 125]. On clean validation data the calibrated interval covered **13 of 15 sampled endpoints (86.7%)**. The nominal target is 90%. The 3,160 overlapping windows below provide a separate trajectory summary. Coverage may change under distribution shift.

| Validation condition | Median MAE | Coverage | Mean interval width |
|---|---:|---:|---:|
| Clean | 9.58 | 91.7% | 34.77 |
| Random loss of 10% | 9.83 | 91.6% | 35.82 |
| Random loss of 30% | 10.28 | 92.3% | 38.77 |
| Sensor S4 unavailable | 10.72 | 90.6% | 37.99 |
| All sensors offline for 10 cycles per 50 | 9.94 | 90.8% | 35.90 |
| Gaussian noise at 0.2 training standard deviations | 10.23 | 90.0% | 35.00 |

For engine 007 at cycle 240, the quantile model predicted a median of **26.14 cycles** with an interval of **14.61–38.05**. The observed target was 19. The earlier prediction example uses a different model, the LSTM.

Integrated Gradients measures each channel's signed contribution relative to a window of training means with the same availability mask. Temporal occlusion replaces successive five-cycle blocks with those means and measures the change in the median. Both describe model behavior and cannot establish a physical fault cause.

### Run the reliability study

After preparing FD001, run the training command once. Skip it to reuse the saved model and calibration. Run the remaining commands to regenerate the report and explain any recorded validation example.

```powershell
.\.venv\Scripts\python.exe -B train_uncertainty.py
.\.venv\Scripts\python.exe -B evaluate_robustness.py
.\.venv\Scripts\python.exe -B explain_prediction.py --engine 7 --cycle 240
```

The model, calibration settings, chart, predictions, report and per-example explanations are in `artifacts/reliability/`.

## Reproducibility

| Dataset | Training engines | Validation engines | Reserved for calibration | Validation windows |
|---|---:|---:|---:|---:|
| FD001 | 70 | 15 | 15 | 3,160 |
| FD002 | 182 | 39 | 39 | 8,166 |

- **Environment** — Python 3.11, NumPy 2.2.6, PyTorch 2.7.1, XGBoost 3.0.2 and Matplotlib 3.10.3.
- **Data separation** — Seed 42 determines the engine split before window generation. All scaling statistics and the six FD002 K-means centers come from training engines.
- **Sampling** — FD001 uses every cycle. FD002 samples every fifth training window while keeping consecutive readings inside each window. Both validation sets use every cycle.
- **Training** — The point-estimate neural models use AdamW, a learning rate of 0.001, batches of 64 and mean squared error. Training stops after seven epochs without improvement, with limits of 100 epochs for FD001 and 20 for FD002.
- **Selection** — The lowest capped validation RMSE selects each checkpoint. Validation tables use those engines. The separate endpoint study uses frozen weights and test trajectories.
- **Verification** — The automated tests cover input validation, engine separation, scaling, whitening, window labels, causal features, padding, metrics, endpoint alignment, operating-condition clustering, quantiles, calibration, missing readings, attribution completeness, replay, fault injection, reports and API responses.

## Local workspace

| Folder | Contents |
|---|---|
| `backend/` | FastAPI routes, WebSocket replay, SQLite reports and inference |
| `frontend/` | React, TypeScript, Vite, Tailwind CSS and Plotly |
| `configs/` | Sensor selection, target cap, window length, seed and dataset checksums |
| `data/` | Original files, engine assignments and processed windows |
| `src/` | Data loading, preprocessing, models and reporting |
| `tests/` | Automated checks for data preparation and model behavior |
| `artifacts/models/` | Five FD001 checkpoints and training histories |
| `artifacts/operating_conditions/` | Three FD002 checkpoints, scalers, histories, predictions and comparison |
| `artifacts/` | FD001 audit, plots, scaler, predictions and validation report |

### Check existing models without retraining

Run these commands in PowerShell from the full project folder with the local environment and saved outputs available. The `-B` flag prevents Python from writing bytecode caches.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B verify_models.py
```

The verifier checks 59 saved models without retraining or replacing reference reports. It compares individual predictions for five FD001 baselines, three FD002 scaling variants and the calibrated FD001 model. For the 50 hybrid experiments it checks the validation window count, RMSE, MAE, bias, capped RMSE, raw interval coverage and mean width against the saved experiment tables. The absolute tolerance for each metric is 0.0001.

Run both checks before and after changing the pipeline. Keep the original reports as references during this comparison. Running `evaluate_models.py` regenerates the FD001 predictions and would replace a reference.

### Evaluation and checkpoints

[Evaluation](src/evaluation.py) accepts matching, finite, one-dimensional arrays. Bias is predicted life minus actual life. The PHM score sums asymmetric penalties over the supplied cycles. Interval coverage is a fraction from zero to one and includes both boundaries. Hybrid reports separate full-life RMSE from capped RMSE and measure interval coverage against the training target.

[Checkpoint handling](src/checkpoints.py) uses `save_checkpoint` and `load_checkpoint` for training, evaluation and replay. Loaders return an inference-ready model and metadata. Use a separate output folder when trying a new model. Publishing a checkpoint replaces the destination after the temporary file is written.

```python
from src.checkpoints import load_checkpoint
from src.config import EXPERIMENTS

model, metadata = load_checkpoint(
    "hybrid", EXPERIMENTS / "FD004/selected_42.pt", subset="FD004", seed=42
)
print(metadata["parameters"]["window"])
```

Existing PyTorch state dictionaries and XGBoost JSON files remain readable. New hybrid checkpoints record sensor order. New quantile checkpoints include calibration in the weights file and also export a readable `calibration.json`. Older quantile checkpoints require that JSON file beside the weights.

### Pipeline map

The training scripts and dashboard share configuration, data loading and model creation. Run commands from the repository root.

- [Configuration](src/config.py) reads [fd001.json](configs/fd001.json) for the baseline window, sensor order, target cap and seed. [optimization.json](configs/optimization.json) defines the hybrid settings and each dataset's training, validation and calibration engine counts followed by the training stride. The split seeds must agree.
- [Data loading](src/data_loading.py) provides `load_development("FD002")` for raw development histories and `load_processed("validation")` for prepared FD001 windows. The first checks the pinned file hash and returns a cached, read-only array. Filter by engine split before fitting. The second checks the scaler's sensor order, shapes, engine membership and capped targets. Official test labels stay in the separate endpoint evaluation path.
- [Engine splitting](src/preprocessing.py) uses the same seeded permutation across consumers. The original FD002 scaling study retains permutation order. Other workflows use sorted engine IDs. Restart the application after changing settings or replacing data to clear cached histories.

### Model creation and training

[build_model](src/model_factory.py) constructs networks for training and checkpoint replay. [fit_model](src/training.py) returns a trained model, its metric history, the metric name and a one-based selected epoch or boosting round. The existing training scripts still save to their original locations. Use the following example for an in-memory run that leaves the dashboard checkpoints untouched.

```python
from src.datasets import load, tensors
from src.training import fit_model

train = tensors(load("train"))
validation = tensors(load("validation"))
result = fit_model("gru", train, validation, seed=42, epochs=2)
print(result.metric, result.history, result.selected_epoch)
```

LSTM, GRU, CNN-GRU and attention models accept tensor batches and use validation RMSE for early stopping. XGBoost accepts prepared dictionaries and uses its native boosting loop. Hybrid models accept experiment windows, a subset and parameters, with selection based on full-life RMSE for both targets. Quantile training uses only the training dictionary and retains the final epoch. The uncertainty script then calibrates on separate engines.

| Model family | Training entry point | Data and model code |
|---|---|---|
| FD001 XGBoost and LSTM | `train_models.py` | `src/datasets.py`, `src/models.py` |
| FD001 temporal networks | `train_temporal.py` | `src/datasets.py`, `src/temporal.py` |
| FD002 scaling variants | `study_conditions.py` | Operating settings and scaling in the training script, network in `src/temporal.py` |
| FD001 calibrated intervals | `train_uncertainty.py` | `src/uncertainty.py` |
| FD001–FD004 hybrids | `run_experiments.py`, `optimize_models.py` | `src/experiment_data.py`, `src/experiments.py`, `src/hybrid.py` |

The dashboard uses `backend/inference.py` for replay and `backend/scenarios.py` for CSV uploads and what-if inputs. Preserve the model-specific sensor order, normalization, padding, missing-value handling, target cap and calibration settings when sharing preprocessing code.

<details>
<summary>Implementation guide for the full project workspace</summary>

Run the following commands from the project root.

| Entry point | Purpose |
|---|---|
| `prepare_data.py` | Verify FD001 files, generate windows and create the data audit |
| `train_models.py` | Train XGBoost and LSTM |
| `train_temporal.py` | Train GRU and both CNN-GRU variants |
| `evaluate_models.py` | Reload saved FD001 models and export predictions, charts and metrics |
| `study_conditions.py` | Train all three FD002 scaling variants |
| `verify_models.py` | Verify saved predictions, calibrated intervals and hybrid validation metrics |

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe train_models.py
.\.venv\Scripts\python.exe train_temporal.py
.\.venv\Scripts\python.exe evaluate_models.py
.\.venv\Scripts\python.exe study_conditions.py
.\.venv\Scripts\python.exe verify_models.py
```

Training again replaces the corresponding saved checkpoints and reports.

</details>

## Hybrid optimization experiments

[Research report](artifacts/experiments/report.md) · [Search trials](artifacts/experiments/search.csv) · [Controlled comparisons](artifacts/experiments/ablation.csv) · [Engine-level errors](artifacts/experiments/engine_metrics.csv)

These runs use only development engines. FD001 and FD002 retain their original engine assignments. FD003 uses 70 training, 15 validation and 15 reserved engines. FD004 uses 174, 37 and 38. Neither reserved calibration engines nor official endpoints participate in fitting or checkpoint selection. FD003 and FD004 test performance remains unknown.

The experimental hybrid uses parallel causal convolutions, a GRU, layer normalization, temporal attention and a residual from the observed sensor mean. FD002 and FD004 also receive current operating settings. A point regression head shares the representation with three ordered quantiles. The objective combines scaled squared error and pinball loss. AdamW uses cosine learning-rate decay and gradient clipping. The auxiliary intervals have no conformal calibration. The dashboard displays only point estimates for these hybrids.

Optuna searched eight FD001 configurations using capped training labels and full validation RMSE. The selected 50-cycle configuration was retrained on each dataset with three seeds. A separate controlled experiment pairs capped and uncapped training using the same 30-cycle reference architecture. Validation histories overlap and checkpoint selection uses validation RMSE, so the reported changes are exploratory.

### Reproduce the experiments

Install the updated requirements first. From PowerShell, run these commands in order. The initial run verifies the development files and obtains missing FD003 and FD004 training tables from the NASA archive. The last two commands use saved results without retraining.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B optimize_models.py
.\.venv\Scripts\python.exe -B run_experiments.py ablation
.\.venv\Scripts\python.exe -B run_experiments.py seeds --workers 3
.\.venv\Scripts\python.exe -B run_experiments.py targets --workers 2
.\.venv\Scripts\python.exe -B benchmark_inference.py
.\.venv\Scripts\python.exe -B summarize_experiments.py
```

Set workers to 1 for a lower memory footprint. Configuration lives in [optimization.json](configs/optimization.json). Each subset entry specifies training, validation and reserved engine counts followed by the training stride. Training again replaces matching experimental files under `artifacts/experiments/`. The original checkpoints and endpoint reports stay separate.

## Roadmap

- [x] Validate simulated engine trajectories and build engine-independent splits.
- [x] Compare five models on FD001 and three scaling methods on FD002.
- [x] Repeat development experiments across seeds and extend validation to FD003 and FD004.
- [ ] Evaluate a frozen selection on FD003 and FD004 test endpoints.
- [x] Calibrate FD001 prediction intervals and measure coverage under sensor outages.
- [x] Explain FD001 medians with Integrated Gradients and temporal occlusion.
- [x] Build a FastAPI inference service and React dashboard for recorded fleet replay.
- [x] Report independent FD001 and FD002 endpoint metrics.
- [x] Summarize selected hybrid trajectory errors with equal weight per engine.

## Data and attribution

The benchmark comes from Saxena and Goebel's [NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). The FD001 and FD002 experiments used files from a [public C-MAPSS mirror](https://github.com/hankroark/Turbofan-Engine-Degradation/tree/master/CMAPSSData). Recorded SHA-256 hashes identify the downloaded snapshot. All numeric values in the FD001 and FD002 training, test and RUL files matched the [NASA archive](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) on 15 December 2026. Archive SHA-256: 74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f.

**Research scope** — All results concern simulated engines. A cycle has no fixed conversion to flight hours or days. These estimates cannot determine airworthiness or guide operational maintenance.

Maintained by [Harshavardhan Patil](https://github.com/harshavardhanPatil09) · [Questions and feedback](https://github.com/harshavardhanPatil09/AeroPredict-AI/issues) · [Back to top](#aeropredict-ai)
