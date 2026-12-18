# AeroPredict model guide

Start with the [dashboard setup](../README.md#getting-started). Run commands from the repository root. Use `pipeline.py` for new runs. The specialist commands below can replace published models and reference reports.

### Demo walkthrough

1. Open ENG-007 at cycle 240. The median is 26.14 cycles with a nominal 90% interval of 14.61–38.05.
2. Select **S4 offline** under Sensors. The median changes to 31.29 cycles. This removes S4 for the entire trajectory. Select S4 under **Chart signal** to inspect availability. Other simulations include 10% or 30% random gaps, recurring ten-cycle blackouts and added noise. Return to **None** for the original history.
3. Select **AI explanation** to inspect signed Integrated Gradients contributions in cycles. The missing sensor is held unavailable in the reference. Attribution measures how each input influences the prediction.
4. Play, pause, step or seek through the recording. The API caches predictions for independent windows. WebSocket replay reveals one cycle at a time. Engine rows start at illustrative positions in each recording and reset when switching engines.
5. **Save snapshot** stores a local SQLite record in `artifacts/replays.sqlite3`. **Reports** reopens a saved position with its saved dataset, model selection and fault. Report downloads include experiment results, robustness checks and ablations. **Export CSV** downloads the selected prediction history through the displayed cycle.
6. **Models** compares clean validation errors for the selected dataset and target. Fault selection only changes the fleet view. The review bands are illustrative UI settings, with priority at 30 cycles or below and watch through 60. They have no operational aviation meaning.
7. Open **Review queue** and change capacity to see which simulated engines have the shortest estimated remaining lives at their displayed cycles.

The server is for local use on loopback. It has no login or public deployment configuration. Restart it after updating model checkpoints.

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

![Test endpoint predictions against full remaining cycles](../artifacts/benchmark/endpoints.png)

On FD001 the quantile model achieved **2.69 cycles MAE** on the 25 engines with at most 30 cycles left. Its nominal 90% interval covered **91 of 100 capped targets**, with mean width 40.92 cycles. This interval is calibrated for capped remaining life only. Long remaining lives are difficult to estimate, especially on FD002 where 57 engines exceed the training cap.

[Full results](../artifacts/benchmark/results.md) · [FD001 predictions](../artifacts/benchmark/FD001.csv) · [FD002 predictions](../artifacts/benchmark/FD002.csv) · [Input hashes](../artifacts/benchmark/inputs.json)

To reproduce the endpoint study with the saved models, run the command below from the project root. It downloads missing benchmark files, checks their recorded hashes and regenerates the reports without training. Preserve the original checkpoints and these scores before any further experiments. Future model selection should use development engines only. Both reported test sets have now been inspected.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.evaluate_endpoints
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
.\.venv\Scripts\python.exe -B -m scripts.rebuild_fd001 quantile
.\.venv\Scripts\python.exe -B -m scripts.evaluate_robustness
.\.venv\Scripts\python.exe -B -m scripts.explain_prediction --engine 7 --cycle 240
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

## Model workflows

### Model CLI

Use [pipeline.py](../pipeline.py) from the project root. After installation, start with a saved model. These commands work without a running web server.

```powershell
.\.venv\Scripts\python.exe pipeline.py --help
.\.venv\Scripts\python.exe pipeline.py list
.\.venv\Scripts\python.exe pipeline.py evaluate --dataset FD001 --model cnn_gru
.\.venv\Scripts\python.exe pipeline.py compare --dataset FD004 --target full
```

FD001 supports `xgboost`, `lstm`, `gru`, `cnn_gru`, `attention` and `quantile`. All four datasets support `hybrid` (selected capped model) and `hybrid_full` (full-life model). The three FD002 scaling experiments remain in `scripts/study_conditions.py` and are covered by `verify`.

- `prepare` fetches missing development tables, verifies checksums and fills missing FD001 windows using the saved scaler. It leaves existing checkpoints and reports in place.
- `evaluate` scores validation cycles against the model's target by default. `compare` uses a common reference, capped at 125 cycles unless you specify `--target full`. Only the calibrated model reports interval coverage against the capped reference.
- `predict` reads the dashboard CSV format and returns the last cycle's estimate. Download the sample in **CSV prediction** and save it as `sample.csv` in the project root for the example below.
- `train` creates a checkpoint and `training.json` in a unique directory under `artifacts/runs/`. `run` also reloads the checkpoint and writes `evaluation.json`. Use `--output` to choose a new folder. Existing folders are rejected. Neither command changes the dashboard's selected models.

```powershell
.\.venv\Scripts\python.exe pipeline.py predict --model quantile --input sample.csv
.\.venv\Scripts\python.exe pipeline.py train --model gru --epochs 2
$run = .\.venv\Scripts\python.exe pipeline.py run --dataset FD004 --model hybrid --epochs 1 | ConvertFrom-Json
.\.venv\Scripts\python.exe pipeline.py evaluate --dataset FD004 --model hybrid --checkpoint $run.checkpoint
```

Short runs demonstrate the workflow. Omit `--epochs` for the configured training schedule. If you choose a different hybrid seed, pass that same `--seed` when reloading it. Model commands print JSON to standard output and errors to standard error.

### Check existing models without retraining

Run these commands in PowerShell from the full project folder with the local environment and saved outputs available. The `-B` flag prevents Python from writing bytecode caches.

```powershell
.\.venv\Scripts\python.exe -B pipeline.py test
.\.venv\Scripts\python.exe -B pipeline.py verify
```

The verifier checks 59 saved models without retraining or replacing reference reports. It compares individual predictions for five FD001 baselines, three FD002 scaling variants and the calibrated FD001 model. For the 50 hybrid experiments it checks the validation window count, RMSE, MAE, bias, capped RMSE, raw interval coverage and mean width against the saved experiment tables. The absolute tolerance for each metric is 0.0001.

Run both checks before and after changing the pipeline. Keep the original reports as references during this comparison. Running `scripts/evaluate_models.py` regenerates the FD001 predictions and would replace a reference.

### Evaluation and checkpoints

[Evaluation](../src/evaluation.py) accepts matching, finite, one-dimensional arrays. Bias is predicted life minus actual life. The PHM score sums asymmetric penalties over the supplied cycles. Interval coverage is a fraction from zero to one and includes both boundaries. Hybrid reports separate full-life RMSE from capped RMSE and measure interval coverage against the training target.

[Checkpoint handling](../src/checkpoints.py) uses `save_checkpoint` and `load_checkpoint` for training, evaluation and replay. Loaders return an inference-ready model and metadata. Use a separate output folder when trying a new model. Publishing a checkpoint replaces the destination after the temporary file is written.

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

- [Configuration](../src/config.py) reads [fd001.json](../configs/fd001.json) for the baseline window, sensor order, target cap and seed. [optimization.json](../configs/optimization.json) defines the hybrid settings and each dataset's training, validation and calibration engine counts followed by the training stride. The split seeds must agree.
- [Data loading](../src/data_loading.py) provides `load_development("FD002")` for raw development histories and `load_processed("validation")` for prepared FD001 windows. The first checks the pinned file hash and returns a cached, read-only array. Filter by engine split before fitting. The second checks the scaler's sensor order, shapes, engine membership and capped targets. Official test labels stay in the separate endpoint evaluation path.
- [Engine splitting](../src/preprocessing.py) uses the same seeded permutation across consumers. The original FD002 scaling study retains permutation order. Other workflows use sorted engine IDs. Restart the application after changing settings or replacing data to clear cached histories.

### Model creation and training

[build_model](../src/model_factory.py) constructs networks for training and checkpoint replay. [fit_model](../src/training.py) returns a trained model, its metric history, the metric name and a one-based selected epoch or boosting round. The existing training scripts still save to their original locations. Use the following example for an in-memory run that leaves the dashboard checkpoints untouched.

```python
from src.datasets import load, tensors
from src.training import fit_model

train = tensors(load("train"))
validation = tensors(load("validation"))
result = fit_model("gru", train, validation, seed=42, epochs=2)
print(result.metric, result.history, result.selected_epoch)
```

LSTM, GRU, CNN-GRU and attention models accept tensor batches and use validation RMSE for early stopping. XGBoost accepts prepared dictionaries and uses its native boosting loop. Hybrid models accept experiment windows, a subset and parameters, with selection based on full-life RMSE for both targets. Quantile training uses only the training dictionary and retains the final epoch. The uncertainty script then calibrates on separate engines.

### Shared inference

The CLI and FastAPI use the same [Predictor](../src/inference.py) to select a checkpoint, prepare sensor windows and predict remaining cycles. [Replay](../backend/inference.py) adds per-engine caching, simulated faults and API response formatting. CSV predictions take only the observed readings as input. The CLI returns the latest cycle and the dashboard also shows the history and sensor contributions.

| Dashboard selection | CLI model | History | Prediction |
|---|---|---|---|
| Calibrated CNN-GRU | `quantile` | Left padding | Median and nominal 90% interval on FD001 |
| Hybrid · capped | `hybrid` | Right padding | Point estimate trained with a 125-cycle cap |
| Hybrid · full | `hybrid_full` | Right padding | Point estimate trained on full life |

The dashboard's **Models** tab and `pipeline.py compare` compute scores from loaded checkpoints using the same validation engines and target. The dashboard caches results for the running process. Restart FastAPI after replacing a checkpoint. A separate CLI run folder leaves the dashboard's selected models unchanged.

## Rebuilding published results

Use these commands only when intentionally regenerating the FD001 and FD002 reference files. Run the training groups separately to control which models change. Restart the dashboard after replacing checkpoints.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_data
.\.venv\Scripts\python.exe -m scripts.rebuild_fd001 baseline
.\.venv\Scripts\python.exe -m scripts.rebuild_fd001 temporal
.\.venv\Scripts\python.exe -m scripts.evaluate_models
.\.venv\Scripts\python.exe -m scripts.study_conditions
```

## Hybrid optimization experiments

[Experiment report](../artifacts/experiments/report.md) · [Search trials](../artifacts/experiments/search.csv) · [Controlled comparisons](../artifacts/experiments/ablation.csv) · [Engine-level errors](../artifacts/experiments/engine_metrics.csv)

These runs use only development engines. FD001 and FD002 retain their original engine assignments. FD003 uses 70 training, 15 validation and 15 reserved engines. FD004 uses 174, 37 and 38. Neither reserved calibration engines nor official endpoints participate in fitting or checkpoint selection. FD003 and FD004 test performance remains unknown.

The experimental hybrid uses parallel causal convolutions, a GRU, layer normalization, temporal attention and a residual from the observed sensor mean. FD002 and FD004 also receive current operating settings. A point regression head shares the representation with three ordered quantiles. The objective combines scaled squared error and pinball loss. AdamW uses cosine learning-rate decay and gradient clipping. The auxiliary intervals have no conformal calibration. The dashboard displays only point estimates for these hybrids.

Optuna searched eight FD001 configurations using capped training labels and full validation RMSE. The selected 50-cycle configuration was retrained on each dataset with three seeds. A separate controlled experiment pairs capped and uncapped training using the same 30-cycle reference architecture. Validation histories overlap and checkpoint selection uses validation RMSE, so the reported changes are exploratory.

### Reproduce the experiments

Install the updated requirements first. From PowerShell, run these commands in order. The initial run verifies the development files and obtains missing FD003 and FD004 training tables from the NASA archive. The last two commands use saved results without retraining.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m scripts.optimize_models
.\.venv\Scripts\python.exe -B -m scripts.run_experiments ablation
.\.venv\Scripts\python.exe -B -m scripts.run_experiments seeds --workers 3
.\.venv\Scripts\python.exe -B -m scripts.run_experiments targets --workers 2
.\.venv\Scripts\python.exe -B -m scripts.benchmark_inference
.\.venv\Scripts\python.exe -B -m scripts.summarize_experiments
```

Set workers to 1 for a lower memory footprint. Configuration lives in [optimization.json](../configs/optimization.json). Each subset entry specifies training, validation and reserved engine counts followed by the training stride. Training again replaces matching experimental files under `artifacts/experiments/`. The original checkpoints and endpoint reports stay separate.
