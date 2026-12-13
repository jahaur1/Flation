<h1 align="center">Flation</h1>
<p align="center"><strong>A fluctuation-aware attention network for hourly runoff forecasting</strong></p>
<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#model-architecture">Model architecture</a> ·
  <a href="#training">Training</a> ·
  <a href="#dataset">Dataset</a> ·
  <a href="#paper-status">Paper status</a>
</p>

Flation learns from historical data when to rely on recent streamflow trends and when to give more weight to rainfall and other inputs as flow conditions change.

![A multi-peak storm at Station 703. Rainfall is shown above the observed discharge and forecasts from Flation and the baseline models.](assets/storm-703.png)

## Model architecture

![Flation architecture showing dual-branch spectral encoding, controlled cross-channel integration attention, TimeGate, the zero-flow floor and optional calibration.](assets/flation-architecture.png)

## Quick start

The repository includes the data and pretrained weights. The local test environment used Python 3.11, PyTorch 2.11.0 and CUDA 12.8.

### 1. Clone the repository and create a virtual environment

```bash
git clone https://github.com/jahaur1/Flation.git
cd Flation
python -m venv .venv
```

Activate the virtual environment for your platform.

- **Linux or macOS** — `source .venv/bin/activate`
- **Windows PowerShell** — `.\.venv\Scripts\Activate.ps1`

To use an NVIDIA GPU, install a compatible [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) before installing the remaining dependencies.

### 2. Install dependencies and evaluate the pretrained models

```bash
python -m pip install -r requirements.txt
python reproduce_main_results.py
```

<details>
<summary>Select stations, run on CPU or evaluate a single calibration mode</summary>

```bash
python reproduce_main_results.py --device cpu --sites 1015 708
python reproduce_main_results.py --jensen none
python reproduce_main_results.py --jensen train
```

Both modes use the same pretrained weights. Use `--jensen none` to evaluate uncalibrated forecasts. With `--jensen train`, the script estimates a calibration factor from training residuals while keeping the model weights fixed.

</details>

## Training

Run the following command to train a model for each of the five stations from scratch with seed 2024 and compare forecasts before and after calibration.

```bash
python reproduce_main_results.py --mode train
```

The script saves the summary to `outputs/main_results_summary.csv`.

To save calibrated forecasts for each run in `window24.csv`, use `train.py` directly.

```bash
# Train only Station 703 with seed 2024
python train.py --sites 703 --seeds 2024

# Train all five stations with five seeds per station
python train.py --seeds 2021 2022 2023 2024 2025
```

By default, `train.py` saves model weights, calibration factors, forecasts and evaluation metrics under `outputs/train_runs/`.

<details>
<summary>Training objective and train-Jensen calibration</summary>

Flation applies `log1p` to discharge, standardizes the transformed values and minimizes mean squared error (MSE) on that scale. After checkpoint selection, the training script estimates one calibration factor per station using only the training split.

```text
factor = exp(-0.5 × σ² × Var(y − ŷ))
Q_cal  = max((1 + Q_raw) × factor − 1, 0)
```

Here, σ is the standard deviation of log-transformed discharge in the training split, and y − ŷ denotes residuals on the standardized log scale. Q_raw and Q_cal denote discharge before and after calibration. The factor is at most one, so calibration can only reduce the forecast or leave it unchanged. See the [calibration code](train.py).

</details>

## Dataset

The five monitoring stations are on Calvert and Hecate Islands in British Columbia, Canada. We retained only observations marked *Accepted Value*. Of the seven watersheds in the original dataset, we excluded 819 and 844 because their discharge estimates had greater uncertainty.

**Data source**

Korver, M., Haughton, E., Floyd, B., and Giesbrecht, I. (2021). [High-resolution hydrometeorological data from seven small coastal watersheds, British Columbia, Canada, 2013–2019](https://doi.org/10.21966/J99C-9C14). Hakai Institute.

## Repository structure

| Path | Contents |
|:-----|:---------|
| [`reproduce_main_results.py`](reproduce_main_results.py) | Evaluate pretrained models or retrain and compare forecasts before and after calibration |
| [`train.py`](train.py) | Train station models, apply TimeGate and the zero-flow floor, and estimate calibration factors |
| [`src/`](src/) | Spectral encoding, attention, data processing and evaluation metrics |
| [`data/`](data/) | Hourly observations for five stations in CSV format |
| [`checkpoints/`](checkpoints/) | One pretrained checkpoint per station, trained with seed 2024 |

## Paper status

Under review

## License

The code is released under the [MIT License](LICENSE). The derived data in `data/` are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
