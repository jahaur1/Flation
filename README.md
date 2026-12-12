# Flation

Official implementation of **Flation** (`target-query` shared-spectrum backbone + `TimeGate` + `STE Floor` + `train-Jensen` post-processing calibration) for hourly short-term runoff forecasting.

## Repository Structure

```text
.
├── LICENSE                          # MIT License
├── README.md                        # Project documentation
├── requirements.txt                 # Python dependencies
├── train.py                         # Pure-MSE training (TimeGate + STE floor) + train-Jensen calibration
├── reproduce_main_results.py        # Evaluate seed-2024 checkpoints on all 5 datasets (raw & train-Jensen)
├── checkpoints/                     # Seed-2024 pretrained weights for each watershed site
│   ├── site_1015/seed_2024/best_model.pth
│   ├── site_708/seed_2024/best_model.pth
│   ├── site_703/seed_2024/best_model.pth
│   ├── site_693/seed_2024/best_model.pth
│   └── site_626/seed_2024/best_model.pth
├── data/                            # 5 hourly watershed runoff & rainfall datasets
│   ├── WTS1015_1.csv
│   ├── WTS708_1.csv
│   ├── WTS703_1.csv
│   ├── WTS693_1.csv
│   └── WTS626_1.csv
├── reference/
│   └── expected_main_results.csv    # Reference metrics for automated verification
└── src/                             # Core model, data pipeline, and evaluation metrics
    ├── __init__.py
    ├── cross_transformer.py
    ├── data.py
    ├── metrics.py
    ├── model.py
    └── patch_layers.py
```

## Environment & Installation

- **Python**: 3.8+ (verified on Python 3.11+ / CUDA and CPU)
- **Hardware**: Supports both CPU and NVIDIA CUDA GPUs (CUDA recommended for training from scratch)

### Setup

```bash
git clone https://github.com/jahaur1/Flation.git
cd Flation

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

> **Note for GPU users**: If `pip install torch` installs a CPU-only wheel on your platform, install the CUDA-enabled PyTorch build matching your driver from [pytorch.org](https://pytorch.org/get-started/locally/) before running `pip install -r requirements.txt`.

## Reproducing Main Results

All main experimental results across the 5 watershed datasets (`1015`, `708`, `703`, `693`, `626`) can be reproduced directly with a single script using seed 2024:

### 1. Evaluate Provided Seed-2024 Checkpoints (Fast, ~20s on GPU)

```bash
python reproduce_main_results.py
```

This loads the pretrained `target-query` checkpoints under `checkpoints/`, evaluates both the **uncalibrated pure-MSE model** (`jensen=none`, matching Tables 2–3) and **`train-Jensen` post-processing calibration** (`jensen=train`), and verifies the metrics against `reference/expected_main_results.csv`. Results are printed to the terminal only and are not saved to files.

To evaluate only one calibration mode:

```bash
python reproduce_main_results.py --jensen none    # Uncalibrated pure-MSE Flation
python reproduce_main_results.py --jensen train   # Flation + train-Jensen
```

### 2. Train the Model from Scratch

`train.py` trains the `target-query` `ConstrainedE2EFlation` model with pure standardized `log1p`-space MSE (`F.mse_loss`) and estimates the frozen training-split `train-Jensen` calibration factor:

$$f_{\mathrm{tr}} = \exp\!\left(-\tfrac{1}{2}\sigma_{\mathrm{tr}}^2\,\mathrm{Var}(y_{\mathrm{tr}} - \hat{y}_{\mathrm{tr}})\right), \qquad \hat{Q}_{\mathrm{cal}} = \max\!\big((1 + \hat{Q})\, f_{\mathrm{tr}} - 1,\; 0\big).$$

```bash
python train.py
```

To train and then evaluate against the test split:

```bash
python reproduce_main_results.py --mode train
```

To train across all 5 seeds (`2021–2025`):

```bash
python train.py --seeds 2021 2022 2023 2024 2025
```

To run on CPU or on a subset of sites:

```bash
python train.py --device cpu
python train.py --sites 1015 708
python reproduce_main_results.py --device cpu
python reproduce_main_results.py --sites 1015 708
```

## Dataset

The hydrometeorological data used in this study are derived from
the following dataset published by the Hakai Institute:

Korver, M., Haughton, E., Floyd, B., and Giesbrecht, I. (2021).
*High-resolution hydrometeorological data from seven small coastal
watersheds, British Columbia, Canada, 2013–2019*. Hakai Institute.
https://doi.org/10.21966/J99C-9C14

The original dataset is licensed under the
[Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## License

- **Code**: The source code is released under the [MIT License](LICENSE).
- **Data**: The hydrometeorological data in `data/` are derived
  from the Hakai Institute dataset and are distributed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  See the [Dataset](#dataset) section for attribution and
  processing details.
