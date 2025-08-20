# Transformer-based Regression on 1D spectra

This repo trains a 1D Transformer to predict target concentrations of 3 chemical compounds from measured spectra.  
It supports:

- **Refit with known best hyper-parameters** (default; fastest)
- **Hyperparameter search** via `HalvingRandomSearchCV` (opt-in)

Outputs include learning curves and residual plots saved to `./Output/`.

---

## Repo structure

```
.
├─ modeling.py        # Model/pipeline builders, search helpers, plotting
├─ run_wanda.py       # CLI entrypoint (loads data, trains, saves figures)
├─ DatasetWanda.mat   # (you provide) MATLAB data file
└─ Output/            # created on first run; figures saved here
```

---

## Requirements

- Python 3.9+ recommended
- Packages used in this project:

```python
math
numpy
torch
torch.nn
torch.optim
matplotlib
skorch
scikit-learn
scipy
itertools
os
argparse
```

---

## Installation

### > Option 1: Install with pip

```bash
python -m venv your_venv
source your_venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install --upgrade pip

# CPU PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Core packages
pip install numpy scipy scikit-learn skorch matplotlib
```

For **CUDA**, replace the torch install line with the matching wheel from [pytorch.org](https://pytorch.org/get-started/locally/).  
The scripts automatically select GPU if `torch.cuda.is_available()`.

---

### > Option 2: Install with Poetry

```bash
poetry init --no-interaction

# Add dependencies
poetry add torch torchvision torchaudio
poetry add numpy scipy scikit-learn skorch matplotlib

# Activate environment
poetry shell
```

If you want GPU support, pick the CUDA-specific `torch` wheel from [pytorch.org](https://pytorch.org/get-started/locally/) and install via Poetry.

---

### > Clone the repository

```bash
cd where_you_want_to_clone
git clone https://github.com/sarin-the-clone/wandaful.git
cd wanadaful
```
---

## Data

Place `DatasetWanda.mat` in the project root (or pass a custom path to your dataset via `--data`).  
Expected fields:

- `Xtr[0,0]['data']`, `Xts[0,0]['data']` (2D arrays; first 5 columns are dropped)
- `Ytr`, `Yts` (targets, 3 columns)

Filtering:
- By default, rows with `Y[:,1] >= 95` are removed (see `load_matlab_dataset_raw` in `run_wanda.py` to change).

To be fixed: Dataset shouldn't come already with train and test split. Initial Train and Test are merged and splitted again in the code anyway.

---


## Quick start

### Note :
Remember to activate your virtual environment if it is not already the case :
```bash
source your_venv/bin/activate
```

### 1) Refit with known best hyper-parameters (default)

```bash
python run_wanda.py 
```
or
```bash
python run_wanda.py --data ./DatasetWanda.mat
```
### 2) Run hyperparameter search (slower)

```bash
poetry run python run_wanda.py --search --data ./DatasetWanda.mat
```

---
### 3) Custom hyperparameters
***1) Refit with known best hyper-parameters*** and ***2) Run hyperparameter search*** can run with specific hyperparameter values or hyperparameter grid by modifying DEFAULT_BEST_PARAMS or DEFAULT_PARAM_GRID in run_wanda.py


## CLI

```bash
python run_wanda.py [--search] [--data PATH] [--device {cpu,cuda}] [--no-stratify]
```

- `--search` → run `HalvingRandomSearchCV`. Omit to just refit with known best parameters.  
- `--data PATH` → path to `.mat` file (default: `./DatasetWanda.mat`).  
- `--device` → default: `cuda` if available, else `cpu`.  
- `--no-stratify` → disable stratified train/test split (default is stratified).  

---

## Outputs

Figures saved to `./Output/`:

- `Cross validation RMSEP curves.jpg`
- `Prediction and Residuals for trainning set.jpg`
- `Prediction and Residuals for test set .jpg`

Console logs include hyper-parameters used and RMSE per target.

---

