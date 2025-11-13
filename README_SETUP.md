# Environment Setup

## Current Setup
- **Python**: 3.12.2 (Anaconda3 at `/opt/anaconda3`)
- **Virtual Environment**: `.venv` (links to conda python)

## Installation Options

### Option 1: Using Conda (Recommended)
```bash
# Create new conda environment
conda env create -f environment.yml

# Activate
conda activate vit_featup_adversarial

# Or update existing environment
conda env update -f environment.yml
```

### Option 2: Using pip with requirements.txt
```bash
# Install in current environment
pip install -r requirements.txt

# Or create new venv
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Option 3: Using pyproject.toml (editable install)
```bash
pip install -e .
```

## Verify Installation
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import timm; print(f'timm: {timm.__version__}')"
```

## Project Structure
```
.
├── configs/           # Experiment configurations
│   ├── experiments/   # Full experiment configs
│   ├── model/         # Model configs
│   ├── data/          # Dataset configs
│   └── attacks/       # Attack configs
├── src/               # Source code
│   ├── models/        # Model implementations (ViT, FeatUP)
│   ├── attacks/       # Attack factory
│   ├── data/          # Data loading
│   └── utils/         # Utilities (config, visualization)
├── scripts/           # Entry points
├── weights/           # Model checkpoints
├── results/           # Experiment results
└── data/              # Datasets
```

## Running Experiments

### Baseline ViT (No FeatUP)
```bash
PYTHONPATH=. python scripts/run_experiment.py \
  --config configs/experiments/vit_baseline_imagenette.yaml
```

### ViT with FeatUP Enhancement
```bash
PYTHONPATH=. python scripts/run_experiment.py \
  --config configs/experiments/vit_featup_imagenette.yaml
```

## Results
Results are saved to `results/{experiment_name}/`:
- `adversarial_examples/` - Visual comparisons (clean vs adversarial)
- `attack_comparison.png` - Performance charts
- `results_summary.txt` - Detailed metrics
