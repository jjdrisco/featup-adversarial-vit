# Enhancing Adversarial Robustness of Vision Transformers through Feature Upsampling

**Authors:** John Driscoll, Ben Tenwolden, Derrick Yao  
**Institution:** UC San Diego (DSC 291 - Safety in Generative AI)

## Abstract

Vision Transformers (ViTs) achieve state-of-the-art performance on image classification but remain vulnerable to adversarial attacks. We integrate Feature Upsampling (FeatUp), a feature enhancement technique, to improve ViT adversarial robustness without sacrificing clean accuracy. Through systematic evaluation of clean training, adversarial training, and a novel two-stage approach, we demonstrate that FeatUp significantly enhances robustness against gradient-based attacks while maintaining high clean accuracy. Our two-stage method combines clean pre-training with adversarial fine-tuning of only the FeatUp module while freezing the ViT backbone, achieving 98.78% clean accuracy, 97.66% FGSM robustness, and 39.14% PGD robustness on Imagenette. This substantially improves over the baseline ViT (96.79% clean, 55.86% FGSM, 11.95% PGD) and avoids the catastrophic forgetting observed in full adversarial training (87.13% clean accuracy). Ablations confirm that FeatUp's bottleneck expansion and residual connections drive robustness and that freezing the ViT backbone preserves pretrained representations and prevents catastrophic forgetting.

See [`paper.pdf`](paper.pdf) for detailed methodology, results, and analysis.

## Features

- **Model Backbone**: Any ViT model via [`timm`](https://github.com/huggingface/pytorch-image-models)
- **Datasets**: Support for CIFAR-10/100 and Hugging Face datasets (e.g., Imagenette)
- **Attack Suite**: FGSM, PGD, BIM, C&W, and extensible attack factory
- **FeatUP Integration**: Modular feature upsampling with frozen ViT backbone support
- **Config-Driven**: YAML-based experiment configuration for reproducibility

## Installation

### Option 1: Using Conda (Recommended)

```bash
conda env create -f environment.yml
conda activate vit_featup_adversarial
```

### Option 2: Using pip

```bash
pip install -r requirements.txt
```

### Option 3: Editable Install

```bash
pip install -e .
```

### Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import timm; print(f'timm: {timm.__version__}')"
```

## Project Structure

```
.
├── configs/              # Experiment configurations
│   ├── experiments/      # Full experiment configs
│   ├── model/           # Model configs
│   ├── attacks/         # Attack configs
├── src/                 # Source code
│   ├── models/          # ViT and FeatUP implementations
│   ├── attacks/         # Attack factory
│   ├── utils/           # Utilities (config, visualization)
│   └── trainer.py       # Training and evaluation logic
├── scripts/             # Entry point scripts
│   ├── run_experiment.py
│   ├── evaluate_single_model.py
│   └── evaluate_all_models.py
└── paper.pdf            # Research paper
```

## Usage

### Running Experiments

#### Baseline ViT (No FeatUP)

```bash
PYTHONPATH=. python scripts/run_experiment.py \
  --config configs/experiments/vit_baseline_imagenette.yaml
```

#### ViT with FeatUP Enhancement

```bash
PYTHONPATH=. python scripts/run_experiment.py \
  --config configs/experiments/vit_featup_imagenette.yaml
```

#### FeatUP with Adversarial Training

```bash
PYTHONPATH=. python scripts/run_experiment.py \
  --config configs/experiments/vit_featup_advtrain_imagenette.yaml
```

#### Two-Stage Training (Clean then Adversarial)

```bash
PYTHONPATH=. python scripts/run_experiment.py \
  --config configs/experiments/vit_featup_clean_then_advtrain.yaml
```

### Evaluation

Evaluate a single trained model:

```bash
PYTHONPATH=. python scripts/evaluate_single_model.py \
  --checkpoint results/vit_featup_advtrain_imagenette/checkpoints/final_model.pt \
  --config configs/experiments/vit_featup_advtrain_imagenette.yaml
```

Evaluate all models:

```bash
PYTHONPATH=. python scripts/evaluate_all_models.py
```

## Results

Results are saved to `results/{experiment_name}/`:
- `checkpoints/` - Model checkpoints
- `adversarial_examples/` - Visual comparisons (clean vs adversarial)
- `attack_comparison.png` - Performance charts
- `results_summary.txt` - Detailed metrics

## Configuration

Experiments are configured via YAML files in `configs/experiments/`. Key configuration sections:

- `data`: Dataset settings (Imagenette, CIFAR-10, etc.)
- `model`: ViT backbone and FeatUP module settings
- `training`: Optimizer, scheduler, and training hyperparameters
- `attacks`: Adversarial attack configurations

See existing configs for examples.

## Extending the Codebase

### Adding New Attacks

Extend `src/attacks/factory.py` by registering a builder in the `ATTACK_REGISTRY`:

```python
@ATTACK_REGISTRY.register("my_attack")
def build_my_attack(model, config):
    # Your attack implementation
    return MyAttack(model, **config)
```

### Custom Models

Add new model architectures in `src/models/` following the existing patterns.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{featup_adversarial_vit2025,
  title={Enhancing Adversarial Robustness of Vision Transformers through Feature Upsampling},
  author={Driscoll, John and Tenwolden, Ben and Yao, Derrick},
  year={2025},
  institution={UC San Diego}
}
```

## License

This project is open source and available under the MIT License.

## Acknowledgments

This research was conducted as part of DSC 291 at UC San Diego. We thank the authors of FeatUP and the timm library for their excellent open-source contributions.

