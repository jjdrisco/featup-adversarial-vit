# ViT Robustness with FeatUP

End-to-end research sandbox for evaluating the adversarial robustness of Vision Transformers (ViTs) while leveraging a pre-trained FeatUP latent enhancer to re-train the classifier head. The project provides modular components for data handling, attack orchestration, training, evaluation, and experiment configuration via YAML.

## Highlights
- **Model Backbone**: Any ViT model exposed by [`timm`](https://github.com/huggingface/pytorch-image-models).
- **Data Sources**: TorchVision classics (CIFAR-10/100) plus Hugging Face hub datasets such as Imagenette for faster prototyping.
- **Attack Suite**: FGSM, PGD, PIM (momentum iterative), AutoAttack-ready interface, and an extensible factory for future attacks.
- **FeatUP Integration**: Drop-in enhancer that can wrap frozen ViT features and support label re-training with enhanced embeddings.
- **Config-Driven**: YAML specifies datasets, models, attacks, and experiment settings to streamline reproducibility.

## Layout
```
configs/
  data/
  model/
  attacks/
  experiments/
scripts/
  run_experiment.py
src/
  attacks/
  data/
  models/
  utils/
  trainer.py
```

## Getting Started
1. Install dependencies (assumes Python ≥ 3.9):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```

2. Review and edit the YAML configs under `configs/`. The default experiment (`configs/experiments/baseline.yaml`) targets Imagenette via the Hugging Face `datasets` hub; it will download automatically into `data/imagenette/`.

3. (Optional) Download a pre-trained FeatUP module and a compatible ViT checkpoint. Update the config paths:
   - `model.featup.checkpoint`: points to the FeatUP `.pt` file.
   - `model.checkpoint`: optional path to resume a ViT checkpoint or fine-tuned weights.

4. Launch an experiment:
   ```bash
   python scripts/run_experiment.py --config configs/experiments/baseline.yaml
   ```

The script orchestrates training (if enabled), clean evaluation, and adversarial evaluation. Results are printed to the console; you can extend `ExperimentLogger` in `src/trainer.py` to persist them.

## Adding New Attacks
Extend `src/attacks/factory.py` by registering a builder in the `ATTACK_REGISTRY`. Keep dependencies light—prefer implementations available in `torchattacks` or standalone modules imported lazily.

## Notes on FeatUP
The project assumes access to a FeatUP module compatible with the ViT feature dimension. Place checkpoints in `artifacts/featup/` (or another path) and update the config. If no checkpoint is provided, the enhancer defaults to an identity mapping so experiments remain runnable.

## Next Steps
- Add logging backends (Weights & Biases, TensorBoard).
- Extend configs for different datasets (ImageNet-1k, CIFAR-100).
- Explore label-smoothing or knowledge distillation when retraining with FeatUP.
# featupadv
