# DSC291 Project Status

## Current Training Status

**Active Training:** FeatUp Adversarial Training with Fine-tuned ViT
- **Status:** In Progress (Epoch 1/5, ~54% complete)
- **Config:** `configs/experiments/vit_finetuned_featup_advtrain_imagenette.yaml`
- **Output:** `results/vit_finetuned_featup_advtrain_imagenette/`
- **Approach:** Training FeatUp module adversarially with a frozen fine-tuned ViT base
- **Expected Completion:** ~15 minutes remaining

## Models Trained (Checkpoints Available)

1. **ViT Baseline** - Clean training on Imagenette
   - Config: `configs/experiments/vit_baseline_imagenette.yaml`
   - Checkpoint: `results/vit_baseline_imagenette/checkpoints/final_model.pt`

2. **ViT + FeatUp (Clean)** - FeatUp trained on clean data
   - Config: `configs/experiments/vit_featup_imagenette.yaml`
   - Checkpoint: `results/vit_featup_imagenette/checkpoints/final_model.pt`

3. **ViT Adversarial Training** - Full model trained with adversarial examples
   - Config: `configs/experiments/vit_advtrain_imagenette.yaml`
   - Checkpoint: `results/vit_advtrain_imagenette/checkpoints/final_model.pt`

4. **FeatUp Adv (Pretrained ViT)** - FeatUp adversarially trained with frozen pretrained ViT
   - Config: `configs/experiments/vit_featup_advtrain_imagenette.yaml`
   - Checkpoint: `results/vit_featup_advtrain_imagenette/checkpoints/final_model.pt`

5. **FeatUp Adv (Finetuned ViT)** - FeatUp adversarially trained with frozen fine-tuned ViT
   - Config: `configs/experiments/vit_finetuned_featup_advtrain_imagenette.yaml`
   - Checkpoint: `results/vit_finetuned_featup_advtrain_imagenette/checkpoints/final_model.pt`
   - **Status:** Training in progress

## Evaluation Results

Last comprehensive evaluation completed with 4 models (before latest training):

### Clean Accuracy
- ViT Baseline: 96.79%
- ViT + FeatUp: 99.67%
- ViT Adversarial Training: 87.13%
- FeatUp Adversarial Training: 98.39%

### PGD Attack Robustness (eps=8/255)
- ViT Baseline: 15.84%
- ViT + FeatUp: 16.69%
- **ViT Adversarial Training: 83.97%** (best robustness)
- FeatUp Adversarial Training: 35.75%

## Next Steps

1. **Wait for training completion** (~15 minutes)
2. **Re-run comprehensive evaluation** with all 5 models
3. **Generate updated visualizations** with new results
4. **Analyze** how fine-tuned ViT base affects FeatUp adversarial training

## Project Structure

### Scripts
- `scripts/run_experiment.py` - Main training script
- `scripts/evaluate_all_models.py` - Comprehensive model evaluation
- `scripts/visualize_evaluation_results.py` - Generate result visualizations

### Configs
- `configs/data/imagenette.yaml` - Dataset configuration
- `configs/model/vit_base.yaml` - Base ViT model settings
- `configs/attacks/attack_suite.yaml` - Attack configurations (FGSM, BIM, PGD)
- `configs/experiments/*.yaml` - Individual experiment configs (5 total)

### Results
- `comprehensive_evaluation_results.json` - Current evaluation results
- `evaluation_visualizations/` - Generated charts and plots

## Recent Cleanup

Removed unused files:
- `configs/data/cifar10.yaml` - Not using CIFAR-10 dataset
- `configs/experiments/vit_spatial_featup_imagenette.yaml` - Spatial FeatUp not in evaluation
- `configs/experiments/baseline.yaml` - Duplicate/old config
- `configs/experiments/vit_baseline_notraining.yaml` - Not needed for final results

## Key Research Question

**Does adversarially training FeatUp with a fine-tuned ViT (vs pretrained ViT) improve robustness while maintaining clean accuracy?**

This is the modular approach where:
- ViT learns clean features on the dataset
- FeatUp learns robust upsampling separately
- Both components are dataset-specific but trained with different objectives
