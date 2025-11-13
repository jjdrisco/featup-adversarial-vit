#!/usr/bin/env python3
"""Generate project proposal document."""

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

def add_heading_with_style(doc, text, level=1):
    """Add a styled heading."""
    heading = doc.add_heading(text, level=level)
    if level == 1:
        heading.runs[0].font.size = Pt(16)
        heading.runs[0].font.color.rgb = RGBColor(0, 0, 128)
    return heading

def add_paragraph_with_style(doc, text, bold=False, italic=False):
    """Add a styled paragraph."""
    para = doc.add_paragraph(text)
    if bold or italic:
        run = para.runs[0]
        run.font.bold = bold
        run.font.italic = italic
    return para

def create_proposal():
    """Create the project proposal document."""
    doc = Document()

    # Title
    title = doc.add_heading('Enhancing Adversarial Robustness of Vision Transformers through Feature Upsampling', level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Subtitle
    subtitle = doc.add_paragraph('DSC 291 Project Proposal')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].font.size = Pt(12)
    subtitle.runs[0].font.italic = True

    doc.add_paragraph()  # spacing

    # Abstract
    add_heading_with_style(doc, '1. Abstract', level=1)
    doc.add_paragraph(
        'Vision Transformers (ViTs) have achieved remarkable performance on image classification tasks, '
        'yet remain vulnerable to adversarial attacks. This project proposes to investigate the use of '
        'Feature Upsampling (FeatUp) as a defense mechanism to enhance the adversarial robustness of ViTs. '
        'We will explore multiple training strategies, including clean training, adversarial training, and '
        'novel two-stage training approaches, to determine the most effective method for balancing clean '
        'accuracy with adversarial robustness across various attack types.'
    )

    doc.add_paragraph()

    # Introduction and Motivation
    add_heading_with_style(doc, '2. Introduction and Motivation', level=1)

    doc.add_paragraph(
        'Deep neural networks, particularly Vision Transformers, have demonstrated state-of-the-art '
        'performance on various computer vision tasks. However, their susceptibility to adversarial '
        'examples—inputs with imperceptible perturbations designed to cause misclassification—poses '
        'significant security concerns for real-world deployment.'
    )

    doc.add_paragraph(
        'Recent work has shown that feature-level manipulations can improve model robustness. FeatUp, '
        'a feature upsampling technique originally designed to enhance feature resolution, presents a '
        'promising avenue for improving adversarial robustness by learning more robust feature representations. '
        'However, the optimal integration strategy for FeatUp in adversarially robust ViT architectures '
        'remains unexplored.'
    )

    doc.add_paragraph()

    # Research Questions
    add_heading_with_style(doc, '3. Research Questions', level=1)

    doc.add_paragraph('This project aims to address the following research questions:')

    questions = [
        'How does integrating FeatUp with Vision Transformers affect clean accuracy and adversarial robustness?',
        'What training strategy (clean, adversarial, or two-stage) yields the best trade-off between clean accuracy and robustness?',
        'Does freezing the ViT backbone while training FeatUp adversarially prevent catastrophic forgetting while improving robustness?',
        'How does FeatUp-enhanced robustness generalize across different attack types (L∞ and L2 norm attacks)?',
        'Can two-stage training (clean pre-training followed by adversarial fine-tuning) achieve near-optimal clean accuracy while significantly improving adversarial robustness?'
    ]

    for i, q in enumerate(questions, 1):
        doc.add_paragraph(f'{i}. {q}', style='List Number')

    doc.add_paragraph()

    # Methodology
    add_heading_with_style(doc, '4. Proposed Methodology', level=1)

    add_heading_with_style(doc, '4.1 Model Architecture', level=2)
    doc.add_paragraph(
        'We will implement an enhanced ViT architecture that integrates FeatUp as follows:'
    )

    components = [
        'Base Model: Vision Transformer (ViT-Base/16) pretrained on ImageNet',
        'FeatUp Module: Multi-layer perceptron with hidden dimension multiplier of 4, dropout regularization, and residual connections',
        'Integration: FeatUp processes ViT feature embeddings before the classification head',
        'Two variants: Standard (FeatUp on CLS token only) and Spatial (FeatUp on all patch tokens)'
    ]

    for comp in components:
        doc.add_paragraph(comp, style='List Bullet')

    add_heading_with_style(doc, '4.2 Training Strategies', level=2)
    doc.add_paragraph('We will investigate five distinct training approaches:')

    strategies = [
        ('Baseline', 'Standard ViT trained on clean data without FeatUp'),
        ('Clean Training', 'ViT + FeatUp trained together on clean data'),
        ('Full Adversarial Training', 'ViT + FeatUp trained together on adversarial examples (PGD-7, ε=8/255)'),
        ('FeatUp Adversarial (Frozen ViT)', 'Pretrained ViT frozen, only FeatUp trained adversarially'),
        ('Two-Stage Training (Clean-then-Adversarial)', 'Stage 1: Train ViT + FeatUp on clean data; Stage 2: Freeze ViT, train FeatUp adversarially')
    ]

    for name, desc in strategies:
        para = doc.add_paragraph()
        para.add_run(f'{name}: ').bold = True
        para.add_run(desc)

    add_heading_with_style(doc, '4.3 Adversarial Attack Evaluation', level=2)
    doc.add_paragraph('We will evaluate model robustness against multiple attack types:')

    attacks = [
        ('FGSM (Fast Gradient Sign Method)', 'Single-step gradient attack, ε=8/255'),
        ('BIM (Basic Iterative Method)', '10-step iterative attack, ε=8/255, α=2/255'),
        ('PGD (Projected Gradient Descent)', '10-step iterative attack with random initialization, ε=8/255, α=2/255'),
        ('C&W (Carlini-Wagner)', 'L2-norm optimization-based attack, 50 iterations')
    ]

    for name, desc in attacks:
        para = doc.add_paragraph()
        para.add_run(f'{name}: ').bold = True
        para.add_run(desc)

    doc.add_paragraph()

    # Experimental Design
    add_heading_with_style(doc, '5. Experimental Design', level=1)

    add_heading_with_style(doc, '5.1 Dataset', level=2)
    doc.add_paragraph(
        'Experiments will be conducted on Imagenette, a subset of 10 easily classified ImageNet classes. '
        'This dataset provides sufficient complexity while enabling rapid experimentation.'
    )

    add_heading_with_style(doc, '5.2 Training Configuration', level=2)

    config = [
        'Optimizer: AdamW with learning rate 5e-4',
        'Scheduler: Cosine annealing with warm restarts',
        'Batch size: 64',
        'Epochs: 10 for clean training, 5 for adversarial fine-tuning',
        'Hardware: NVIDIA RTX A6000 GPUs',
        'Precision: Mixed precision (FP16) for computational efficiency'
    ]

    for item in config:
        doc.add_paragraph(item, style='List Bullet')

    add_heading_with_style(doc, '5.3 Evaluation Metrics', level=2)

    metrics = [
        'Clean Accuracy: Model performance on unperturbed test images',
        'Robust Accuracy: Model performance on adversarially perturbed images for each attack type',
        'Robustness-Accuracy Trade-off: Comparing clean accuracy vs. robust accuracy across methods',
        'Cross-norm Generalization: Evaluating L∞-trained models on L2 attacks and vice versa'
    ]

    for metric in metrics:
        doc.add_paragraph(metric, style='List Bullet')

    doc.add_paragraph()

    # Expected Contributions
    add_heading_with_style(doc, '6. Expected Contributions', level=1)

    contributions = [
        'Empirical analysis of FeatUp\'s effectiveness as an adversarial defense mechanism for Vision Transformers',
        'Comparison of training strategies for integrating FeatUp, identifying optimal approaches for different robustness requirements',
        'Demonstration of two-stage training as a method to achieve high clean accuracy while improving adversarial robustness',
        'Analysis of cross-norm generalization: how L∞-trained models perform against L2 attacks',
        'Open-source implementation and trained models for reproducibility'
    ]

    for i, contrib in enumerate(contributions, 1):
        doc.add_paragraph(f'{i}. {contrib}', style='List Number')

    doc.add_paragraph()

    # Experimental Timeline
    add_heading_with_style(doc, '7. Experimental Timeline', level=1)

    timeline = [
        ('Week 1-2', 'Implementation and baseline experiments (ViT baseline, ViT + FeatUp clean)'),
        ('Week 3-4', 'Adversarial training experiments (full adversarial, FeatUp adversarial with frozen ViT)'),
        ('Week 5-6', 'Two-stage training experiments and comprehensive evaluation across all attacks'),
        ('Week 7-8', 'Analysis, visualization, and final report preparation')
    ]

    for period, task in timeline:
        para = doc.add_paragraph()
        para.add_run(f'{period}: ').bold = True
        para.add_run(task)

    doc.add_paragraph()

    # Technical Challenges
    add_heading_with_style(doc, '8. Anticipated Technical Challenges', level=1)

    challenges = [
        ('Computational Cost', 'Adversarial training is computationally expensive; we will use mixed precision and batch optimization'),
        ('Hyperparameter Sensitivity', 'FeatUp architecture and training parameters may require careful tuning'),
        ('Catastrophic Forgetting', 'Adversarial training may degrade clean accuracy; two-stage training aims to mitigate this'),
        ('Attack Transfer', 'Ensuring robustness generalizes across different attack types and norms')
    ]

    for challenge, solution in challenges:
        para = doc.add_paragraph()
        para.add_run(f'{challenge}: ').bold = True
        para.add_run(solution)

    doc.add_paragraph()

    # References
    add_heading_with_style(doc, '9. References', level=1)

    references = [
        'Dosovitskiy, A., et al. (2020). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." ICLR 2021.',
        'Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). "Explaining and Harnessing Adversarial Examples." ICLR 2015.',
        'Madry, A., et al. (2018). "Towards Deep Learning Models Resistant to Adversarial Attacks." ICLR 2018.',
        'Carlini, N., & Wagner, D. (2017). "Towards Evaluating the Robustness of Neural Networks." IEEE S&P.',
        'Fu, S., et al. (2024). "FeatUp: A Model-Agnostic Framework for Features at Any Resolution." ICLR 2024.'
    ]

    for ref in references:
        doc.add_paragraph(ref, style='List Bullet')

    # Save document
    output_path = 'DSC291_Project_Proposal.docx'
    doc.save(output_path)
    print(f'Project proposal saved to: {output_path}')
    return output_path

if __name__ == '__main__':
    create_proposal()
