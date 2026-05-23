# Limited-Resource Image Colorization with WGAN-GP and Diffusion Models

> How well can adversarial and diffusion-based colorization methods perform under limited data, limited compute, and short training budgets?

The goal is not to claim state-of-the-art performance. Instead, this project studies what can realistically be achieved with a small subset of Places365 and limited GPU access.

---

## Project Motivation

Image colorization is difficult because a grayscale image can have many valid color versions. For example, the same grayscale jacket could reasonably be blue, green, brown, or black. This makes the task different from simple image reconstruction.

Older CNN-based methods often preserve structure but produce dull colors. GAN-based methods can improve color richness, but they can be unstable and sensitive to hyperparameters. Diffusion models can produce more realistic results, but they are slower and require careful conditioning so that they recolor the input image instead of generating a new scene.

This project focuses on that trade-off.

---

## Main Research Question

Under a limited-resource setup, how do conditional WGAN-GP and diffusion-based colorization methods compare in terms of:

- visual quality,
- structure preservation,
- color realism,
- inference speed,
- training cost,
- and hardware requirements?

---

## Methods Studied

The planned model families are:

### 1. Conditional WGAN-GP

This model is used as the main adversarial baseline.  
It replaces the earlier Pix2Pix-style cGAN with a more stable Wasserstein GAN with gradient penalty.

The grayscale image is used as the condition, and the model learns to generate a colorized output.

### 2. Vanilla Diffusion / Stable Diffusion img2img

This model acts as a diffusion baseline without explicit ControlNet guidance.  
It helps test whether a pretrained diffusion model can colorize grayscale images while still preserving the original structure.

### 3. ControlNet with Canny Conditioning

This model uses Canny edges as the structural condition.  
It tests whether hard edge maps help preserve the input scene.

### 4. ControlNet with HED Soft-Edge Conditioning

This model uses HED soft-edge maps as the structural condition.  
The goal is to provide cleaner semantic structure without forcing the model to follow every small texture edge.

### 5. ControlNet with HED + Luminance Lock

This version applies luminance-lock post-processing.  
The model predicts colors, but the final output keeps the original grayscale luminance channel. This helps preserve brightness and structure.

---

## Dataset

This project uses the `Places365` dataset through `torchvision`.

The full Places365 train-standard split is very large, so this project uses controlled subsets for feasibility. The subset size, seed, and train/validation split are fixed through configuration files.

Planned settings:

| Setting | Value |
|---|---|
| Dataset | Places365 train-standard small split |
| Subset size | 4,000 or 8,000 images |
| Split | 90% train / 10% validation |
| Seed | 42 |
| Image sizes | 128, 256, or 384 depending on model |

The goal is to keep the comparison fair by using the same subset and split wherever possible.

---

## Repository Structure

```text
limited-resource-diffusion-colorization/
│
├── configs/
│   ├── cwgan_gp_128.yaml
│   ├── diffusion_img2img.yaml
│   ├── controlnet_canny.yaml
│   ├── controlnet_hed.yaml
│   └── robustness.yaml
│
├── src/
│   ├── data/
│   │   └── places365_loader.py
│   │
│   ├── models/
│   │   ├── cwgan_gp.py
│   │   ├── diffusion_img2img.py
│   │   └── controlnet_colorization.py
│   │
│   ├── training/
│   │   ├── train_cwgan_gp.py
│   │   └── train_controlnet.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── luminance_lock.py
│   │   ├── robustness.py
│   │   └── compare_models.py
│   │
│   └── utils/
│       ├── logger.py
│       ├── resource_tracker.py
│       └── visualization.py
│
├── scripts/
│   ├── create_fixed_split.py
│   ├── run_cwgan_gp.sh
│   ├── run_diffusion_img2img.sh
│   ├── run_controlnet_canny.sh
│   ├── run_controlnet_hed.sh
│   └── generate_paper_assets.py
│
├── outputs/
│   └── .gitkeep
│
├── docs/
│   └── experiment_plan.md
│
├── requirements.txt
└── README.md
