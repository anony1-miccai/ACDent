# Anatomy-Constrained Landmark Learning for Automated Pediatric Mixed Dentition Space Analysis

**Anonymized Authors**  
**Anonymized Affiliations**  
`email@anonymized.com`

## Abstract
Mixed dentition space analysis is essential for early orthodontic planning in pediatric patients. Conventional approaches such as Moyers and Tanaka-Johnston analyses depend on physical dental casts or intraoral scans, leading to time-intensive and costly workflows. We propose an automated framework for pediatric mixed dentition assessment using structure-aware deep landmark learning from routine dental images. The method formulates maxillary and mandibular arch evaluation as structured landmark regression with geometry-based constraints that enforce anatomical continuity, inter-tooth dimensional consistency, and adjacency preservation. These constraints reduce anatomically implausible predictions and improve robustness in data-limited settings. The predicted landmarks are used to compute mesiodistal tooth widths and estimate arch space discrepancy following standard orthodontic protocols. A clinical study was conducted in collaboration with orthodontists, and measurements were verified by expert clinicians. Results demonstrate improved structural stability and clinically reliable space discrepancy estimation compared to unconstrained baselines. This work supports low-cost, image-based pediatric orthodontic analysis and emphasizes the role of anatomy-aware learning for reliable craniofacial assessment.

## Project Overview
This repository contains a modular end-to-end heatmap-based landmark learning pipeline for pediatric maxillary and mandibular mixed dentition analysis.

- **Training pipeline** (`acdentnet/training.py`, `train.py`)
- **Evaluation pipeline** (`acdentnet/evaluator.py`, `eval.py`)
- **Model/data/metrics modules** (`acdentnet/`)
- **Interactive inference UI** (`app.py`, Gradio)

The current workflow predicts structured line landmarks and computes line-wise geometric measurements in pixel and millimeter units.

## Method Summary
### 1) Structured Landmark Formulation
Each image is represented as line endpoints (14 keypoints maximum):
- **Mandible:** `scale`, `incisor1`, `incisor2`, `incisor3`, `incisor4`, `left_arc`, `right_arc`
- **Maxilla:** `scale`, `left_arc`, `right_arc` (remaining points padded)

### 2) Heatmap Regression Backbone
- ResNet-50 encoder + transposed-convolution decoder
- Multi-channel keypoint heatmap output (`NUM_KPS=14`)
- Heatmap regression with valid-keypoint masking

### 3) Geometry-Aware Optimization and Measurement
Implemented objectives/constraints include:
- coordinate consistency via soft-argmax coordinate supervision
- line-length consistency for paired endpoints
- arc side-order consistency (left/right ordering)
- arc-center alignment and arc-side contrast constraints

## Repository Structure
```text
ACDentNet/
├── README.md
├── assets/
│   ├── <weights_directory>/
│   │   ├── <maxilla_weights>.pth
│   │   └── <mandible_weights>.pth
│   └── inference/
├── app.py
├── train.py
├── eval.py
└── acdentnet/
    ├── __init__.py
    ├── config.py
    ├── data.py
    ├── model.py
    ├── geometry.py
    ├── metrics.py
    ├── plotting.py
    ├── training.py
    └── evaluator.py
```

## Environment
Tested with Python 3.9+ and PyTorch.

Install dependencies:
```bash
pip install torch torchvision opencv-python numpy matplotlib tqdm gradio
```

## Data Configuration
Default split-based configuration used by training/evaluation:
- split root: `<your_split_root>`
- fold layout:
  - `fold_i/train/images`
  - `fold_i/train_annotations.json`
  - `fold_i/test/images`
  - `fold_i/test_annotations.json`

## Training
```bash
cd ACDentNet
python train.py --split-root /path/to/split_dataset_512 --k-folds 5
```

Outputs include:
- per-fold model weights/logs
- `kfold_summary.csv`
- best-overall model weights file
- consolidated artifact manifest

## Evaluation
```bash
cd ACDentNet
python eval.py \
  --weights /path/to/model_weights.pth \
  --split-root /path/to/split_dataset_512 \
  --fold-name fold_1
```

Outputs include:
- prediction JSON for test images
- line-wise error metrics in px/mm

## Gradio Inference
```bash
cd ACDentNet
python app.py
```

Interface provides:
- image upload
- arch selection (`maxilla` / `mandible`)
- line overlay visualization on resized `512x512` image
- line dimensions (`px`, `mm`) and JSON exportable output

Default app model weights are loaded from:
- `assets/<weights_directory>/<maxilla_weights>.pth`
- `assets/<weights_directory>/<mandible_weights>.pth`

Latest inference artifacts are saved to:
- `assets/inference/latest_maxilla_overlay.png`
- `assets/inference/latest_maxilla_lines.json`
- `assets/inference/latest_mandible_overlay.png`
- `assets/inference/latest_mandible_lines.json`

## Sample Outputs
### Maxilla Overlay
![Maxilla Overlay](assets/inference/latest_maxilla_overlay.png)

### Mandible Overlay
![Mandible Overlay](assets/inference/latest_mandible_overlay.png)

## Evaluation Metrics
Current evaluation reports:
- `scale_px`, `incisor_sum_px`, `left_arc_px`, `right_arc_px`
- `scale_mm`, `incisor_sum_mm`, `left_arc_mm`, `right_arc_mm`
- aggregate metrics: `sum_incisor_left_right_px`, `sum_incisor_left_right_mm`

## Reproducibility Notes
- Seeded runs are supported (`--seed`).
- Best model weights are selected using validation loss.
- K-fold training supports consistent fold-wise artifacts and logs.

## Clinical Relevance
The framework targets low-cost, image-based pediatric orthodontic triage and planning support by generating structured measurements compatible with mixed dentition analysis workflows.

## Disclaimer
This code is for research use and not a standalone clinical decision system.
