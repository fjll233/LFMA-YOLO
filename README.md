# LFMA-YOLO: Lightweight Frequency-domain Modulation Attention for Coal-Gangue Instance Segmentation

This repository contains the official implementation of the paper:

> **LFMA-YOLO: Lightweight Frequency-domain Modulation Attention Network with Knowledge Distillation for Robust Coal-Gangue Instance Segmentation in Complex Underground Environments**

## Overview

LFMA-YOLO addresses the performance degradation of coal-gangue instance segmentation caused by complex degradation environments (low light, fog, motion blur) in underground coal mines. The key innovations include:

- **Lightweight Frequency-domain Modulation Attention (LFMA)**: A compact frequency-domain attention module that adaptively enhances degraded frequency components and suppresses noise using a three-band partitioning strategy.
- **Knowledge Distillation**: A multi-layer feature alignment strategy that mitigates "frequency modulation collapse" during training, enabling functional decoupling across network stages.
- **Only 0.03M additional parameters** and **0.04 GFLOPs** overhead, maintaining 255.5 FPS inference speed.

## Repository Structure

```
LFMA-YOLO/
├── data/
│   ├── dataset/dataset.yaml     # Training dataset config
│   └── Degradation test set/    # Composite degradation test set
│       ├── dataset.yaml         # Test dataset config (4481 images)
│       └── val/                 # Test images organized by degradation type
├── lfem_plugin/                 # Core LFMA module implementations
│   ├── __init__.py
│   ├── lfem_v6_8.py             # Final LFMA module (v6.8)
│   ├── lfem_v6.py               # Base LFMA module
│   ├── yolo_injector.py         # Model injection utility
│   └── attention_modules.py     # Comparison attention modules (SE, CBAM, ECA, EMA)
├── models/                      # Pretrained model weights
│   ├── LFMA-YOLO.pt             # Standard trained model
│   ├── LFMA-YOLO(distil).pt     # Knowledge-distilled model
│   └── teacher.pt               # Teacher model for KD training
├── train.py                     # Standard training with LFMA
├── train_kd.py                  # Knowledge distillation training
├── val.py                       # Evaluation on Degradation test set
├── detect.py                    # Single-image inference
├── yolov8n-seg.pt               # Pretrained YOLOv8n-seg weights
└── requirements.txt             # Python dependencies
```

## Quick Start

### 1. Environment Setup

```bash
pip install ultralytics>=8.0.0
pip install -r requirements.txt
```

### 2. Inference

```bash
python detect.py <image_path>
```

### 3. Training

```bash
# Standard training with LFMA
python train.py

# Knowledge distillation training
python train_kd.py [mode]    # mode: l9 | l2_l9 | l2_l9_logit | all
```

### 4. Evaluation

```bash
python val.py
```

Evaluates `models/LFMA-YOLO(distil).pt` on the Degradation test set (4481 images, 30214 instances) and outputs Box/Mask mAP50, mAP50-95, Precision, Recall, and F1 metrics.

## Model Zoo

| Model | Path | Description |
|-------|------|-------------|
| LFMA-YOLO | `models/LFMA-YOLO.pt` | Standard LFMA-trained YOLOv8n-seg |
| LFMA-YOLO (distil) | `models/LFMA-YOLO(distil).pt` | Knowledge-distilled variant |
| Teacher | `models/teacher.pt` | YOLOv8l-seg teacher for KD |

## License

This project is licensed under the MIT License.
