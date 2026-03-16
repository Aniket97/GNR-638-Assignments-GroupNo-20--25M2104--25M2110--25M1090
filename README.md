# GNR638: Pre-trained CNN Representation Transfer and Robustness Analysis (ASSINGMENT 2)

A structured experimental study comparing **ResNet50**, **DenseNet121**, and **EfficientNet-B0** pretrained on ImageNet, evaluated on the **Aerial Images Dataset (AID)** for 30-class scene classification. The assignment covers transfer learning, fine-tuning strategies, few-shot robustness, corruption robustness, and layer-wise feature probing.

> CUDA is required to run this code.** All scripts assume GPU availability. CPU execution is supported but will take much more time.

---

## Repository Structure

```
.
├── 4.1/                  # Linear Probe Transfer
│   ├── resnet.py
│   ├── dense.py
│   └── efficientnet.py
├── 4.2/                  # Fine-Tuning Strategies
│   ├── resnet.py
│   ├── dense.py
│   └── efficientnet.py
├── 4.3/                  # Few-Shot Learning Analysis
│   ├── resnet.py
│   ├── dense.py
│   └── efficientnet.py
├── 4.4/                  # Corruption Robustness Evaluation
│   └── main.py
|   └── models
|   └── utils
|   └── config.py
├── 4.5/                  # Layer-Wise Feature Probing
│   └── main.py
|   └── models
|   └── utils
|   └── config.py
└── datasets/
    │ ├── class_1/
    |     └── images
    │ └── class_2/
    |     └── images
    └...
```

---

## Dataset

**Aerial Images Dataset (AID)** — 30-class aerial scene classification.

Download from the course-provided link and place it inside the `datasets/` folder in image-folder format (each subdirectory = one class, containing `.jpg` images).

---

## Requirements

- Python 3.12
- CUDA-compatible GPU (required)
- PyTorch with CUDA support
- torchvision
- timm (HuggingFace)
- numpy
- matplotlib
- scikit-learn
- torchinfo (for MACs/FLOPs)

Install dependencies:

```bash
pip install -r requirements.txt
```

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install timm torchinfo numpy matplotlib scikit-learn
```

> Update the `cu118` suffix to match your CUDA version (e.g. we used `cu130` for CUDA 13.0). Check compatibility at [pytorch.org](https://pytorch.org/get-started/locally/).

All models are loaded via the `timm` library with ImageNet pretrained weights.

---

## Experiments

### 4.1 — Linear Probe Transfer

Backbone is fully frozen. Only a linear classifier on top is trained.

**Reports:** training/validation accuracy curves, confusion matrix, PCA/t-SNE/UMAP feature embeddings.

```bash
cd 4.1
python resnet.py
python dense.py
python efficientnet.py
```

---

### 4.2 — Fine-Tuning Strategies

Four strategies compared under fixed hyperparameters:
- Linear probe (frozen backbone)
- Last block fine-tuning
- Full fine-tuning
- Selective unfreezing (≤20% of backbone parameters)

**Reports:** accuracy vs % unfrozen parameters, gradient norm statistics, convergence curves.

```bash
cd 4.2
python resnet.py
python dense.py
python efficientnet.py
```

---

### 4.3 — Few-Shot Learning Analysis

Models trained on 100%, 20%, and 5% of the training data (subsets generated with a fixed random seed).

**Reports:** validation accuracy per data regime, relative performance drop (Δ = (Acc₁₀₀% − Acc₅%) / Acc₁₀₀%), training–validation gap.

```bash
cd 4.3
python resnet.py
python dense.py
python efficientnet.py
```

---

### 4.4 — Corruption Robustness Evaluation

Corruptions applied **only at evaluation time**:
- Gaussian noise (σ = 0.05, 0.1, 0.2)
- Motion blur
- Brightness shift

**Reports:** accuracy under each corruption, Corruption Error (= 1 − Acc_corrupted), Relative Robustness (= Acc_corrupted / Acc_clean).

```bash
cd 4.4
python main.py
```

---

### 4.5 — Layer-Wise Feature Probing

Intermediate representations extracted from early, middle, and final layers. Separate linear classifiers trained per layer.

**Reports:** validation accuracy vs depth, feature norm statistics, PCA 2D plots (fixed subset: 30 classes × 30 samples/class, consistent across all models and layers).

```bash
cd 4.5
python main.py
```

---

## Reproducibility

All experiments use a fixed random seed (42) for dataset splits and weight initialisation. Seeds are group-specific as required by the assignment.

---
