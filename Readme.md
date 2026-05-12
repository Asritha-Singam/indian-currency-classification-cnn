# Indian Currency Classification using CNNs

A deep learning project focused on classifying Indian currency denominations using Convolutional Neural Networks (CNNs), MobileNet-style depthwise separable convolutions, Grad-CAM interpretability, and augmentation analysis.

---

# Overview

This project explores image classification in real-world noisy conditions using Indian currency note images. The work focuses on:

- CNN architecture design
- Spatial dimension analysis
- Receptive field understanding
- Parameter-efficient deep learning
- Depthwise separable convolutions
- Data augmentation
- Grad-CAM interpretability
- Confusion matrix analysis

The project was implemented using PyTorch and trained on a custom Indian Currency Notes dataset.

---

# Dataset

Dataset Classes:
- INR10
- INR20
- INR50
- INR100
- INR200
- INR500
- INR2000

All images were resized to:

```python
128 × 128
```

Dataset characteristics:
- Real-world lighting variations
- Rotations
- Different backgrounds
- Crumpled notes
- Partial occlusions

---

# Technologies Used

- Python
- PyTorch
- NumPy
- Matplotlib
- Seaborn
- torchvision
- pytorch-grad-cam

---

# Project Structure

```bash
.
├── dataset/
├── models/
├── figures/
├── notebooks/
├── saved_models/
├── README.md
└── requirements.txt
```

---

# Part A — Theoretical Foundations

## 2A.1 Spatial Dimension Calculations

Implemented convolution dimension calculations using:

```python
O = ((I - K + 2P) / S) + 1
```

Studied:
- Output feature map dimensions
- Channel transformations
- Stride and padding effects

---

## 2A.2 Receptive Field Analysis

Analysed:
- Effective receptive fields
- Stacked convolutions
- Comparison between:
  - Two 3×3 convolutions
  - One 5×5 convolution

Key observation:
- Stacked smaller kernels achieve similar receptive fields with fewer parameters.

---

## 2A.3 Parameter Efficiency

Compared:
- Standard Conv2D
- Depthwise Separable Convolution

Calculated:
- Exact parameter counts
- Compression ratios
- Computational savings

Studied why MobileNet-style architectures are efficient for edge devices.

---

## 2A.4 BatchNorm vs LayerNorm

Analysed:
- Batch normalization axes
- Small-batch instability
- Why Transformers use LayerNorm instead of BatchNorm

---

# Part B — Practical Implementation

# 2B.1 Baseline CNN

Implemented a CNN with 4 convolutional blocks:

```python
Conv2D → BatchNorm → ReLU → MaxPool(2)
```

Architecture ends with:
- Global Average Pooling
- Fully connected classification layer

Training:
- 15 epochs
- Cross-entropy loss
- Adam optimizer

Reported:
- Training loss
- Test accuracy

---

# 2B.2 Mobile-Friendly CNN

Implemented a parameter-efficient architecture using:

```python
Depthwise Separable Convolutions
```

in the final convolution blocks.

Compared against baseline CNN:
- Total parameter count
- Accuracy
- Compression ratio

Key goal:
- Maintain comparable accuracy with significantly fewer parameters.

---

# 2B.3 Data Augmentation Study

Applied the following augmentation pipeline:

```python
RandomRotation(±30°)
ColorJitter(brightness=0.3, contrast=0.3)
RandomHorizontalFlip(p=0.5)
RandomAffine(translate=(0.1, 0.1))
```

Studied:
- Generalization improvements
- Robustness to real-world distortions
- Performance changes with augmentation

---

# 2B.4 Grad-CAM Interpretability

Generated Grad-CAM heatmaps for the final convolutional layer.

Analysed model attention across denominations:
- Denomination numerals
- Mahatma Gandhi portrait
- Color patterns
- Reverse-side motifs

Studied whether the model learns semantically meaningful features.

---

# 2B.5 Confusion Matrix Analysis

Computed confusion matrices for the best-performing model.

Analysed:
- Most confused denomination pairs
- Color and texture similarity
- Visual feature overlap

Suggested targeted improvements beyond generic augmentation.

---

# Models Implemented

## Baseline CNN
- Standard convolution layers
- Higher parameter count
- Strong baseline accuracy

## Mobile-Friendly CNN
- Depthwise separable convolutions
- Reduced computation
- Parameter-efficient architecture

---

# Key Features

- Custom CNN architectures
- MobileNet-inspired optimization
- Data augmentation pipeline
- Grad-CAM visual explanations
- Confusion matrix visualization
- Parameter efficiency analysis
- Theoretical CNN calculations

---

# Results

The project evaluates:

- Training loss curves
- Test accuracy
- Parameter counts
- Compression ratios
- Confusion matrices
- Grad-CAM heatmaps

and compares performance between:
- Standard CNNs
- Mobile-friendly CNNs

---

# Installation

Clone the repository:

```bash
git clone https://github.com/your-username/indian-currency-classification-cnn.git
```

Install dependencies:

```bash
pip install torch torchvision numpy matplotlib seaborn grad-cam
```

---

# Running the Project

Run training:

```bash
python train.py
```

Run evaluation:

```bash
python evaluate.py
```

Generate Grad-CAM visualizations:

```bash
python gradcam.py
```

---

# Learning Outcomes

This project strengthened understanding of:

- CNN architecture design
- Spatial dimension calculations
- Receptive fields
- BatchNorm and LayerNorm
- Efficient deep learning architectures
- Image augmentation
- Model interpretability
- Computer vision workflows
- PyTorch training pipelines

---

# Resume Description

Designed and implemented CNN-based Indian currency classification models using PyTorch, including MobileNet-style depthwise separable convolutions for parameter-efficient inference. Performed augmentation studies, Grad-CAM interpretability analysis, and confusion matrix evaluation to study robustness and model decision behavior under real-world image variations.

---

# Future Improvements

- Transfer learning with EfficientNet/ResNet
- Quantization for edge deployment
- Real-time webcam classification
- Currency detection + localization
- Vision Transformers (ViTs)
- Mixed precision training
- ONNX/TensorRT deployment
