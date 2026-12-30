## 1. Project Overview

This project proposes a hybrid deep learning framework for automated skin disease classification using dermoscopic images and patient metadata. The framework integrates image preprocessing, metadata preprocessing, dual-stream feature extraction, attention-based feature fusion, transformer-based classification, and hyperparameter optimization.

## 2. Dataset Used

**Dataset:** Derm7pt

**Dataset Repository:**  
https://github.com/jeremykawahara/derm7pt

The Derm7pt dataset contains dermoscopic images and corresponding clinical metadata for skin lesion analysis. It provides diagnostic information and structured patient and lesion attributes that can support automated skin disease classification.

## 3. Proposed Methodology

The proposed framework consists of the following stages:

1. **Image Preprocessing:** Antistrophic Adaptive Gaussian Filter (AAdGF) is applied to reduce noise and improve image quality.
2. **Metadata Preprocessing:** Data cleaning is performed to handle missing, inconsistent, and irrelevant metadata.
3. **Image Feature Extraction:** Axial Absolute Dual Feed Vision Transformer (AADF-ViT) extracts global contextual features from dermoscopic images.
4. **Metadata Feature Extraction:** Gated Dual Attention Enclosed ResNeXt-based Autoencoder (GDAR-AE) extracts informative metadata representations and reduces feature dimensionality.
5. **Feature Fusion:** Weighted Soft Attention combines image and metadata features.
6. **Classification:** Knowledge Distillation-based Optimized Bidirectional Depthwise Rotary Mask Transformer (KD-OBD-RMT) performs skin disease classification.
7. **Hyperparameter Optimization:** Chaotic Spotted Deer Optimization Algorithm (CSDOA) optimizes the classification model's hyperparameters.

## 4. Proposed Architecture

AAdGF → AADF-ViT → Image Features

Metadata Cleaning → GDAR-AE → Metadata Features

Image Features + Metadata Features → Weighted Soft Attention → KD-OBD-RMT → Skin Disease Classification

CSDOA is employed to optimize the classification model.


## 5. Technologies

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- OpenCV
- Scikit-learn
- Matplotlib

