# Melanoma classification project

A comprehensive machine learning project for automated melanoma classification using dermatoscopic images. This project implements various computer vision and machine learning techniques including image segmentation, feature extraction, and classification models. 

The features extracted are not in the repository due to their large size.

## 📋 Table of contents

- [Project overview](#project-overview)
- [Dataset](#dataset)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)

## 🎯 Project overview

This project focuses on the automated classification of skin lesions for melanoma detection using dermatoscopic images. The pipeline includes:

- **Image preprocessing**: Resizing and segmentation of skin lesions.
- **Feature extraction**: Implementation of ABCDE criteria (Asymmetry, Border, Color, Diameter, Evolving) and advanced texture features.
- **Machine Learning**: Multiple classification algorithms including Random Forest, SVM, and KNN.
- **Deep Learning**: U-Net architecture for semantic segmentation.

## 📊 Dataset

The dataset consists of dermatoscopic images with the following structure:

- **Training set**: 19,000 images with metadata
- **Test set**: Images for evaluation
- **Classes**: Multi-class skin lesion classification
- **Metadata**: Patient information including age, sex, and lesion position

### Metadata format
```
ID, CLASS, SEX, AGE, POSITION
```

## 📁 Repository structure

```
kaggle_melanoma_classification/
├── README.md                          # Project documentation
├── IMA205_Report.pdf                  # Detailed project report
├── SampleSubmission.csv               # Kaggle submission format
│
├── 📊 Data Files
├── metadataTrain.csv                  # Training metadata
├── metadataTest.csv                   # Test metadata
├── metadataTrain_features1.csv        # Extracted features (method 1)
├── metadataTest_features1.csv         # Test features (method 1)
├── metadataTrain_features2.csv        # Extracted features (method 2)
├── metadataTest_features2.csv         # Test features (method 2)
│
├──
├── Train/                             # Training images
│   ├── Train/                         # Original training images
│   ├── Train_resize/                  # Resized training images
│   ├── Train_seg/                     # Segmented training images
│   ├── Train_segresize/               # Segmented + resized images
│   ├── Train_wseg/                    # Training images with segmentation
│   └── Segmentation/                  # Manual segmentation masks
│
├── Test/                              # Test images
│   ├── Test/                          # Original test images
│   ├── Test_resize/                   # Resized test images
│   ├── Test_seg/                      # Segmented test images
│   ├── Test_segresize/                # Segmented + resized test images
│   ├── Test_wseg/                     # Test images with segmentation
│   └── Segmentation/                  # Test segmentation masks
│
└──
    └── src/
        ├── __init__.py
        ├──
        ├── eda.ipynb                   # Exploratory Data Analysis
        ├── extract_and_ML.ipynb       # Feature extraction and ML pipeline
        ├── visualisation_trad_seg.ipynb # Traditional segmentation visualization
        │
        └──
        ├── features_extraction.py      # Feature extraction algorithms
        ├── resize.py                   # Image preprocessing utilities
        ├── segmentation_unet.py        # U-Net segmentation model
        └── traditional_segmentation.py # Classical segmentation methods
```
## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (for U-Net training)

### Setup
1. Clone this repository:
```bash
git clone https://github.com/antoineverier/kaggle-melanoma-classification.git
cd kaggle_melanoma_classification
```

2. Install dependencies:
```bash
pip install -r requirements.txt  # Create this file with above dependencies
```

## 🔬 Methodology

### 1. **Data preprocessing**
   - Image resizing to standard dimensions
   - Segmentation mask generation
   - Data quality assessment and cleaning

### 2. **Feature engineering**
   - Implementation of dermatological ABCDE criteria
   - Advanced texture analysis using GLCM
   - Multi-color space feature extraction
   - Statistical moment computation

### 3. **Model development**
   - Traditional ML approaches with engineered features
   - Deep learning segmentation for improved lesion isolation
   - Ensemble methods for robust classification
   - Cross-validation and hyperparameter tuning

### 4. **Evaluation**
   - Balanced accuracy for imbalanced dataset
   - Cross-validation for model robustness
   - Feature importance analysis
   - Segmentation quality assessment