# Brain Tumor Segmentation using Deep Learning

This project implements a deep learning pipeline to perform automatic brain tumor segmentation from MRI images. The model is based on the U-Net convolutional neural network architecture, widely used for biomedical image segmentation tasks.

The system processes MRI scans and predicts pixel-wise tumor regions, enabling visualization of tumor boundaries directly on the original medical images.

---

## Project Overview

Brain tumor detection from MRI scans is an important task in medical imaging. Manual annotation of tumors is time-consuming and requires expert radiologists. This project demonstrates how deep learning can assist in identifying tumor regions using semantic segmentation techniques.

The model learns to map MRI images to tumor masks, allowing automated prediction and visualization.

---

## Model Architecture

The segmentation model is based on the U-Net architecture, which consists of:

- Encoder layers for feature extraction
- Decoder layers for spatial reconstruction
- Skip connections to preserve spatial information

This architecture is widely used in medical imaging tasks due to its ability to capture both global context and fine details.

---

## Features

- MRI image preprocessing
- Deep learning model training
- Tumor mask prediction
- Tumor region visualization with overlays
- End-to-end segmentation pipeline

---

## Tech Stack

- Python
- PyTorch
- OpenCV
- NumPy
- Matplotlib

---

## Dataset

LGG MRI Segmentation Dataset (TCGA) from Kaggle.

The dataset contains MRI brain scans along with corresponding tumor masks used for supervised learning.

---

## How to Run

### Train the model
python train.py

### Run prediction
python predict.py

### Example Output

The system outputs three visualizations:
1.Original MRI Scan
2.Predicted Tumor Mask
3.Tumor Overlay on MRI

### Applications

Medical image analysis
Tumor localization
Computer-assisted diagnosis
Biomedical AI research


### Author

Surya Gopireddy