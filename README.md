# Network Traffic Anomaly Detection using Autoencoder

An AI-based cybersecurity project that detects anomalous network traffic using an Autoencoder Neural Network built with PyTorch.

The system learns normal network behavior from the NSL-KDD dataset and identifies suspicious traffic using reconstruction error analysis. The project also includes an interactive Streamlit dashboard for training, evaluation, visualization, and real-time CSV traffic analysis.

---

# Project Overview

Traditional cybersecurity systems struggle to detect unknown or evolving attacks using rule-based methods alone. This project applies unsupervised deep learning to anomaly detection by training an autoencoder only on normal traffic.

After training:
- Normal traffic is reconstructed with low error
- Suspicious traffic produces higher reconstruction error
- A threshold is used to classify traffic as Normal or Anomaly

The system also explains anomalous predictions using feature-level reconstruction error heatmaps.

---

# Features

## Autoencoder-Based Anomaly Detection
- PyTorch autoencoder neural network
- Learns normal traffic behavior
- Detects anomalies using reconstruction error

## Data Preprocessing
- One-hot encoding for categorical features
- Standard scaling for numeric features
- Automatic preprocessing pipeline saving/loading

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

## Visualization
- Training loss graph
- Reconstruction error distribution
- Feature correlation heatmap
- Confusion matrix visualization
- Per-feature anomaly heatmaps

## Interactive Streamlit Dashboard
- Train/retrain model
- Load previously trained model
- Evaluate dataset samples
- Upload custom network traffic CSV files
- Detect anomalous records
- Download detected anomalies
- Visual anomaly analysis

---

# Dataset

This project uses the NSL-KDD dataset.

Default dataset files:

```text
KDDTrain+_20Percent.txt
KDDTest+.txt