# Network Traffic Anomaly Detection using Autoencoder

This project detects anomalous network traffic using an Autoencoder Neural Network.

The autoencoder is trained on normal network traffic. After training, it reconstructs traffic samples. If the reconstruction error is high, the sample is classified as anomalous.

---

## Dataset

This project uses the NSL-KDD dataset.

Default files:

```text
KDDTrain+_20Percent.txt
KDDTest+.txt
```

The 20% training file is used to make training faster on normal laptops.

---

## Project Flow

```text
Dataset
→ Preprocessing
→ Train autoencoder on normal traffic
→ Calculate reconstruction error
→ Set threshold
→ Predict normal/anomaly
→ Generate graphs and metrics
```

---

## Project Structure

```text
network-autoencoder-anomaly-detection/
│
├── data/
├── src/
│   ├── preprocess.py
│   └── model.py
├── results/
├── models/
├── download_dataset.py
├── train.py
├── predict_sample.py
├── requirements.txt
└── README.md
```

---

## Installation

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```bash
venv\Scripts\Activate.ps1
```

If activation is blocked:

```bash
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again:

```bash
venv\Scripts\Activate.ps1
```

Install requirements:

```bash
pip install -r requirements.txt
```

---

## Download Dataset

Run:

```bash
python download_dataset.py
```

---

## Train the Model

Run:

```bash
python train.py
```

---

## Predict One Sample

After training:

```bash
python predict_sample.py
```

---

## Outputs

After training, the project creates:

```text
models/autoencoder.pth
results/training_loss.png
results/reconstruction_error_distribution.png
results/confusion_matrix.png
results/feature_correlation_heatmap.png
results/metrics.csv
results/reconstruction_errors.csv
```

---

## Results to Show

Use these in your report or presentation:

1. Training loss curve
2. Reconstruction error distribution
3. Confusion matrix
4. Feature correlation heatmap
5. Accuracy, precision, recall, and F1-score

---

## Main ML Concepts

### Autoencoder

A neural network that tries to reconstruct its input.

### Reconstruction Error

The difference between the original input and the reconstructed output.

### Threshold

The cutoff used to decide whether a sample is normal or anomalous.

In this project:

```text
threshold = 95th percentile of normal training reconstruction errors
```

### Decision Rule

```text
if reconstruction_error > threshold:
    anomaly
else:
    normal
```

---

## Suggested Explanation

This project trains an autoencoder on normal network traffic only. The model learns the structure of normal behavior. When attack traffic is passed into the model, it usually produces a higher reconstruction error because the pattern is different from what the model learned. A threshold is then used to classify each sample as normal or anomalous.

---

## Future Improvements

- Use the full KDDTrain+ dataset
- Try different thresholds
- Compare with Random Forest or SVM
- Add a Streamlit dashboard
- Add per-feature anomaly contribution
- Use CICIDS2017 for a more modern dataset
