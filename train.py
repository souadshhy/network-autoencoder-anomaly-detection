import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocess import (
    load_nsl_kdd,
    add_binary_label,
    split_features_labels,
    build_preprocessor
)
from src.model import Autoencoder


def plot_loss(losses):
    plt.figure(figsize=(9, 5))
    plt.plot(losses)
    plt.title("Autoencoder Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/training_loss.png")
    plt.close()


def plot_reconstruction_error(errors, threshold):
    plt.figure(figsize=(9, 5))
    plt.hist(errors, bins=60)
    plt.axvline(threshold, linestyle="--", label=f"Threshold = {threshold:.4f}")
    plt.title("Reconstruction Error Distribution")
    plt.xlabel("Reconstruction Error")
    plt.ylabel("Number of Samples")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/reconstruction_error_distribution.png")
    plt.close()


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["Normal", "Anomaly"],
        yticklabels=["Normal", "Anomaly"]
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png")
    plt.close()


def plot_feature_heatmap(df):
    numeric_df = df.select_dtypes(exclude=["object"]).drop(columns=["difficulty"], errors="ignore")

    plt.figure(figsize=(14, 10))
    corr = numeric_df.corr()
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("results/feature_correlation_heatmap.png")
    plt.close()


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    train_path = "data/KDDTrain_20Percent.txt"
    test_path = "data/KDDTest.txt"

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("Dataset files are missing. Run: python download_dataset.py")

    train_df = add_binary_label(load_nsl_kdd(train_path))
    test_df = add_binary_label(load_nsl_kdd(test_path))

    plot_feature_heatmap(train_df)

    normal_train_df = train_df[train_df["binary_label"] == 0]

    X_normal_train, _ = split_features_labels(normal_train_df)
    X_test, y_test = split_features_labels(test_df)

    preprocessor = build_preprocessor(X_normal_train)

    X_normal_processed = preprocessor.fit_transform(X_normal_train)
    X_test_processed = preprocessor.transform(X_test)

    if hasattr(X_normal_processed, "toarray"):
        X_normal_processed = X_normal_processed.toarray()

    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    X_normal_processed = X_normal_processed.astype(np.float32)
    X_test_processed = X_test_processed.astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_tensor = torch.tensor(X_normal_processed, dtype=torch.float32).to(device)
    X_test_tensor = torch.tensor(X_test_processed, dtype=torch.float32).to(device)

    model = Autoencoder(input_dim=X_train_tensor.shape[1]).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 30
    batch_size = 128
    losses = []

    model.train()

    for epoch in range(epochs):
        permutation = torch.randperm(X_train_tensor.size(0))
        epoch_loss = 0.0
        batch_count = 0

        for i in range(0, X_train_tensor.size(0), batch_size):
            indices = permutation[i:i + batch_size]
            batch = X_train_tensor[indices]

            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batch_count += 1

        average_loss = epoch_loss / batch_count
        losses.append(average_loss)

        print(f"Epoch {epoch + 1}/{epochs} | Loss: {average_loss:.6f}")

    plot_loss(losses)

    model.eval()

    with torch.no_grad():
        train_reconstructed = model(X_train_tensor)
        train_errors = torch.mean((X_train_tensor - train_reconstructed) ** 2, dim=1).cpu().numpy()

        test_reconstructed = model(X_test_tensor)
        test_errors = torch.mean((X_test_tensor - test_reconstructed) ** 2, dim=1).cpu().numpy()

    threshold = np.percentile(train_errors, 95)

    y_pred = (test_errors > threshold).astype(int)
    y_true = y_test.values

    plot_reconstruction_error(test_errors, threshold)
    plot_confusion_matrix(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        target_names=["Normal", "Anomaly"],
        zero_division=0
    )

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print("\\nClassification Report:")
    print(report)

    print("\\nMain Metrics:")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    pd.DataFrame([{
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "threshold": threshold
    }]).to_csv("results/metrics.csv", index=False)

    pd.DataFrame({
        "true_label": y_true,
        "prediction": y_pred,
        "reconstruction_error": test_errors
    }).to_csv("results/reconstruction_errors.csv", index=False)

    torch.save(model.state_dict(), "models/autoencoder.pth")

    print("\\nSaved outputs:")
    print("models/autoencoder.pth")
    print("results/training_loss.png")
    print("results/reconstruction_error_distribution.png")
    print("results/confusion_matrix.png")
    print("results/feature_correlation_heatmap.png")
    print("results/metrics.csv")
    print("results/reconstruction_errors.csv")


if __name__ == "__main__":
    main()
