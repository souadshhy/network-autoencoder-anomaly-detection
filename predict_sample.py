import os
import numpy as np
import torch

from src.preprocess import load_nsl_kdd, add_binary_label, split_features_labels, build_preprocessor
from src.model import Autoencoder


def main():
    train_path = "data/KDDTrain_20Percent.txt"
    test_path = "data/KDDTest.txt"
    model_path = "models/autoencoder.pth"

    if not os.path.exists(model_path):
        print("No trained model found. Run: python train.py")
        return

    train_df = add_binary_label(load_nsl_kdd(train_path))
    test_df = add_binary_label(load_nsl_kdd(test_path))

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

    model = Autoencoder(input_dim=X_normal_processed.shape[1]).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    X_train_tensor = torch.tensor(X_normal_processed, dtype=torch.float32).to(device)
    X_test_tensor = torch.tensor(X_test_processed, dtype=torch.float32).to(device)

    with torch.no_grad():
        train_reconstructed = model(X_train_tensor)
        train_errors = torch.mean((X_train_tensor - train_reconstructed) ** 2, dim=1).cpu().numpy()
        threshold = np.percentile(train_errors, 95)

        sample = X_test_tensor[0].unsqueeze(0)
        reconstructed = model(sample)
        error = torch.mean((sample - reconstructed) ** 2).item()

    prediction = "Anomaly" if error > threshold else "Normal"
    actual = "Anomaly" if y_test.iloc[0] == 1 else "Normal"

    print("Sample Prediction")
    print("-----------------")
    print(f"Reconstruction error: {error:.6f}")
    print(f"Threshold           : {threshold:.6f}")
    print(f"Predicted class     : {prediction}")
    print(f"Actual class        : {actual}")


if __name__ == "__main__":
    main()
