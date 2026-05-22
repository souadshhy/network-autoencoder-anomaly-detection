import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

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


st.set_page_config(
    page_title="Network Anomaly Detection",
    layout="wide"
)

st.title("Network Traffic Anomaly Detection using Autoencoder")


TRAIN_PATH = "data/KDDTrain_20Percent.txt"
TEST_PATH = "data/KDDTest.txt"

MODEL_PATH = "models/autoencoder.pth"
PREPROCESSOR_PATH = "models/preprocessor.pkl"
THRESHOLD_PATH = "models/threshold.pkl"

METRICS_PATH = "results/metrics.csv"
RECONSTRUCTION_ERRORS_PATH = "results/reconstruction_errors.csv"


def dataset_exists():
    return os.path.exists(TRAIN_PATH) and os.path.exists(TEST_PATH)


def saved_model_exists():
    return (
        os.path.exists(MODEL_PATH)
        and os.path.exists(PREPROCESSOR_PATH)
        and os.path.exists(THRESHOLD_PATH)
    )


def prepare_matrix(preprocessor, df):
    df = df.copy()

    df = df.drop(
        columns=["label", "difficulty", "binary_label"],
        errors="ignore"
    )

    processed = preprocessor.transform(df)

    if hasattr(processed, "toarray"):
        processed = processed.toarray()

    return processed.astype(np.float32)


def train_model(epochs=30, batch_size=128):
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    train_df = add_binary_label(load_nsl_kdd(TRAIN_PATH))
    test_df = add_binary_label(load_nsl_kdd(TEST_PATH))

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

    X_train_tensor = torch.tensor(
        X_normal_processed,
        dtype=torch.float32
    ).to(device)

    X_test_tensor = torch.tensor(
        X_test_processed,
        dtype=torch.float32
    ).to(device)

    input_dim = X_train_tensor.shape[1]

    model = Autoencoder(input_dim=input_dim).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    losses = []

    progress_bar = st.progress(0)
    log_box = st.empty()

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

        progress_bar.progress((epoch + 1) / epochs)
        log_box.write(
            f"Epoch {epoch + 1}/{epochs} | Loss: {average_loss:.6f}"
        )

    model.eval()

    with torch.no_grad():
        train_reconstructed = model(X_train_tensor)
        train_errors = torch.mean(
            (X_train_tensor - train_reconstructed) ** 2,
            dim=1
        ).cpu().numpy()

        test_reconstructed = model(X_test_tensor)
        test_errors = torch.mean(
            (X_test_tensor - test_reconstructed) ** 2,
            dim=1
        ).cpu().numpy()

    threshold = np.percentile(train_errors, 95)

    y_true = y_test.values
    y_pred = (test_errors > threshold).astype(int)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
        },
        MODEL_PATH
    )

    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(threshold, THRESHOLD_PATH)

    metrics_df = pd.DataFrame([
        {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, zero_division=0),
            "threshold": threshold
        }
    ])

    metrics_df.to_csv(METRICS_PATH, index=False)

    reconstruction_df = pd.DataFrame(
        {
            "true_label": y_true,
            "prediction": y_pred,
            "reconstruction_error": test_errors
        }
    )

    reconstruction_df.to_csv(RECONSTRUCTION_ERRORS_PATH, index=False)

    return (
        model,
        preprocessor,
        threshold,
        losses,
        y_true,
        y_pred,
        test_errors,
        train_df
    )


def load_saved_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    input_dim = checkpoint["input_dim"]

    model = Autoencoder(input_dim=input_dim).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    threshold = joblib.load(THRESHOLD_PATH)

    return model, preprocessor, threshold


def evaluate_test_set(model, preprocessor, threshold):
    test_df = add_binary_label(load_nsl_kdd(TEST_PATH))

    X_test, y_test = split_features_labels(test_df)
    X_test_processed = prepare_matrix(preprocessor, X_test)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_test_tensor = torch.tensor(
        X_test_processed,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        reconstructed = model(X_test_tensor)
        test_errors = torch.mean(
            (X_test_tensor - reconstructed) ** 2,
            dim=1
        ).cpu().numpy()

    y_true = y_test.values
    y_pred = (test_errors > threshold).astype(int)

    return test_df, y_true, y_pred, test_errors


def predict_dataframe_with_feature_errors(
    model,
    preprocessor,
    threshold,
    uploaded_df
):
    processed = prepare_matrix(preprocessor, uploaded_df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_tensor = torch.tensor(
        processed,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        reconstructed = model(input_tensor)

        feature_errors = (
            (input_tensor - reconstructed) ** 2
        ).cpu().numpy()

        total_errors = feature_errors.mean(axis=1)

    predictions = np.where(
        total_errors > threshold,
        "Anomaly",
        "Normal"
    )

    result_df = uploaded_df.copy()
    result_df["reconstruction_error"] = total_errors
    result_df["prediction"] = predictions

    return result_df, feature_errors


def plot_loss(losses):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(losses)
    ax.set_title("Training Loss per Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.grid(True)
    return fig


def plot_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["Normal", "Anomaly"],
        yticklabels=["Normal", "Anomaly"],
        ax=ax
    )

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    return fig


def plot_error_distribution(errors, threshold):
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.hist(errors, bins=60)
    ax.axvline(
        threshold,
        linestyle="--",
        label=f"Threshold = {threshold:.4f}"
    )

    ax.set_title("Reconstruction Error Distribution")
    ax.set_xlabel("Reconstruction Error")
    ax.set_ylabel("Number of Samples")
    ax.legend()

    return fig


def plot_heatmap(df):
    numeric_df = df.select_dtypes(exclude=["object"]).drop(
        columns=["difficulty"],
        errors="ignore"
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        center=0,
        ax=ax
    )

    ax.set_title("Feature Correlation Heatmap")

    return fig


def save_result_graphs(losses, y_true, y_pred, test_errors, threshold, train_df):
    os.makedirs("results", exist_ok=True)

    loss_fig = plot_loss(losses)
    loss_fig.savefig("results/training_loss.png", bbox_inches="tight")

    confusion_fig = plot_confusion(y_true, y_pred)
    confusion_fig.savefig("results/confusion_matrix.png", bbox_inches="tight")

    error_fig = plot_error_distribution(test_errors, threshold)
    error_fig.savefig(
        "results/reconstruction_error_distribution.png",
        bbox_inches="tight"
    )

    heatmap_fig = plot_heatmap(train_df)
    heatmap_fig.savefig(
        "results/feature_correlation_heatmap.png",
        bbox_inches="tight"
    )


def delete_saved_files():
    files_to_delete = [
        MODEL_PATH,
        PREPROCESSOR_PATH,
        THRESHOLD_PATH,
        METRICS_PATH,
        RECONSTRUCTION_ERRORS_PATH,
        "results/training_loss.png",
        "results/confusion_matrix.png",
        "results/reconstruction_error_distribution.png",
        "results/feature_correlation_heatmap.png",
    ]

    for file_path in files_to_delete:
        if os.path.exists(file_path):
            os.remove(file_path)

    for key in list(st.session_state.keys()):
        del st.session_state[key]


st.sidebar.header("Controls")

epochs = st.sidebar.slider("Epochs", 5, 50, 30)

batch_size = st.sidebar.selectbox(
    "Batch Size",
    [32, 64, 128, 256],
    index=2
)

if not dataset_exists():
    st.error("Dataset files are missing. Run `python download_dataset.py` first.")
    st.stop()

st.success("Dataset found.")

if saved_model_exists():
    st.info("Saved trained model found. You can load it without retraining.")
else:
    st.warning("No saved model found. Train once first.")


if st.sidebar.button("Train / Retrain Autoencoder"):
    with st.spinner("Training model..."):
        (
            model,
            preprocessor,
            threshold,
            losses,
            y_true,
            y_pred,
            test_errors,
            train_df
        ) = train_model(
            epochs=epochs,
            batch_size=batch_size
        )

    save_result_graphs(
        losses,
        y_true,
        y_pred,
        test_errors,
        threshold,
        train_df
    )

    test_df = add_binary_label(load_nsl_kdd(TEST_PATH))

    st.session_state["model"] = model
    st.session_state["preprocessor"] = preprocessor
    st.session_state["threshold"] = threshold
    st.session_state["losses"] = losses
    st.session_state["y_true"] = y_true
    st.session_state["y_pred"] = y_pred
    st.session_state["test_errors"] = test_errors
    st.session_state["train_df"] = train_df
    st.session_state["test_df"] = test_df

    st.success("Training completed. Model, threshold, preprocessor, and graphs were saved.")

    st.subheader("Training Loss")
    st.pyplot(plot_loss(losses))


if st.sidebar.button("Load Saved Model"):
    if not saved_model_exists():
        st.error("No saved model found. Train the model first.")
    else:
        model, preprocessor, threshold = load_saved_model()

        test_df, y_true, y_pred, test_errors = evaluate_test_set(
            model,
            preprocessor,
            threshold
        )

        train_df = add_binary_label(load_nsl_kdd(TRAIN_PATH))

        st.session_state["model"] = model
        st.session_state["preprocessor"] = preprocessor
        st.session_state["threshold"] = threshold
        st.session_state["y_true"] = y_true
        st.session_state["y_pred"] = y_pred
        st.session_state["test_errors"] = test_errors
        st.session_state["test_df"] = test_df
        st.session_state["train_df"] = train_df

        st.success("Saved model loaded successfully.")


if st.sidebar.button("Delete Saved Model and Results"):
    delete_saved_files()
    st.success("Saved model, threshold, preprocessor, and result files were deleted.")


if "model" in st.session_state:
    st.header("Model Evaluation on NSL-KDD Test Set")

    y_true = st.session_state["y_true"]
    y_pred = st.session_state["y_pred"]
    test_errors = st.session_state["test_errors"]
    threshold = st.session_state["threshold"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.4f}")
    col2.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.4f}")
    col3.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.4f}")
    col4.metric("F1-score", f"{f1_score(y_true, y_pred, zero_division=0):.4f}")

    st.subheader("Confusion Matrix")
    st.pyplot(plot_confusion(y_true, y_pred))

    st.subheader("Reconstruction Error Distribution")
    st.pyplot(plot_error_distribution(test_errors, threshold))

    st.subheader("Feature Correlation Heatmap")
    st.pyplot(plot_heatmap(st.session_state["train_df"]))

    st.subheader("Classification Report")

    report = classification_report(
        y_true,
        y_pred,
        target_names=["Normal", "Anomaly"],
        zero_division=0,
        output_dict=True
    )

    st.dataframe(pd.DataFrame(report).transpose())

    st.header("View and Test One Dataset Sample")

    sample_index = st.number_input(
        "Choose test sample index",
        min_value=0,
        max_value=len(test_errors) - 1,
        value=0
    )

    selected_sample = st.session_state["test_df"].iloc[[sample_index]]

    st.subheader("Selected Test Sample")
    st.dataframe(selected_sample)

    if st.button("Evaluate Selected Sample"):
        error = test_errors[sample_index]
        actual = "Anomaly" if y_true[sample_index] == 1 else "Normal"
        prediction = "Anomaly" if error > threshold else "Normal"

        st.write(f"Reconstruction Error: `{error:.6f}`")
        st.write(f"Threshold: `{threshold:.6f}`")

        if prediction == "Anomaly":
            st.error(f"Predicted: {prediction}")
        else:
            st.success(f"Predicted: {prediction}")

        st.info(f"Actual Class: {actual}")

    st.header("Upload Unlabeled Network Traffic CSV")

    st.write(
        "Upload a CSV file with the same network traffic feature columns. "
        "The file should be unlabeled, so the system will only predict Normal or Anomaly."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        uploaded_df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data Preview")
        st.dataframe(uploaded_df.head())

        if st.button("Predict Uploaded CSV"):
            try:
                result_df, feature_errors = predict_dataframe_with_feature_errors(
                    st.session_state["model"],
                    st.session_state["preprocessor"],
                    threshold,
                    uploaded_df
                )

                st.subheader("All Uploaded Traffic Predictions")
                st.dataframe(result_df)

                normal_count = (result_df["prediction"] == "Normal").sum()
                anomaly_count = (result_df["prediction"] == "Anomaly").sum()

                col1, col2 = st.columns(2)
                col1.metric("Normal Records", int(normal_count))
                col2.metric("Anomalous Records", int(anomaly_count))

                st.subheader("Detected Anomalous Records")

                anomalies_df = result_df[
                    result_df["prediction"] == "Anomaly"
                ]

                if len(anomalies_df) > 0:
                    st.dataframe(anomalies_df)

                    anomaly_indices = anomalies_df.index.to_list()
                    anomaly_feature_errors = feature_errors[anomaly_indices]

                    average_feature_errors = anomaly_feature_errors.mean(axis=0)

                    feature_names = (
                        st.session_state["preprocessor"]
                        .get_feature_names_out()
                    )

                    feature_importance_df = pd.DataFrame(
                        {
                            "feature": feature_names,
                            "average_reconstruction_error": average_feature_errors
                        }
                    ).sort_values(
                        by="average_reconstruction_error",
                        ascending=False
                    )

                    st.subheader("Top Features Contributing to Anomalies")
                    st.dataframe(feature_importance_df.head(20))

                    st.subheader("Anomaly Feature Error Heatmap")

                    top_features = feature_importance_df.head(15)["feature"].values

                    top_indices = [
                        list(feature_names).index(feature)
                        for feature in top_features
                    ]

                    heatmap_data = pd.DataFrame(
                        anomaly_feature_errors[:, top_indices],
                        columns=top_features
                    )

                    fig, ax = plt.subplots(figsize=(12, 6))

                    sns.heatmap(
                        heatmap_data,
                        cmap="Reds",
                        ax=ax
                    )

                    ax.set_title(
                        "Feature Reconstruction Errors for Detected Anomalies"
                    )

                    ax.set_xlabel("Features")
                    ax.set_ylabel("Anomalous Record Index")

                    st.pyplot(fig)

                    st.subheader("Uploaded File Reconstruction Error Graph")

                    fig2, ax2 = plt.subplots(figsize=(10, 4))

                    ax2.plot(
                        result_df["reconstruction_error"].values,
                        marker="o"
                    )

                    ax2.axhline(
                        threshold,
                        linestyle="--",
                        label=f"Threshold = {threshold:.4f}"
                    )

                    ax2.set_title(
                        "Reconstruction Error per Uploaded Record"
                    )

                    ax2.set_xlabel("Record Index")
                    ax2.set_ylabel("Reconstruction Error")
                    ax2.legend()
                    ax2.grid(True)

                    st.pyplot(fig2)

                    anomaly_csv = anomalies_df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        label="Download Detected Anomalies",
                        data=anomaly_csv,
                        file_name="detected_anomalies.csv",
                        mime="text/csv"
                    )

                else:
                    st.success("No anomalous records detected.")

                full_csv = result_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download All Prediction Results",
                    data=full_csv,
                    file_name="network_traffic_predictions.csv",
                    mime="text/csv"
                )

            except Exception as error:
                st.error("Prediction failed.")
                st.write(
                    "Make sure the uploaded CSV has the same feature columns as the NSL-KDD dataset."
                )
                st.code(str(error))

else:
    st.info("Train a model or load a saved model from the sidebar.")