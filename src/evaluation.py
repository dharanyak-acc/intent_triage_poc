"""Evaluation metrics and confusion matrix generation for batch predictions."""

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np


def load_data():
    """Load batch output and manifest data."""
    batch_output = pd.read_csv("temp_batch/batch_output.csv")
    manifest = pd.read_csv("temp_batch/manifest.csv")
    return batch_output, manifest


def calculate_classification_metrics(y_true, y_pred):
    """Calculate classification metrics and confusion matrix."""
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": cm,
        "unique_labels": sorted(set(y_true) | set(y_pred)),
    }


def calculate_binary_metrics(y_true, y_pred, metric_name):
    """Calculate binary classification metrics."""
    y_true_binary = [1 if x == "yes" else 0 for x in y_true]
    y_pred_binary = [1 if x == "yes" else 0 for x in y_pred]

    accuracy = accuracy_score(y_true_binary, y_pred_binary)
    report = classification_report(y_true_binary, y_pred_binary, output_dict=True)
    cm = confusion_matrix(y_true_binary, y_pred_binary)

    return {
        f"{metric_name}_accuracy": accuracy,
        f"{metric_name}_classification_report": report,
        f"{metric_name}_confusion_matrix": cm,
    }


def evaluate_predictions():
    """Generate comprehensive evaluation metrics."""
    batch_output, manifest = load_data()

    # Dynamically find prediction columns
    pred_classification_col = [
        col for col in batch_output.columns if "predicted_classification" in col
    ][0]
    pred_vulnerable_col = [
        col for col in batch_output.columns if "predicted_vulnerable" in col
    ][0]
    pred_bereavement_col = [
        col for col in batch_output.columns if "predicted_bereavement" in col
    ][0]

    # Classification evaluation
    classification_metrics = calculate_classification_metrics(
        batch_output["classification"],
        batch_output[pred_classification_col],
    )

    # Vulnerability evaluation
    vulnerability_metrics = calculate_binary_metrics(
        batch_output["is_vulnerable"],
        batch_output[pred_vulnerable_col],
        "vulnerability",
    )

    # Bereavement evaluation
    bereavement_metrics = calculate_binary_metrics(
        batch_output["is_bereavement"],
        batch_output[pred_bereavement_col],
        "bereavement",
    )

    # Print results
    print("=== CLASSIFICATION METRICS ===")
    print(f"Accuracy: {classification_metrics['accuracy']:.4f}")
    print("\nClassification Report:")
    for label, metrics in classification_metrics["classification_report"].items():
        if isinstance(metrics, dict):
            print(
                f"{label}: precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, f1={metrics['f1-score']:.4f}"
            )

    print("\nConfusion Matrix:")
    print("Labels:", classification_metrics["unique_labels"])
    print(classification_metrics["confusion_matrix"])

    print("\n=== VULNERABILITY METRICS ===")
    print(f"Accuracy: {vulnerability_metrics['vulnerability_accuracy']:.4f}")
    print("Confusion Matrix (0=No, 1=Yes):")
    print(vulnerability_metrics["vulnerability_confusion_matrix"])

    print("\n=== BEREAVEMENT METRICS ===")
    print(f"Accuracy: {bereavement_metrics['bereavement_accuracy']:.4f}")
    print("Confusion Matrix (0=No, 1=Yes):")
    print(bereavement_metrics["bereavement_confusion_matrix"])

    return {**classification_metrics, **vulnerability_metrics, **bereavement_metrics}


if __name__ == "__main__":
    metrics = evaluate_predictions()
