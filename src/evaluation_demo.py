"""Evaluation metrics and confusion matrix generation for demo batch predictions."""

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np


def load_demo_data():
    """Load demo batch output and manifest data."""
    batch_output = pd.read_csv("temp_batch/intent_embedding_llm_gpt-4o.csv", sep='\t')
    manifest = pd.read_csv("temp_batch/manifest_demo.csv")
    return batch_output, manifest


def calculate_classification_metrics(y_true, y_pred):
    """Calculate classification metrics and confusion matrix."""
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": cm,
        "unique_labels": sorted(set(y_true) | set(y_pred))
    }


def calculate_binary_metrics(y_true, y_pred, metric_name):
    """Calculate binary classification metrics."""
    y_true_binary = [1 if x == 'yes' else 0 for x in y_true]
    y_pred_binary = [1 if x == 'yes' else 0 for x in y_pred]
    
    accuracy = accuracy_score(y_true_binary, y_pred_binary)
    report = classification_report(y_true_binary, y_pred_binary, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true_binary, y_pred_binary)
    
    return {
        f"{metric_name}_accuracy": accuracy,
        f"{metric_name}_classification_report": report,
        f"{metric_name}_confusion_matrix": cm
    }


def evaluate_demo_predictions():
    """Generate comprehensive evaluation metrics for demo data."""
    batch_output, manifest = load_demo_data()
    
    # Classification evaluation
    classification_metrics = calculate_classification_metrics(
        batch_output['classification'],
        batch_output['predicted_classification_intent_embedding_llm_gpt-4o']
    )
    
    # Vulnerability evaluation
    vulnerability_metrics = calculate_binary_metrics(
        batch_output['is_vulnerable'],
        batch_output['predicted_vulnerable_intent_embedding_llm_gpt-4o'],
        'vulnerability'
    )
    
    # Bereavement evaluation
    bereavement_metrics = calculate_binary_metrics(
        batch_output['is_bereavement'],
        batch_output['predicted_bereavement_intent_embedding_llm_gpt-4o'],
        'bereavement'
    )
    
    # Calculate additional metrics
    total_samples = len(batch_output)
    avg_cost = batch_output['predicted_cost_intent_embedding_llm_gpt-4o'].mean()
    avg_latency = batch_output['predicted_latency_intent_embedding_llm_gpt-4o'].mean()
    
    # Print results
    print("=== DEMO EVALUATION RESULTS ===")
    print(f"Total samples: {total_samples}")
    print(f"Average cost: ${avg_cost:.6f}")
    print(f"Average latency: {avg_latency:.0f}ms")
    
    print("\n=== CLASSIFICATION METRICS ===")
    print(f"Accuracy: {classification_metrics['accuracy']:.4f}")
    print(f"Unique classes: {len(classification_metrics['unique_labels'])}")
    
    print("\n=== VULNERABILITY METRICS ===")
    print(f"Accuracy: {vulnerability_metrics['vulnerability_accuracy']:.4f}")
    
    print("\n=== BEREAVEMENT METRICS ===")
    print(f"Accuracy: {bereavement_metrics['bereavement_accuracy']:.4f}")
    
    # Combine all metrics
    all_metrics = {
        **classification_metrics,
        **vulnerability_metrics,
        **bereavement_metrics,
        'total_samples': total_samples,
        'avg_cost': avg_cost,
        'avg_latency': avg_latency
    }
    
    return all_metrics


if __name__ == "__main__":
    metrics = evaluate_demo_predictions()