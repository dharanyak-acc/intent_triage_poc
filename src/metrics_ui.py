"""Gradio UI for displaying evaluation metrics and confusion matrices."""

import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.evaluation import evaluate_predictions


def create_confusion_matrix_plot(cm, labels, title):
    """Create confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    return fig


def create_accuracy_chart(metrics):
    """Create accuracy comparison bar chart."""
    accuracies = {
        "Classification": metrics["accuracy"],
        "Vulnerability": metrics["vulnerability_accuracy"],
        "Bereavement": metrics["bereavement_accuracy"],
    }

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(
        accuracies.keys(), accuracies.values(), color=["#ff7f0e", "#2ca02c", "#d62728"]
    )
    ax.set_title("Model Accuracy Comparison")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)

    # Add value labels on bars
    for bar, acc in zip(bars, accuracies.values()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{acc:.1%}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    return fig


def generate_metrics_report():
    """Generate comprehensive metrics report."""
    # Load data first to get dynamic values
    batch_output = pd.read_csv("temp_batch/batch_output.csv")
    manifest = pd.read_csv("temp_batch/manifest.csv")

    metrics = evaluate_predictions()

    # Dynamic calculations
    total_samples = len(batch_output)
    unique_classes = len(metrics["unique_labels"])

    # Calculate performance insights
    classification_perfect = metrics["accuracy"] == 1.0
    vulnerability_perfect = metrics["vulnerability_accuracy"] == 1.0
    bereavement_perfect = metrics["bereavement_accuracy"] == 1.0

    # Find most predicted class
    pred_col = [
        col for col in batch_output.columns if "predicted_classification" in col
    ][0]
    most_predicted = (
        batch_output[pred_col].mode()[0] if not batch_output[pred_col].empty else "N/A"
    )

    # Calculate average cost and latency
    cost_col = [col for col in batch_output.columns if "predicted_cost" in col][0]
    latency_col = [col for col in batch_output.columns if "predicted_latency" in col][0]
    avg_cost = batch_output[cost_col].mean()
    avg_latency = batch_output[latency_col].mean()

    # Create plots
    accuracy_plot = create_accuracy_chart(metrics)

    classification_cm = create_confusion_matrix_plot(
        metrics["confusion_matrix"],
        metrics["unique_labels"],
        "Classification Confusion Matrix",
    )

    vulnerability_cm = create_confusion_matrix_plot(
        metrics["vulnerability_confusion_matrix"],
        ["No", "Yes"],
        "Vulnerability Detection Confusion Matrix",
    )

    bereavement_cm = create_confusion_matrix_plot(
        metrics["bereavement_confusion_matrix"],
        ["No", "Yes"],
        "Bereavement Detection Confusion Matrix",
    )

    # Create dynamic summary text
    summary = f"""
    ## Model Evaluation Summary
    
    ### Overall Performance:
    - **Classification Accuracy**: {metrics['accuracy']:.1%}
    - **Vulnerability Detection Accuracy**: {metrics['vulnerability_accuracy']:.1%}
    - **Bereavement Detection Accuracy**: {metrics['bereavement_accuracy']:.1%}
    
    ### Dataset Details:
    - **Total samples**: {total_samples}
    - **Unique classes**: {unique_classes}
    - **Most predicted class**: {most_predicted}
    - **Average processing cost**: ${avg_cost:.6f}
    - **Average latency**: {avg_latency:.0f}ms
    
    ### Performance Analysis:
    - **Classification**: {'Perfect accuracy achieved' if classification_perfect else 'Needs improvement'}
    - **Vulnerability Detection**: {'Perfect accuracy achieved' if vulnerability_perfect else 'Needs improvement'}
    - **Bereavement Detection**: {'Perfect accuracy achieved' if bereavement_perfect else 'Needs improvement'}
    """

    return (
        summary,
        accuracy_plot,
        classification_cm,
        vulnerability_cm,
        bereavement_cm,
        batch_output,
    )


def create_interface():
    """Create Gradio interface."""
    with gr.Blocks(title="Model Evaluation Dashboard") as demo:
        gr.Markdown("# 🎯 Model Evaluation Dashboard")

        with gr.Row():
            generate_btn = gr.Button("Generate Metrics Report", variant="primary")

        with gr.Row():
            summary_text = gr.Markdown()

        with gr.Row():
            accuracy_plot = gr.Plot(label="Accuracy Comparison")

        with gr.Row():
            with gr.Column():
                classification_plot = gr.Plot(label="Classification Confusion Matrix")
            with gr.Column():
                vulnerability_plot = gr.Plot(label="Vulnerability Detection")
            with gr.Column():
                bereavement_plot = gr.Plot(label="Bereavement Detection")

        with gr.Row():
            raw_data = gr.Dataframe(label="Raw Batch Output Data")

        generate_btn.click(
            fn=generate_metrics_report,
            outputs=[
                summary_text,
                accuracy_plot,
                classification_plot,
                vulnerability_plot,
                bereavement_plot,
                raw_data,
            ],
        )

    return demo


if __name__ == "__main__":
    demo = create_interface()
    demo.launch()
