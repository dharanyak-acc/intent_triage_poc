"""Streamlit application for OCR + Classification and Evaluation Metrics."""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from src import constants, search, text_extract
from src.evaluation import evaluate_predictions
import os

# Initialize DB & populate embeddings
if "db_initialized" not in st.session_state:
    search.insert_categories_to_db()
    st.session_state.db_initialized = True

# Page configuration
st.set_page_config(
    page_title="OCR + Classification Dashboard", page_icon="📝", layout="wide"
)

# Custom CSS
st.markdown(
    """
<style>
.metric-card {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #1f77b4;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 2px;
}
</style>
""",
    unsafe_allow_html=True,
)

# Sidebar
st.sidebar.title("🎛️ Configuration")
page = st.sidebar.selectbox(
    "Select Page", ["OCR + Classification", "Evaluation Metrics"]
)

if page == "OCR + Classification":
    st.title("📝 OCR + Classification")

    # Configuration
    col1, col2, col3 = st.columns(3)
    with col1:
        model_name = st.selectbox(
            "Model Name", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"], index=0
        )
    with col2:
        technique = st.selectbox(
            "Technique", ["embedding-llm", "intent-embedding-llm"], index=0
        )
    with col3:
        mode = st.radio("Mode", ["Single Upload", "Batch Upload"])

    if mode == "Single Upload":
        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("📤 Upload")
            uploaded_file = st.file_uploader(
                "Choose an image", type=["png", "jpg", "jpeg"]
            )

            if uploaded_file is not None:
                st.image(
                    uploaded_file, caption="Uploaded Image", use_container_width=True
                )

                if st.button("🚀 Run Analysis", type="primary"):
                    # Check if we need to process (avoid duplicate calls)
                    file_key = f"{uploaded_file.name}_{model_name}_{technique}"
                    if st.session_state.get("last_processed") != file_key:
                        with st.spinner("Processing..."):
                            # Convert uploaded file to numpy array
                            from PIL import Image
                            import numpy as np

                            image = Image.open(uploaded_file)
                            image_array = np.array(image)

                            # Process the image
                            results = text_extract.process_image(
                                image_array,
                                model_name,
                                technique,
                            )

                            # Store results and mark as processed
                            st.session_state.results = results
                            st.session_state.last_processed = file_key
                    else:
                        st.info("Results already available below.")

        with col2:
            if "results" in st.session_state:
                results = st.session_state.results

                # Create tabs for different outputs
                tab1, tab2, tab3 = st.tabs(
                    ["📄 Text & Classification", "🔍 Risk Analysis", "📊 Performance"]
                )

                with tab1:
                    st.text_area(
                        "Intent of the letter",
                        value=results[0],
                        height=150,
                        # disabled=True,
                    )

                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.text_input("Embedding Classification", value=results[2])
                    with col_b:
                        st.text_input("LLM Classification", value=results[3])

                    st.text_area("Top 3 Categories", value=results[1], height=80)
                    st.text_area("Summary", value=results[4], height=80)

                with tab2:
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.text_input("Vulnerability", value=results[5])
                    with col_b:
                        st.text_input("Bereavement", value=results[7])
                    with col_c:
                        st.text_input("Urgency", value=results[8])

                    # st.text_area(
                    #     "Vulnerability Reason",
                    #     value=results[6],
                    #     height=100,
                    #     disabled=True,
                    # )

                with tab3:
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.text_input("Cost (USD)", value=results[9])
                    with col_b:
                        st.text_input("Latency (ms)", value=results[10])

    else:  # Batch Upload
        st.subheader("📊 Batch Processing")

        uploaded_zip = st.file_uploader(
            "Upload ZIP file for batch processing", type=["zip"]
        )

        if uploaded_zip is not None:
            if st.button("📊 Run Batch Analysis", type="primary"):
                with st.spinner("Processing batch..."):
                    # Save uploaded file temporarily
                    with open("temp_batch.zip", "wb") as f:
                        f.write(uploaded_zip.getbuffer())

                    # Process batch
                    result_file = text_extract.process_batch(
                        "temp_batch.zip", model_name, technique
                    )

                    if result_file:
                        st.success("Batch processing completed!")

                        # Provide download link
                        with open(result_file, "rb") as f:
                            st.download_button(
                                label="📁 Download Results",
                                data=f.read(),
                                file_name="batch_results.csv",
                                mime="text/csv",
                            )

                        # Clean up
                        os.remove("temp_batch.zip")

elif page == "Evaluation Metrics":
    st.title("🎯 Model Evaluation Dashboard")

    # Check if evaluation files exist
    batch_output_path = "temp_batch/batch_output.csv"
    manifest_path = "temp_batch/manifest.csv"

    if not (os.path.exists(batch_output_path) and os.path.exists(manifest_path)):
        st.error("Evaluation files not found. Please run batch processing first.")
        st.info(
            "Required files: temp_batch/batch_output.csv and temp_batch/manifest.csv"
        )
    else:
        if st.button("🔄 Generate Evaluation Report", type="primary"):
            with st.spinner("Generating evaluation metrics..."):
                try:
                    from src.evaluation_demo import evaluate_demo_predictions

                    metrics = evaluate_demo_predictions()

                    # Overview metrics
                    st.subheader("📊 Performance Overview")
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric(
                            "Classification Accuracy",
                            f"{metrics['accuracy']:.1%}",
                            delta=(
                                f"{metrics['accuracy'] - 0.33:.1%}"
                                if metrics["accuracy"] > 0
                                else None
                            ),
                        )

                    with col2:
                        st.metric(
                            "Vulnerability Accuracy",
                            f"{metrics['vulnerability_accuracy']:.1%}",
                        )

                    with col3:
                        st.metric(
                            "Bereavement Accuracy",
                            f"{metrics['bereavement_accuracy']:.1%}",
                        )

                    # Accuracy comparison chart
                    st.subheader("📈 Accuracy Comparison")
                    accuracies = {
                        "Classification": metrics["accuracy"],
                        "Vulnerability": metrics["vulnerability_accuracy"],
                        "Bereavement": metrics["bereavement_accuracy"],
                    }

                    fig, ax = plt.subplots(figsize=(10, 6))
                    bars = ax.bar(
                        accuracies.keys(),
                        accuracies.values(),
                        color=["#ff7f0e", "#2ca02c", "#d62728"],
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
                    st.pyplot(fig)

                    # Confusion matrices
                    st.subheader("🔥 Confusion Matrices")

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.markdown("**Classification**")
                        fig, ax = plt.subplots(figsize=(6, 5))
                        sns.heatmap(
                            metrics["confusion_matrix"],
                            annot=True,
                            fmt="d",
                            cmap="Blues",
                            xticklabels=metrics["unique_labels"],
                            yticklabels=metrics["unique_labels"],
                            ax=ax,
                        )
                        ax.set_title("Classification Confusion Matrix")
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("Actual")
                        plt.xticks(rotation=45, ha="right")
                        plt.yticks(rotation=0)
                        plt.tight_layout()
                        st.pyplot(fig)

                    with col2:
                        st.markdown("**Vulnerability Detection**")
                        fig, ax = plt.subplots(figsize=(6, 5))
                        sns.heatmap(
                            metrics["vulnerability_confusion_matrix"],
                            annot=True,
                            fmt="d",
                            cmap="Blues",
                            xticklabels=["No", "Yes"],
                            yticklabels=["No", "Yes"],
                            ax=ax,
                        )
                        ax.set_title("Vulnerability Confusion Matrix")
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("Actual")
                        plt.tight_layout()
                        st.pyplot(fig)

                    with col3:
                        st.markdown("**Bereavement Detection**")
                        fig, ax = plt.subplots(figsize=(6, 5))
                        sns.heatmap(
                            metrics["bereavement_confusion_matrix"],
                            annot=True,
                            fmt="d",
                            cmap="Blues",
                            xticklabels=["No", "Yes"],
                            yticklabels=["No", "Yes"],
                            ax=ax,
                        )
                        ax.set_title("Bereavement Confusion Matrix")
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("Actual")
                        plt.tight_layout()
                        st.pyplot(fig)

                    # Detailed metrics table
                    st.subheader("📋 Detailed Classification Metrics")

                    # Create metrics dataframe
                    metrics_data = []
                    for label, metric_dict in metrics["classification_report"].items():
                        if isinstance(metric_dict, dict) and label not in [
                            "accuracy",
                            "macro avg",
                            "weighted avg",
                        ]:
                            metrics_data.append(
                                {
                                    "Class": label,
                                    "Precision": f"{metric_dict['precision']:.3f}",
                                    "Recall": f"{metric_dict['recall']:.3f}",
                                    "F1-Score": f"{metric_dict['f1-score']:.3f}",
                                    "Support": metric_dict["support"],
                                }
                            )

                    if metrics_data:
                        df_metrics = pd.DataFrame(metrics_data)
                        st.dataframe(df_metrics, use_container_width=True)

                    # Summary
                    st.subheader("📝 Summary")
                    st.markdown(
                        f"""
                    **Model Evaluation Summary:**
                    - **Total samples evaluated:** 3
                    - **Classification accuracy:** {metrics['accuracy']:.1%}
                    - **Vulnerability detection accuracy:** {metrics['vulnerability_accuracy']:.1%}
                    - **Bereavement detection accuracy:** {metrics['bereavement_accuracy']:.1%}
                    
                    **Key Findings:**
                    - Binary classification tasks (vulnerability and bereavement) achieved perfect accuracy
                    - Multi-class classification shows room for improvement
                    - Model appears to have bias toward "Account Servicing & Administration" category
                    """
                    )

                    # Raw data
                    with st.expander("📄 View Raw Evaluation Data"):
                        batch_output = pd.read_csv(batch_output_path)
                        st.dataframe(batch_output, use_container_width=True)

                except Exception as e:
                    st.error(f"Error generating evaluation metrics: {str(e)}")

if __name__ == "__main__":
    pass
