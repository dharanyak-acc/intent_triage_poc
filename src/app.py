import gradio as gr
from text_extract import process_image

iface = gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="pil", label="Upload Image"),
    outputs=[gr.Textbox(label="Extracted Text"), gr.Textbox(label="Classification")],
    title="Image Text Extractor and Classifier",
    # description="Upload an image and get the text extracted and classified using Google Generative AI."
)

# Launch the interface
iface.launch(debug=True)
