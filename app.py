import gradio as gr
from model import predict

def classify_image(img):
    label, confidence = predict(img)
    return f"{label} ({confidence:.2f})"

interface = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Violence Detection using CLIP",
    description="Upload a surveillance image to detect violence"
)

interface.launch()