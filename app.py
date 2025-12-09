import gradio as gr
from ultralytics import YOLO
import torch
from PIL import Image
import numpy as np

model = YOLO('yolov8n.pt')

def detect_objects_from_webcam(image_input):
    if image_input is None:
        return None

    results = model(image_input, conf=0.5)

    processed_image = results[0].plot()

    return processed_image

demo = gr.Interface(
    fn=detect_objects_from_webcam,
    inputs=gr.Image(sources=["webcam"], streaming=True, label="Live Webcam Feed"),
    outputs=gr.Image(label="Object Detection Output"),
    title="Real-time YOLOv8 Object Detection on Gradio Cloud",
    description="Open Your Camera",
    live=True
)

if __name__ == "__main__":
    demo.launch()
