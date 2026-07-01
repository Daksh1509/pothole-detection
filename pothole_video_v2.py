import gradio as gr
from ultralytics import YOLO
import cv2
import torch
import tempfile
import os

# Load YOLO model
model = YOLO("pothole_best.pt")

def process_video(video_path):
    try:
        # Create temp output path
        output_path = os.path.join(tempfile.gettempdir(), "pothole_output.mp4")

        # Load video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return "Error: Could not open video."

        # Get video details
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Process frame by frame
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Run YOLO detection with improved confidence and IoU threshold
            results = model.predict(frame, conf=0.25, iou=0.45, verbose=False)
            annotated_frame = results[0].plot()

            out.write(annotated_frame)

        cap.release()
        out.release()

        return output_path

    except Exception as e:
        return f"Error during processing: {str(e)}"

# Define Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("## 🕳️ Pothole Detection System using YOLOv8")
    gr.Markdown("Upload a road video and detect potholes automatically.")

    video_input = gr.Video(label="Upload Input Video")
    video_output = gr.Video(label="Detected Output Video")

    run_btn = gr.Button("🚀 Run Detection")

    def run_detection(video):
        if video is None:
            return None
        output = process_video(video)
        if not os.path.exists(output):
            return None
        return output

    run_btn.click(run_detection, inputs=video_input, outputs=video_output)

# Launch app
demo.launch(share=True)
