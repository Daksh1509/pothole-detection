import gradio as gr
import cv2
from ultralytics import YOLO
import tempfile
import os

# Load YOLOv8 model
model = YOLO("weights/pothole_best.pt")

def detect_potholes(video_path):
    # Temporary output file
    tmp_output = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = tmp_output.name

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Processing {frame_count} frames...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection
        results = model(frame, verbose=False)
        annotated_frame = results[0].plot()
        out.write(annotated_frame)

    cap.release()
    out.release()

    print(f"✅ Detection completed! Saved to: {out_path}")
    return out_path  # Return video path for Gradio display


# ---------- GRADIO APP ----------
with gr.Blocks() as demo:
    gr.Markdown("## 🕳️ Pothole Detection using YOLOv8")
    gr.Markdown("Upload a road video — the system detects and marks potholes automatically.")

    video_input = gr.Video(label="Upload Road Video")
    video_output = gr.Video(label="Detected Output Video")

    run_btn = gr.Button("Detect Potholes")

    run_btn.click(
        fn=detect_potholes,
        inputs=video_input,
        outputs=video_output
    )

demo.launch()
