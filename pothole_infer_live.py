# pothole_gradio_simple.py
"""
Simple pothole detection using Ultralytics (YOLOv8) + Gradio.
- Put a pretrained pothole model in ./weights/best.pt if you have one.
- Otherwise it will use yolov8n.pt (general-purpose) which Ultralytics auto-downloads.
Run:
    python pothole_gradio_simple.py
Then open the displayed Gradio link (usually http://127.0.0.1:7860).
"""

import os
from pathlib import Path
import numpy as np
from PIL import Image
import gradio as gr

# ultralytics (YOLOv8)
from ultralytics import YOLO

# Paths
WEIGHTS_DIR = Path("weights")
WEIGHTS_DIR.mkdir(exist_ok=True)
LOCAL_BEST = WEIGHTS_DIR / "pothole_best.pt"

# Choose model: prefer local best.pt, else use ultralytics default yolov8n.pt
if LOCAL_BEST.exists():
    MODEL_PATH = str(LOCAL_BEST)
else:
    MODEL_PATH = "yolov8n.pt"  # ultralytics will auto-download if missing

print("Loading model:", MODEL_PATH)
model = YOLO(MODEL_PATH)

# Optional mapping for class names (community pothole models usually have class 0 = pothole)
CLASS_NAMES = {0: "pothole"}

def parse_results(res):
    boxes = []
    if hasattr(res, "boxes") and res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy()
        for box, conf, cid in zip(xyxy, confs, cls_ids):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            boxes.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": float(conf),
                "class_id": int(cid),
                "label": CLASS_NAMES.get(int(cid), str(int(cid)))
            })
    return boxes

def annotate_image(img_rgb, boxes):
    import cv2
    out = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        label = f"{b['label']} {b['confidence']:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0,255,0), 2)
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - 18), (x1 + w, y1), (0,255,0), -1)
        cv2.putText(out, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
    out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    return out_rgb

def detect_potholes(img_pil: Image.Image, conf: float = 0.25, iou: float = 0.45):
    """Gradio callback: returns annotated image, boxes json, and count"""
    if img_pil is None:
        return None, {"error": "no image provided"}, 0

    img_rgb = np.array(img_pil.convert("RGB"))
    results = model.predict(source=img_rgb, conf=conf, iou=iou, verbose=False, max_det=200)
    res = results[0]
    boxes = parse_results(res)
    annotated = annotate_image(img_rgb, boxes)
    return Image.fromarray(annotated), boxes, len(boxes)

# Build Gradio UI
title = "Simple Pothole Detector (YOLO + Gradio)"
desc = "Upload a road image and click Detect. If you have a pothole-trained model, put it in ./weights/best.pt."

with gr.Blocks() as demo:
    gr.Markdown(f"## {title}\n\n{desc}")
    with gr.Row():
        img_in = gr.Image(type="pil", label="Upload road image")
        with gr.Column():
            conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Confidence threshold")
            iou = gr.Slider(0.1, 0.9, value=0.45, step=0.01, label="NMS IOU threshold")
            btn = gr.Button("Detect")
    out_img = gr.Image(type="pil", label="Detections")
    out_json = gr.JSON(label="Boxes")
    out_count = gr.Textbox(label="Pothole count", interactive=False)

    btn.click(fn=detect_potholes, inputs=[img_in, conf, iou], outputs=[out_img, out_json, out_count])

if __name__ == "__main__":
    demo.launch()
