# pothole_infer_live.py
"""
Robust pothole detection runner (pretrained YOLO .pt).
Features:
 - Uses local weights in ./weights/ (prefers best.pt)
 - OpenCV webcam live mode (tries multiple backends for Windows)
 - Gradio UI for image upload (no in-browser webcam to avoid version issues)
 - Optional save annotated images to ./outputs/
Usage:
  # Gradio (image upload)
  python pothole_infer_live.py

  # OpenCV webcam (fast, press 'q' to quit)
  python pothole_infer_live.py --webcam --camera-index 0
"""

import os
import argparse
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
import gradio as gr

# Try import ultralytics
try:
    from ultralytics import YOLO
except Exception as e:
    raise ImportError("Install ultralytics: pip install ultralytics") from e

# ---------- Configuration ----------
WEIGHTS_DIR = Path("weights")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# If you want to force a model filename, set MODEL_NAME env var, else it auto-finds *.pt
MODEL_NAME = os.getenv("MODEL_NAME", None)

# ---------- Load model ----------
def find_model_path():
    if MODEL_NAME:
        p = WEIGHTS_DIR / MODEL_NAME
        if not p.exists():
            raise FileNotFoundError(f"MODEL_NAME set but file missing: {p}")
        return p
    pts = list(WEIGHTS_DIR.glob("*.pt"))
    if not pts:
        raise FileNotFoundError("No .pt files found in weights/ — run downloader or place your model there.")
    best = WEIGHTS_DIR / "best.pt"
    return best if best.exists() else pts[0]

MODEL_PATH = find_model_path()
print("Using model:", MODEL_PATH)
model = YOLO(str(MODEL_PATH))  # load local model

# Optional class names mapping (community models often use single class 0 -> pothole)
CLASS_NAMES = {0: "pothole"}

# ---------- Helpers ----------
def parse_results(res):
    """Convert ultralytics Results -> list of dicts"""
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

def draw_boxes_cv2(img_bgr, boxes):
    out = img_bgr.copy()
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        label = f"{b['label']} {b['confidence']:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0,255,0), 2)
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - 18), (x1 + w, y1), (0,255,0), -1)
        cv2.putText(out, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
    return out

# ---------- Camera open utility (tries multiple backends on Windows) ----------
def open_camera_with_backends(index):
    """
    Try several backends to open camera. Returns cv2.VideoCapture or None.
    On Windows, CAP_DSHOW and CAP_MSMF often work; fallback to default.
    """
    # Try with CAP_DSHOW (works often on Windows)
    backends = []
    # Check platform to decide order
    if os.name == "nt":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, -1]
    else:
        backends = [-1]  # default for Linux/Mac

    for b in backends:
        try:
            if b == -1:
                cap = cv2.VideoCapture(index)
            else:
                cap = cv2.VideoCapture(index, b)
            time.sleep(0.1)
            if cap is not None and cap.isOpened():
                # quick read to confirm
                ret, _ = cap.read()
                if ret:
                    return cap
                # if not reading frames, release and continue
                cap.release()
        except Exception:
            try:
                cap.release()
            except Exception:
                pass
            continue
    return None

# ---------- OpenCV webcam live mode ----------
def run_opencv_webcam(conf=0.25, iou=0.45, camera_index=0):
    print(f"Starting OpenCV webcam (index={camera_index}). Press 'q' to quit.")
    cap = open_camera_with_backends(camera_index)
    if cap is None or not cap.isOpened():
        # as a fallback try direct VideoCapture without backend arguments
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {camera_index}. Ensure the camera is connected and not used by another app.")

    fps_count = 0
    t0 = time.time()
    try:
        # Use streaming prediction from ultralytics for memory efficiency
        for res in model.predict(source=int(camera_index), conf=conf, iou=iou, stream=True):
            # Get frame from res.orig_img if provided; otherwise read from cap
            frame = None
            if hasattr(res, "orig_img") and res.orig_img is not None:
                frame = res.orig_img
                # ensure BGR for OpenCV display
                if frame.ndim == 3 and frame.shape[2] == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            if frame is None:
                ret, frame = cap.read()
                if not ret:
                    print("Frame read failed; stopping.")
                    break

            boxes = parse_results(res)
            out = draw_boxes_cv2(frame, boxes)
            # show detection count on top-left
            cv2.putText(out, f"Count: {len(boxes)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.imshow("Pothole Detection (press q to quit)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            fps_count += 1
    finally:
        try:
            cap.release()
        except Exception:
            pass
        cv2.destroyAllWindows()
        elapsed = time.time() - t0
        print(f"Stopped. {fps_count} frames in {elapsed:.2f}s ({(fps_count/elapsed) if elapsed>0 else 0:.2f} FPS)")

# ---------- Gradio UI (image upload only) ----------
def detect_image_pil(img_pil: Image.Image, conf: float=0.25, iou: float=0.45, save: bool=False):
    if img_pil is None:
        return None, {"error": "No image provided"}
    img_rgb = np.array(img_pil.convert("RGB"))
    results = model.predict(source=img_rgb, conf=conf, iou=iou, verbose=False, max_det=200)
    res = results[0]
    boxes = parse_results(res)

    # Prepare annotated image
    out = None
    if hasattr(res, "orig_img") and res.orig_img is not None:
        out = res.orig_img
    else:
        out = img_rgb.copy()
    # convert to BGR for drawing then back
    try:
        out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    except Exception:
        out_bgr = out.copy()
    out_bgr = draw_boxes_cv2(out_bgr, boxes)
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    out_pil = Image.fromarray(out_rgb)

    saved_path = ""
    if save:
        ts = int(time.time())
        saved_path = str(OUT_DIR / f"annotated_{ts}.jpg")
        out_pil.save(saved_path)

    return out_pil, {"boxes": boxes, "count": len(boxes), "saved": saved_path}

def run_gradio(server_name="0.0.0.0", share=False):
    title = "Pretrained Pothole Detector (Image Upload)"
    desc = "Upload a road image and detect potholes. For live camera use the local OpenCV mode (use --webcam)."

    with gr.Blocks() as demo:
        gr.Markdown(f"## {title}\n\n{desc}")
        with gr.Row():
            img_in = gr.Image(type="pil", label="Upload Image")
            with gr.Column():
                conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Confidence")
                iou = gr.Slider(0.1, 0.9, value=0.45, step=0.01, label="NMS IOU")
                save_chk = gr.Checkbox(label="Save annotated image to outputs/", value=False)
                run_btn = gr.Button("Detect")
        out_img = gr.Image(type="pil", label="Detections")
        out_json = gr.JSON(label="Details (boxes, count, saved_path)")

        run_btn.click(fn=detect_image_pil, inputs=[img_in, conf, iou, save_chk], outputs=[out_img, out_json])

    demo.launch(server_name=server_name, share=share)

# ---------- CLI ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--webcam", action="store_true", help="Use local OpenCV webcam window (fast).")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index for local webcam (default 0).")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IOU threshold.")
    parser.add_argument("--share", action="store_true", help="Allow Gradio share link (not recommended).")
    args = parser.parse_args()

    if args.webcam:
        run_opencv_webcam(conf=args.conf, iou=args.iou, camera_index=args.camera_index)
    else:
        run_gradio(share=args.share)
