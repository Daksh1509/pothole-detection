# download_pothole_model.py
"""
Download a pretrained pothole .pt into ./weights/ if it's missing.
Default MODEL_URL points to a community GitHub raw file (change if desired).
Usage:
    python download_pothole_model.py
Or override:
    MODEL_URL=https://... python download_pothole_model.py
"""

import os
import sys
from pathlib import Path
import requests
from tqdm import tqdm

# DEFAULT: community pretrained model. If you want a different pretrained model,
# replace the URL below with the raw URL of a .pt file (GitHub raw, or direct download).
# Example community model raw (may change over time):
DEFAULT_MODEL_URL = "https://github.com/AagmanBhatia/Pot-hole-detection/raw/main/best.pt"

MODEL_URL = os.getenv("MODEL_URL", DEFAULT_MODEL_URL)
OUT_DIR = Path("weights")
OUT_DIR.mkdir(exist_ok=True)

# Try to infer filename from URL
fname = os.getenv("MODEL_NAME")
if not fname:
    fname = MODEL_URL.split("/")[-1].split("?")[0] or "pothole_model.pt"
out_path = OUT_DIR / fname

if out_path.exists():
    print(f"[OK] Model already exists at {out_path}. Nothing to do.")
    sys.exit(0)

print(f"Downloading model from:\n  {MODEL_URL}\n-> {out_path}")
try:
    resp = requests.get(MODEL_URL, stream=True, timeout=30)
    resp.raise_for_status()
except Exception as e:
    print("Download failed:", str(e))
    print("If this URL is no longer valid, get a direct .pt link (raw GitHub or Roboflow export) and set it via MODEL_URL env var.")
    sys.exit(2)

total = int(resp.headers.get("content-length", 0))
with open(out_path, "wb") as f, tqdm(
    desc=str(out_path.name),
    total=total,
    unit="iB",
    unit_scale=True,
    unit_divisor=1024,
) as bar:
    for chunk in resp.iter_content(chunk_size=1024 * 1024):
        if chunk:
            f.write(chunk)
            bar.update(len(chunk))

print("Download complete.")
print(f"Saved model to: {out_path}")
print("You can now run pothole_infer_live.py (it will use the model in weights/).")
