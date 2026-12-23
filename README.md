# YOLO26 Review — Industrial Object Tracking

A local computer vision prototype that uses Ultralytics YOLO, OpenCV and Streamlit to demonstrate video object detection, tracking and CSV-based monitoring. The dashboard is oriented around airplane detection.

## How it works

1. `app.py` checks for `model/yolo26n.pt` and attempts to download the weights via Ultralytics if missing.
2. The Streamlit interface lets the user choose a webcam or video, model path and confidence threshold.
3. `src/tracker.py` handles video processing and tracking in a separate OpenCV window.
4. The dashboard displays the generated CSV logs and counts distinct track identifiers.

## Run locally

Use a desktop environment with Python, a camera or local video, and the GUI support required by OpenCV.

```bash
git clone https://github.com/Bouchask/yolo26-review.git
cd yolo26-review
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

If automatic weight retrieval fails, obtain compatible weights from the official Ultralytics distribution and set the model path in the dashboard. Choose a local test video or webcam and click **Run Tracker**. Press `q` in the OpenCV window to stop.

## Project structure

- `app.py` — application launcher
- `interface/dashboard.py` — Streamlit controls and CSV reporting
- `src/yolo.py` — model setup
- `src/tracker.py` — tracking and video processing
- `requirements.txt` — Python dependencies

## Evaluation and limitations

This is a local exploratory review, not a validated industrial monitoring product. No mAP, tracking accuracy or runtime benchmark is claimed. To evaluate it, record the model version, hardware, resolution, detection quality and tracking FPS on a labeled test clip. Use footage you have permission to process and do not commit private videos or logs.
