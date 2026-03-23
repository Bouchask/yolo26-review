import streamlit as st
import cv2
import pandas as pd
from PIL import Image
import os
import sys

# Add project root to sys.path to allow importing from 'src'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tracker import IndustrialTracker

def main():
    st.set_page_config(page_title="YOLOv26 Industrial Monitor", layout="wide")
    
    st.title("✈️ YOLOv26 Industrial Tracking Dashboard")
    st.sidebar.header("Configuration")
    
    # Model Selection
    model_path = st.sidebar.text_input("Model Path", "model/yolo26n.pt")
    conf_threshold = st.sidebar.slider("Vectorizer Threshold (%)", 0, 100, 80) / 100.0
    source = st.sidebar.selectbox("Source", ["Webcam", "Video File"])
    video_path = 0 if source == "Webcam" else st.sidebar.file_uploader("Upload Video", type=["mp4", "avi"])
    
    st.sidebar.markdown("---")
    st.sidebar.info("Press 'Run Tracker' to start the analysis. The tracking window will open separately for high-performance processing.")

    if st.sidebar.button("Run Tracker"):
        if source == "Video File" and video_path is not None:
            # Save uploaded file temporarily
            temp_path = "temp_video.mp4"
            with open(temp_path, "wb") as f:
                f.write(video_path.read())
            source_input = temp_path
        else:
            source_input = 0

        st.warning("Tracking is active in the OpenCV window. Close the window or press 'q' to stop.")
        
        tracker = IndustrialTracker(
            model_path=model_path,
            source=source_input,
            log_file="interface/live_logs.csv",
            conf_threshold=conf_threshold
        )
        tracker.run()

    # Log View
    st.subheader("📊 Real-time Detection Logs")
    log_path = "interface/live_logs.csv"
    if os.path.exists(log_path):
        df = pd.read_csv(log_path)
        st.dataframe(df.sort_values(by="Timestamp", ascending=False), use_container_width=True)
        
        # Simple Metrics
        total_unique = len(df['Track_ID'].unique()) if not df.empty else 0
        st.metric("Total Unique Airplanes Detected", total_unique)
    else:
        st.info("No logs found. Start the tracker to begin logging.")

if __name__ == "__main__":
    main()
