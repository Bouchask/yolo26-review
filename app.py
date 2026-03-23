import subprocess
import sys
from src.yolo import setup_model

def main():
    print("--- Initializing YOLOv26 Industrial System ---")
    
    # Ensure YOLOv26 model is installed in the 'model' folder
    setup_model("yolo26n.pt")
    
    # Launch the Streamlit interface
    print("--- Launching Dashboard ---")
    subprocess.run(["streamlit", "run", "interface/dashboard.py"])

if __name__ == "__main__":
    main()
