import os
import shutil
from ultralytics import YOLO

def setup_model(model_name="yolo26n.pt", model_dir="model"):
    """
    Checks if the YOLOv26 model exists in the target directory.
    If not, downloads it and moves it to the 'model' folder.
    """
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    target_path = os.path.join(model_dir, model_name)
    
    if not os.path.exists(target_path):
        print(f"[*] YOLOv26: Model '{model_name}' not found in '{model_dir}'.")
        print(f"[*] Downloading...")
        
        # YOLO() will trigger a download to the current working directory if not found
        try:
            model = YOLO(model_name)
            # Move from current directory to the model folder
            if os.path.exists(model_name):
                shutil.move(model_name, target_path)
                print(f"[+] Successfully downloaded and moved to {target_path}")
            else:
                # Some versions might download to a weights/ folder
                alt_path = os.path.join("weights", model_name)
                if os.path.exists(alt_path):
                    shutil.move(alt_path, target_path)
                    print(f"[+] Successfully moved from weights/ to {target_path}")
        except Exception as e:
            print(f"[!] Error downloading model: {e}")
    else:
        print(f"[OK] YOLOv26 model confirmed at: {target_path}")
    
    return target_path
