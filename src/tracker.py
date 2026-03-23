import cv2
import csv
import time
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

class IndustrialTracker:
    def __init__(self, model_path='yolo26n.pt', source=0, roi_line=None, log_file='detections.csv'):
        """
        Initialize the Industrial Tracking System.
        
        Args:
            model_path (str): Path to YOLOv26 model weights.
            source (str/int): Video source (file path or camera index).
            roi_line (tuple): Line coordinates ((x1, y1), (x2, y2)) for the counting ROI.
            log_file (str): Path to output CSV log.
        """
        # Load YOLOv26 model
        self.model = YOLO(model_path)
        self.source = source
        self.roi_line = roi_line or ((100, 300), (500, 300))  # Default horizontal line
        self.log_file = Path(log_file)
        
        # State Management
        self.seen_ids = set()
        self.track_history = {}  # Store previous centers to detect crossing
        self.total_count = 0
        
        # Initialize CSV
        self._setup_csv()

    def _setup_csv(self):
        """Creates the CSV file with headers if it doesn't exist."""
        if not self.log_file.exists():
            with open(self.log_file, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Timestamp', 'Track_ID', 'Class', 'Status'])

    def log_detection(self, track_id, cls_name):
        """Logs a unique detection to the CSV file."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, track_id, cls_name, 'New Detection'])
        print(f"[*] Logged New Object: {cls_name} (ID: {track_id}) at {timestamp}")

    def is_crossing_line(self, prev_pos, curr_pos):
        """
        Checks if the movement from prev_pos to curr_pos crosses the ROI line.
        Uses a simple vertical crossing check for this implementation.
        """
        line_y = self.roi_line[0][1]
        # Check if the object moved across the line_y threshold
        if (prev_pos[1] <= line_y < curr_pos[1]) or (curr_pos[1] <= line_y < prev_pos[1]):
            # Check if it's within the horizontal bounds of the line
            x_min = min(self.roi_line[0][0], self.roi_line[1][0])
            x_max = max(self.roi_line[0][0], self.roi_line[1][0])
            if x_min <= curr_pos[0] <= x_max:
                return True
        return False

    def run(self):
        """Main loop for real-time detection and tracking."""
        # Run tracking using ByteTrack (default in ultralytics)
        results = self.model.track(
            source=self.source,
            stream=True,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[4] # Assuming 4 is 'airplane' in COCO, adjust if using custom model
        )

        for result in results:
            frame = result.orig_img
            boxes = result.boxes
            
            # Draw ROI Line
            cv2.line(frame, self.roi_line[0], self.roi_line[1], (0, 255, 255), 3)
            cv2.putText(frame, "Counting Line", (self.roi_line[0][0], self.roi_line[0][1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            if boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
                bboxes = boxes.xyxy.cpu().numpy()
                cls_indices = boxes.cls.int().cpu().tolist()

                for track_id, bbox, cls_idx in zip(track_ids, bboxes, cls_indices):
                    x1, y1, x2, y2 = map(int, bbox)
                    center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                    cls_name = self.model.names[cls_idx]

                    # Logic: Check for cross and uniqueness
                    is_logged = track_id in self.seen_ids
                    status_text = "LOGGED" if is_logged else "NEW"
                    color = (0, 255, 0) if is_logged else (0, 0, 255)

                    # Update history and check for crossing
                    if track_id in self.track_history:
                        prev_center = self.track_history[track_id]
                        if not is_logged and self.is_crossing_line(prev_center, center):
                            self.seen_ids.add(track_id)
                            self.total_count += 1
                            self.log_detection(track_id, cls_name)
                    
                    self.track_history[track_id] = center

                    # Visualization
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"ID: {track_id} {cls_name} [{status_text}]"
                    cv2.putText(frame, label, (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    cv2.circle(frame, center, 4, color, -1)

            # Display Total Count
            cv2.putText(frame, f"Total Unique Airplanes: {self.total_count}", (20, 50),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)

            cv2.imshow("YOLOv26 Industrial Tracking System", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cv2.destroyAllWindows()

if __name__ == "__main__":
    # Note: Ensure yolo26n.pt is available or will be auto-downloaded by ultralytics
    # Source 0 is the webcam. Replace with 'path/to/video.mp4' for files.
    tracker = IndustrialTracker(
        model_path='yolo26n.pt', 
        source=0, 
        roi_line=((50, 400), (600, 400))
    )
    tracker.run()
