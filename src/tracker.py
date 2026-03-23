import cv2
import csv
import os
import numpy as np
import pickle
import traceback
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

class IndustrialTracker:
    def __init__(self, model_path='yolo26n.pt', source=0, roi_line=None, log_file='detections.csv', conf_threshold=0.8):
        """
        Ultra-Stable Industrial Tracker with Fail-Safe Vectorization.
        """
        print(f"[*] Initializing Tracker (YOLOv26) | Conf: {conf_threshold}")
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            print(f"[!] Error loading YOLO model: {e}")
            raise

        self.source = source
        self.roi_line = roi_line or ((100, 300), (500, 300))
        self.log_file = Path(log_file)
        self.conf_threshold = conf_threshold
        
        # Vector Database
        self.db_path = Path("model/vector_db.bin")
        self.vector_db = self._load_db()
        self.next_unique_id = len(self.vector_db) + 1
        
        # Caching & Optimization
        self.track_to_vector_cache = {}
        self.session_seen_ids = set()
        self.track_history = {}
        self.total_count = 0
        self.use_deep_embed = True # Will auto-disable if crash detected
        
        self._setup_csv()

    def _load_db(self):
        if self.db_path.exists():
            try:
                with open(self.db_path, "rb") as f:
                    data = pickle.load(f)
                    return data if isinstance(data, list) else []
            except Exception:
                return []
        return []

    def _save_db(self):
        try:
            with open(self.db_path, "wb") as f:
                pickle.dump(self.vector_db, f)
        except Exception as e:
            print(f"[!] DB Save Error: {e}")

    def _get_embedding(self, frame, bbox):
        """Extracts a normalized feature vector from a crop."""
        try:
            x1, y1, x2, y2 = map(int, bbox)
            h_f, w_f = frame.shape[:2]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w_f, x2), min(h_f, y2)
            
            crop = frame[y1:y2, x1:x2]
            if crop.size < 100: return None
            
            # Ensure fixed size for vector stability
            crop_resized = cv2.resize(crop, (64, 64))

            if self.use_deep_embed:
                try:
                    # Attempt YOLOv26 embedding
                    res = self.model.embed(crop_resized, verbose=False)
                    if res is not None and len(res) > 0:
                        return res[0].cpu().numpy().flatten()
                except Exception:
                    print("[!] YOLO .embed() not supported/stable. Falling back to Visual Vectorization.")
                    self.use_deep_embed = False # Fallback for session
            
            # Fallback: Color-Spatial Vector (Fast & Robust)
            # Flattened resized image normalized to unit length
            vec = crop_resized.flatten().astype(np.float32)
            return vec / (np.linalg.norm(vec) + 1e-6)
            
        except Exception as e:
            print(f"[!] Critical Error in Embedding: {e}")
            return None

    def _find_match(self, new_vector):
        if not self.vector_db or new_vector is None:
            return None, 0
        
        try:
            db_vectors = np.array([entry['vector'] for entry in self.vector_db])
            if len(db_vectors.shape) == 1: # Handle single entry case
                db_vectors = db_vectors.reshape(1, -1)
                
            # Ensure dimensions match
            if db_vectors.shape[1] != new_vector.shape[0]:
                print("[!] DB/Vector dimension mismatch. Clearing cache for safety.")
                return None, 0

            norm_new = np.linalg.norm(new_vector)
            norm_db = np.linalg.norm(db_vectors, axis=1)
            
            similarities = np.dot(db_vectors, new_vector) / (norm_db * norm_new + 1e-6)
            idx = np.argmax(similarities)
            
            return self.vector_db[idx]['id'], similarities[idx]
        except Exception as e:
            print(f"[!] Matcher Error: {e}")
            return None, 0

    def _setup_csv(self):
        if not self.log_file.exists():
            with open(self.log_file, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Timestamp', 'Vector_ID', 'Similarity', 'Status'])

    def log_detection(self, v_id, sim):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_file, mode='a', newline='') as f:
            csv.writer(f).writerow([ts, v_id, f"{sim:.2f}", 'Logged'])

    def run(self):
        window_name = "Industrial Monitor (Press Q to Exit)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

        try:
            # Use lower stream=True for generator
            results = self.model.track(source=self.source, stream=True, persist=True, conf=self.conf_threshold, classes=[4])

            for result in results:
                frame = result.orig_img
                boxes = result.boxes
                
                # Visuals
                cv2.line(frame, self.roi_line[0], self.roi_line[1], (0, 255, 255), 2)

                if boxes.id is not None:
                    track_ids = boxes.id.int().cpu().tolist()
                    bboxes = boxes.xyxy.cpu().numpy()

                    for t_id, bbox in zip(track_ids, bboxes):
                        # 1. Check Cache
                        if t_id not in self.track_to_vector_cache:
                            vec = self._get_embedding(frame, bbox)
                            m_id, sim = self._find_match(vec)
                            
                            if m_id is not None and sim >= 0.80:
                                self.track_to_vector_cache[t_id] = {'id': m_id, 'sim': sim, 'new': False}
                            elif vec is not None:
                                # New airplane
                                new_id = self.next_unique_id
                                self.vector_db.append({'vector': vec, 'id': new_id})
                                self.next_unique_id += 1
                                self._save_db()
                                self.track_to_vector_cache[t_id] = {'id': new_id, 'sim': 1.0, 'new': True}
                            else:
                                continue

                        data = self.track_to_vector_cache[t_id]
                        v_id, sim, is_new = data['id'], data['sim'], data['new']

                        # 2. Logic & Visualization
                        x1, y1, x2, y2 = map(int, bbox)
                        center = (int((x1+x2)/2), int((y1+y2)/2))
                        
                        if t_id in self.track_history:
                            prev_c = self.track_history[t_id]
                            # Line Crossing check
                            if v_id not in self.session_seen_ids:
                                line_y = self.roi_line[0][1]
                                if (prev_c[1] <= line_y < center[1]) or (center[1] <= line_y < prev_c[1]):
                                    self.session_seen_ids.add(v_id)
                                    self.total_count += 1
                                    self.log_detection(v_id, sim)
                        
                        self.track_history[t_id] = center
                        
                        color = (0, 0, 255) if is_new else (0, 255, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"ID:{v_id} ({sim:.0%})", (x1, y1-10), 0, 0.6, color, 2)

                cv2.putText(frame, f"Count: {self.total_count}", (30, 60), 0, 1.2, (255, 255, 255), 3)
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord('q'): break

        except Exception as e:
            print(f"[CRITICAL ERROR]: {e}")
            traceback.print_exc()
        finally:
            cv2.destroyAllWindows()
            print("[*] Tracker Session Closed Safely.")

if __name__ == "__main__":
    IndustrialTracker().run()
