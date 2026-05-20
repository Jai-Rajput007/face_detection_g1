import os
import cv2
import pickle
import argparse
import time
import logging
import numpy as np
import threading
import queue
import pyttsx3
from pathlib import Path
from datetime import datetime
from insightface.app import FaceAnalysis
from realsense import RealSenseCamera


DATASET_DIR    = Path("dataset")         
ENCODINGS_FILE = Path("encodings.pkl")   
LOG_DIR        = Path("logs")            
RECOGNITION_THRESHOLD = 0.50              
FRAME_SCALE    = 0.5                       

 
LOG_DIR.mkdir(exist_ok=True) 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "voice_system.log")
    ]
)
log = logging.getLogger(__name__)


current_frame = None
detected_faces = []
is_running = True
recognition_data = None


speech_queue = queue.Queue()

def tts_worker():
    
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 160)  
        while is_running:
            try:
                text = speech_queue.get(timeout=1)
                engine.say(text)
                engine.runAndWait()
                speech_queue.task_done()
            except queue.Empty:
                continue
    except Exception as e:
        log.error(f"TTS Engine Error: {e}")

def compute_cosine_distance(emb1, emb2):
    return 1 - np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

def detection_worker():
     
    global detected_faces, current_frame, is_running
    
    log.info("Loading InsightFace ONNX Models in background...")
    face_app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    face_app.prepare(ctx_id=0, det_size=(640, 640))
    
    last_greeted = {}
    GREET_COOLDOWN = 60
    
    log.info("Detection Worker Started.")
    
    while is_running:
        if current_frame is None:
            time.sleep(0.01)
            continue
            
       
        frame_to_process = current_frame.copy()
        
        
        small = cv2.resize(frame_to_process, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
        
        
        faces = face_app.get(small)
        
        results = []
        for face in faces:
            
            bbox = (face.bbox / FRAME_SCALE).astype(int)
            unknown_emb = face.normed_embedding
            
            
            min_dist = 1.0
            best_match = "Unknown"
            
            for i, known_emb in enumerate(recognition_data["embeddings"]):
                dist = compute_cosine_distance(unknown_emb, known_emb)
                if dist < min_dist:
                    min_dist = dist
                    best_match = recognition_data["names"][i]
            
            name = "Unknown"
            conf = 0
            if min_dist <= RECOGNITION_THRESHOLD:
                name = best_match
                conf = max(0, int((1 - min_dist) * 100))
                
                
                now = time.time()
                if name not in last_greeted or (now - last_greeted[name]) > GREET_COOLDOWN:
                    speech_queue.put(f"Hello, {name}!")
                    last_greeted[name] = now
                    log.info("RECOGNISED: %s", name)

            results.append({
                "bbox": bbox,
                "name": name,
                "conf": conf,
                "min_dist": min_dist
            })
            
        detected_faces = results
        
        time.sleep(0.01)

def load_encodings() -> dict:
    if not ENCODINGS_FILE.exists():
        log.error("encodings.pkl not found. Please run encode mode first.")
        raise FileNotFoundError(str(ENCODINGS_FILE))
    with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)
    log.info("Loaded %d embeddings for %d unique people.",
             len(data["embeddings"]), len(set(data["names"])))
    return data

def main():
    global recognition_data, current_frame, is_running
    
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["recognize", "list"], default="recognize")
    args = parser.parse_args()

    if args.mode == "list":
        
        if ENCODINGS_FILE.exists():
            data = load_encodings()
            print(f"Registered people: {set(data['names'])}")
        return

    try:
        recognition_data = load_encodings()
    except Exception as e:
        log.error(f"Failed to load encodings: {e}")
        return

    cam = RealSenseCamera()
    
    
    detect_thread = threading.Thread(target=detection_worker, daemon=True)
    detect_thread.start()
    
    tts_thread = threading.Thread(target=tts_worker, daemon=True)
    tts_thread.start()

    log.info("RealSense Voice Recognition System Started. Press 'q' to quit.")

    while True:
        ret, frame, depth_frame = cam.get_frame()
        if not ret:
            continue

        
        current_frame = frame

        
        for res in detected_faces:
            bbox = res["bbox"]
            name = res["name"]
            conf = res["conf"]
            
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            label = f"{name} ({conf}%)" if name != "Unknown" else "Unknown"

            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            cv2.putText(frame, label, (bbox[0], bbox[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            
            cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
            if 0 <= cx < depth_frame.shape[1] and 0 <= cy < depth_frame.shape[0]:
                depth_val = depth_frame[cy, cx]
                if depth_val > 0:
                    cv2.putText(frame, f"{depth_val}mm", (bbox[0], bbox[3] + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Voice Recognition System (RealSense)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    is_running = False
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
