import os
import cv2
import pickle
import time
import logging
import numpy as np
import threading
import queue
import json
import asyncio
from pathlib import Path
from datetime import datetime
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from insightface.app import FaceAnalysis
from realsense import RealSenseCamera
import pyttsx3

# Configuration
DATASET_DIR = Path("dataset")
ENCODINGS_FILE = Path("encodings.pkl")
LOG_DIR = Path("logs")
RECOGNITION_THRESHOLD = 0.50
FRAME_SCALE = 0.5

LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "dashboard.log")
    ]
)
log = logging.getLogger(__name__)

app = FastAPI()

# Global state
class GlobalState:
    def __init__(self):
        self.current_frame = None
        self.processed_frame = None
        self.detected_faces = []
        self.is_running = True
        self.recognition_data = None
        self.fps = 0
        self.total_detections = 0
        self.clients = set()
        self.lock = threading.Lock()
        self.log_history = []  # Store recent detections
        self.speech_queue = queue.Queue()

state = GlobalState()

def tts_worker():
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 160)
        while state.is_running:
            try:
                text = state.speech_queue.get(timeout=1)
                engine.say(text)
                engine.runAndWait()
                state.speech_queue.task_done()
            except queue.Empty:
                continue
    except Exception as e:
        log.error(f"TTS Engine Error: {e}")

# Load encodings
def load_encodings():
    if not ENCODINGS_FILE.exists():
        log.error("encodings.pkl not found.")
        return None
    with open(ENCODINGS_FILE, "rb") as f:
        return pickle.load(f)

state.recognition_data = load_encodings()

def compute_cosine_distance(emb1, emb2):
    return 1 - np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

def detection_worker():
    log.info("Loading InsightFace ONNX Models...")
    face_app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    face_app.prepare(ctx_id=0, det_size=(640, 640))
    
    last_greeted = {}
    GREET_COOLDOWN = 60
    
    log.info("Detection Worker Started.")
    
    while state.is_running:
        if state.current_frame is None:
            time.sleep(0.01)
            continue
            
        with state.lock:
            frame_to_process = state.current_frame.copy()
        
        small = cv2.resize(frame_to_process, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
        faces = face_app.get(small)
        
        results = []
        for face in faces:
            bbox = (face.bbox / FRAME_SCALE).astype(int)
            unknown_emb = face.normed_embedding
            
            min_dist = 1.0
            best_match = "Unknown"
            
            if state.recognition_data:
                for i, known_emb in enumerate(state.recognition_data["embeddings"]):
                    dist = compute_cosine_distance(unknown_emb, known_emb)
                    if dist < min_dist:
                        min_dist = dist
                        best_match = state.recognition_data["names"][i]
            
            name = "Unknown"
            conf = 0
            if min_dist <= RECOGNITION_THRESHOLD:
                name = best_match
                conf = max(0, int((1 - min_dist) * 100))
                
                # Greeting and Logging
                now = time.time()
                if name not in last_greeted or (now - last_greeted[name]) > GREET_COOLDOWN:
                    state.speech_queue.put(f"Hello, {name}!")
                    last_greeted[name] = now
                    log_entry = {
                        "name": name,
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "conf": conf,
                        "id": int(time.time() * 1000)
                    }
                    state.log_history.insert(0, log_entry)
                    if len(state.log_history) > 50:
                        state.log_history.pop()
                    log.info("RECOGNISED: %s", name)

            results.append({
                "bbox": bbox.tolist(),
                "name": name,
                "conf": conf,
                "dist": float(min_dist)
            })
            
        state.detected_faces = results
        time.sleep(0.01)

def camera_worker():
    cam = RealSenseCamera()
    prev_time = time.time()
    
    while state.is_running:
        ret, frame, depth_frame = cam.get_frame()
        if not ret:
            continue

        with state.lock:
            state.current_frame = frame.copy()
            
        # Draw on frame for the stream
        display_frame = frame.copy()
        
        for res in state.detected_faces:
            bbox = res["bbox"]
            name = res["name"]
            conf = res["conf"]
            
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(display_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            cv2.putText(display_frame, f"{name} ({conf}%)", (bbox[0], bbox[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Depth info
            cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
            if 0 <= cx < depth_frame.shape[1] and 0 <= cy < depth_frame.shape[0]:
                depth_val = depth_frame[cy, cx]
                if depth_val > 0:
                    res["depth"] = int(depth_val)
                    cv2.putText(display_frame, f"{depth_val}mm", (bbox[0], bbox[3] + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        curr_time = time.time()
        state.fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        with state.lock:
            state.processed_frame = display_frame

    cam.release()

@app.on_event("startup")
async def startup_event():
    threading.Thread(target=detection_worker, daemon=True).start()
    threading.Thread(target=camera_worker, daemon=True).start()
    threading.Thread(target=tts_worker, daemon=True).start()

def gen_frames():
    while state.is_running:
        if state.processed_frame is None:
            time.sleep(0.05)
            continue
            
        ret, buffer = cv2.imencode('.jpg', state.processed_frame)
        if not ret:
            continue
            
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03) # ~30 FPS limit for streaming

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    state.clients.add(websocket)
    
    # Send history on connect
    await websocket.send_json({"type": "history", "data": state.log_history})
    
    try:
        while True:
            # Send telemetry data
            data = {
                "type": "update",
                "fps": round(state.fps, 1),
                "faces": state.detected_faces,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "log_history": state.log_history[:10] # Send recent few for sync
            }
            await websocket.send_json(data)
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        state.clients.remove(websocket)
    except Exception as e:
        log.error(f"WebSocket Error: {e}")
        state.clients.remove(websocket)

# Serve static files
static_path = Path(__file__).parent / "static"
static_path.mkdir(exist_ok=True)
app.mount("/", StaticFiles(directory=str(static_path), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
