import os
import cv2
import pickle
import argparse
import time
import logging
import numpy as np
from pathlib import Path
from datetime import datetime
from insightface.app import FaceAnalysis

 
DATASET_DIR    = Path("dataset")         
ENCODINGS_FILE = Path("encodings.pkl")   
LOG_DIR        = Path("logs")            
CAPTURES_PER_PERSON = 30                 
CAPTURE_DELAY  = 0.3                     
RECOGNITION_THRESHOLD = 0.50              
FRAME_SCALE    = 0.5                      

 
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "system.log")
    ]
)
log = logging.getLogger(__name__)

 
app = None
def get_face_app():
    global app
    if app is None:
        log.info("Loading InsightFace ONNX Models...")
        app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
        app.prepare(ctx_id=0, det_size=(640, 640))
    return app


 

def ensure_dirs():
    DATASET_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)

def list_registered_people():
    if not DATASET_DIR.exists():
        print("  No dataset found. Run --mode capture first.")
        return
    people = [p.name for p in DATASET_DIR.iterdir() if p.is_dir() and not p.name.startswith('.')]
    if not people:
        print("  Dataset is empty.")
    else:
        print(f"\n  Registered people ({len(people)}):")
        for i, name in enumerate(sorted(people), 1):
            images = list(Path(DATASET_DIR / name).glob("*.jpg"))
            print(f"    {i:>3}. {name:<25} ({len(images)} images)")


 

def capture_faces(name: str, count: int = CAPTURES_PER_PERSON, cam_id: int = 0):
    ensure_dirs()
    save_dir = DATASET_DIR / name
    save_dir.mkdir(parents=True, exist_ok=True)

     
    cap = cv2.VideoCapture(cam_id, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_id)
        if not cap.isOpened():
            log.error("Cannot open camera %d. Ensure terminal has permissions.", cam_id)
            return

    log.info("Starting capture for: %s  (target: %d images)", name, count)
    captured = 0
    last_capture_time = 0
    
    face_app = get_face_app()

    while captured < count:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        
         
        faces = face_app.get(frame)

        for face in faces:
            bbox = face.bbox.astype(int)
            cv2.rectangle(display, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 220, 90), 2)

        now = time.time()
        auto_fire = (now - last_capture_time) >= CAPTURE_DELAY
        key = cv2.waitKey(1) & 0xFF
        manual_fire = key == ord(' ')

        if len(faces) > 0 and (auto_fire or manual_fire):
             
            faces = sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
            bbox = faces[0].bbox.astype(int)
            
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pad_x, pad_y = int(w * 0.2), int(h * 0.2)
            y1 = max(bbox[1] - pad_y, 0)
            x1 = max(bbox[0] - pad_x, 0)
            y2 = min(bbox[3] + pad_y, frame.shape[0])
            x2 = min(bbox[2] + pad_x, frame.shape[1])

            face_crop = frame[y1:y2, x1:x2]
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = save_dir / f"{ts}.jpg"
            cv2.imwrite(str(filename), face_crop)
            
            captured += 1
            last_capture_time = now
            log.info("Saved image %d/%d → %s", captured, count, filename.name)

        
        cv2.putText(display, f"Person : {name}", (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 100), 1)
        cv2.putText(display, f"Captured: {captured}/{count}", (10, 60), cv2.FONT_HERSHEY_DUPLEX, 0.8, (100, 255, 100), 1)
        cv2.putText(display, "SPACE=manual  Q=quit", (10, display.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Face Capture – " + name, display)

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    log.info("Capture complete. Total images saved: %d", captured)


 

def encode_faces():
    ensure_dirs()
    known_embeddings = []
    known_names = []
    skipped = 0
    processed = 0

    person_dirs = sorted([d for d in DATASET_DIR.iterdir() if d.is_dir() and not d.name.startswith('.')])
    if not person_dirs:
        log.warning("No person folders found in dataset/. Run capture first.")
        return

    face_app = get_face_app()

    for person_dir in person_dirs:
        name = person_dir.name
        images = list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.png"))
        log.info("  Processing: %-25s (%d images)", name, len(images))

        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            faces = face_app.get(img)
            if len(faces) > 0:
                 
                faces = sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
                known_embeddings.append(faces[0].normed_embedding)
                known_names.append(name)
                processed += 1
            else:
                log.debug("    No face detected in %s", img_path.name)
                skipped += 1

    data = {"embeddings": known_embeddings, "names": known_names}
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(data, f)

    log.info("Encoding complete.")
    log.info("  Processed : %d", processed)
    log.info("  Skipped   : %d", skipped)
    log.info("  Saved to  : %s", ENCODINGS_FILE)


 

def compute_cosine_distance(emb1, emb2):
    return 1 - np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

def load_encodings() -> dict:
    if not ENCODINGS_FILE.exists():
        log.error("encodings.pkl not found. Run --mode encode first.")
        raise FileNotFoundError(str(ENCODINGS_FILE))
    with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)
    log.info("Loaded %d embeddings for %d unique people.",
             len(data["embeddings"]), len(set(data["names"])))
    return data

def recognize_from_webcam(data: dict, cam_id: int = 0):
    cap = cv2.VideoCapture(cam_id, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_id)
        if not cap.isOpened():
            log.error("Cannot open camera %d", cam_id)
            return

    log.info("Starting real-time recognition. Press Q to quit.")
    attendance_log = {}
    
    face_app = get_face_app()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        small = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
        faces = face_app.get(small)

        for face in faces:
             
            bbox = (face.bbox / FRAME_SCALE).astype(int)
            left, top, right, bottom = bbox[0], bbox[1], bbox[2], bbox[3]

            unknown_emb = face.normed_embedding
            
             
            min_dist = 1.0
            best_match = "Unknown"
            
            for i, known_emb in enumerate(data["embeddings"]):
                dist = compute_cosine_distance(unknown_emb, known_emb)
                if dist < min_dist:
                    min_dist = dist
                    best_match = data["names"][i]
            
            if min_dist <= RECOGNITION_THRESHOLD:
                name = best_match
                conf = max(0, int((1 - min_dist) * 100))
                color = (0, 220, 90)
                label = f"{name} {conf}%"
                
                if name not in attendance_log:
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    attendance_log[name] = ts
                    log.info("RECOGNISED: %s at %s", name, ts)
            else:
                name = "Unknown"
                color = (0, 60, 255)
                label = "Unknown"

            
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 30), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, label, (left + 6, bottom - 8),
                        cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1)
        
        cv2.putText(frame, "Face Recognition | Q=quit", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 50), 1)

        cv2.imshow("Face Recognition System", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if attendance_log:
        log_file = LOG_DIR / f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(log_file, "w") as f:
            f.write("Name,First Seen\n")
            for person, ts in attendance_log.items():
                f.write(f"{person},{ts}\n")
        log.info("Attendance log saved → %s", log_file)


 

def build_argparser():
    p = argparse.ArgumentParser(description="High-End Face Recognition System (InsightFace Version)")
    p.add_argument("--mode", choices=["capture", "encode", "recognize", "list"], required=True)
    p.add_argument("--name", type=str, default="")
    p.add_argument("--count", type=int, default=CAPTURES_PER_PERSON)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=RECOGNITION_THRESHOLD)
    return p

def main():
    args = build_argparser().parse_args()
    global RECOGNITION_THRESHOLD
    RECOGNITION_THRESHOLD = args.threshold
    ensure_dirs()

    if args.mode == "list":
        list_registered_people()
    elif args.mode == "capture":
        if not args.name.strip():
            print("ERROR: --name is required for capture mode.")
            return
        capture_faces(args.name.strip(), args.count, args.camera)
    elif args.mode == "encode":
        encode_faces()
    elif args.mode == "recognize":
        data = load_encodings()
        recognize_from_webcam(data, args.camera)

if __name__ == "__main__":
    main()
