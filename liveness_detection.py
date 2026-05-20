import cv2
import pickle
import time
import random
import numpy as np
import math
from pathlib import Path
import face_recognition
import threading
import pyttsx3

 
from insightface.app import FaceAnalysis

 

ENCODINGS_FILE = Path("encodings.pkl")
RECOGNITION_THRESHOLD = 0.50

def compute_cosine_distance(emb1, emb2):
    return 1 - np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

def load_encodings():
    if not ENCODINGS_FILE.exists():
        print("Error: encodings.pkl not found! Run your main face_recognition_system.py in --mode encode first.")
        return None
    with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)
    print(f"Loaded {len(data['embeddings'])} embeddings for {len(set(data['names']))} people.")
    return data

def get_distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def get_mouth_metrics(landmarks):
    top_lip = landmarks['top_lip']
    bottom_lip = landmarks['bottom_lip']
    
    left_corner = top_lip[0]
    right_corner = top_lip[6]
    top_mid = top_lip[3]
    bottom_mid = bottom_lip[3]
    
    mouth_width = get_distance(left_corner, right_corner)
    mouth_height = get_distance(top_mid, bottom_mid)
    
    chin = landmarks['chin']
    face_left = chin[0]
    face_right = chin[16]
    face_width = get_distance(face_left, face_right)
    
    mar = mouth_height / mouth_width if mouth_width > 0 else 0
    smile_ratio = mouth_width / face_width if face_width > 0 else 0
    
    return mar, smile_ratio

def speak(text):
    def run_tts():
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except:
            pass
    threading.Thread(target=run_tts, daemon=True).start()

def main():
    db = load_encodings()
    if not db:
        return

     
    print("Loading InsightFace Models. Please wait...")
    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))

    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    
    challenges = ["open mouth", "say something"]
    current_challenge = random.choice(challenges)
    challenge_start = time.time()
    
    speech_frames = 0
    was_open = False
    verification_success = False
    speech_done = False
    identified_name = "Unknown"
    lock_success_until = 0

    print("Starting System. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret: break
            
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
         
        faces = app.get(frame)
        
        if faces:
             
            faces = sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
            face = faces[0]
            bbox = face.bbox.astype(int)
            
             
            min_dist = 1.0
            best_match = "Unknown"
            unknown_emb = face.normed_embedding
            
            for i, known_emb in enumerate(db["embeddings"]):
                dist = compute_cosine_distance(unknown_emb, known_emb)
                if dist < min_dist:
                    min_dist = dist
                    best_match = db["names"][i]
            
            identified_name = best_match if min_dist <= RECOGNITION_THRESHOLD else "Unknown"

             
            b_left, b_top, b_right, b_bottom = max(0, bbox[0]), max(0, bbox[1]), min(w, bbox[2]), min(h, bbox[3])
            
            if time.time() < lock_success_until:
                 
                pass 
            else:
                if verification_success:
                     
                    verification_success = False
                    speech_done = False
                    current_challenge = random.choice(challenges)
                    speech_frames = 0
                    challenge_start = time.time()
                    
                 
                face_location = [(b_top, b_right, b_bottom, b_left)]
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                landmarks_list = face_recognition.face_landmarks(rgb_frame, face_locations=face_location)

                if landmarks_list:
                    landmarks = landmarks_list[0]
                    mar, smile_ratio = get_mouth_metrics(landmarks)

                    is_open_mouth = mar > 0.35

                    if identified_name != "Unknown":
                        if current_challenge == "open mouth":
                             if is_open_mouth: verification_success = True
                        elif current_challenge == "say something":
                             if is_open_mouth and not was_open: speech_frames += 1
                             was_open = is_open_mouth
                             if speech_frames >= 4: verification_success = True
                    
            
                    for lip_type in ['top_lip', 'bottom_lip']:
                        for pt in landmarks[lip_type]:
                            cv2.circle(frame, pt, 2, (0, 255, 255), -1)
                            
                    cv2.putText(frame, f"MAR: {mar:.2f} | SM: {smile_ratio:.2f}", (b_left, b_bottom + 20), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                
                if time.time() - challenge_start > 15:
                    current_challenge = random.choice(challenges)
                    challenge_start = time.time()
                    speech_frames = 0
                    
                if verification_success and not speech_done:
                    lock_success_until = time.time() + 4.0 
                    speak(f"Hello, {identified_name}! Verification successful.")
                    speech_done = True

            
            if time.time() < lock_success_until:
                
                cv2.rectangle(frame, (b_left, b_top), (b_right, b_bottom), (0, 255, 0), 3)
                cv2.rectangle(frame, (0, 0), (w, h), (0, 255, 0), 10)
                
                
                cv2.rectangle(frame, (0, 0), (w, 150), (0, 0, 0), -1)
                
                greeting = f"Hello, {identified_name.upper()}!"
                cv2.putText(frame, greeting, (30, 60), cv2.FONT_HERSHEY_COMPLEX, 1.5, (0, 255, 0), 3)
                cv2.putText(frame, "Verification Successful!", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                
                cv2.rectangle(frame, (b_left, b_top), (b_right, b_bottom), (0, 165, 255), 2)
                cv2.rectangle(frame, (0, 0), (w, 100), (0, 0, 0), -1)
                
                id_text = f"ID: {identified_name}"
                id_color = (0, 255, 0) if identified_name != "Unknown" else (0, 0, 255)
                
                if identified_name == "Unknown":
                    msg = "UNKNOWN FACE DETECTED"
                    sub_msg = "Please register this face first."
                else:
                    msg = "LIVENESS PENDING..."
                    sub_msg = f"Action Required: PLEASE {current_challenge.upper()}"
                    
                cv2.putText(frame, id_text, (20, 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, id_color, 2)
                cv2.putText(frame, msg, (20, 65), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 165, 255), 1)
                if identified_name != "Unknown":
                    cv2.putText(frame, sub_msg, (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
        else:
            cv2.putText(frame, "NO FACE DETECTED", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)

        cv2.imshow('Liveness & Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
             break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
