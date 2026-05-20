import cv2
import mediapipe as mp
import math
import time
import random

mp_face_mesh = mp.solutions.face_mesh

def get_distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=False,
                                      min_detection_confidence=0.5, min_tracking_confidence=0.5)

    challenges = ["smile", "open mouth", "say something"]
    current_challenge = random.choice(challenges)
    challenge_start = time.time()
    
    
    speech_frames = 0
    was_open = False
    
    success = False
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
            
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                pts = face_landmarks.landmark
                
            
                lip_top = pts[13]
                lip_bottom = pts[14]
                lip_left = pts[78]
                lip_right = pts[308]
                face_left = pts[234]
                face_right = pts[454]
                
                mouth_height = get_distance(lip_top, lip_bottom)
                mouth_width = get_distance(lip_left, lip_right)
                face_width = get_distance(face_left, face_right)
                
                mar = mouth_height / mouth_width if mouth_width > 0 else 0
                smile_ratio = mouth_width / face_width if face_width > 0 else 0
                
                is_open = mar > 0.15 
                is_smile = smile_ratio > 0.45 
                
                if current_challenge == "open mouth":
                    if is_open:
                        success = True
                elif current_challenge == "smile":
                    if is_smile:
                        success = True
                elif current_challenge == "say something":
                    
                    if is_open and not was_open:
                        speech_frames += 1
                    was_open = is_open
                    if speech_frames > 3:
                        success = True
                        
                cv2.putText(frame, f"Challenge: {current_challenge.upper()}", (20, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(frame, f"MAR: {mar:.2f} | SM: {smile_ratio:.2f}", (20, 80), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
                
                if success:
                    cv2.putText(frame, "LIVENESS VERIFIED!", (20, h - 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                    
        cv2.imshow('Liveness', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    print("Run this file manually")
