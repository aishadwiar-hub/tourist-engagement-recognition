import os
import csv
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Konfigurasi Path
METADATA_CSV = "dataset/engagement_seq/metadata_daisee_3class.csv"
OUTPUT_DIR = "dataset/engagement_seq/features_v2"
MODEL_WEIGHTS = "yolov12n.pt"

os.makedirs(OUTPUT_DIR, exist_ok=True)

base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
face_mesh_detector = vision.FaceLandmarker.create_from_options(options)

def compute_distance(p1, p2):
    return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def extract_mediapipe_features(face_lm):
    face_left = face_lm[234]
    face_right = face_lm[454]
    face_width = compute_distance(face_left, face_right) + 1e-6

    l_eye_v = compute_distance(face_lm[159], face_lm[145])
    l_eye_h = compute_distance(face_lm[33], face_lm[133]) + 1e-6
    ear_left = l_eye_v / l_eye_h

    r_eye_v = compute_distance(face_lm[386], face_lm[374])
    r_eye_h = compute_distance(face_lm[362], face_lm[263]) + 1e-6
    ear_right = r_eye_v / r_eye_h
    ear_avg = (ear_left + ear_right) / 2.0

    mouth_v = compute_distance(face_lm[13], face_lm[14])
    mouth_h = compute_distance(face_lm[78], face_lm[308]) + 1e-6
    mar = mouth_v / mouth_h
    
    smile_ratio = mouth_h / face_width
    frown_dist = compute_distance(face_lm[107], face_lm[336])
    frown_ratio = frown_dist / face_width

    nose_tip = face_lm[1]
    eye_center_x = (face_lm[33].x + face_lm[263].x) / 2.0
    eye_center_y = (face_lm[33].y + face_lm[263].y) / 2.0
    
    yaw_approx = (nose_tip.x - eye_center_x) / face_width
    pitch_approx = (nose_tip.y - eye_center_y) / face_width
    
    dist_eyes = compute_distance(face_lm[33], face_lm[263]) + 1e-6
    roll_approx = (face_lm[263].y - face_lm[33].y) / dist_eyes

    return [
        ear_avg, mar, smile_ratio, frown_ratio, 
        yaw_approx, pitch_approx, roll_approx, 
        l_eye_v, r_eye_v, mouth_v
    ]

def compute_yolo_features(box, img_w, img_h, prev_box=None):
    x1, y1, x2, y2 = box[:4]
    conf = box[4]
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2
    cy = y1 + h / 2
    
    cx_norm = cx / img_w
    cy_norm = cy / img_h
    w_norm = w / img_w
    h_norm = h / img_h
    aspect_ratio = w / h if h > 0 else 0
    area_norm = w_norm * h_norm
    
    if prev_box is not None:
        px1, py1, px2, py2 = prev_box[:4]
        pw = px2 - px1
        ph = py2 - py1
        pcx = px1 + pw / 2
        pcy = py1 + ph / 2
        vx = (cx - pcx) / img_w
        vy = (cy - pcy) / img_h
        v_area = area_norm - ((pw / img_w) * (ph / img_h))
    else:
        vx, vy, v_area = 0.0, 0.0, 0.0
        
    return [
        cx_norm, cy_norm, w_norm, h_norm, aspect_ratio, area_norm, 
        vx, vy, v_area, conf
    ]

def main():
    print(f"Loading YOLO model from: {MODEL_WEIGHTS}")
    model = YOLO(MODEL_WEIGHTS)
    
    CLASS_LIMIT = 1500 
    class_counts = {"disengaged": 0, "neutral_engagement": 0, "high_engagement": 0}
    
    videos = []
    with open(METADATA_CSV, 'r') as f:
        reader = csv.DictReader(f)
        all_rows = list(reader)
        import random
        random.seed(42)
        random.shuffle(all_rows)
        
        for row in all_rows:
            label = row['label']
            if label in class_counts and class_counts[label] < CLASS_LIMIT:
                videos.append(row)
                class_counts[label] += 1
                
    print(f"Total video untuk ekstraksi (Max {CLASS_LIMIT}/kelas): {len(videos)}")
    
    import time
    for i, row in enumerate(videos):
        video_path = row['clip_path']
        clip_id = Path(video_path).stem
        out_path = os.path.join(OUTPUT_DIR, f"{clip_id}.npy")
        
        if os.path.exists(out_path):
            continue
            
        if not os.path.exists(video_path):
            continue
            
        if i % 10 == 0:
            print(f"[{i+1}/{len(videos)}] Processing {clip_id}...")
            
        cap = cv2.VideoCapture(video_path)
        seq_features = []
        prev_box = None
        frame_idx = 0
        
        while cap.isOpened() and frame_idx < 100: 
            ret, frame = cap.read()
            if not ret:
                break
                
            img_h, img_w = frame.shape[:2]
            
            results = model.track(frame, persist=True, tracker="botsort.yaml", verbose=False)
            res = results[0]
            boxes = res.boxes.data.cpu().numpy() if res.boxes else []
            
            person_box = None
            if len(boxes) > 0:
                persons = [b for b in boxes if int(b[-1]) == 0]
                if persons:
                    person_box = sorted(persons, key=lambda x: (x[2]-x[0])*(x[3]-x[1]), reverse=True)[0]
            
            if person_box is not None:
                yolo_feats = compute_yolo_features(person_box, img_w, img_h, prev_box)
                prev_box = person_box
            else:
                if prev_box is not None:
                    yolo_feats = compute_yolo_features(prev_box, img_w, img_h, prev_box)
                else:
                    yolo_feats = [0]*10
            
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            mesh_results = face_mesh_detector.detect(mp_image)
            
            mp_feats = [0]*11 
            if mesh_results.face_landmarks:
                face_lm = mesh_results.face_landmarks[0]
                mp_feats = extract_mediapipe_features(face_lm) + [1.0] 
            else:
                mp_feats[-1] = 0.0 
                
            combined_feats = yolo_feats + mp_feats
            seq_features.append(combined_feats)
            frame_idx += 1
            
        cap.release()
        
        if len(seq_features) > 0:
            np.save(out_path, np.array(seq_features, dtype=np.float32))

if __name__ == "__main__":
    main()
