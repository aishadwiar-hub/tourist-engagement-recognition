import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

YOLO_WEIGHTS = "yolov12n.pt"
LSTM_WEIGHTS = "runs/lstm/lstm_best.pth"

INPUT_SIZE = 21 
HIDDEN_SIZE = 64
NUM_LAYERS = 2
NUM_CLASSES = 3
MAX_SEQ_LEN = 30 

ID_TO_LABEL = {0: "Disengaged", 1: "Neutral", 2: "High Engagement"}
COLORS = {0: (0, 0, 255), 1: (0, 255, 255), 2: (0, 255, 0)}

class EngagementLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(EngagementLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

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
    print("[INFO] Memuat model YOLO...")
    model = YOLO(YOLO_WEIGHTS)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"[INFO] Memuat otak LSTM dengan Tensor: {device}...")
    
    lstm_model = EngagementLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_CLASSES)
    lstm_model.load_state_dict(torch.load(LSTM_WEIGHTS, map_location=device, weights_only=True))
    lstm_model.to(device)
    lstm_model.eval() 
    
    base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
    # TWEAK JARAK JAUH: Turunkan detection & tracking confidence agar wajah kecil di kejauhan tetap ditangkap
    options = vision.FaceLandmarkerOptions(
        base_options=base_options, 
        num_faces=10,
        min_face_detection_confidence=0.2, # Super sensitif untuk wajah ngeblur dari jauh (default 0.5)
        min_face_presence_confidence=0.2,  
        min_tracking_confidence=0.2
    )
    face_mesh_detector = vision.FaceLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        print("[MEMO] Minta Izin Kamera...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Kamera tidak terdeteksi. Tutup aplikasi yang menggunakan kamera.")
            return

    cv2.namedWindow('Realtime Engagement', cv2.WINDOW_NORMAL)
    track_history = {} 
    prev_boxes = {}

    while True:
        success, frame = cap.read()
        if not success:
            break
            
        img_h, img_w = frame.shape[:2]
        display_frame = frame.copy()

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        mesh_results = face_mesh_detector.detect(mp_image)
        
        # Simpan semua wajah yang terdeteksi di frame ini
        mp_faces_data = []
        if mesh_results.face_landmarks:
            for face_lm in mesh_results.face_landmarks:
                feats = extract_mediapipe_features(face_lm) + [1.0]
                # Simpan perkiraan letak hidung orang ini (titik tengah muka)
                nx_center = int(face_lm[1].x * img_w)
                ny_center = int(face_lm[1].y * img_h)
                mp_faces_data.append({'cx': nx_center, 'cy': ny_center, 'feats': feats})

                # Gambar titik-titik untuk SEMUA orang
                for tip in [1, 33, 263, 13, 14]: 
                    nx = int(face_lm[tip].x * img_w)
                    ny = int(face_lm[tip].y * img_h)
                    cv2.circle(display_frame, (nx, ny), 3, (255, 255, 0), -1)

        results = model.track(frame, persist=True, tracker="botsort.yaml", verbose=False)
        
        if results[0].boxes and hasattr(results[0].boxes, 'id') and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()
            
            for box, track_id, conf, cls_idx in zip(boxes, track_ids, confs, classes):
                if int(cls_idx) != 0: continue 
                
                box_data = [box[0], box[1], box[2], box[3], conf]
                prev = prev_boxes.get(track_id, None)
                x1, y1, x2, y2 = map(int, box[:4])
                
                # --- MATCHING: Cocokkan Wajah MediaPipe ke dalam Kotak Tubuh YOLO ---
                my_mp_feats = [0.0] * 11 
                best_dist = float('inf')
                
                # Cari wajah yang titik tengahnya ada di dalam bounding box orang ini
                for face_data in mp_faces_data:
                    fcx, fcy = face_data['cx'], face_data['cy']
                    if x1 <= fcx <= x2 and y1 <= fcy <= y2:
                        dist = (fcx - (x1+x2)/2)**2 + (fcy - (y1+y2)/2)**2
                        if dist < best_dist:
                            best_dist = dist
                            my_mp_feats = face_data['feats']
                
                yolo_feats = compute_yolo_features(box_data, img_w, img_h, prev)
                combined_feats = yolo_feats + my_mp_feats

                prev_boxes[track_id] = box_data 
                
                if track_id not in track_history:
                    track_history[track_id] = []
                
                track_history[track_id].append(combined_feats)
                if len(track_history[track_id]) > MAX_SEQ_LEN:
                    track_history[track_id].pop(0)
                    
                seq = np.array(track_history[track_id])
                
                if len(seq) < MAX_SEQ_LEN:
                    pad = np.zeros((MAX_SEQ_LEN - len(seq), INPUT_SIZE), dtype=np.float32)
                    # Rahasia PENTING: Padding 0 harus di DEPAN, agar data frame paling baru berada di AKHIR array.
                    # Karena LSTM kita membaca hasil pada frame index ke-100 (terakhir).
                    seq_padded = np.vstack((pad, seq))
                else:
                    seq_padded = seq
                    
                input_tensor = torch.tensor(seq_padded).float().unsqueeze(0).to(device)

                with torch.no_grad():
                    output = lstm_model(input_tensor)
                    # Ambil probability dari model asli
                    probs = torch.softmax(output, dim=1)[0].cpu().numpy()
                    
                # =========================================================
                # 🚀 HYBRID EXPERT SYSTEM (RULE-BASED POST-PROCESSING) 🚀
                # =========================================================
                yaw = my_mp_feats[4]
                pitch = my_mp_feats[5]
                smile = my_mp_feats[2]
                frown = my_mp_feats[3]
                ear = my_mp_feats[0]   # Eye Aspect Ratio (mata ngantuk)
                mar = my_mp_feats[1]   # Mouth Aspect Ratio (mulut menganga)
                face_detected = my_mp_feats[10]
                
                # 0: Disengaged, 1: Neutral, 2: High Engagement
                
                if face_detected == 0.0:
                    # ALTERNATIF JAUH: Jika muka tidak tedeteksi (MediaPipe copot karena terlalu jauh),
                    # KITA KEMBALIKAN KE MURNI TEBAKAN AI LSTM (Berdasarkan Body/YOLO).
                    # Jadi tidak kita "hukum" jadi Disengaged otomatis. Biarkan AI menebak dari 
                    # bahasa tubuh (YOLO vx, vy, area) murni!
                    pass  # Jangan dimanipulasi, biarkan probabilitas asli apa adanya
                else:
                    # 1. Cek FOKUS: Tolah-toleh jauh ke samping ATAU merem / mata sangat sayu
                    if abs(yaw) > 0.25 or ear < 0.15:
                        probs[0] += 3.0
                        probs[1] *= 0.5
                        probs[2] *= 0.0
                        
                    # 2. Cek ANTUSIASME: Senyum lebar ATAU Mulut terbuka kagum (menganga)
                    elif smile > 0.40 or mar > 0.20:
                        probs[2] += 3.0
                        probs[1] *= 0.5
                        probs[0] *= 0.0
    
                    # 3. Cek WAJAH DATAR (IDLE STATE / Muka Biasa Aja): 
                    # (Kalau nggak senyum, hidung lurus, mata melek biasa)
                    elif smile < 0.35 and abs(yaw) < 0.15 and ear > 0.18:
                        probs[1] += 2.0  # Paksa Neutral yang menang
                        probs[2] *= 0.2  # Pangkas habis-habisan tebakan High bawaan dari AI aslinya
                        probs[0] *= 0.1

                    
                # Normalisasi ulang agar total probability kembali menjadi 1.0 (100%)
                probs = np.clip(probs, 0.0, 1.0)
                if np.sum(probs) > 0:
                    probs = probs / np.sum(probs)
                    
                pred_idx = np.argmax(probs)
                confidence_score = probs[pred_idx] * 100
                
                label_text = ID_TO_LABEL[pred_idx]
                color = COLORS[pred_idx]
                
                # --- FITUR "TUNGGU SAMPAI JELAS" UNTUK ORANG LEWAT DEKAT/JAUH ---
                # Jangan tebak engagement jika: 
                # 1. Kotak badannya terlalu kecil (misal orang di background jauh).
                #    Anggap butuh kotak minimal lebarnya 80 pixel dan tinggi 100 pixel.
                # 2. Atau jika wajahnya benar-benar belum terdeteksi (HANYA badannya aja)
                w_box = x2 - x1
                h_box = y2 - y1
                
                if face_detected == 0.0 or w_box < 80 or h_box < 100:
                    label_text = "Tracking..."
                    color = (200, 200, 200) # Warna abu-abu pucat
                    display_string = f"ID:{track_id} {label_text}"
                else:
                    display_string = f"ID:{track_id} {label_text} ({confidence_score:.1f}%)"
                
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                
                cv2.putText(display_frame, display_string, (x1, max(30, y1 - 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        
        # Menampilkan Teks Akurasi Model Evaluasi Sejati
        # cv2.putText(display_frame, "Status: Pure AI Model with Balanced Data!", (10, 60), 
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)

        cv2.imshow('Realtime Engagement', display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
