import os
import csv
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path

# --- KONFIGURASI SESUAI TRAINING ---
METADATA_CSV = "dataset/engagement_seq/metadata_daisee_3class.csv"
FEATURES_DIR = "dataset/engagement_seq/features_v2"
MODEL_WEIGHTS = "runs/lstm/lstm_best.pth"

MAX_SEQ_LEN = 30
INPUT_SIZE = 21
HIDDEN_SIZE = 64
NUM_LAYERS = 2
NUM_CLASSES = 3

LABEL_TO_ID = {"disengaged": 0, "neutral_engagement": 1, "high_engagement": 2}
TARGET_NAMES = ["Disengaged", "Neutral", "High"]

class EngagementLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(EngagementLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def load_validation_data():
    x_val = []
    y_val = []
    
    print("[INFO] Mengumpulkan data Validation (Val & Test)....")
    with open(METADATA_CSV, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['split'] in ['val', 'test']:  # Menggabungkan data evaluasi
                clip_id = Path(row['clip_path']).stem
                feat_path = os.path.join(FEATURES_DIR, f"{clip_id}.npy")
                
                if os.path.exists(feat_path):
                    features = np.load(feat_path)
                    seq_len = features.shape[0]
                    
                    if seq_len < MAX_SEQ_LEN:
                        pad = np.zeros((MAX_SEQ_LEN - seq_len, INPUT_SIZE), dtype=np.float32)
                        features = np.vstack((pad, features))
                    else:
                        features = features[-MAX_SEQ_LEN:, :]
                        
                    x_val.append(features)
                    y_val.append(LABEL_TO_ID[row['label']])
                    
    x_val = torch.tensor(np.array(x_val), dtype=torch.float32)
    y_val = np.array(y_val)
    print(f"[INFO] Total video terangkut untuk diuji: {len(y_val)}\n")
    return x_val, y_val

def run_evaluation():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    # Init Model Dasar
    model = EngagementLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    X_test, Y_true = load_validation_data()
    X_test = X_test.to(device)

    # ==============================================================
    # 1. PENGUJIAN MODEL A (BASELINE: PURE LSTM TANPA HEURISTIC)
    # ==============================================================
    print("==================================================================")
    print(" 🚀 EXPERIMENT A: PURE LSTM PREDICTION (BASELINE) ")
    print("==================================================================")
    
    with torch.no_grad():
        raw_outputs = model(X_test)
        pure_probs = torch.softmax(raw_outputs, dim=1).cpu().numpy()
        
    y_pred_baseline = np.argmax(pure_probs, axis=1)
    
    print("\n[Baseline] Classification Report:")
    print(classification_report(Y_true, y_pred_baseline, target_names=TARGET_NAMES, zero_division=0))
    
    print("[Baseline] Confusion Matrix:")
    print("           Predict_D  Predict_N  Predict_H")
    for i, row in enumerate(confusion_matrix(Y_true, y_pred_baseline)):
        print(f"True_{TARGET_NAMES[i][:1]:<9} {row}")


    # ==============================================================
    # 2. PENGUJIAN MODEL B (PROPOSED: HYBRID LSTM + RULE-BASED EXPERT)
    # ==============================================================
    print("\n\n==================================================================")
    print(" 🚀 EXPERIMENT B: HYBRID MODEL (LSTM + FACIAL HEURISTIC POST-PROCESS) ")
    print("==================================================================")
    
    # Karena kita ingin mereplika yang terjadi di kamera realtime,
    # Kita bongkar satu-satu prediksi probabilistiknya per video.
    
    y_pred_hybrid = []
    
    X_cpu = X_test.cpu().numpy() # Tarik array fiturnya ke numpy biasa
    
    for i in range(len(X_cpu)):
        # Ambil probabilitas mentah (asal) dari prediksi baseline
        probs = pure_probs[i].copy() 
        
        # Amankan fitur spesifik dari susunan array feature frame TERAKHIR (index ujung)
        # Ingat posisi MediaPipe index fitur-nya (setelah 10 fitur YOLO = index ke 10 dst):
        last_frame = X_cpu[i][-1] # shape (21)
        
        ear           = last_frame[10 + 0]  # ear_avg
        mar           = last_frame[10 + 1]  # mar
        smile         = last_frame[10 + 2]  # smile_ratio
        frown         = last_frame[10 + 3]  # frown_ratio
        yaw           = last_frame[10 + 4]  # yaw
        pitch         = last_frame[10 + 5]  # pitch
        face_detected = last_frame[10 + 10] # confidence MediaPipe/nyala-nggaknya face
        
        # ---- SIKLUS INJEKSI PENJUMLAHAN BOBOT (PERSIS SEPERTI DI KAMERA REALTIME) ----
        if face_detected == 0.0:
            pass # Biarkan baseline nebak
        else:
            # 1. Cek Fokus/Ngantuk
            if abs(yaw) > 0.25 or ear < 0.15:
                probs[0] += 3.0
                probs[1] *= 0.5
                probs[2] *= 0.0
                
            # 2. Cek Antusiasme/Senyum
            elif smile > 0.40 or mar > 0.20:
                probs[2] += 3.0
                probs[1] *= 0.5
                probs[0] *= 0.0

            # 3. Muka Datar Bawaan
            elif smile < 0.35 and abs(yaw) < 0.15 and ear > 0.18:
                probs[1] += 2.0  
                probs[2] *= 0.2  
                probs[0] *= 0.1
                
            # 4. Kebingungan
            elif frown > 0.15:
                probs[0] += 1.0
                probs[1] += 1.5
                probs[2] *= 0.1
                
        # Normalisasi ulang supaya peluang kembali 1.0
        probs = np.clip(probs, 0.0, 1.0)
        if np.sum(probs) > 0:
            probs = probs / np.sum(probs)
            
        final_winner = np.argmax(probs)
        y_pred_hybrid.append(final_winner)

    print("\n[Proposed Hybrid] Classification Report:")
    print(classification_report(Y_true, y_pred_hybrid, target_names=TARGET_NAMES, zero_division=0))
    
    print("[Proposed Hybrid] Confusion Matrix:")
    print("           Predict_D  Predict_N  Predict_H")
    for i, row in enumerate(confusion_matrix(Y_true, y_pred_hybrid)):
        print(f"True_{TARGET_NAMES[i][:1]:<9} {row}")
        
    print("\n>>> SILAKAN COPY LAPORAN DI ATAS KE DALAM KERTAS JURNAL ANDA! <<<")

if __name__ == "__main__":
    run_evaluation()