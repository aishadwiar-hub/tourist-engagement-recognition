import os
import csv
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, accuracy_score

METADATA_CSV = "dataset/engagement_seq/metadata_daisee_3class.csv"
FEATURES_DIR = "dataset/engagement_seq/features"

def rule_based_classification(features_array):
    """
    Model 1 Baseline: Logika Berbasis Aturan (Rule-Based)
    features_array shape: (Total_Frame, 13)
    [cx_norm, cy_norm, w_norm, h_norm, aspect_ratio, area_norm, vx, vy, v_area, conf, face_conf, gesture_conf, 0.0]
    """
    if len(features_array) == 0:
        return "disengaged"
        
    # Ambil rata-rata nilai fitur selama video berlangsung
    mean_feat = np.mean(features_array, axis=0)
    
    area_norm = mean_feat[5]
    vx = mean_feat[6]
    vy = mean_feat[7]
    conf = mean_feat[9]
    
    # Menghitung magnitudo pergerakan rata-rata (velocity)
    movement_magnitude = np.sqrt(vx**2 + vy**2)
    
    # Logika Heuristik Sederhana:
    # 1. Jika orang tidak terdeteksi dengan baik (luas sangat kecil atau confidence sangat rendah) = disengaged
    if area_norm < 0.05 or conf < 0.3:
        return "disengaged"
        
    # 2. Jika gerakan terlalu liar (magnitude perpindahan besar) = disengaged (hilang fokus)
    if movement_magnitude > 0.05:
        return "disengaged"
        
    # 3. Jika luas stabil, confidence cukup, dan berada fokus melihat depan
    # Misal kita setting threshold area > 0.2 merupakan engagement kuat
    if area_norm > 0.15 and conf > 0.7:
        return "high_engagement"
        
    # Sisanya dianggap netral
    return "neutral_engagement"

def main():
    true_labels = []
    pred_labels = []
    
    processed_count = 0
    missing_features_count = 0
    
    print("Memulai evaluasi Model 1 (Baseline YOLOv12-only)...")
    
    with open(METADATA_CSV, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            clip_id = Path(row['clip_path']).stem
            true_label = row['label']
            feat_path = os.path.join(FEATURES_DIR, f"{clip_id}.npy")
            
            # Kita hanya mengevaluasi data yang sudah selesai diekstrak saja
            if os.path.exists(feat_path):
                features = np.load(feat_path)
                
                pred_label = rule_based_classification(features)
                
                true_labels.append(true_label)
                pred_labels.append(pred_label)
                
                processed_count += 1
            else:
                missing_features_count += 1

    print(f"\nSelesai! Mengevaluasi {processed_count} data video (Sisa {missing_features_count} proses background).")
    
    if processed_count > 0:
        print("\n--- HASIL EVALUASI MODEL 1 (BASELINE) ---")
        print(f"Accuracy: {accuracy_score(true_labels, pred_labels):.4f}")
        print("\nClassification Report:")
        print(classification_report(true_labels, pred_labels, 
              labels=["disengaged", "neutral_engagement", "high_engagement"], zero_division=0))
    else:
        print("Belum ada fitur (.npy) yang selesai diekstrak, tunggu sebentar lagi.")

if __name__ == "__main__":
    main()
