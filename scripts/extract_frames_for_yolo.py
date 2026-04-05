import os
import csv
import cv2
import random
from pathlib import Path
from tqdm import tqdm # membutuhkan tqdm: pip install tqdm

# Konfigurasi Path
METADATA_CSV = "dataset/engagement_seq/metadata_daisee_3class.csv"
OUTPUT_DIR = "dataset/baseline_cls"

# Parameter Sampling
FRAMES_PER_VIDEO = 3  # Berapa gambar yang diambil dari 1 video (10 detik DAiSEE)
MAX_VIDEOS_PER_CLASS_TRAIN = 1000  # Batasi agar dataset tidak terlalu raksasa
MAX_VIDEOS_PER_CLASS_VAL = 200

def extract_random_frames(video_path, output_folder, prefix, num_frames=3):
    """Membuka video, mengambil 'num_frames' gambar secara acak, menyimpannya sebagai .jpg"""
    if not os.path.exists(video_path):
        return False
        
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 10:
        cap.release()
        return False
        
    # Pilih frame acak yang akan diekstrak
    frame_indices = sorted(random.sample(range(5, total_frames - 5), min(num_frames, total_frames - 10)))
    
    saved_count = 0
    current_frame = 0
    target_idx = 0
    
    while cap.isOpened() and target_idx < len(frame_indices):
        ret, frame = cap.read()
        if not ret:
            break
            
        if current_frame == frame_indices[target_idx]:
            # Simpan frame
            out_path = os.path.join(output_folder, f"{prefix}_frame{current_frame}.jpg")
            
            # Crop ke tengah jika rasionya terlalu wide (menyesuaikan input YOLO)
            h, w = frame.shape[:2]
            
            # DAiSEE resolusinya biasa 640x480 (w x h). 
            # YOLO menyukai square/kotak (640x640), kita biarkan as-is, Ultralytics akan auto-resize.
            cv2.imwrite(out_path, frame)
            
            saved_count += 1
            target_idx += 1
            
        current_frame += 1
        
    cap.release()
    return saved_count > 0


def main():
    print("Membaca metadata...")
    data = {"train": {"disengaged": [], "neutral_engagement": [], "high_engagement": []},
            "val": {"disengaged": [], "neutral_engagement": [], "high_engagement": []},
            "test": {"disengaged": [], "neutral_engagement": [], "high_engagement": []}}
            
    with open(METADATA_CSV, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row['split']
            label = row['label']
            if split in data and label in data[split]:
                data[split][label].append(row['clip_path'])

    # Acak list video agar sampling representatif
    for s in data.keys():
        for l in data[s].keys():
            random.shuffle(data[s][l])
            
    # Buat Struktur Folder Classification YOLO
    classes = ["disengaged", "neutral_engagement", "high_engagement"]
    for split in ["train", "val"]:
        for cls in classes:
            os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)
            
    print(f"Directory terbuat di: {os.path.abspath(OUTPUT_DIR)}")

    # Eksekusi Ekstraksi
    for split in ["train", "val"]:
        print(f"\n--- Memproses {split.upper()} set ---")
        max_vids = MAX_VIDEOS_PER_CLASS_TRAIN if split == "train" else MAX_VIDEOS_PER_CLASS_VAL
        
        for cls in classes:
            videos = data[split][cls]
            limit = min(len(videos), max_vids)
            selected_videos = videos[:limit]
            
            print(f"Mengekstrak {limit} video untuk kelas '{cls}' ...")
            out_folder = os.path.join(OUTPUT_DIR, split, cls)
            
            success_count = 0
            # Tanpa tqdm agar terminal output bersih, pakai custom print
            for i, vid_path in enumerate(selected_videos):
                prefix = Path(vid_path).stem
                if extract_random_frames(vid_path, out_folder, prefix, num_frames=FRAMES_PER_VIDEO):
                    success_count += 1
                    
                # Print progress tiap 100 video
                if (i+1) % 100 == 0:
                    print(f"  -> Proses {i+1}/{limit} video selesai...")
                    
            print(f"  [+] Selesai mengekstrak class {cls} (Berhasil: {success_count}/{limit})")

    print("\nProses ekstrasi selesai! Folder YOLO Classification telah siap.")

if __name__ == "__main__":
    main()
