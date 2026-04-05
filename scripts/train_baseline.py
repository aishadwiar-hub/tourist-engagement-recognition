from ultralytics import YOLO
import os

def main():
    # Menggunakan model YOLO nano khusus klasifikasi (-cls)
    # Jika yolov12n-cls.pt belum ada secara lokal, ultralytics akan mendownloadnya
    model = YOLO('yolov12n-cls.pt')

    # Pastikan data menunjuk ke Absolute Path khusus klasifikasi
    data_dir = os.path.abspath('dataset/baseline_cls')
    
    print(f"Mulai pelatihan Baseline dari direktori dataset: {data_dir}")
    print("Mempersiapkan YOLOv12-cls. Proses ini bisa memakan waktu...")

    # Mulai training
    # Karena kita menggunakan Mac (mps/cpu), bs(batch size) kita set moderat
    results = model.train(
        data=data_dir,
        epochs=30,           # Jumlah siklus pembelajaran
        imgsz=224,           # Standar resolusi untuk klasifikasi (agar lebih ringan di memori)
        batch=16,            # Berapa gambar yang diolah sekali jalan
        project='runs/baseline',      # Folder output hasil
        name='yolo_daisee_cls',       # Nama eksperimen
        patience=5,          # Berhenti jika setelah 5 epoch tidak ada perbaikan akurasi
        verbose=True
    )
    
    print("Training berhasil diselesaikan!")
    print("Hasil evaluasi, bobot (weights), dan grafik tersimpan di folder: runs/baseline/yolo_daisee_cls")

if __name__ == '__main__':
    main()
