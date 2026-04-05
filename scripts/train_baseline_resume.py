from ultralytics import YOLO
import os

def main():
    # Folder data kita
    data_dir = os.path.abspath('dataset/baseline_cls')
    
    # Path checkpoint terakhir yang gagal/berhenti di tengah jalan
    resume_checkpoint = 'runs/classify/runs/baseline/yolo_daisee_cls/weights/last.pt'

    if os.path.exists(resume_checkpoint):
        print(f"Menemukan checkpoint sebelumnya! Melanjutkan training dari {resume_checkpoint}...")
        # Load model dari checkpoint terakhir (bukan dari model nano awal)
        model = YOLO(resume_checkpoint)
        
        # Resume training
        model.train(resume=True)
    else:
        print("Tidak ditemukan checkpoint (last.pt). Memulai training dari awal...")
        model = YOLO('yolov12n-cls.pt')
        
        model.train(
            data=data_dir,
            epochs=30,
            imgsz=224,
            batch=16,
            project='runs/baseline',
            name='yolo_daisee_cls',
            patience=5,
            verbose=True
        )
    
    print("Selesai!")

if __name__ == '__main__':
    main()
