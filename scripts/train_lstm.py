import os
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import random
from collections import Counter
try:
    from sklearn.metrics import classification_report, confusion_matrix
    has_sklearn = True
except ImportError:
    has_sklearn = False

# --- KONFIGURASI ---
METADATA_CSV = "dataset/engagement_seq/metadata_daisee_3class.csv"
FEATURES_DIR = "dataset/engagement_seq/features_v2" 
MODEL_SAVE_DIR = "runs/lstm/"

MAX_SEQ_LEN = 30     # Diperkecil jadi 30 frame agar responsif! (~1 detik delay)
INPUT_SIZE = 21      # 10 (YOLO) + 11 (MediaPipe Face Mesh)
HIDDEN_SIZE = 64     
NUM_LAYERS = 2       
NUM_CLASSES = 3
BATCH_SIZE = 64      # Agak diperbesar agar training lebih mulus karena data membengkak 
EPOCHS = 15

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

LABEL_TO_ID = {
    "disengaged": 0,
    "neutral_engagement": 1,
    "high_engagement": 2
}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

# --- DATASET & TEKNIK BALANCING RANDOM OVERSAMPLING ---
class EngagementDataset(Dataset):
    def __init__(self, metadata_csv, features_dir, split_type="train", max_seq_len=MAX_SEQ_LEN):
        self.max_seq_len = max_seq_len
        self.data = []
        
        print(f"Loading {split_type.upper()} dataset...")
        temp_data = []
        if not os.path.exists(metadata_csv):
            print(f"File metadata tidak ditemukan: {metadata_csv}")
            return
            
        with open(metadata_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['split'] == split_type:
                    clip_id = Path(row['clip_path']).stem
                    feat_path = os.path.join(features_dir, f"{clip_id}.npy")
                    
                    if os.path.exists(feat_path):
                        temp_data.append({
                            "path": feat_path,
                            "label": LABEL_TO_ID[row['label']]
                        })
        
        # --- TEKNIK OVERSAMPLING (Hanya dilakukan pada set Training) ---
        if split_type == "train" and len(temp_data) > 0:
            counts = Counter([item['label'] for item in temp_data])
            print(f"   [Asli] Distribusi kelas '{split_type}':\n          {counts}")
            
            # Cari jumlah kelas terbanyak
            max_count = max(counts.values())
            balanced_data = []
            
            # Duplikasi kelas minoritas secara random hingga jumlahnya setara dengan yang terbanyak
            for cls_id in LABEL_TO_ID.values():
                cls_items = [item for item in temp_data if item['label'] == cls_id]
                if len(cls_items) > 0:
                    clones = random.choices(cls_items, k=max_count)
                    balanced_data.extend(clones)
                    
            self.data = balanced_data
            random.shuffle(self.data) # Aduk agar tidak belajar berurutan
            
            new_counts = Counter([item['label'] for item in self.data])
            print(f"   [Balanced] Distribusi baru '{split_type}' sesudah Oversampling:\n          {new_counts}")
        else:
            self.data = temp_data
            
        print(f"-> Total sampel {split_type} siap pakai: {len(self.data)}\n")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        features = np.load(item['path']) 
        
        seq_len = features.shape[0]
        if seq_len < self.max_seq_len:
            # Padding kosong apabila framenya tidak memenuhi 30
            pad_amount = self.max_seq_len - seq_len
            pad_matrix = np.zeros((pad_amount, INPUT_SIZE), dtype=np.float32)
            # Selalu pasang padding di DEPAN waktu untuk Deep Learning Recurrent
            features = np.vstack((pad_matrix, features))
        else:
            # Truncating: karena yang menentukan klasifikasi akhir seringkali adalah sisa-sisa
            # gerakan terujung, kita potong untuk hanya mengambil frame paling belakang.
            features = features[-self.max_seq_len:, :]
            
        return torch.tensor(features, dtype=torch.float32), torch.tensor(item['label'], dtype=torch.long)

# --- ARSITEKTUR JARINGAN LSTM ---
class EngagementLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(EngagementLSTM, self).__init__()
        
        # Tambahkan dropout sedikit lebih besar karena data kita main duplikasi oversampling 
        # (rawan menghafal / overfit)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        # Ekstrak kesimpulan perenungan LSTM di indeks frame paling terakhir
        prediction = self.fc(out[:, -1, :]) 
        return prediction

# --- CORE TRAINING LOOP ---
def main():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"=== Memulai Training dengan Hardware: {device} ===\n")
    
    train_dataset = EngagementDataset(METADATA_CSV, FEATURES_DIR, split_type="train")
    val_dataset = EngagementDataset(METADATA_CSV, FEATURES_DIR, split_type="val")
    
    if len(train_dataset) == 0:
        print("ERROR: Dataset kosong!")
        return
        
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model = EngagementLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_CLASSES).to(device)
    
    # KARENA SEKARANG DATA SUDAH SEIMBANG MURNI, KITA TIDAK MEMAKAI DENDA CROSS-ENTROPY WEIGHT LAGI!
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Scheduler untuk menurunkan Learning Rate apabila loss-nya mentok (stuck)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    best_val_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0
        
        for seqs, labels in train_loader:
            seqs, labels = seqs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(seqs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            
        # Evaluasi pada set Validation
        model.eval()
        total_val_loss = 0
        all_preds = []
        all_trues = []
        
        with torch.no_grad():
            for seqs, labels in val_loader:
                seqs, labels = seqs.to(device), labels.to(device)
                outputs = model(seqs)
                loss = criterion(outputs, labels)
                total_val_loss += loss.item()
                
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_trues.extend(labels.cpu().numpy())
                
        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)
        scheduler.step(avg_val_loss)
        
        correct = sum(1 for p, t in zip(all_preds, all_trues) if p == t)
        val_acc = correct / len(all_trues) if len(all_trues) > 0 else 0
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, "lstm_best.pth"))
            print("   -> (Tersimpan model terbaik berdasar Validation Loss!)")
    
    # -------------------------------------------------------------
    # PENILAIAN HASIL AKHIR MENGGUNAKAN METRIK PENELITIAN SEJATI
    # -------------------------------------------------------------
    print("\n=== PELATIHAN SELESAI ===")
    print("Mempersiapkan Laporan Evaluasi Akademik (Confusion Matrix & F1-Score)...")
    
    model.load_state_dict(torch.load(os.path.join(MODEL_SAVE_DIR, "lstm_best.pth"), map_location=device, weights_only=True))
    model.eval()
    
    final_preds, final_trues = [], []
    with torch.no_grad():
        for seqs, labels in val_loader:
            seqs = seqs.to(device)
            outputs = model(seqs)
            preds = torch.argmax(torch.softmax(outputs, dim=1), dim=1)
            final_preds.extend(preds.cpu().numpy())
            final_trues.extend(labels.cpu().numpy())
            
    if has_sklearn:
        print("\n[RESEARCH REPORT] Classification Report (Mengukur Pura-nya Akurasi tiap Kelas):")
        print(classification_report(final_trues, final_preds, target_names=["Disengaged", "Neutral", "High"], zero_division=0))
        print("\n[RESEARCH REPORT] Confusion Matrix (Matriks Sebaran Prediksi):")
        print("          D    N    H")
        matrix = confusion_matrix(final_trues, final_preds)
        for i, row in enumerate(matrix):
            lbl = ["Disengaged", "Neutral", "High"][i]
            print(f"{lbl:10} {row}")
    else:
        print("Scikit-learn belum terinstall. Install dengan 'pip install scikit-learn' untuk melihat matriks.")
        
if __name__ == "__main__":
    main()
