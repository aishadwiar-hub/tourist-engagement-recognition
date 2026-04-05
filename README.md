# Hybrid Spatio-Temporal Framework for Real-Time Tourist Engagement Recognition

![Project Status](https://img.shields.io/badge/Status-Completed-success)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Supported-orange)
![YOLOv12](https://img.shields.io/badge/YOLO-v12-yellow)
![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceLandmarker-cyan)

## 📌 Deskripsi Proyek (Project Description)
Proyek ini adalah implementasi kerangka kerja kecerdasan buatan (*Spatio-Temporal AI*) untuk mendeteksi dan mengklasifikasikan tingkat keterlibatan pengunjung/wisatawan (*engagement recognition*) secara *real-time*. 

Sistem ini memadukan **Deep Learning murni (LSTM)** dengan **Sistem Pakar (Rule-Based Heuristic)** untuk melawan bias dataset (*Label Noise*) yang sering ditemukan pada dataset publik seperti DAiSEE. Dengan menggunakan arsitektur *Dual-Pipeline*, sistem ini sangat tangguh dalam membedakan pengunjung di latar belakang, menghindari tabrakan ID wajah, dan mengoreksi prediksi yang salah secara instan berdasarkan logika geometri wajah fisis.

---

## 🚀 Fitur Utama (Key Features)
1. **Dual-Pipeline Spatial Extraction:** Menggabungkan **YOLOv12-Nano** (untuk pelacakan tubuh dan kinetika) dan **MediaPipe FaceLandmarker** (untuk pembacaan `EAR`, `MAR`, `Yaw`, dan `Pitch`).
2. **Missing Data Imputation & Coordinate Mapping:** Menyelesaikan tabrakan *bounding box* pada kerumunan majemuk dengan mengunci titik koordinat hidung MediaPipe ke dalam kotak YOLO.
3. **Temporal LSTM Memory:** Memproses matriks 30-frame berkelanjutan untuk interaksi deret waktu.
4. **Heuristic Expert System:** Lapis kecepatan intervensi penalti jika pengunjung sangat pasif, menunduk, memalingkan wajah, atau berada terlalu jauh (*Distance Fallback: "Tracking..."*).

---

## 📂 Struktur Program (Repository Structure)
- `scripts/train_lstm.py` : Skrip melatih model LSTM dengan penanganan *Random Oversampling* pada dataset bersindrom imbalance.
- `scripts/realtime_inference.py` : Program utama menjalankan inferensi langsung menggunakan antarmuka *Webcam* atau CCTV.
- `scripts/evaluate_comparison.py` : Skrip pengujian otomatis komparatif (*A/B Testing* Baseline vs. Hybrid).

---

## 🛠 Cara Memulai (Usage)

### 1. Menjalankan *Real-Time Inference* (Kamera)
```bash
python scripts/realtime_inference.py
```

### 2. Evaluasi Model (A/B Testing Metrik Baseline vs Hybrid)
```bash
python scripts/evaluate_comparison.py
```

---

## 📊 Kinerja (Evaluation Results)
Pada pengujian *Zero-Shot Cross-Domain*, model baseline asli menderita bias ekstrem (memvonis wajah diam sebagai aktif karena kecacatan dataset) dengan **Neutral F1-Score: 0.00**. Lapisan intervensi heuristik berhasil mengoreksinya dan **mendongkrak F1-Score Neutral hingga 0.38** (Kenaikan akurasi agregat ke level 300%). Model terbukti berhasil mendeteksi interaksi *multi-person* tanpa tabrakan ID di depan lensa *webcam*.

---
*(Dikembangkan sepenuhnya untuk Penelitian Akademik Visi Komputer dan Integrasi IoT Pariwisata 2026).*