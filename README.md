<p align="center"><img src="static/logo.svg" width="300" alt="BananaVision"></p>

# BananaVision — Klasifikasi Tingkat Kematangan Buah Pisang Menggunakan ResNet50V2

Sistem klasifikasi tingkat kematangan buah pisang (*unripe, ripe, overripe, rotten*) berbasis **Deep Learning** dengan arsitektur **ResNet50V2** (transfer learning), dilengkapi antarmuka web dan validasi objek non-pisang.

**Stack:** TensorFlow/Keras · Flask · HTML · JavaScript · TailwindCSS

## Struktur Proyek

```
banana-app/
├── train.py               # Script training (2 tahap: feature extraction + fine-tuning)
├── app.py                 # Backend Flask + inferensi + validasi "bukan pisang"
├── templates/index.html   # Antarmuka web
├── static/logo.svg        # Logo BananaVision
├── requirements.txt
├── dataset/               # ← letakkan dataset di sini (lihat di bawah)
├── banana_model.keras     # ← dihasilkan otomatis oleh train.py
└── class_names.json       # ← dihasilkan otomatis oleh train.py
```

## Alur Lengkap dari Nol

### 1. Instalasi
```bash
pip install -r requirements.txt
```

### 2. Unduh Dataset
Pilihan dataset publik (unduh salah satu, tanpa perlu foto sendiri):

| Sumber | Catatan |
|---|---|
| Kaggle — *Banana Ripeness Classification Dataset* (shahriar26s) | ±13.000 citra |
| Roboflow Universe — *Banana Ripeness Classification* | 4 kelas, ekspor format "folder classification" |

Susun (atau biarkan, jika sudah begini) dengan struktur folder-per-kelas:
```
dataset/
├── train/
│   ├── unripe/  ├── ripe/  ├── overripe/  └── rotten/
├── valid/   (opsional)
└── test/    (opsional)
```
> Jika tidak ada folder train/valid/test, `train.py` otomatis membagi 80/20.

### 3. Training
```bash
python train.py --data_dir dataset --epochs 15 --fine_tune_epochs 10
```
Proses ini menghasilkan `banana_model.keras`, `class_names.json`, serta grafik akurasi/loss, confusion matrix, dan classification report di folder `training_results/` (siap dipakai untuk laporan/portofolio).

Tanpa GPU, training tetap bisa berjalan (lebih lambat). Alternatif: jalankan `train.py` di **Google Colab** (GPU gratis), lalu unduh `banana_model.keras` + `class_names.json` ke folder proyek.

### 4. Jalankan Aplikasi Web
```bash
python app.py
```
Buka **http://127.0.0.1:5000**

## Fitur Utama
- Klasifikasi 4 kelas kematangan dengan distribusi probabilitas softmax
- **Validasi objek**: citra non-pisang ditolak oleh model penjaga MobileNetV2 (ImageNet)
- Peringatan otomatis saat konfidensi model < 60%
- Urutan kelas terbaca otomatis dari `class_names.json` (bebas risiko label tertukar)
- Antarmuka responsif dengan pratinjau unggahan dan drag & drop

## Endpoint API

| Method | Endpoint   | Deskripsi |
|--------|-----------|-----------|
| GET    | `/`        | Halaman utama |
| GET    | `/health`  | Status server & model |
| POST   | `/predict` | Klasifikasi citra (field `image`) → JSON |
