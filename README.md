# PalmSense — Oil Palm Maturity Detection System

Aplikasi web berbasis **Flask** dan **Machine Learning** untuk mendeteksi tingkat kematangan buah kelapa sawit (**Mentah**, **Setengah Matang**, dan **Matang**) dari gambar yang diunggah pengguna, serta menampilkan evaluasi performa model pada data uji.

## Metodologi Machine Learning (Berdasarkan Notebook)

Seluruh pipeline Machine Learning pada aplikasi ini mengikuti implementasi asli di [`klasifikasi_sawit_knn.ipynb`](klasifikasi_sawit_knn.ipynb):

- **Ekstraksi Fitur**: **RGB-HSV Color & 3D HSV Histogram** menggunakan OpenCV dan NumPy (bukan MobileNetV2).
  - Gambar diubah ukurannya ke `256 x 256` piksel, lalu dipotong di bagian tengah sebesar 60% (`[51:205, 51:205]` / `154 x 154` piksel) dan dinormalisasi ke `[0, 1]`.
  - Menghasilkan **79 fitur** (`rata-rata+histogram`):
    - 7 fitur rata-rata: rata-rata R, G, B, representasi melingkar Hue (`sin` dan `cos`), rata-rata Saturation, dan rata-rata Value.
    - 72 fitur histogram 3D HSV (`8 x 3 x 3` bin) yang dinormalisasi.
- **Preprocessing & Klasifikasi**: `StandardScaler` + `KNeighborsClassifier(n_neighbors=5, weights="distance", metric="minkowski")`.
- **Dataset**: `dataset_sawit.zip` (741 gambar unik setelah deduplikasi MD5; kelas *Over-ripe* tidak digunakan), dibagi stratified **70% train (518)**, **20% val (148)**, dan **10% test (75)** dengan `random_state=42`.
- **Performa Uji (Test Set, 75 gambar)**:
  - Accuracy: **70.67%** (53 benar, 22 salah)
  - Macro Avg: Precision **73.60%**, Recall **68.47%**, F1-Score **70.00%**
  - Weighted Avg: Precision **72.81%**, Recall **70.67%**, F1-Score **70.62%**

## Struktur Proyek

```text
sawit/
├── app.py                        # Aplikasi utama Flask & endpoint API
├── export_model.py               # Skrip ekspor model & evaluasi dari pipeline notebook
├── klasifikasi_sawit_knn.ipynb   # Notebook asli (dipertahankan tanpa modifikasi)
├── dataset_sawit.zip             # Dataset asli
├── requirements.txt              # Daftar dependensi Python
├── README.md                     # Dokumentasi proyek
├── models/
│   ├── model_sawit_knn.joblib    # Pipeline StandardScaler + KNN hasil ekspor
│   └── evaluation_metrics.json   # Metrik evaluasi & confusion matrix data test
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py          # Preprocessing & ekstraksi 79 fitur RGB-HSV
│   ├── model_loader.py           # Pemuatan model sekali saat aplikasi berjalan
│   ├── prediction.py             # Validasi gambar & inferensi KNN + predict_proba
│   └── evaluation.py             # Loader data evaluasi JSON
├── templates/
│   └── index.html                # Halaman utama responsif (Bootstrap 5 + Chart.js)
├── static/
│   ├── css/style.css             # Styling Smart Agriculture
│   ├── js/script.js              # Interaksi upload, drag-drop, fetch API & visualisasi
│   └── images/hero-palm.jpg      # Gambar tandan buah segar kelapa sawit
└── uploads/                      # Direktori sementara file unggahan (otomatis dibersihkan)
```

## Instalasi & Menjalankan Secara Lokal

1. Pastikan Python 3.10+ terpasang, lalu masuk ke direktori proyek:
   ```bash
   cd "d:\Tugas Kuliah\Pengolahan Citra dan Visi Komputer\sawit"
   ```
2. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Opsional)* Ekspor ulang model dan metrik evaluasi dari `dataset_sawit.zip` apabila belum tersedia di folder `models/`:
   ```bash
   python export_model.py
   ```
4. Jalankan server Flask:
   ```bash
   python app.py
   ```
5. Buka browser dan akses:
   ```text
   http://127.0.0.1:5000
   ```

## Endpoint Backend

- `GET /` — Menampilkan halaman utama aplikasi PalmSense.
- `POST /predict` — Menerima file gambar (`JPG`, `JPEG`, `PNG`, `WEBP`, maksimal 10 MB) pada field `image`, menjalankan preprocessing + ekstraksi fitur + KNN, menghapus file sementara, dan mengembalikan JSON hasil klasifikasi beserta probabilitas kelas (`predict_proba`).
- `GET /evaluation` — Mengembalikan metrik evaluasi model dan confusion matrix dari data uji (`models/evaluation_metrics.json`).
