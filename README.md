# Banana Lens — Deteksi Kematangan Buah Pisang 🍌

Sistem ini mengklasifikasikan tingkat kematangan buah pisang ke dalam tiga kelas (**`unripe`**, **`half-ripe`**, dan **`ripe`**) menggunakan dataset primer yang diambil di lingkungan Universitas Brawijaya, serta membandingkan pendekatan **PCD + *Handcrafted Features* + *Machine Learning*** (Exp A), ***Raw Image* + MobileNetV2** (Exp B), dan **PCD + MobileNetV2** (Exp C).


## Struktur Repositori

```text
banana_lens/
├── code/
│   ├── pre_processing_&_EDA_v2.ipynb         # Step 1: Validasi data, split 70/15/15, EDA, ablasi & segmentasi PCD
│   ├── Feature_Extraction_dan_ML_v2.ipynb    # Step 2: Ekstraksi 140 fitur, audit kebocoran, CV & tuning ML (Exp A)
│   └── DL_&_COMPVIS_v2.ipynb                 # Step 3: Multi-seed MobileNetV2 Raw (Exp B) vs PCD (Exp C)
├── laporan/
│   ├── figures/                              # Visualisasi pipeline, perbandingan eksperimen & confusion matrix
│   ├── main.tex                              # Dokumen utama laporan (LaTeX dua kolom)
│   ├── references.bib                        # Referensi BibTeX
│   └── README.md                            # Panduan penyusunan dan kompilasi laporan LaTeX
└── README.md
```


## Ringkasan Dataset & Pembagian Split

Dataset utama terdiri dari **1.161 citra primer valid** (387 citra per kelas, 0 file rusak) yang dibagi secara *stratified* dengan proporsi **70% train / 15% val / 15% test** (`random_state=42`):

| Kelas | Train (Asli) | Train (Augmentasi) | Validation | Test | Total Asli |
|---|---:|---:|---:|---:|---:|
| `unripe` | 270 | 810 | 58 | 59 | 387 |
| `half-ripe` | 271 | 813 | 58 | 58 | 387 |
| `ripe` | 271 | 813 | 58 | 58 | 387 |
| **Total** | **812** | **2.436** | **174** | **175** | **1.161** |

- **Akses Dataset & Artefak:** Dataset primer, manifest pembagian data, dan artefak hasil eksperimen tersedia di [Google Drive Proyek](https://drive.google.com/drive/folders/1CJQizFNmG6lS216b76RDJHCe4pj_wv0o?usp=drive_link).
- **Kontrol Kebocoran Data:** Pembagian data dikunci menggunakan `source_id` pada `split_manifest.csv` dan `segment_manifest.csv` untuk memastikan tidak ada tumpang tindih sampel antar split.
- **Augmentasi Terisolasi:** Augmentasi (*horizontal flip*, rotasi `90°`, dan penyesuaian *brightness* proporsional `±15%`) **hanya** diterapkan pada split `train`. Split `val` dan `test` bebas dari augmentasi.


## Alur Pipeline

### 1. Pre-Processing, EDA & Segmentasi PCD (`code/pre_processing_&_EDA_v2.ipynb`)
- **Standardisasi Geometri:** `resize_with_padding` ke `512 × 512` piksel tanpa mendistorsi rasio aspek buah.
- **Pipeline Segmentasi Final:** Gaussian Blur `5 × 5` (`S2`) → ekstraksi kanal **LAB `b*`** → **Otsu Thresholding** pada area valid (non-padding) → operasi morfologi lengkap (*Opening* elips `5 × 5`, *Closing* elips `11 × 11`, `binary_fill_holes`, dan *Largest Connected Component* 8-konektivitas).
- **Ablasi & Validasi Segmentasi:** Menguji 50 konfigurasi kombinasi enhancement (`CLAHE`), filtering (`S0`–`S4`, `unsharp_mask`), kanal warna (`Grayscale`, `HSV_S`, `LAB_b*`), dan morfologi, serta evaluasi IoU & Dice terhadap 30 masker `GT_masks/` (`1,0000 ± 0,0000`).

### 2. Ekstraksi Fitur & Machine Learning Klasik — Exp A (`code/Feature_Extraction_dan_ML_v2.ipynb`)
- **140 Fitur *Handcrafted*:**
  - **Warna (114 fitur):** Statistik (*mean*, *std*, *median*) dan histogram 16-bin ternormalisasi pada kanal RGB dan HSV di dalam area mask.
  - **Tekstur GLCM (20 fitur):** *Contrast*, *dissimilarity*, *homogeneity*, *energy*, dan *correlation* pada 4 sudut (`0°`, `45°`, `90°`, `135°`).
  - **Bentuk `regionprops` (6 fitur):** `area`, `perimeter`, `circularity`, `eccentricity`, `solidity`, dan `aspect_ratio`.
- **Validasi & Tuning:** *Adversarial validation* (`AUC = 0,4866 ± 0,0627`), audit *near-duplicate* berbasis `dHash`, serta penyetelan *hyperparameter* menggunakan 5-Fold `StratifiedGroupKFold` (`groups=source_id`) pada **Random Forest**, **SVM**, dan **KNN** di dalam `sklearn.pipeline.Pipeline`.

### 3. Deep Learning — Exp B & Exp C (`code/DL_&_COMPVIS_v2.ipynb`)
- Menggunakan arsitektur **MobileNetV2** (*ImageNet pretrained*, input `224 × 224` melalui `resize_with_pad`, normalisasi `preprocess_input`) dengan *optimizer* Adam (`lr = 1e-3`) dan `EarlyStopping` pada `val_loss`.
- Dievaluasi pada **3 seed (`42, 43, 44`)** dengan himpunan `source_id` yang identik antara **Exp B** (citra mentah) dan **Exp C** (citra tersegmentasi PCD dari `Step1_Preprocessing_v2/`).


## Ringkasan Hasil Eksperimen (Test Set, N = 175)

| Eksperimen / Model | Accuracy (%) | Precision (%) | Recall (%) | Macro F1 (%) |
|---|---:|---:|---:|---:|
| **Exp A — PCD + Random Forest** | **99,43** | **99,44** | **99,43** | **99,43** |
| Exp A — PCD + SVM | 98,86 | 98,87 | 98,86 | 98,86 |
| Exp A — PCD + KNN | 98,86 | 98,91 | 98,85 | 98,86 |
| Exp B — Raw + MobileNetV2 (3 seed) | 96,95 ± 0,33 | 96,98 ± 0,31 | 96,95 ± 0,33 | 96,95 ± 0,32 |
| Exp C — PCD + MobileNetV2 (3 seed) | 96,38 ± 1,32 | 96,54 ± 1,16 | 96,38 ± 1,32 | 96,36 ± 1,34 |

- Pada Deep Learning, segmentasi PCD meningkatkan *recall* kelas transisi **`half-ripe`** dari **94,83%** (Exp B) menjadi **97,70%** (Exp C), dengan *trade-off* penurunan pada kelas `ripe` dari **98,28%** menjadi **94,25%**.


## Prototipe Aplikasi Web

Prototipe sistem dikembangkan pada repositori terpisah sebagai aplikasi web berbasis arsitektur *serverless* yang di-*deploy* di **Vercel**:
- **Frontend ([banana-classifier](https://github.com/EdgarJason/banana-classifier)):** Dibangun dengan Next.js (React) untuk mengunggah citra pisang dan menampilkan prediksi tingkat kematangan beserta *confidence score*.
- **Backend ([banana-classifier-be](https://github.com/EdgarJason/banana-classifier-be)):** Dibangun dengan Flask (*serverless function*) untuk menangani prapemrosesan PCD dan inferensi model. Model MobileNetV2 dikonversi dari `.keras` ke TensorFlow Lite (`.tflite`) agar sesuai dengan batas ukuran *serverless* Vercel, sedangkan model *Machine Learning* klasik tetap menggunakan `.joblib`.
- **Live Website:** https://bananalensai.vercel.app/


## Cara Menjalankan

### A. Menjalankan Eksperimen Notebook
Notebook dirancang untuk dijalankan secara berurutan di **Google Colab** dengan struktur folder proyek di Google Drive:

1. Jalankan `code/pre_processing_&_EDA_v2.ipynb` untuk memvalidasi `Dataset/Raw Dataset/`, membuat split manifest, dan menghasilkan output segmentasi ke `Dataset/Step1_Preprocessing_v2/`.
2. Jalankan `code/Feature_Extraction_dan_ML_v2.ipynb` untuk mengekstraksi fitur dan melatih/mengevaluasi model ML klasik ke `Feature Extraction dan ML_v2/`.
3. Jalankan `code/DL_&_COMPVIS_v2.ipynb` untuk melatih/mengevaluasi MobileNetV2 (Exp B & Exp C) serta menyimpan model dan ringkasan hasil ke `Deep Learning and Compvis_v2/`.

### B. Mengompilasi Laporan LaTeX
Masuk ke folder `laporan/` lalu kompilasi menggunakan TeX Live (atau unggah isi `laporan/` ke Overleaf):

```bash
cd laporan
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```


## Tim Pengembang

BananaLens dikembangkan oleh Kelompok 1 sebagai Proyek Akhir mata kuliah Pengolahan Citra Digital & Visi Komputer, kelas TIF-A.

| Anggota | Peran | Tanggung Jawab Utama |
|---|---|---|
| **Dealova Nabila Salmah** | Mahasiswa 1 — Data & PCD | Akuisisi data dan pengolahan citra |
| **Trivina Angellina Chandra** | Mahasiswa 2 — Feature & Machine Learning | Ekstraksi fitur dan ML klasik |
| **Edgar Jason Husin** | Mahasiswa 3 — Deep Learning & Computer Vision | Model DL dan integrasi sistem |
