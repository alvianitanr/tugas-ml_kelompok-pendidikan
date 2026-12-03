# Laporan Praktikum Machine Learning
## Aplikasi Web Prediktif Prediksi Skor Ujian Siswa

**Mata Kuliah:** Machine Learning  
**Topik:** Prediksi Performa Akademik Siswa Berbasis Web  
**Dataset:** Student Performance Factors (Kaggle)  
**Repository:** https://github.com/alvianitanr/tugas-ml_kelompok-pendidikan.git

---

## 1. Tujuan Praktikum
Praktikum ini bertujuan untuk:
1. Membangun model Machine Learning yang dapat memprediksi skor ujian siswa (`Exam_Score`) berdasarkan faktor-faktor akademik dan kebiasaan belajar.
2. Mengolah dataset publik Kaggle, melakukan preprocessing, melatih model, dan mengevaluasi performanya.
3. Mengimplementasikan model ke dalam aplikasi web interaktif menggunakan Streamlit agar dapat digunakan oleh pengguna non-teknis.

## 2. Dataset
Dataset yang digunakan adalah **Student Performance Factors** dari Kaggle oleh *lainguyn123*.

- **Sumber:** https://www.kaggle.com/datasets/lainguyn123/student-performance-factors
- **File:** `StudentPerformanceFactors.csv`
- **Jumlah baris mentah:** 6.607
- **Jumlah baris bersih (digunakan):** 6.607
- **Jumlah kolom dataset:** 20
- **Target prediksi:** `Exam_Score` (nilai ujian, regresi)

Dataset ini berisi berbagai faktor yang memengaruhi performa siswa, seperti jam belajar, kehadiran, durasi tidur, nilai sebelumnya, bimbingan belajar, motivasi, dan akses internet.

## 3. Fitur yang Digunakan
Model menggunakan 7 fitur input yang dipilih karena mudah diisi melalui form web:

| Fitur | Tipe | Deskripsi | Contoh Nilai |
|---|---|---|---|
| `Hours_Studied` | Numerik | Jam belajar per minggu | 20 |
| `Attendance` | Numerik | Persentase kehadiran (0-100) | 80 |
| `Sleep_Hours` | Numerik | Durasi tidur per malam | 7 |
| `Previous_Scores` | Numerik | Nilai ujian sebelumnya | 75 |
| `Tutoring_Sessions` | Numerik | Jumlah sesi les/bimbingan | 1 |
| `Motivation_Level` | Kategorikal | Tingkat motivasi | Low/Medium/High |
| `Internet_Access` | Kategorikal | Akses internet | Yes/No |

**Target:** `Exam_Score` - estimasi skor ujian akhir siswa.

## 4. Metodologi

### 4.1 Preprocessing Data
Tahapan preprocessing yang dilakukan pada `train_model.py`:
1. **Load data** dari `StudentPerformanceFactors.csv`.
2. **Seleksi fitur**: mengambil 7 fitur input dan 1 target `Exam_Score`.
3. **Penanganan missing value**: menggunakan `dropna()` untuk menghapus baris yang memiliki nilai kosong pada kolom yang digunakan.
4. **Pembagian data**: `train_test_split` dengan `test_size=0.2` dan `random_state=42` (80% data latih, 20% data uji).
5. **Transformasi fitur** menggunakan `ColumnTransformer`:
   - Fitur kategorikal (`Motivation_Level`, `Internet_Access`) → `OneHotEncoder(handle_unknown="ignore")`.
   - Fitur numerik → `passthrough` (diteruskan tanpa scaling karena Random Forest tidak sensitif terhadap skala).

### 4.2 Model Machine Learning
Model yang digunakan adalah **RandomForestRegressor** dengan konfigurasi:

- `n_estimators=100`
- `random_state=42`

Model dibungkus dalam `Pipeline` bersama preprocessor sehingga proses encoding dan prediksi menjadi satu alur yang konsisten. Pipeline ini disimpan ke file `model_nilai.pkl` menggunakan `joblib`.

### 4.3 Evaluasi Model
Evaluasi dilakukan pada data uji (20%) menggunakan metrik regresi:

| Metrik | Nilai | Penjelasan Sederhana |
|---|---:|---|
| **MAE** (Mean Absolute Error) | **1.43** | Rata-rata selisih prediksi dengan nilai asli sekitar 1,43 poin. Semakin kecil semakin baik. |
| **R2 Score** | **0.57** | Model menjelaskan sekitar 57% variasi nilai ujian. Semakin mendekati 1 semakin baik. |
| **Rata-rata Exam_Score** | **67.24** | Nilai rata-rata skor ujian pada dataset. |

**Interpretasi:** Model memiliki error rata-rata yang cukup kecil (MAE 1,43 pada skala 0-100), sehingga prediksi cukup dekat dengan nilai aktual. Nilai R2 0,57 menunjukkan model cukup mampu menangkap pola, namun masih ada faktor lain di luar 7 fitur yang memengaruhi skor ujian.

## 5. Implementasi Aplikasi Web
Aplikasi web dibangun menggunakan **Streamlit** dengan file utama `app.py`.

### 5.1 Struktur File Proyek
```text
.
├── .streamlit/
│   └── config.toml              # Tema biru muda & cream, konfigurasi server
├── app.py                       # Aplikasi web Streamlit
├── train_model.py               # Training, evaluasi, simpan model & metadata
├── StudentPerformanceFactors.csv# Dataset Kaggle
├── model_nilai.pkl              # Model pipeline terlatih
├── model_meta.json              # Metadata dataset & metrik model
├── requirements.txt             # Dependensi Python
└── Laporan_Praktikum_Prediksi_Skor_Ujian.md
```

### 5.2 Fitur Aplikasi
1. **Sidebar Ringkasan Dataset**
   - Menampilkan total baris mentah, baris bersih, jumlah fitur model (7), dan rata-rata skor dataset.

2. **Tab 1 — Prediksi Nilai**
   - Form input 2 kolom dengan `number_input`, `slider`, dan `selectbox` berlabel Bahasa Indonesia.
   - Output: estimasi skor ujian akhir (dibatasi 0-100, 2 desimal) dan selisih terhadap rata-rata dataset.
   - Kategori hasil: **Sangat Baik** (>=80), **Lulus/Baik** (>=70), **Perlu Perhatian** (<70).
   - Saran otomatis berdasarkan input (mis. jam belajar rendah, kehadiran rendah, tidur kurang).

3. **Tab 2 — Eksplorasi Dataset**
   - Kartu metrik: nilai tertinggi, terendah, rata-rata, median.
   - Grafik: rata-rata `Exam_Score` berdasarkan `Motivation_Level`.
   - Grafik: hubungan `Hours_Studied` vs `Exam_Score`.
   - Tabel cuplikan 10 baris pertama dataset.

4. **Tab 3 — Info Model & Dataset**
   - Menampilkan MAE dan R2 Score.
   - Penjelasan 7 fitur yang digunakan.
   - Tautan sumber dataset Kaggle.

### 5.3 Tampilan dan UX
- Tema warna **biru muda dan cream** untuk tampilan yang nyaman dan tidak flat.
- Layout `wide` agar grafik dan komponen punya ruang lega.
- Komponen dibungkus dalam container/card agar rapi saat presentasi.
- Jika `model_nilai.pkl` belum ada, aplikasi otomatis melatih model dari CSV (jika tersedia).

## 6. Cara Menjalankan Aplikasi

### 6.1 Instalasi Dependensi
```powershell
pip install -r requirements.txt
```

### 6.2 Melatih Model
Pastikan `StudentPerformanceFactors.csv` ada di folder proyek, lalu jalankan:
```powershell
python train_model.py
```
Output yang diharapkan:
```text
MAE: 1.4293
R2 Score: 0.5724
Rata-rata Exam_Score: 67.24
Model disimpan ke model_nilai.pkl
Metadata disimpan ke model_meta.json
```

### 6.3 Menjalankan Web App
```powershell
streamlit run app.py
```
Akses di browser:
- Lokal: `http://localhost:8501`
- Jaringan LAN: `http://<IP-laptop>:8501` (server dikonfigurasi `0.0.0.0`)

## 7. Hasil Pengujian
Pengujian manual dengan contoh input:

| Hours_Studied | Attendance | Sleep_Hours | Previous_Scores | Tutoring_Sessions | Motivation | Internet | Prediksi |
|---:|---:|---:|---:|---:|---|---|---:|
| 20 | 80 | 7 | 75 | 1 | Medium | Yes | 66.62 |

Hasil prediksi **66.62** masuk kategori **Perlu Perhatian** (di bawah 70), dengan selisih -0.62 poin dari rata-rata dataset (67.24). Aplikasi juga memberikan saran perbaikan sesuai input.

## 8. Kesimpulan
1. Model **RandomForestRegressor** berhasil dibangun untuk memprediksi `Exam_Score` dengan MAE **1.43** dan R2 **0.57**.
2. Pipeline preprocessing + model memastikan input kategorikal ditangani konsisten saat training dan prediksi.
3. Aplikasi Streamlit menyediakan antarmuka yang mudah dipahami, informatif, dan cocok untuk presentasi tugas kelompok.
4. Model ini berguna sebagai alat estimasi awal, bukan penentu mutlak, karena performa siswa juga dipengaruhi faktor lain yang tidak tercakup dalam 7 fitur.

## 9. Saran Pengembangan
1. Menambah fitur lain dari dataset (mis. `Parental_Involvement`, `Access_to_Resources`) untuk meningkatkan R2.
2. Mencoba model lain seperti XGBoost/Gradient Boosting dan membandingkan metrik.
3. Menambahkan fitur simpan riwayat prediksi atau export hasil.
4. Deploy ke Streamlit Community Cloud agar dapat diakses publik melalui link.