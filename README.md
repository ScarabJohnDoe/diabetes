# 🩺 Alat Prediksi Risiko Diabetes

> **Sistem skrining awal berbasis Machine Learning untuk tenaga kesehatan**
>
> ⚠️ **Penting:** Tools ini adalah alat bantu skrining, **bukan pengganti diagnosis medis**.

---

## 📋 Daftar Isi
1. [Tujuan Tools](#tujuan-tools)
2. [Target Pengguna](#target-pengguna)
3. [Dataset](#dataset)
4. [Variabel Prediktor](#variabel-prediktor)
5. [Metode Machine Learning](#metode-machine-learning)
6. [Performa Model](#performa-model)
7. [Cara Menggunakan](#cara-menggunakan)
8. [Keterbatasan Model](#keterbatasan-model)
9. [Aspek Etik dan Privasi](#aspek-etik-dan-privasi)
10. [Referensi](#referensi)

---

## 🎯 Tujuan Tools

Tools ini dirancang untuk:

1. **Memprediksi risiko diabetes** berdasarkan gejala klinis pasien (tanpa tes laboratorium)
2. **Menampilkan probabilitas risiko** dalam bentuk persentase
3. **Mengidentifikasi faktor risiko** spesifik yang meningkatkan atau menurunkan risiko
4. **Memberikan rekomendasi** pemeriksaan lanjutan yang sesuai

Alur penggunaan: Tenaga kesehatan mengisi gejala pasien → sistem memproses → hasil prediksi
dan rekomendasi ditampilkan secara real-time.

---

## 👩‍⚕️ Target Pengguna

- Dokter umum, dokter keluarga, dokter puskesmas
- Perawat dan bidan yang melakukan skrining komunitas
- Tenaga kesehatan di fasilitas pelayanan kesehatan tingkat pertama (FKTP)
- Peneliti kesehatan untuk keperluan skrining populasi

---

## 📊 Dataset

| Atribut | Detail |
|---|---|
| **Nama** | Early Stage Diabetes Risk Prediction Dataset |
| **Sumber** | UCI Machine Learning Repository |
| **URL** | https://archive.ics.uci.edu/dataset/529 |
| **Jumlah Sampel** | 520 pasien |
| **Lokasi Pengumpulan** | Sylhet Diabetes Hospital, Bangladesh (2020) |
| **Label Target** | Positif Diabetes / Negatif Diabetes |

**Alasan pemilihan dataset:**
- Menggunakan variabel **berbasis gejala** yang dapat dikumpulkan lewat anamnesis (tanpa tes lab)
- Data dari **fasilitas kesehatan nyata** (bukan data sintetis)
- Tersedia bebas dan memiliki **dokumentasi lengkap**
- Telah divalidasi dalam **publikasi ilmiah peer-reviewed**
- Distribusi kelas yang relatif seimbang (61.5% positif, 38.5% negatif)

---

## 📌 Variabel Prediktor

| # | Variabel | Tipe | Deskripsi Klinis |
|---|---|---|---|
| 1 | Usia | Numerik | Usia pasien (tahun) |
| 2 | Jenis Kelamin | Kategorik | Laki-laki / Perempuan |
| 3 | Poliuria | Biner | BAK ≥8×/hari atau volume >2.5 L/hari |
| 4 | Polidipsia | Biner | Rasa haus berlebihan |
| 5 | Penurunan BB mendadak | Biner | BB turun >5% dalam 1 bulan tanpa diet |
| 6 | Kelemahan | Biner | Kelelahan tidak biasa |
| 7 | Polifagia | Biner | Rasa lapar berlebihan |
| 8 | Infeksi jamur kelamin | Biner | Candida rekuren |
| 9 | Pandangan kabur | Biner | Penglihatan buram intermiten |
| 10 | Gatal-gatal | Biner | Pruritus tanpa sebab jelas |
| 11 | Irritabilitas | Biner | Perubahan mood mudah tersinggung |
| 12 | Penyembuhan luka lambat | Biner | Luka sembuh >2 minggu |
| 13 | Paresis parsial | Biner | Kelemahan otot sebagian |
| 14 | Kekakuan otot | Biner | Stiffness terutama pagi hari |
| 15 | Alopecia | Biner | Kerontokan rambut abnormal |
| 16 | Obesitas | Biner | BMI ≥30 kg/m² |

---

## 🤖 Metode Machine Learning

**Model yang dibandingkan:**

| Model | Kelebihan | Kekurangan |
|---|---|---|
| Logistic Regression | Mudah diinterpretasi, cepat | Tidak menangkap hubungan non-linear |
| Decision Tree | Visualisasi mudah, interpretabel | Mudah overfit jika tidak di-prune |
| Random Forest | Akurasi tinggi, robust | Kurang interpretabel langsung |
| XGBoost | Performa terbaik umumnya | Butuh tuning hyperparameter |

**Kriteria pemilihan model terbaik:**
Skor komposit = 40% AUC-ROC + 40% F1-Score + 20% Sensitivitas

> Sensitivitas diprioritaskan untuk **meminimalkan false negative** (pasien diabetes yang terlewat skrining) — prinsip penting dalam alat skrining kesehatan.

**Pipeline preprocessing:**
1. Pembersihan nama kolom
2. Encoding label target (Positif=1, Negatif=0)
3. Encoding variabel kategorik (Ya=1, Tidak=0)
4. Stratified train/test split 80:20

---

## 📈 Performa Model

Performa akan terisi setelah menjalankan `train_model.py`. Lihat bagian "Performa Model Detail"
di sidebar aplikasi Streamlit, atau cek file `models/metadata.json`.

**Metrik evaluasi yang digunakan:**

| Metrik | Keterangan |
|---|---|
| **Akurasi** | Proporsi prediksi benar keseluruhan |
| **Sensitivitas (Recall)** | Proporsi diabetes terdeteksi — **prioritas utama skrining** |
| **Spesifisitas** | Proporsi non-diabetes teridentifikasi |
| **Presisi** | Proporsi "berisiko" yang benar-benar positif |
| **F1-Score** | Harmonik presisi dan recall |
| **ROC-AUC** | Kemampuan diskriminasi keseluruhan |

---

## 🚀 Cara Menggunakan

### Prasyarat
- Python 3.9 atau lebih baru
- Koneksi internet (untuk unduh dataset pertama kali)

### Langkah 1: Instalasi dependensi

```bash
cd diabetes-predictor
pip install -r requirements.txt
```

### Langkah 2: Latih model (wajib dilakukan sekali)

```bash
python train_model.py
```

Script ini akan:
- Mengunduh dataset dari UCI secara otomatis
- Melatih 4 model ML dan membandingkan performanya
- Menyimpan model terbaik ke `models/best_model.pkl`
- Menyimpan metadata ke `models/metadata.json`
- Menyimpan plot EDA dan evaluasi ke folder `data/`

### Langkah 3: Jalankan aplikasi web

```bash
streamlit run app.py
```

Buka browser di: **http://localhost:8501**

### Langkah 4: Gunakan aplikasi

1. Isi data pasien di formulir (usia, jenis kelamin, dan 14 gejala klinis)
2. Klik tombol **"Prediksi Risiko Diabetes"**
3. Baca hasil:
   - Klasifikasi risiko (Berisiko / Tidak Berisiko)
   - Persentase probabilitas risiko
   - Faktor yang meningkatkan risiko
   - Faktor yang menurunkan risiko
   - Rekomendasi pemeriksaan lanjutan

---

## ⚠️ Keterbatasan Model

1. **Asal data:** Dataset dikumpulkan di Bangladesh — mungkin ada perbedaan karakteristik
   populasi dengan pasien Indonesia

2. **Tanpa data laboratorium:** Model tidak menggunakan gula darah, HbA1c, atau profil lipid
   yang merupakan standar emas diagnosis diabetes

3. **Variabel subjektif:** Semua variabel berbasis laporan pasien (dapat terpengaruh bias recall)

4. **Ukuran sampel:** Hanya 520 rekaman — relatif kecil untuk generalisasi luas

5. **Satu jenis diabetes:** Dataset tidak membedakan tipe 1, tipe 2, dan gestasional

6. **Bukan pengganti klinis:** Hasil harus selalu divalidasi dengan pemeriksaan klinis lengkap

---

## 🔒 Aspek Etik dan Privasi

- **Tidak ada penyimpanan data:** Data pasien yang dimasukkan tidak disimpan di mana pun
- **Tidak ada transmisi data:** Aplikasi berjalan 100% lokal — tidak ada data dikirim ke internet
- **Anonimitas:** Sistem tidak meminta atau menyimpan identitas pasien
- **Transparansi:** Metode, dataset, dan keterbatasan diungkapkan secara terbuka
- **Informed consent:** Tenaga kesehatan bertanggung jawab menjelaskan sifat alat ini kepada pasien
- **Tidak menggantikan dokter:** Keputusan klinis tetap merupakan hak dan tanggung jawab dokter

---

## 📚 Referensi

1. **Islam, M.M.F., Ferdousi, R., Rahman, S., & Bushra, H.Y. (2020).** Likelihood prediction
   of diabetes at early stage using data mining techniques. *Computer Vision and Machine
   Intelligence in Medical Image Analysis*, pp. 113–125. Springer.
   DOI: https://doi.org/10.1007/978-981-13-8798-2_12

2. **American Diabetes Association. (2024).** Standards of Care in Diabetes—2024.
   *Diabetes Care*, 47(Supplement 1). DOI: https://doi.org/10.2337/dc24-Sint

3. **International Diabetes Federation. (2023).** IDF Diabetes Atlas, 11th edition.
   Brussels: IDF. https://diabetesatlas.org

4. **Kementerian Kesehatan RI. (2018).** Riset Kesehatan Dasar (RISKESDAS) 2018.
   Jakarta: Badan Penelitian dan Pengembangan Kesehatan.

5. **WHO. (2023).** Diabetes. World Health Organization.
   https://www.who.int/news-room/fact-sheets/detail/diabetes

---

> Dikembangkan untuk keperluan edukasi dan penelitian kesehatan.
> Seluruh keputusan klinis tetap merupakan tanggung jawab tenaga medis yang berwenang.
