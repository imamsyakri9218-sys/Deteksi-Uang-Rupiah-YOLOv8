# Deteksi-Uang-Rupiah-YOLOv8
Proyek UAS Pembelajaran Mesin Lanjut (ECS60233) – Teknik Komputer, Universitas Andalas
# Deteksi Nominal Uang Kertas Rupiah Realtime Berbasis YOLOv8

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/imamsyakri9218-sys/Deteksi-Uang-Rupiah-YOLOv8/blob/main/PML_Kel_Suneo.ipynb)

**Proyek UAS Pembelajaran Mesin Lanjut (ECS60233)**  
Teknik Komputer – Universitas Andalas

---

## Anggota Kelompok

| No | Nama | NIM |
|----|------|-----|
| 1 | Fariz Arditio Arafat | 2311513025 |
| 2 | Muhammad Imam Syakri | 2311513009 |
| 3 | Andri Muhammad Arief | 2311512035 |

## Deskripsi Proyek

Proyek ini mengembangkan sistem deteksi nominal uang kertas Rupiah
secara real-time menggunakan algoritma YOLOv8 dengan membandingkan
dua arsitektur model, yaitu YOLOv8n dan YOLOv8s.

Sistem dikembangkan untuk membantu proses transaksi pembayaran
tunai di kantin kampus serta mendukung pengguna tunanetra
dalam mengenali nominal uang kertas Rupiah.

## Kelas Deteksi

Sistem mampu mendeteksi tujuh nominal uang kertas Rupiah.

- Rp1.000
- Rp2.000
- Rp5.000
- Rp10.000
- Rp20.000
- Rp50.000
- Rp100.000

## Dataset

Dataset terdiri atas 500 citra uang kertas Rupiah yang berasal
dari data primer dan data sekunder.

| Sumber Dataset | Jumlah |
|----------------|--------|
| Data sekunder (Kaggle) | 350 citra |
| Data primer (foto mandiri) | 150 citra |
| **Total** | **500 citra** |

Sumber data sekunder menggunakan dataset Kaggle
"Uang emisi 2022 baru" oleh fannyzahrahramadhan.

### Pembagian Dataset

| Dataset | Jumlah | Persentase |
|---------|--------|------------|
| Training | 350 | 70% |
| Validation | 75 | 15% |
| Testing | 75 | 15% |
| **Total** | **500** | **100%** |

## Metode Penelitian

1. Pengumpulan dataset
2. Anotasi dan persiapan dataset
3. Pembagian dataset
4. Pelatihan model YOLOv8n dan YOLOv8s
5. Evaluasi performa model
6. Analisis kesalahan deteksi
7. Pengujian model secara real-time

## Hasil Pengujian

### Perbandingan Performa Model

| Parameter | YOLOv8n | YOLOv8s |
|-----------|---------|---------|
| Precision | 98,34% | 99,08% |
| Recall | 99,61% | 99,70% |
| mAP50 | 100% | 100% |
| mAP50-95 | 98,79% | 98,88% |
| FPS GPU T4 | 36,8 | 40,0 |
| FPS CPU | 8,3 | 3,2 |
| Ukuran Model | 6,5 MB | 22,5 MB |

### Pemilihan Model Terbaik

YOLOv8n dipilih sebagai model untuk implementasi real-time
berdasarkan pertimbangan berikut.

- Performa deteksi mendekati YOLOv8s.
- Kecepatan inferensi CPU sekitar 2,6 kali lebih tinggi.
- Ukuran model sekitar 3,5 kali lebih kecil.
- Lebih sesuai untuk implementasi pada perangkat dengan
  sumber daya komputasi terbatas.

Pengujian aplikasi menggunakan webcam pada laptop demonstrasi
menghasilkan kecepatan sekitar 22 FPS.

## Teknologi yang Digunakan

- Python
- Google Colab
- Ultralytics YOLOv8
- OpenCV

## Isi Repositori

| File | Keterangan |
|------|------------|
| `PML_Kel_Suneo.ipynb` | Notebook pelatihan dan evaluasi model |
| `best_yolov8n.pt` | Bobot model YOLOv8n terbaik |
| `kasir_rupiah_realtime.py` | Program deteksi menggunakan webcam |
| `README.md` | Dokumentasi proyek |
| `.gitignore` | Konfigurasi file yang diabaikan Git |

## Cara Menjalankan Program

### 1. Clone Repository

```bash
git clone https://github.com/imamsyakri9218-sys/Deteksi-Uang-Rupiah-YOLOv8.git
```

### 2. Masuk ke Direktori Proyek

```bash
cd Deteksi-Uang-Rupiah-YOLOv8
```

### 3. Instalasi Library

```bash
pip install ultralytics opencv-python
```

### 4. Menjalankan Deteksi Realtime

```bash
python kasir_rupiah_realtime.py --model best_yolov8n.pt --conf 0.593
```

Pastikan webcam tersedia dan dapat diakses oleh perangkat.

## Google Colab

Notebook pelatihan dan evaluasi model dapat diakses melalui
tombol berikut.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/imamsyakri9218-sys/Deteksi-Uang-Rupiah-YOLOv8/blob/main/PML_Kel_Suneo.ipynb)

## Kesimpulan

Hasil pengujian menunjukkan bahwa YOLOv8n dan YOLOv8s memiliki
performa deteksi yang tinggi dalam mengenali tujuh nominal
uang kertas Rupiah. YOLOv8n dipilih untuk implementasi
real-time karena memiliki ukuran model yang lebih kecil dan
kecepatan inferensi CPU yang lebih tinggi dengan selisih
mAP50-95 sebesar 0,09 poin persentase.

---

**Teknik Komputer | Universitas Andalas**

**Pembelajaran Mesin Lanjut | ECS60233**
